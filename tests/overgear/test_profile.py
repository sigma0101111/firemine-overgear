"""Tests of phase 6, profile: the parsers of the engines' own loggers, the two summaries, the plan that makes the series and the report
that reads it.

The parsers run on real logs saved in fixtures/: vk-perf.log holds three blocks of the Vulkan perf logger (a decode graph of Qwen4
without drafts and the verification graph of the same model with one MTP draft, both from the lab of 2026-12-04, and a block made by
hand whose totals are printed in exponent form, as a prompt graph of 4,096 tokens prints them), strata-stages.engine.log holds two
real lines of the Strata engine (the decode timing of one request and the GPU stages of another). The plan and the report run on the
fake machine of test_phases.py: no GPU, no engine, no job (the submit is patched).
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import unittest
from unittest import mock

from overgear import arms, campaign, cli, handoff, jobs, logs, machine, nemoprofile, phases, profile, rules, series
from overgear.campaign import Campaign

from . import test_nemoprofile
from .test_arms import CONTEXT
from .test_phases import PhasesBase
from .test_series import read_json

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name: str) -> str:
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as stream:
        return stream.read()


fixture_text = read


def fixture_bytes(name: str) -> bytes:
    with open(os.path.join(HERE, "fixtures", name), "rb") as stream:
        return stream.read()


def blk(nodes: int, total: float | None = None, line: int = 1) -> dict:
    """A parsed block of `nodes` graph nodes, as `parse_vk_blocks` gives it (one entry that holds them all)."""
    total = float(nodes) * 4 if total is None else total
    entry = {"name": "ADD", "count": nodes, "avg_us": total / nodes, "total_us": total, "gflops": None, "fusion": None, "op": "ADD"}
    return {"line": line, "entries": [entry], "nodes": nodes, "total_us": total, "sum_us": total}


def window(windows: int, **fields) -> dict:
    """A parsed decode timing line with the fields given."""
    return {"line": 1, "pipelined": False, "windows": windows, **fields}


PERF_BLOCK = read("vk-perf.log").splitlines()[:71]  # the 2157-node graph, as it stands in the lab's log (lines 4820-4890)


def repeated(times: int = 4) -> str:
    """A perf log of `times` of the same decode block with a server line between each, as the logger and llama-server write one file."""
    separator = "0.03.736.875 I slot print_timing: id  0 | task 0 | prompt eval time =     127.42 ms /    35 tokens (    3.64 ms per token,   274.69 tokens per second)"
    return "\n".join(("\n".join(PERF_BLOCK), separator) * times) + "\n"


CONC_BLOCK = ("----------------\nVulkan Timings:\nCONCAT, FILL: 28 x 2.984 us = 83.56 us\n"
              "CPY, GET_ROWS, FILL, CPY: 1312 x 4.095 us = 5372.64 us (63.9888 GFLOPS/s)\nTotal time: 5456.2 us.\n")

# A pipelined decode timing line: the format string of generate.cpp (0.2.26, line 24080) with the numbers of the serial line of the fixture.
PIPELINED = ("strata decode timing: 175 windows, avg T 1.67, 1.46 tokens/window, 19.49 ms/window = verify 18.10 (GPU-reach wait 9.60 + "
             "per-layer host 7.67 [plan 0.02 actq 0.02 jobs 0.01 CPU 2.39] + stage 5.23) + commit/emit 0.01 + draft 1.34; per layer-window: "
             "CPU experts 1.22 (1.44 entries), VRAM hits 11.93, PCIe 0.02; adapt wait 0.03 join 0.00, 9.3 swaps/window")


class VkBlocksTest(unittest.TestCase):
    def test_vk_block_from_the_real_log(self):
        block = profile.parse_vk_blocks(read("vk-perf.log"))[0]
        self.assertEqual(block["nodes"], 2157)
        self.assertAlmostEqual(block["total_us"], 8265.08)
        entry = next(e for e in block["entries"] if e["name"].startswith("MUL_MAT_ID_MUL"))
        self.assertEqual((entry["fusion"], entry["op"], entry["count"]), ("MUL_MAT_ID_MUL", "MUL_MAT_ID_VEC", 8))

    def test_the_fixture_holds_three_blocks_in_order(self):
        blocks = profile.parse_vk_blocks(read("vk-perf.log"))
        self.assertEqual([block["nodes"] for block in blocks], [2157, 2428, 95])
        self.assertEqual(blocks[1]["total_us"], 9608.88)  # the verification graph of the MTP log (lab fuse/prof/server-ref-mtp1.log)
        self.assertEqual([block["line"] for block in blocks], [1, 72, 143])  # the line of the dashes that start each

    def test_the_sum_of_the_entries_is_the_total_up_to_rounding(self):
        for block in profile.parse_vk_blocks(read("vk-perf.log")):
            self.assertAlmostEqual(block["sum_us"], block["total_us"], delta=0.5, msg=block["line"])

    def test_every_field_of_an_entry(self):
        block = profile.parse_vk_blocks(read("vk-perf.log"))[0]
        flash = next(e for e in block["entries"] if e["name"].startswith("FLASH_ATTN_EXT"))
        self.assertEqual((flash["count"], flash["avg_us"], flash["total_us"], flash["gflops"]), (10, 12.76, 127.6, 328.707))
        self.assertEqual((flash["fusion"], flash["op"]), (None, "FLASH_ATTN_EXT"))
        add = next(e for e in block["entries"] if e["name"] == "ADD")
        self.assertEqual((add["count"], add["avg_us"], add["total_us"], add["gflops"]), (80, 1.721, 137.68, None))
        self.assertEqual(len(block["entries"]), 68)

    def test_exponent_totals_are_parsed(self):                 # Review Focus 2
        block = profile.parse_vk_blocks(read("vk-perf.log"))[-1]
        self.assertEqual(block["total_us"], 1.23457e+06)
        big = block["entries"][0]
        self.assertEqual((big["count"], big["avg_us"], big["total_us"], big["gflops"]), (1, 1.00123e+06, 1.00123e+06, 2100.3))
        self.assertEqual(block["sum_us"], 1.23457e+06)
        self.assertEqual(block["nodes"], 95)

    def test_a_name_is_split_into_its_fusion_and_its_op(self):
        for name, expected in (("MUL_MAT_ID_MUL MUL_MAT_ID_VEC iq3_s m=2048 n=8 k=512 n_expert=256", ("MUL_MAT_ID_MUL", "MUL_MAT_ID_VEC")),
                               ("MULTI_ADD ADD", ("MULTI_ADD", "ADD")),
                               ("GDN_CACHE GATED_DELTA_NET", ("GDN_CACHE", "GATED_DELTA_NET")),
                               ("RMS_NORM_MUL RMS_NORM(2048,4,1,1)", ("RMS_NORM_MUL", "RMS_NORM")),
                               ("TOPK_MOE_EARLY_SOFTMAX_NORM SOFT_MAX", ("TOPK_MOE_EARLY_SOFTMAX_NORM", "SOFT_MAX")),
                               ("MUL_MAT_VEC q6_K m=248320 n=1 k=2048", (None, "MUL_MAT_VEC")),
                               ("MUL_MAT f32 m=256 n=16 k=256", (None, "MUL_MAT")),
                               ("FLASH_ATTN_EXT dst(256,16,1,1),  q(256,1,16,1)", (None, "FLASH_ATTN_EXT")),
                               ("TOP_K K=64 (64,1,1,1)", (None, "TOP_K")),
                               ("RMS_NORM(2048,4,1,1)", (None, "RMS_NORM")),
                               ("ADD", (None, "ADD")),
                               ("CONCAT, FILL", (None, "CONCAT"))):  # a barrier interval of the concurrent logger: names joined by ", "
            with self.subTest(name=name):
                self.assertEqual(profile.split_name(name), expected)

    def test_a_concurrent_block_keeps_the_joined_name(self):
        block = profile.parse_vk_blocks(CONC_BLOCK)[0]
        self.assertEqual((block["nodes"], block["total_us"]), (1340, 5456.2))
        self.assertEqual(block["entries"][0]["name"], "CONCAT, FILL")
        self.assertEqual(block["entries"][1]["gflops"], 63.9888)

    def test_server_lines_between_the_blocks_and_inside_one_are_ignored(self):
        lines = PERF_BLOCK[:10] + ["0.03.736.900 I slot update: something"] + PERF_BLOCK[10:]
        text = "\n".join(["loading the model", *lines, "0.03.736.875 I slot print_timing: id  0 | task 0 |  eval time = 1 ms / 1 tokens"])
        blocks = profile.parse_vk_blocks(text)
        self.assertEqual([(block["line"], block["nodes"]) for block in blocks], [(2, 2157)])

    def test_a_block_cut_before_its_total_has_none(self):
        text = "\n".join(PERF_BLOCK[:-1])  # the log ends before `Total time`
        blocks = profile.parse_vk_blocks(text)
        self.assertEqual(len(blocks), 1)
        self.assertIsNone(blocks[0]["total_us"])
        self.assertEqual(blocks[0]["nodes"], 2157)
        self.assertAlmostEqual(blocks[0]["sum_us"], 8265.08, delta=0.5)

    def test_a_header_with_no_total_before_the_next_header_is_a_cut_block(self):
        text = "\n".join(PERF_BLOCK[:20] + PERF_BLOCK)
        blocks = profile.parse_vk_blocks(text)
        self.assertEqual([block["total_us"] is None for block in blocks], [True, False])

    def test_no_block_is_no_error(self):
        self.assertEqual(profile.parse_vk_blocks("hello\nVulkan: nothing\n"), [])
        self.assertEqual(profile.parse_vk_blocks(""), [])


class VkSummaryTest(unittest.TestCase):
    def test_vk_summary_picks_the_verification_graph_of_a_cycle(self):
        blocks = [blk(87), blk(2428), blk(77)] * 4
        self.assertEqual(profile.vk_summary(blocks, [])["decode"]["nodes"], 2428)
        self.assertEqual(profile.vk_summary(blocks, [])["cycle"], [87, 2428, 77])

    def test_the_graphs_of_the_warm_up_do_not_make_the_decode_graph(self):
        # the lab's log without drafts: three warm-up graphs of 2340 nodes, then 65 graphs of 2157: the largest total seen three times is
        # the warm-up's, and the decode graph is the one the end of the log repeats
        blocks = [blk(2340)] * 3 + [blk(2157)] * 65
        summary = profile.vk_summary(blocks, [])
        self.assertEqual((summary["decode"]["nodes"], summary["cycle"]), (2157, [2157]))

    def test_the_cycle_keeps_the_order_of_the_first_appearance_whatever_the_tail_starts_with(self):
        blocks = [blk(2702), blk(87), blk(78), blk(78)] + [blk(87), blk(2428), blk(77)] * 20
        self.assertEqual(profile.vk_summary(blocks[:-1], [])["cycle"], [87, 2428, 77])  # the tail of 30 starts in the middle of a cycle

    def test_a_total_seen_twice_is_not_a_cycle(self):
        summary = profile.vk_summary([blk(2157), blk(2157), blk(87)], [])
        self.assertIsNone(summary["decode"])
        self.assertEqual(summary["cycle"], [])
        self.assertRegex(" ".join(summary["warnings"]), "no graph repeats at least 3 times")

    def test_the_decode_figures_are_those_of_the_blocks_of_that_graph(self):
        first = profile.parse_vk_blocks(read("vk-perf.log"))[0]
        slower = dict(first, total_us=9000.0, line=999)
        summary = profile.vk_summary([first, first, slower], [])
        decode = summary["decode"]
        self.assertEqual((decode["nodes"], decode["blocks"], decode["line"]), (2157, 3, first["line"]))
        self.assertEqual(decode["total_us"], 8265.08)  # the median of the three
        top = decode["top"]
        self.assertEqual(len(top), 15)
        self.assertEqual(top[0]["name"], "MUL_MAT_VEC q5_K m=12288 n=1 k=2048")
        self.assertEqual((top[0]["count"], top[0]["total_us"]), (30, 704.36))
        self.assertAlmostEqual(top[0]["share"], 704.36 / 8265.08, places=4)
        self.assertEqual([entry["total_us"] for entry in top], sorted((entry["total_us"] for entry in top), reverse=True))
        self.assertEqual(set(top[0]), {"name", "count", "total_us", "share"})

    def test_the_entries_are_those_of_the_graph_that_took_the_median(self):
        # Muse Glimmer 1.5 on 2026-12-24: the last graph came after a prompt of 33,792 cells and took 35.1 ms against a median of 31.4: its attention was three times
        # the median's, and its shares put over the median's time made 24.2 ms of the 26.9 that its matrix products take: a rule let them pass
        def graph(attention: float, line: int) -> dict:
            entries = [{"name": "MUL_MAT_VEC q4_K m=8 n=1 k=8", "op": "MUL_MAT_VEC", "fusion": None, "count": 1, "total_us": 27000.0},
                       {"name": "FLASH_ATTN_EXT dst(1,1,1,1)", "op": "FLASH_ATTN_EXT", "fusion": None, "count": 1, "total_us": attention}]
            return {"nodes": 900, "total_us": 27000.0 + attention, "sum_us": 27000.0 + attention, "entries": entries, "line": line, "complete": True}
        decode = profile.vk_summary([graph(3000.0, 1), graph(3500.0, 2), graph(4000.0, 3), graph(12000.0, 4)], [])["decode"]
        self.assertEqual((decode["total_us"], decode["line"], decode["blocks"]), (30500.0, 2, 4))  # of an even number, the lower of the two in the middle: a graph that ran
        self.assertAlmostEqual(decode["by_op"]["MUL_MAT_VEC"] * decode["total_us"], 27000.0, delta=5)

    def test_fused_counts_the_groups_of_each_fusion(self):
        fused = profile.vk_summary([profile.parse_vk_blocks(read("vk-perf.log"))[0]] * 3, [])["decode"]["fused"]
        self.assertEqual(fused["SIGMOID_MUL"], 41)
        self.assertEqual(fused["MUL_MAT_ID_MUL"], 8 + 16 + 16)
        self.assertEqual(fused["RMS_NORM_MUL"], 10 + 30 + 10 + 84 + 10 + 10)
        self.assertEqual(fused["GDN_CACHE"], 30)
        self.assertNotIn("MUL_MAT_VEC", fused)  # an op, not a fusion

    def test_by_op_is_the_share_of_the_time_of_each_op(self):
        by_op = profile.vk_summary([profile.parse_vk_blocks(read("vk-perf.log"))[0]] * 3, [])["decode"]["by_op"]
        self.assertAlmostEqual(sum(by_op.values()), 1.0, places=3)
        self.assertEqual(next(iter(by_op)), "MUL_MAT_VEC")  # the largest share first
        self.assertGreater(by_op["MUL_MAT_VEC"], by_op["MUL_MAT_ID_VEC"])
        self.assertIn("FLASH_ATTN_EXT", by_op)

    def test_the_attention_is_that_of_the_step_at_the_longest_text_that_repeats(self):
        """The step is read at the median block, which is a short request's; the attention is the one part that grows with the text."""
        def step(cells: int, us: float, line: int, others: float = 9000.0) -> dict:
            text = ("Vulkan Timings:\nFLASH_ATTN_EXT dst(128,32,6,1),  q(128,6,32,1),  k(128,%d,2,1),  v(128,%d,2,1),  m(%d,6,1,1): 13 x %g us = %g us\nFLASH_ATTN_EXT dst(128,32,6,1),  q(128,6,32,1),  k(128,2560,2,1),  "
                    "v(128,2560,2,1),  m(2560,6,1,1): 39 x 30 us = 1170 us\nMUL_MAT_VEC q4_K m=19968 n=6 k=6656: 104 x %g us = %g us\nTotal time: %g us.\n"
                    % (cells, cells, cells, us, 13 * us, others / 104, others, 13 * us + 1170 + others))
            return {**profile.parse_vk_blocks(text)[0], "line": line}

        short, long = [step(2560, 30.0, at) for at in range(6)], [step(33792, us, 10 + us) for us in (240.0, 250.0, 245.0)]
        read = profile.vk_summary(short + long + [step(77824, 690.0, 99)], [])["decode"]  # one block at 77,824 cells: no measure
        self.assertEqual((read["total_us"], read["line"]), (10560.0, 5))  # the step is the short one's
        found = read["attention"]
        self.assertEqual((found["cells"], found["blocks"], found["total_us"], found["us"]), (33792, 3, 13355.0, 13 * 245.0 + 1170))
        self.assertEqual([(each["count"], each["total_us"]) for each in found["entries"]], [(13, 3185.0), (39, 1170.0)])  # the longest first, and no other node
        self.assertEqual(sorted(found["entries"][0]), ["count", "name", "total_us"])
        self.assertIsNone(profile.vk_summary([blk(2157)] * 4, [])["decode"]["attention"])  # a step with none

    def test_barrier_intervals_are_the_decode_graph_of_the_concurrent_blocks(self):
        serial = [blk(87), blk(2428), blk(77)] * 4
        concurrent = [blk(70), blk(1340), blk(60)] * 4
        summary = profile.vk_summary(serial, concurrent)
        self.assertEqual(summary["barrier_intervals"], 1340)
        self.assertEqual(summary["decode"]["nodes"], 2428)  # the serial count is the nodes, not the intervals
        self.assertIsNone(profile.vk_summary(serial, [])["barrier_intervals"])

    def test_a_concurrent_log_with_no_repeated_graph_is_said(self):
        summary = profile.vk_summary([blk(2157)] * 5, [blk(1340), blk(1000)])
        self.assertIsNone(summary["barrier_intervals"])
        self.assertRegex(" ".join(summary["warnings"]), "concurrent")

    def test_a_block_cut_by_the_end_of_the_log_is_left_out_and_said(self):
        cut = dict(blk(2157), total_us=None)
        summary = profile.vk_summary([blk(2157)] * 4 + [cut], [])
        self.assertEqual(summary["decode"]["blocks"], 4)
        self.assertRegex(" ".join(summary["warnings"]), "1 block cut before its Total time")

    def test_no_block_gives_no_decode_and_a_warning(self):
        summary = profile.vk_summary([], [])
        self.assertEqual((summary["decode"], summary["cycle"], summary["barrier_intervals"], summary["blocks"]), (None, [], None, 0))
        self.assertTrue(summary["warnings"])

    def test_the_keys_of_the_summary(self):
        summary = profile.vk_summary([blk(87), blk(2428), blk(77)] * 4, [blk(1340)] * 4)
        self.assertEqual(sorted(summary), ["barrier_intervals", "blocks", "cycle", "decode", "warnings"])
        self.assertEqual(sorted(summary["decode"]), ["attention", "blocks", "by_op", "fused", "line", "nodes", "top", "total_us"])


# The blocks of a real log of Mistral 5 Nano (nemochonk) on llama-next-vulkan b13448 with `--n-cpu-moe 31`, MTP with one draft: 160 tokens in 105 steps,
# serial and concurrent logger (the lab of 2026-12-18, 2778 blocks each; the fixtures keep one block of each size, from the steady decode). A step is
# 24 splits of the verification (`116 40 43 66 40 43 43 66 ... 43 43 351`, the last holds the output head: m=262144 rows), then the drafter's update
# graph (33 nodes, no head) and, in 79 steps of 105, its draft graph (37 nodes, with a head of its own). The concurrent logger prints a block only up
# to the last barrier of a graph, so the heads are in none of its blocks but the draft's.
VERIFY = [116, 40, 43, 66, 40, 43, 43, 66, 40, 43, 43, 66, 40, 43, 43, 66, 40, 43, 43, 66, 40, 43, 43, 351]
CONC_VERIFY = [76, 26, 30, 40, 26, 29, 30, 40, 26, 29, 30, 40, 26, 29, 30, 40, 26, 29, 30, 40, 26, 29, 30, 228]


def pieces(name: str) -> dict:
    """{nodes: the text of the block} of a fixture of real blocks."""
    text = read(name)
    return {block["nodes"]: "\n".join(text.splitlines()[block["line"] - 1:block["line"] - 1 + len(block["entries"]) + 3]) + "\n"
            for block in profile.parse_vk_blocks(text)}


NANO, NANO_CONC = pieces("nano-vk-serial.log"), pieces("nano-vk-concurrent.log")


def nano_log(drafts: list, pieces_: dict = NANO, verify: list = VERIFY, update: int = 33, draft: int = 37) -> str:
    """The log of a decode: a verification, then for each flag of `drafts` the drafter's update graph, its draft graph when the flag is true, and the
    next verification. The text is that of the blocks, one after the other."""
    order = list(verify)
    for drafted in drafts:
        order += [update] + ([draft] if drafted else []) + verify
    return "".join(pieces_[nodes] for nodes in order)


DRAFTS = [True, False, True, True, False, True, False, True, True, True]  # 7 steps after a draft, 3 after none
NANO_US = {block["nodes"]: block["total_us"] for block in profile.parse_vk_blocks(read("nano-vk-serial.log"))}
WITH_DRAFT = sum(VERIFY) + 33 + 37
WITHOUT_DRAFT = sum(VERIFY) + 33


def vk_text(entries: list) -> str:
    """One block of the Vulkan perf logger as ggml-vulkan.cpp prints it; `entries` are (name, count, average us)."""
    lines = ["----------------", "Vulkan Timings:"]
    for name, count, average in sorted(entries):
        lines.append("%s: %d x %g us = %g us" % (name, count, average, count * average))
    return "\n".join(lines + ["Total time: %g us." % sum(count * average for _, count, average in entries)]) + "\n"


def headed(nodes: int, total: float | None = None) -> dict:
    """A parsed block of `nodes` nodes of a whole graph: the output head is one of them."""
    block = blk(nodes, total)
    head = {"name": "MUL_MAT_VEC q6_K m=248320 n=1 k=2048", "count": 1, "avg_us": 400.0, "total_us": 400.0, "gflops": None, "fusion": None, "op": "MUL_MAT_VEC"}
    block["entries"][0] = dict(block["entries"][0], count=nodes - 1, total_us=block["total_us"] - 400.0)
    block["entries"].append(head)
    return block


class SplitStepTest(unittest.TestCase):
    """With experts on the CPU a token is 24 graphs of the card, and the logger prints a block for each: the summary describes the whole step."""

    def summary(self, drafts=DRAFTS, conc=None, wall=None) -> dict:
        return profile.vk_summary(profile.parse_vk_blocks(nano_log(drafts)), profile.parse_vk_blocks(conc) if conc else [], wall)

    def test_the_blocks_of_the_fixtures_are_the_real_ones(self):
        self.assertEqual(sorted(NANO), [33, 37, 40, 43, 66, 116, 351])
        self.assertEqual(sorted(NANO_CONC), [22, 24, 26, 29, 30, 40, 76, 228])
        self.assertEqual(len(profile.parse_vk_blocks(nano_log(DRAFTS))), 24 * 11 + 10 + 7)

    def test_a_step_is_the_splits_of_its_verification_and_the_drafters_graphs_next_to_them(self):
        summary = self.summary()
        decode = summary["decode"]
        self.assertEqual((decode["nodes"], decode["blocks"], summary["splits"]), (WITH_DRAFT, 7, 26))
        self.assertEqual(summary["cycle"], [WITH_DRAFT, WITHOUT_DRAFT])  # the first appearance in the log, the first verification (nothing before it) is not repeated
        self.assertEqual(summary["blocks"], 24 * 11 + 17)
        self.assertEqual(summary["warnings"][:0], [])

    def test_the_total_time_and_the_entries_are_the_sums_over_the_splits(self):
        blocks = profile.parse_vk_blocks(nano_log(DRAFTS))
        decode = profile.vk_summary(blocks, [])["decode"]
        step = blocks[24:24 + 26]  # the first step after a draft: the update graph, the draft graph, a verification
        self.assertEqual([block["nodes"] for block in step], [33, 37] + VERIFY)
        self.assertAlmostEqual(decode["total_us"], sum(block["total_us"] for block in step), places=2)
        head = next(entry for entry in decode["top"] if entry["name"] == "MUL_MAT_VEC q8_0 m=262144 n=1 k=3072")  # the verification's head and the draft's
        self.assertEqual(head["count"], 2)
        self.assertEqual(decode["top"][0]["name"], max(((e["name"], e["total_us"]) for e in decode["top"]), key=lambda pair: pair[1])[0])
        self.assertAlmostEqual(sum(decode["by_op"].values()), 1.0, places=2)
        norms = [entry["count"] for entry in decode["top"] if entry["name"].startswith("RMS_NORM+MUL RMS_NORM(3072,")]  # in every split of the verification
        self.assertTrue(norms and sum(norms) > 20)

    def test_the_fusions_of_the_second_llama_cpp_are_named_by_a_plus(self):
        decode = self.summary()["decode"]
        self.assertIn("RMS_NORM+MUL", decode["fused"])
        self.assertIn("MUL_MAT+SILU", decode["fused"])
        self.assertIn("MUL_MAT_VEC", decode["by_op"])  # the op after the fusion, not the first word

    def test_the_line_of_the_step_is_where_its_first_block_starts(self):
        text = nano_log(DRAFTS)
        blocks = profile.parse_vk_blocks(text)
        decode = profile.vk_summary(blocks, [])["decode"]
        last_with_draft = max(i for i in range(len(blocks)) if blocks[i]["nodes"] == 33 and blocks[i + 1]["nodes"] == 37)
        self.assertEqual(decode["line"], blocks[last_with_draft]["line"])

    def test_a_graph_that_the_card_holds_whole_is_read_as_it_was(self):
        blocks = [headed(87), headed(2428), headed(77)] * 4
        summary = profile.vk_summary(blocks, [])
        self.assertEqual((summary["cycle"], summary["decode"]["nodes"], summary["blocks"]), ([87, 2428, 77], 2428, 12))
        self.assertEqual(sorted(summary), ["barrier_intervals", "blocks", "cycle", "decode", "warnings"])  # no `splits`, no `off_gpu`
        self.assertEqual(sorted(summary["decode"]), ["attention", "blocks", "by_op", "fused", "line", "nodes", "top", "total_us"])
        self.assertEqual(summary["warnings"], [])

    def test_a_drafter_of_the_whole_card_without_a_head_in_its_update_graph_is_read_as_it_was(self):
        blocks = [blk(87), headed(2428), headed(77)] * 4  # the update graph (87 nodes) has no head: still one block of a verification of 2428
        summary = profile.vk_summary(blocks, [])
        self.assertEqual((summary["decode"]["nodes"], summary["cycle"]), (2428, [87, 2428, 77]))
        self.assertNotIn("splits", summary)

    def test_a_log_with_no_output_head_is_read_block_by_block_and_says_so(self):
        # the head may run on the CPU, or the vocabulary be small: then no block ends a step, and one split would describe it
        summary = profile.vk_summary(profile.parse_vk_blocks(NANO[40] * 8), [])
        self.assertEqual((summary["decode"]["nodes"], summary["decode"]["blocks"]), (40, 8))
        self.assertNotIn("splits", summary)
        self.assertRegex(" ".join(summary["warnings"]), "no block holds the output head")

    def test_the_head_is_a_matrix_product_of_at_least_20000_rows(self):
        narrow = vk_text([("MUL_MAT_VEC q4_K m=19999 n=1 k=4096", 1, 5.0)])
        self.assertRegex(" ".join(profile.vk_summary(profile.parse_vk_blocks(narrow * 8), [])["warnings"]), "no block holds the output head")
        wide = vk_text([("MUL_MAT_VEC q4_K m=20000 n=1 k=4096", 1, 5.0)])
        self.assertEqual(profile.vk_summary(profile.parse_vk_blocks(wide * 8), [])["warnings"], [])

    def test_a_step_that_the_end_of_the_log_cut_is_left_out(self):
        text = nano_log(DRAFTS) + NANO[33] + NANO[116] + NANO[40][:-30]  # the next step begins: two blocks and a third cut in its Total time line
        summary = profile.vk_summary(profile.parse_vk_blocks(text), [])
        self.assertEqual((summary["decode"]["blocks"], summary["decode"]["nodes"], summary["splits"]), (7, WITH_DRAFT, 26))
        self.assertRegex(" ".join(summary["warnings"]), "1 block cut before its Total time")

    def test_the_start_of_the_log_before_the_first_verification_ends_is_a_step_of_its_own(self):
        text = NANO[40] * 7 + NANO[351] + nano_log(DRAFTS)  # the log begins in a verification
        summary = profile.vk_summary(profile.parse_vk_blocks(text), [])
        self.assertEqual((summary["cycle"], summary["splits"]), ([WITH_DRAFT, WITHOUT_DRAFT], 26))

    def test_the_barrier_intervals_of_a_step_are_cut_out_of_the_concurrent_log_where_the_serial_one_is_cut(self):
        conc = nano_log(DRAFTS, NANO_CONC, CONC_VERIFY, 22, 24)
        summary = self.summary(conc=conc)
        self.assertEqual(summary["barrier_intervals"], sum(CONC_VERIFY) + 22 + 24)
        self.assertEqual(summary["warnings"][:0], [])

    def test_a_concurrent_log_of_the_first_requests_is_read_against_these_alone(self):
        """The concurrent companion runs one workload, the serial one all of them: the first requests are the same in both."""
        ends = "slot print_timing: id  0 | task 1 |        eval time =    3644.22 ms /   128 tokens (   28.69 ms per token,    34.85 tokens per second)\n"
        serial = nano_log(DRAFTS) + ends + nano_log(DRAFTS[:4]) + ends + nano_log(DRAFTS[2:]) + ends
        for requests, reaches in ((1, len((nano_log(DRAFTS) + ends).splitlines())), (3, None), (0, None)):
            self.assertEqual(profile._conc_reaches(serial, ends * requests), reaches)
        conc = nano_log(DRAFTS, NANO_CONC, CONC_VERIFY, 22, 24) + ends
        read_ = lambda reaches: profile.vk_summary(profile.parse_vk_blocks(serial), profile.parse_vk_blocks(conc), None, reaches)  # noqa: E731
        self.assertEqual(read_(profile._conc_reaches(serial, conc))["barrier_intervals"], sum(CONC_VERIFY) + 22 + 24)
        self.assertIsNone(read_(None)["barrier_intervals"])  # against all of them it does not pair

    def test_a_concurrent_log_that_does_not_pair_is_said(self):
        conc = nano_log(DRAFTS[:-1], NANO_CONC, CONC_VERIFY, 22, 24)
        summary = self.summary(conc=conc)
        self.assertIsNone(summary["barrier_intervals"])
        self.assertRegex(" ".join(summary["warnings"]), r"concurrent log: it has \d+ blocks and the serial log \d+")

    def test_no_wall_time_is_not_known_and_the_summary_says_why(self):
        summary = self.summary()
        self.assertIsNone(summary["off_gpu"])
        self.assertRegex(" ".join(summary["warnings"]), "time off the GPU not known: no eval time line in the log and no decode speed of the arm")

    def test_the_time_off_the_gpu_is_the_step_less_the_gpu_time_of_the_steps_the_log_repeats(self):
        wall = {"source": "the log", "ms_per_token": 68.0, "tokens_per_step": 1.5}
        summary = self.summary(wall=wall)
        verify_us = sum(NANO_US[nodes] for nodes in VERIFY)
        steps_us = (7 * (verify_us + NANO_US[33] + NANO_US[37]) + 3 * (verify_us + NANO_US[33])) / 10  # the mean of the steps the log repeats
        off = summary["off_gpu"]
        self.assertEqual((off["source"], off["step_ms"], off["tokens_per_step"]), ("the log", 102.0, 1.5))
        self.assertAlmostEqual(off["gpu_ms"], steps_us / 1000, places=3)
        self.assertAlmostEqual(off["off_gpu_ms"], 102.0 - steps_us / 1000, places=3)
        self.assertAlmostEqual(off["share"], 1 - steps_us / 1000 / 102.0, places=4)
        self.assertEqual(summary["warnings"], [])

    def test_a_step_with_no_count_of_tokens_is_one_token_when_the_log_shows_no_drafter_else_not_known(self):
        wall = {"source": "the arm's decode speed", "ms_per_token": 30.0, "tokens_per_step": None}
        summary = self.summary(wall=wall)
        self.assertIsNone(summary["off_gpu"])
        self.assertRegex(" ".join(summary["warnings"]), "not known: the decode speed of the arm gives the time of a token")

    def test_a_gpu_time_above_the_wall_time_is_said_and_not_hidden(self):
        wall = {"source": "x", "ms_per_token": 1.0, "tokens_per_step": 1.0}
        summary = self.summary(wall=wall)
        self.assertLess(summary["off_gpu"]["off_gpu_ms"], 0)
        self.assertRegex(" ".join(summary["warnings"]), "GPU time of a step is larger than its wall time")

    def test_the_wall_time_is_not_asked_of_a_graph_the_card_holds_whole(self):
        wall = {"source": "x", "ms_per_token": 10.0, "tokens_per_step": 1.0}
        self.assertNotIn("off_gpu", profile.vk_summary([headed(2157)] * 5, [], wall))

    def test_a_fusion_named_by_a_plus_is_split_from_its_op(self):
        for name, expected in (("MUL_MAT+SILU MUL_MAT_VEC q8_0 m=1536 n=2 k=3072", ("MUL_MAT+SILU", "MUL_MAT_VEC")),
                               ("RMS_NORM+MUL+[SET_ROWS,x] RMS_NORM(3072,2,1,1)", ("RMS_NORM+MUL+[SET_ROWS,x]", "RMS_NORM")),
                               ("MUL+ADD MUL", ("MUL+ADD", "MUL")),
                               ("MUL_MAT_ID+SCALE+TANH+SCALE+RELU+SQR MUL_MAT_ID_VEC mxfp4 m=4096 n=10 k=768 n_expert=512", ("MUL_MAT_ID+SCALE+TANH+SCALE+RELU+SQR", "MUL_MAT_ID_VEC")),
                               ("MUL_MAT_VEC q8_0 m=262144 n=2 k=3072", (None, "MUL_MAT_VEC"))):
            with self.subTest(name=name):
                self.assertEqual(profile.split_name(name), expected)


class StepWallTest(unittest.TestCase):
    def test_the_real_log_gives_the_step_from_its_eval_time_and_its_accepted_drafts(self):
        wall = profile.step_wall("llama-next-vulkan", read("nano-vk-server.log"), {})
        self.assertEqual(wall["source"], "the eval time lines of the engine's log")
        self.assertAlmostEqual(wall["ms_per_token"], 68.0735, places=3)  # 14.69 tok/s
        self.assertAlmostEqual(wall["tokens_per_step"], 160 / 105, places=4)  # 160 tokens, 55 of them drafts that were accepted: 105 steps

    def test_eval_lines_with_no_draft_line_are_one_token_a_step(self):
        line = [l for l in read("nano-vk-server.log").splitlines() if "  eval time" in l]
        self.assertEqual(profile.step_wall("llama-vulkan", "\n".join(line), {})["tokens_per_step"], 1.0)

    def test_the_arms_decode_speed_serves_when_the_log_has_no_eval_line(self):
        summary = {"w1": {"n": 2, "median": 40.0, "min": 39.0, "max": 41.0, "worst": 39.0}}
        wall = profile.step_wall("llama-next-vulkan", "loading\n", summary)
        self.assertEqual((wall["ms_per_token"], wall["tokens_per_step"], wall["source"]), (25.0, 1.0, "the arm's decode speed"))

    def test_with_a_drafter_in_the_log_the_decode_speed_does_not_say_the_tokens_a_step(self):
        summary = {"w1": {"n": 2, "median": 40.0}}
        wall = profile.step_wall("llama-next-vulkan", "0.52 I common_speculative_init_result: creating MTP draft context\n", summary)
        self.assertEqual((wall["ms_per_token"], wall["tokens_per_step"]), (25.0, None))

    def test_nothing_gives_nothing(self):
        self.assertIsNone(profile.step_wall("llama-next-vulkan", "loading\n", {}))
        self.assertIsNone(profile.step_wall("llama-next-vulkan", "", {"w1": {"median": None}}))


class StrataParsersTest(unittest.TestCase):
    def test_strata_window_line_and_stages(self):
        w = profile.parse_strata_windows(read("strata-stages.engine.log"))[0]
        self.assertEqual((w["windows"], w["gpu_wait_ms"], w["cpu_ms"], w["swaps_per_window"]), (175, 9.60, 2.39, 9.3))
        s = profile.parse_strata_stages(read("strata-stages.engine.log"))[0]
        self.assertEqual((s["windows"], s["gdn"]["waitCPU"], s["qsa"]["attention"], s["gdn"]["hc0 norm"]), (193, 4.24, 0.38, 0.19))

    def test_every_field_of_the_serial_window_line(self):
        w = profile.parse_strata_windows(read("strata-stages.engine.log"))[0]
        self.assertEqual(w, {
            "line": 1, "pipelined": False, "windows": 175, "avg_t": 1.67, "tokens_per_window": 1.46, "ms_per_window": 19.49,
            "adapt_wait_ms": 0.03, "verify_ms": 18.10, "gpu_wait_ms": 9.60, "host_ms": 7.67, "plan_ms": 0.02, "actq_ms": 0.02,
            "jobs_ms": 0.01, "cpu_ms": 2.39, "stage_ms": 5.23, "commit_ms": 0.01, "draft_ms": 1.34, "join_ms": 0.00, "other_ms": 0.00,
            "layer_window": {"cpu_experts": 1.22, "cpu_entries": 1.44, "vram_hits": 11.93, "pcie": 0.02}, "swaps_per_window": 9.3})

    def test_the_pipelined_format_is_read_too(self):
        w = profile.parse_strata_windows(PIPELINED)[0]
        self.assertTrue(w["pipelined"])
        self.assertEqual((w["windows"], w["ms_per_window"], w["verify_ms"], w["gpu_wait_ms"], w["host_ms"], w["stage_ms"]),
                         (175, 19.49, 18.10, 9.60, 7.67, 5.23))
        self.assertEqual((w["commit_ms"], w["draft_ms"], w["adapt_wait_ms"], w["join_ms"], w["swaps_per_window"]), (0.01, 1.34, 0.03, 0.00, 9.3))
        self.assertEqual((w["layer_window"]["vram_hits"], w["cpu_ms"]), (11.93, 2.39))
        self.assertNotIn("other_ms", w)  # the pipelined line has no `other`

    def test_the_line_number_is_that_of_the_line(self):
        text = "noise\n" + read("strata-stages.engine.log")
        self.assertEqual(profile.parse_strata_windows(text)[0]["line"], 2)

    def test_a_negative_zero_is_a_zero_and_a_missing_piece_costs_only_itself(self):
        line = read("strata-stages.engine.log").splitlines()[0].replace("other 0.00", "other -0.00").replace("stage 5.23", "stagé 5.23")
        w = profile.parse_strata_windows(line)[0]
        self.assertEqual(w["other_ms"], 0.0)
        self.assertNotIn("stage_ms", w)
        self.assertEqual(w["gpu_wait_ms"], 9.60)

    def test_stage_names_are_stripped_and_keep_their_inner_spaces(self):
        s = profile.parse_strata_stages(read("strata-stages.engine.log"))[0]
        self.assertEqual((s["total_ms"], len(s["gdn"]), len(s["qsa"])), (20.94, 23, 25))  # counted by hand on the line
        self.assertEqual((s["gdn"]["q8+qkv/q-idx gemv"], s["gdn"]["router (proj+topk)"], s["gdn"]["(gap)"], s["gdn"]["hc0 up"]),
                         (0.82, 0.86, 0.07, 1.17))
        self.assertEqual((s["qsa"]["k/v+norm-rope"], s["qsa"]["scores+topk"], s["qsa"]["PCIe grp"]), (0.27, 0.11, 0.13))
        self.assertEqual(sorted(s), ["gdn", "qsa", "total_ms", "windows"])

    def test_a_stage_line_of_a_second_card_is_not_the_first_cards_profile(self):
        line = "strata decode GPU stages, stage 1 (ms/window): GDN layers: conv 0.18 | total 0.18 ms/window over 10 windows"
        self.assertEqual(profile.parse_strata_stages(line), [])

    def test_a_model_without_qsa_layers_has_an_empty_section(self):
        line = "strata decode GPU stages (ms/window): GDN layers: conv 0.18 waitCPU 1.00 | total 1.18 ms/window over 10 windows"
        self.assertEqual(profile.parse_strata_stages(line), [{"windows": 10, "total_ms": 1.18, "gdn": {"conv": 0.18, "waitCPU": 1.0}, "qsa": {}}])

    def test_lines_it_does_not_know_are_ignored(self):
        self.assertEqual((profile.parse_strata_windows("strata serve: prompt 66 tokens\nhello\n"), profile.parse_strata_stages("x\n")), ([], []))


class StrataSummaryTest(unittest.TestCase):
    def fixture_summary(self) -> dict:
        text = read("strata-stages.engine.log")
        return profile.strata_summary(profile.parse_strata_windows(text), profile.parse_strata_stages(text))

    def test_the_shares_of_the_window(self):
        summary = self.fixture_summary()
        self.assertEqual((summary["requests"], summary["windows"]), (1, 175))
        shares = summary["shares"]
        self.assertAlmostEqual(shares["gpu"], 9.60 / 19.49, places=4)
        self.assertAlmostEqual(shares["host"], (7.67 + 5.23) / 19.49, places=4)
        self.assertAlmostEqual(shares["draft"], 1.34 / 19.49, places=4)
        self.assertAlmostEqual(shares["adapt"], (0.03 + 0.00) / 19.49, places=4)
        self.assertAlmostEqual(summary["ms_per_token"], 19.49 / 1.46, places=3)
        self.assertEqual((summary["gpu_wait_ms"], summary["swaps_per_window"], summary["layer_window"]["vram_hits"]), (9.6, 9.3, 11.93))

    def test_the_means_are_weighted_by_the_windows_of_each_line(self):
        windows = [window(100, ms_per_window=20.0, tokens_per_window=1.0, gpu_wait_ms=10.0), window(300, ms_per_window=30.0, tokens_per_window=2.0)]
        summary = profile.strata_summary(windows, [])
        self.assertEqual((summary["requests"], summary["windows"]), (2, 400))
        self.assertAlmostEqual(summary["ms_per_window"], 27.5)
        self.assertAlmostEqual(summary["tokens_per_window"], 1.75)
        self.assertEqual(summary["gpu_wait_ms"], 10.0)  # a field is the mean of the lines that have it
        self.assertAlmostEqual(summary["ms_per_token"], 27.5 / 1.75, places=3)

    def test_a_share_that_lacks_a_part_is_none(self):
        summary = profile.strata_summary([window(10, ms_per_window=20.0, tokens_per_window=1.0, gpu_wait_ms=5.0)], [])
        self.assertEqual(summary["shares"], {"gpu": 0.25, "host": None, "draft": None, "adapt": None})

    def test_the_stages_are_the_twelve_largest(self):
        stages = self.fixture_summary()["stages"]
        self.assertEqual(len(stages), 12)
        self.assertEqual({key: stages[0][key] for key in ("kind", "name", "ms")}, {"kind": "gdn", "name": "waitCPU", "ms": 4.24})
        self.assertEqual([entry["ms"] for entry in stages], sorted((entry["ms"] for entry in stages), reverse=True))
        self.assertAlmostEqual(stages[0]["share"], 4.24 / 20.94, places=4)
        self.assertEqual(set(stages[0]), {"kind", "name", "ms", "share"})

    def test_a_stage_a_line_did_not_print_counts_as_zero_in_the_mean(self):
        one = {"windows": 100, "total_ms": 2.0, "gdn": {"conv": 2.0}, "qsa": {}}
        two = {"windows": 300, "total_ms": 1.0, "gdn": {"conv": 1.0, "waitCPU": 1.0}, "qsa": {}}
        summary = profile.strata_summary([], [one, two])
        self.assertEqual((summary["stages_windows"], summary["stages_total_ms"]), (400, 1.25))
        self.assertEqual({entry["name"]: entry["ms"] for entry in summary["stages"]}, {"conv": 1.25, "waitCPU": 0.75})

    def test_no_line_gives_no_numbers_and_a_warning(self):
        summary = profile.strata_summary([], [])
        self.assertEqual((summary["requests"], summary["windows"], summary["stages"], summary["ms_per_token"]), (0, 0, [], None))
        self.assertEqual(summary["shares"], {"gpu": None, "host": None, "draft": None, "adapt": None})
        self.assertRegex(" ".join(summary["warnings"]), "decode timing")

    def test_no_stage_line_is_said(self):
        summary = profile.strata_summary(profile.parse_strata_windows(read("strata-stages.engine.log")), [])
        self.assertEqual(summary["stages"], [])
        self.assertRegex(" ".join(summary["warnings"]), "GPU stages")


class InklingDoneLinesTest(unittest.TestCase):
    """`logs.parse` for strata-inkling: Inkling's server prints `[strata] done:` and no window line."""

    def setUp(self):
        self.text = read("inkling.server.log")

    def test_inkling_done_lines(self):
        found = logs.parse("strata-inkling", self.text)
        self.assertEqual(found["requests"], 11)
        self.assertEqual(found["eval_tokens"], 7 + 280 + 600 + 106 + 289 + 600 + 280 + 600 + 106 + 289 + 600)
        self.assertAlmostEqual(found["eval_tok_s"], 103.53, places=2)  # the mean of the eleven printed rates

    def test_the_first_answer_of_the_log(self):
        # the first answer of the log: "[strata] done: 280 tokens in 3 s (102.5 tok/s) (stop, cancel=False)" and the two lines before it
        lines = self.text.splitlines()
        first = "\n".join(lines[6:9])
        self.assertIn("done: 280 tokens", first)
        found = logs.parse("strata-inkling", first)
        self.assertEqual((found["requests"], found["eval_tokens"], found["eval_tok_s"]), (1, 280, 102.5))

    def test_the_window_keys_stay_absent(self):
        found = logs.parse("strata-inkling", self.text)
        for key in ("avg_t", "tokens_per_window", "ms_per_window", "wait_ms", "verify_ms", "gpu_wait_ms", "host_ms", "stage_ms", "swaps_per_window",
                    "prompt_tokens", "prompt_eval_tok_s"):
            self.assertNotIn(key, found)
        self.assertEqual(found["windows"], 0)
        self.assertNotIn("kfd_pauses", found)  # the line of a pause is the `strata` program's: Inkling's engine is another binary
        self.assertNotIn("kfd_between", found)

    def test_the_other_strata_engines_do_not_count_the_servers_done_lines_twice(self):
        # their server prints the same `done` line as Inkling's, beside the engine's own `strata serve: prompt ...` line
        for engine in ("strata", "strata-q4"):
            self.assertEqual(logs.parse(engine, self.text)["requests"], 0, engine)

    def test_a_cancelled_answer_counts_like_any_other(self):
        line = "[strata] done: 12 tokens in 0 s (90.0 tok/s) (stop, cancel=True)"
        self.assertEqual(logs.parse("strata-inkling", line)["eval_tokens"], 12)


class ProfileSetupBase(PhasesBase):
    """A campaign whose phases before the profile are closed, and a job that is not started."""

    def setUp(self):
        super().setUp()
        self.submitted: list = []

        def fake_submit(campaign_, argv):
            self.submitted.append(list(argv))
            campaign_.add_job("j%d" % len(self.submitted))
            return "j%d" % len(self.submitted)

        for target, replacement in ((jobs, ("submit", fake_submit)), (jobs, ("announce", lambda campaign_, job_id: print("announced %s" % job_id)))):
            patch = mock.patch.object(target, replacement[0], replacement[1])
            patch.start()
            self.addCleanup(patch.stop)
        self.open_phase("profile")

    def plan(self, arm_file: str | None = None, names=None, config=None) -> dict:
        return profile.plan(self.c, config or self.cfg, arm_file or self.spec_file("base"), names, root=self.root)

    def made(self) -> dict:
        return read_json(self.series_file("profile"))

    def refused(self, pattern: str, **kwargs) -> None:
        with self.assertRaisesRegex(phases.ERRORS, pattern):
            self.plan(**kwargs)
        self.assertFalse(os.path.exists(self.series_dir("profile")))
        self.assertEqual((self.submitted, self.stato()["jobs"], self.stato()["phases"]["profile"]["status"]), ([], [], "pending"))


class CompanionsTest(unittest.TestCase):
    def base(self, engine: str, **fields) -> arms.ArmSpec:
        return arms.ArmSpec(**{"name": "base", "model_id": "m", "engine": engine, "options": {"max_context": 1000}, "extra_argv": [],
                               "env": {}, "workloads": ["w2"], **fields})

    def test_the_companions_of_each_engine(self):
        vulkan = [("perf", {"GGML_VK_PERF_LOGGER": "1"}), ("conc", {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_CONCURRENT": "1"})]
        self.assertEqual(profile.COMPANIONS, {
            "llama-vulkan": vulkan,
            "llama-next-vulkan": vulkan,  # every llama.cpp prints the same blocks (ggml-vulkan.cpp's perf logger)
            "llama-fm-vulkan": vulkan,
            "strata-q4": [("timing", {"STRATA_DECODE_TIMING": "1", "STRATA_DRAFT_LOG": "1"}),
                          ("stages", {"STRATA_DECODE_TIMING": "1", "STRATA_DRAFT_LOG": "1", "STRATA_VERIFY_PROFILE": "1"})],
            "strata": [("timing", {"STRATA_DECODE_TIMING": "1", "STRATA_DRAFT_LOG": "1"}),
                       ("stages", {"STRATA_DECODE_TIMING": "1", "STRATA_DRAFT_LOG": "1", "STRATA_VERIFY_PROFILE": "1"})]})

    def test_a_logger_variable_is_set_to_1_and_never_to_0_or_removed(self):
        # the loggers read the variable's presence: GGML_VK_PERF_LOGGER=0 turns the logger on (PITFALLS.md)
        for engine, companions in profile.COMPANIONS.items():
            for suffix, variables in companions:
                self.assertEqual(set(variables.values()), {"1"}, "%s %s" % (engine, suffix))

    def test_strata_companions_put_the_variables_in_the_engines_environment_and_leave_the_arms_env(self):
        base = self.base("strata-q4", env={"KEEP": "1"}, config_patch={"strata_q4": {"extra_args": ["--x"], "env": {"A": "1"}, "spec": 4}})
        timing, stages = profile.companion_specs(base, ["w1"])
        self.assertEqual((timing.name, stages.name), ("base-timing", "base-stages"))
        self.assertEqual(timing.config_patch, {"strata_q4": {"extra_args": ["--x"], "spec": 4,
                                                             "env": {"A": "1", "STRATA_DECODE_TIMING": "1", "STRATA_DRAFT_LOG": "1"}}})
        self.assertEqual(stages.config_patch["strata_q4"]["env"],
                         {"A": "1", "STRATA_DECODE_TIMING": "1", "STRATA_DRAFT_LOG": "1", "STRATA_VERIFY_PROFILE": "1"})
        for companion in (timing, stages):
            self.assertEqual(companion.env, {"KEEP": "1"})  # the arm's env is unchanged: it reaches the server, not the engine
            self.assertEqual(companion.workloads, ["w1"])
            arms.check_additions(companion, {})  # what the series checks when it is made
        self.assertEqual(base.config_patch, {"strata_q4": {"extra_args": ["--x"], "env": {"A": "1"}, "spec": 4}})  # the base is not touched

    def test_a_strata_base_without_a_patch_gets_the_section_and_the_strata_engine_its_own(self):
        for engine, section in (("strata-q4", "strata_q4"), ("strata", "strata")):
            timing, stages = profile.companion_specs(self.base(engine), ["w1"])
            self.assertEqual(timing.config_patch, {section: {"env": {"STRATA_DECODE_TIMING": "1", "STRATA_DRAFT_LOG": "1"}}}, engine)
            self.assertEqual(timing.env, {})
            self.assertIn("STRATA_VERIFY_PROFILE", stages.config_patch[section]["env"])
            for companion in (timing, stages):
                arms.check_additions(companion, {})

    def test_llama_companions_put_the_variables_in_the_arms_env_and_keep_everything_else(self):
        base = self.base("llama-vulkan", env={"KEEP": "1"}, extra_argv=["-b", "512"], options={"max_context": 1000, "drafter": "mtp"},
                         config_patch={"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}, sampled=True, draft_route={"w1": "mtp"})
        perf, conc = profile.companion_specs(base, ["w1", "w2"])
        self.assertEqual((perf.name, conc.name), ("base-perf", "base-conc"))
        self.assertEqual(perf.env, {"KEEP": "1", "GGML_VK_PERF_LOGGER": "1"})
        self.assertEqual(conc.env, {"KEEP": "1", "GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_CONCURRENT": "1"})
        for companion in (perf, conc):
            self.assertEqual((companion.extra_argv, companion.options, companion.sampled, companion.draft_route),
                             (["-b", "512"], {"max_context": 1000, "drafter": "mtp"}, True, {"w1": "mtp"}))
            self.assertEqual(companion.config_patch, {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}})
            arms.check_additions(companion, {})
        self.assertEqual((perf.workloads, conc.workloads), (["w1", "w2"], ["w1"]))  # the concurrent log is read for a count that every step repeats
        self.assertEqual(base.env, {"KEEP": "1"})
        self.assertIsNot(perf.options, base.options)  # copies: the companions share nothing with the base or each other
        self.assertIsNot(perf.config_patch, conc.config_patch)

    def test_the_other_llama_cpps_have_the_loggers_of_the_first_and_the_variables_go_in_the_arms_env(self):
        for engine in ("llama-next-vulkan", "llama-fm-vulkan"):
            with self.subTest(engine=engine):
                base = self.base(engine, env={"KEEP": "1"}, config_patch={"llama": {engine: {"kv_type": "q8_0"}}})
                perf, conc = profile.companion_specs(base, ["w1"])
                self.assertEqual((perf.name, conc.name, perf.env, conc.env), ("base-perf", "base-conc", {"KEEP": "1", "GGML_VK_PERF_LOGGER": "1"},
                                                                              {"KEEP": "1", "GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_CONCURRENT": "1"}))
                self.assertEqual(perf.config_patch, {"llama": {engine: {"kv_type": "q8_0"}}})
                for companion in (perf, conc):
                    arms.check_additions(companion, {})

    def test_an_engine_that_prints_no_anatomy_has_no_companions(self):
        for engine in ("llama-hip", "llama-next-hip", "llama-fm-hip", "strata-inkling"):
            with self.assertRaisesRegex(phases.PhaseError, "%s prints no window anatomy: skip the phase with this reason" % engine):
                profile.companion_specs(self.base(engine), ["w1"])


class PlanTest(ProfileSetupBase):
    """What `profile` makes of an arm: a sweep of its companions, as a job."""

    def test_a_sweep_of_the_two_companions_with_the_rules_of_a_profile(self):
        result = self.plan()
        self.assertEqual((result["sid"], result["job"], result["arms"], result["workloads"]), ("profile", "j1", ["base-perf", "base-conc"], ["w1"]))
        data = self.made()
        self.assertEqual((data["sid"], data["kind"], data["order"], data["compare"]), ("profile", "sweep", ["base-perf", "base-conc"], []))
        self.assertEqual([arm["env"] for arm in data["arms"]],
                         [{"GGML_VK_PERF_LOGGER": "1"}, {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_CONCURRENT": "1"}])
        self.assertEqual([arm["workloads"] for arm in data["arms"]], [["w1"], ["w1"]])
        self.assertEqual(data["arms"][0]["options"], {"max_context": CONTEXT})
        self.assertEqual(self.submitted, [["series", "run", "t1", "profile"]])
        self.assertEqual(self.stato()["jobs"], ["j1"])
        self.assertEqual(self.stato()["phases"]["profile"]["status"], "running")
        written = read_json(os.path.join(self.series_dir("profile"), "RULES.json"))
        self.assertEqual((written["runs"], written["warmup"]), (2, 1))
        self.assertEqual({key: written[key] for key in written if key not in ("runs", "warmup", "written")},
                         {key: value for key, value in rules.DEFAULTS.items() if key not in ("runs", "warmup")})

    def test_a_rule_asked_for_replaces_the_default_of_the_profile_and_the_rest_stay(self):
        """RULES.md names `profile` among the commands that take `--rule key=value`, and the command refused it: a model whose engine starts in more than the 900 s of `ready_timeout_s` (the slowest real
        start was 263 s) had no documented way to be profiled."""
        profile.plan(self.c, self.cfg, self.spec_file("base"), None, root=self.root, rule_overrides={"ready_timeout_s": 1800, "runs": 3})
        written = read_json(os.path.join(self.series_dir("profile"), "RULES.json"))
        self.assertEqual((written["ready_timeout_s"], written["runs"], written["warmup"]), (1800, 3, 1))  # the asked rule wins over the profile's runs of 2; the warm-up of the profile stays
        self.assertEqual(written["guard"], rules.DEFAULTS["guard"])

    def test_a_rule_that_is_no_rule_is_refused_before_the_phase_starts(self):
        with self.assertRaisesRegex(rules.RulesError, "ready_timeout"):
            profile.plan(self.c, self.cfg, self.spec_file("base"), None, root=self.root, rule_overrides={"ready_timeout": 1800})
        self.assertEqual((self.submitted, self.stato()["phases"]["profile"]["status"]), ([], "pending"))
        self.assertFalse(os.path.exists(self.series_dir("profile")))

    def test_the_workloads_asked_for_replace_those_the_file_names(self):
        result = self.plan(self.spec_file("base", workloads=["w2", "u2"]), ["w2", "w5"])
        self.assertEqual(result["workloads"], ["w2", "w5"])
        self.assertEqual([arm["workloads"] for arm in self.made()["arms"]], [["w2", "w5"], ["w2"]])

    def test_a_file_that_names_workloads_is_not_refused_for_them(self):
        self.plan(self.spec_file("base", workloads=["w2"]))
        self.assertEqual(self.made()["arms"][0]["workloads"], ["w1"])  # the default of a profile

    def test_the_arms_own_changes_are_the_companions_too(self):
        path = self.spec_file("base", "-b", "512", env={"KEEP": "1"}, config_patch={"llama": {"llama-vulkan": {"kv_type": "q8_0"}}})
        self.plan(path)
        for arm in self.made()["arms"]:
            self.assertEqual((arm["extra_argv"], arm["config_patch"]), (["-b", "512"], {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}))
            self.assertEqual(arm["env"]["KEEP"], "1")

    def test_an_engine_without_anatomy_is_refused_with_the_reason_and_nothing_is_made(self):
        self.refused("llama-hip prints no window anatomy: skip the phase with this reason", arm_file=self.spec_file("base", engine="llama-hip"))
        self.refused("strata-inkling prints no window anatomy", arm_file=self.spec_file("base", engine="strata-inkling"))

    def test_the_own_model_as_driver_is_refused_and_nothing_is_made(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}):
            with self.assertRaisesRegex(handoff.HandoffError, "the model that drives you"):
                self.plan()
        self.assertEqual((self.submitted, self.stato()["phases"]["profile"]["status"]), ([], "pending"))
        self.assertFalse(os.path.exists(self.series_dir("profile")))

    def test_the_workloads_are_checked(self):
        self.refused("unknown workload 'w9'", names=["w9"])
        self.refused("no workload", names=[])
        self.refused("exactness probe", names=["w1", "x3"])

    def test_an_arm_that_the_first_hold_would_refuse_is_refused_before_the_phase_starts(self):
        self.refused("options: unknown llama-vulkan option 'nope'", arm_file=self.spec_file("base", options={"max_context": CONTEXT, "nope": 1}))
        self.refused("no usable registered model 'nonexistent'", arm_file=self.spec_file("base", model_id="nonexistent"))

    def test_an_arm_that_breaks_what_the_campaign_promised_is_refused_before_the_phase_starts(self):
        """`phases.check_arms` takes the campaign: an arm at another context was found in the hold, after the launcher's engine was stopped."""
        self.refused(r"^context: .* is %d, the campaign's context is %d$" % (CONTEXT * 2, CONTEXT), arm_file=self.spec_file("base", options={"max_context": CONTEXT * 2}))

    def test_an_arm_file_that_cannot_be_read_is_refused(self):
        self.refused("cannot read .*missing.json", arm_file=os.path.join(self.work, "missing.json"))

    def test_a_second_profile_is_refused_because_the_series_exists(self):
        self.plan()
        with self.assertRaisesRegex(series.SeriesError, "series 'profile' exists"):
            self.plan()
        self.assertEqual(self.submitted, [["series", "run", "t1", "profile"]])

    def test_an_earlier_phase_without_a_decision_refuses_and_makes_nothing(self):
        c = self.second_campaign("other")
        own = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)["model"]["id"]  # intake is running; its model is registered, and the arms are held to it
        with self.assertRaisesRegex(campaign.CampaignError, "intake has no decision"):
            profile.plan(c, self.cfg, self.spec_file("base", model_id=own), None, root=self.root)
        self.assertEqual(self.submitted, [])

    def test_what_the_memory_left_now_says_against_an_arm_refuses_it_when_the_card_is_free_and_is_a_warning_when_it_is_not(self):
        self.short_of_memory()
        self.refused("llama-vulkan cannot run .*: .* of weights do not fit")
        self.card_in_use()
        result = self.plan()
        self.assertEqual(sorted(result["warnings"]), ["base-conc", "base-perf"])
        self.assertEqual(self.stato()["phases"]["profile"]["status"], "running")


class ProfileCommandTest(ProfileSetupBase):
    def test_the_command_takes_rule_options_as_the_other_commands_that_make_a_series_do(self):
        code, out, err = self.cli("profile", "t1", "--arm", self.spec_file("base"), "--rule", "ready_timeout_s=1800", "--rule", "runs=3", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        written = read_json(os.path.join(self.series_dir("profile"), "RULES.json"))
        self.assertEqual((written["ready_timeout_s"], written["runs"], written["warmup"]), (1800, 3, 1))

    def test_it_prints_the_series_the_workloads_and_the_job(self):
        code, out, err = self.cli("profile", "t1", "--arm", self.spec_file("base"), "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("created series profile: sweep, order base-perf base-conc\n", out)
        self.assertIn("workloads: w1\n", out)
        self.assertIn(self.series_file("profile"), out)
        self.assertIn("announced j1", out)
        self.assertEqual(self.stato()["phases"]["profile"]["status"], "running")

    def test_the_workloads_option_reaches_the_plan(self):
        code, out, err = self.cli("profile", "t1", "--arm", self.spec_file("base"), "--workloads", "w2,w5", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("workloads: w2 w5\n", out)

    def test_the_arm_is_required(self):
        code, out, err = self.cli("profile", "t1")
        self.assertEqual(code, 2)
        self.assertIn("--arm", err)

    def test_what_cannot_go_on_is_one_line_and_code_1(self):
        code, out, err = self.cli("profile", "t1", "--arm", self.spec_file("base", engine="llama-hip"), "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, "overgear: llama-hip prints no window anatomy: skip the phase with this reason\n")

    def test_the_own_model_as_driver_is_refused_at_once(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}):
            code, out, err = self.cli("profile", "t1", "--arm", self.spec_file("base"), "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: the model that drives you \(%s\) is this campaign's own model" % self.model_id)
        self.assertFalse(os.path.exists(self.series_dir("profile")))

    def test_the_root_option_is_not_in_the_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["profile", "--help"])
        self.assertNotIn("--root", out.getvalue())
        self.assertIn("--arm", out.getvalue())

    def test_the_command_line_next_prints_is_one_the_parser_accepts(self):
        line = campaign.COMMAND_LINES["profile"].format(slug="t1").replace("<arm.json>", self.spec_file("base"))
        self.assertEqual(line.split()[0], "profile")
        code, out, err = self.cli(*line.split(), "--root", self.root)
        self.assertEqual((code, err), (0, ""))


class FinishedSeriesBase(ProfileSetupBase):
    """A profile series that has run: the companions' logs are written by hand where an arm writes them."""

    STATE_LOG = os.path.join("state", "logs", "strata-q4-engine-m.log")

    def finish(self, logs_by_arm: dict, failed: dict | None = None, strata: dict | None = None, result: bool = True) -> None:
        """Write `engine.log` of each arm of the series (a text, by arm name) and RESULT.json. `failed` maps an arm to the reason it did not finish.
        `strata` maps an arm of a Strata engine that ran to its requests, `[(timed, what the server wrote, what the engine wrote)]`: the two logs are the
        texts joined, and `arm.json` records for each request where its lines are (`log_spans`), as `arms.run_arm` does. An arm that is not in it has no `arm.json`."""
        directory = self.series_dir("profile")
        data = read_json(self.series_file("profile"))
        for name in data["order"]:
            arm_dir = os.path.join(directory, "arms", name)
            os.makedirs(os.path.join(arm_dir, "state", "logs"))
            requests, server, engine = [], "", ""
            for timed, server_text, engine_text in (strata or {}).get(name, []):
                spans = {}
                if server_text:
                    spans["engine.log"] = [len(server.encode()), len((server + server_text).encode())]
                if engine_text:
                    spans[self.STATE_LOG] = [len(engine.encode()), len((engine + engine_text).encode())]
                server, engine = server + server_text, engine + engine_text
                requests.append({"workload": "w1", "timed": timed, "log_spans": spans})
            with open(os.path.join(arm_dir, "engine.log"), "w", encoding="utf-8") as stream:
                stream.write(logs_by_arm.get(name, "") + server)
            if name in (strata or {}):
                with open(os.path.join(arm_dir, self.STATE_LOG), "w", encoding="utf-8") as stream:
                    stream.write(engine)
                with open(os.path.join(arm_dir, "arm.json"), "w", encoding="utf-8") as stream:
                    json.dump({"name": name, "requests": requests}, stream)
        if result:
            arms_result = {name: {"failed": (failed or {}).get(name), "disturbed": False, "summary": {}} for name in data["order"]}
            with open(os.path.join(directory, "RESULT.json"), "w", encoding="utf-8") as stream:
                json.dump({"sid": "profile", "kind": "sweep", "order": data["order"], "arms": arms_result, "compare": []}, stream)

    def profile_dir(self) -> str:
        return os.path.join(self.c.dir, "profile")

    def strata_series(self) -> None:
        """The series `profile` of a strata-q4 arm, made as `plan` makes it (the matrix of the fake machine has no strata-q4 to run it), and
        the phase running."""
        base = arms.ArmSpec(name="base", model_id=self.model_id, engine="strata-q4", options={"max_context": CONTEXT}, extra_argv=[], env={},
                            workloads=["w1"])
        series.create(self.c, "profile", "sweep", profile.companion_specs(base, ["w1"]), [], profile.RULES)
        self.c.start_phase("profile")


class ReportTest(FinishedSeriesBase):
    def vulkan(self, **kwargs) -> None:
        self.plan()
        self.finish({"base-perf": repeated(), "base-conc": CONC_BLOCK * 4}, **kwargs)

    def test_the_report_of_a_vulkan_profile(self):
        self.vulkan()
        doc = profile.report(self.c)
        self.assertEqual(sorted(doc), ["arm", "engine", "llama", "speed_note"])
        self.assertEqual((doc["arm"], doc["engine"]), ("base", "llama-vulkan"))
        self.assertEqual(doc["speed_note"], "loggers slow decode (llama -18 to -23 %, STRATA_VERIFY_PROFILE about -9 %): read shares, not speeds")
        summary = doc["llama"]
        self.assertEqual((summary["decode"]["nodes"], summary["decode"]["total_us"], summary["cycle"], summary["barrier_intervals"]),
                         (2157, 8265.08, [2157], 1340))
        self.assertEqual(summary["blocks"], 4)
        self.assertEqual(summary["warnings"], [])

    ARGV = ["/bin/llama-server", "--model", "/m.gguf", "--port", "18110", "-np", "1", "--jinja", "-ngl", "all", "-c", "4096", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0"]

    def arm_record(self, sid: str, name: str, env: dict | None = None, port: str = "18110", reads: tuple = (), **fields) -> None:
        """`arm.json` of an arm of the series `sid` as `arms.run_arm` leaves it, with a cold read of each of `reads`, `(tokens, seconds)`."""
        requests = [{"workload": "cc", "timed": True, "engine": {"eval_tokens": 100, "draft_accepted": 40, "draft_generated": 80}, "usage": {"prompt_tokens": tokens, "cached_tokens": 0},
                     "read": {"tokens": tokens, "seconds": seconds, "tok_s": round(tokens / seconds, 2), "source": "client"}} for tokens, seconds in reads]
        record = {"name": name, "engine": "llama-vulkan", "options": {"max_context": 4096, "spec": 1}, "argv": [word if word != "18110" else port for word in self.ARGV], "env_set": {"QUEUE": "1", **(env or {})},
                  "binary_sha256": "b1", "failed": None, "vram_before": 1 << 20, "vram_ready": 6 << 30, "gtt_ready": 0, "mem_available_min": 50 << 30, "started": "2026-12-20T10:00:00+01:00",
                  "requests": requests or [{"workload": "w1", "timed": True, "engine": {"eval_tokens": 128}, "usage": {"prompt_tokens": 35, "cached_tokens": 0}, "read": None}], **fields}
        directory = os.path.join(self.series_dir(sid), "arms", name)
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "arm.json"), "w", encoding="utf-8") as stream:
            json.dump(record, stream)

    LOGGER = {"GGML_VK_PERF_LOGGER": "1"}

    def test_the_report_of_a_vulkan_profile_says_how_the_engine_started_and_what_its_requests_did(self):
        self.vulkan()
        self.arm_record("profile", "base-perf", self.LOGGER, reads=((4096, 2.0), (2048, 1.0)))
        summary = profile.report(self.c)["llama"]
        self.assertEqual(summary["start"]["options"], {"max_context": 4096, "spec": 1})
        self.assertEqual((summary["start"]["flags"]["-ctk"], summary["start"]["flags"]["--jinja"], "--port" in summary["start"]["flags"]), ("q4_0", True, False))
        self.assertEqual(summary["start"]["env"], {"QUEUE": "1"})  # the base's variables: the companion's logger is not the start's
        self.assertEqual((summary["start"]["ubatch"], summary["start"]["threads"]), (512, None))  # llama.cpp's own micro-batch; the log of the test does not say its threads
        self.assertEqual(summary["workloads"], {"cc": {"requests": 2, "steps": 120, "tokens": 1.667, "drafts": 1.333, "accepted": 0.5}})
        self.assertEqual(summary["prompts"], {"cc": {"max": 4096, "requests": 2}})
        self.assertEqual(summary["memory"], {"vram_before": 1 << 20, "vram_ready": 6 << 30, "gtt_ready": 0, "mem_available_min": 50 << 30})
        self.assertEqual(summary["graphs"], [{"nodes": 2157, "total_us": 8265.08, "per_step": 1.0}])
        self.assertEqual(summary["drafters"], {"mtp": False, "dflash2": None, "arch": None, "list": None, "patched": None, "reads_list": None})  # its file is not there
        read = summary["read"]
        self.assertEqual((read["tok_s"], read["chunk"], read["chunk_ms"], read["from"], read["logger"]), (2048.0, 512, 250.0, "profile/base-perf", True))  # no other arm: the logger's own run

    def test_the_reading_is_the_bases_own_when_an_arm_of_the_same_launch_read_a_prompt_without_the_logger(self):
        self.vulkan()
        self.arm_record("profile", "base-perf", self.LOGGER, reads=((4096, 2.0),))
        self.arm_record("s1", "A1", port="19999", reads=((8192, 2.0),))
        self.arm_record("s2", "B1", reads=((8192, 1.0),), binary_sha256="b2")  # another engine
        self.arm_record("s3", "C1", {"OTHER": "1"}, reads=((8192, 1.0),))  # another start
        self.arm_record("s4", "D1", reads=((8192, 1.0),), failed="engine exited 1")
        self.arm_record("s5", "E1")  # the start, and no cold read
        read = profile.report(self.c)["llama"]["read"]
        self.assertEqual((read["from"], read["logger"], read["tok_s"]), ("s1/A1", False, 4096.0))

    def test_a_profile_whose_arm_left_no_record_says_nothing_of_the_start(self):
        self.vulkan()
        summary = profile.report(self.c)["llama"]
        self.assertEqual([summary[key] for key in ("start", "workloads", "prompts", "read", "memory")], [None, {}, {}, None, None])

    def test_the_markdown_says_the_drafters_graphs_the_drafts_and_the_reading(self):
        self.vulkan()
        self.arm_record("profile", "base-perf", self.LOGGER, reads=((4096, 2.0),))
        self.arm_record("s1", "A1", reads=((8192, 2.0),))
        profile.report(self.c)
        with open(os.path.join(self.profile_dir(), "PROFILE.md"), encoding="utf-8") as stream:
            text = stream.read()
        for words in ("## Drafts", "| cc | 1.667 | 1.333 | 50.0 % |", "## Reading", "read cold at 4096 tok/s in arm s1/A1 (no logger): 512 tokens, a micro-batch, take 125.0 ms"):
            self.assertIn(words, text)

    def test_the_profile_names_what_a_reading_costs(self):
        self.plan()
        self.finish({"base-perf": "\n".join([reading(598, 40000.0)] * 5) + "\n" + repeated(), "base-conc": CONC_BLOCK * 4})
        self.arm_record("profile", "base-perf", self.LOGGER, reads=((4096, 2.0),))
        graph = profile.report(self.c)["llama"]["read_graph"]
        self.assertEqual((graph["nodes"], graph["blocks"], graph["top"][1]["name"]), (1196, 5, "MUL_MAT q4_K m=19968 n=512 k=6656"))
        with open(os.path.join(self.profile_dir(), "PROFILE.md"), encoding="utf-8") as stream:
            text = stream.read()
        for words in ("## The reading of a prompt", "1196 nodes, 100.298 ms, the mean of 5 graphs", "| MUL_MAT q4_K m=19968 n=512 k=6656 | 1 | 40.0 | 39.9 % |"):
            self.assertIn(words, text)
        self.assertNotIn("says nothing of where", text)

    def test_the_files_are_written_in_the_profile_directory_and_the_next_step_is_the_decision(self):
        self.vulkan()
        self.assertEqual(self.c.next_step(), "scripts/overgear profile-report t1")  # the series has its result, the report is missing
        doc = profile.report(self.c)
        self.assertEqual(read_json(os.path.join(self.profile_dir(), "PROFILE.json")), json.loads(json.dumps(doc)))
        self.assertTrue(os.path.isfile(os.path.join(self.profile_dir(), "PROFILE.md")))
        self.assertTrue(os.path.isfile(os.path.join(self.c.dir, campaign.REPORT_STEPS["profile"][0])))
        self.assertEqual(self.c.next_step(), 'scripts/overgear decide t1 profile "<what you decided>"')

    def test_the_markdown_says_what_a_node_is_and_gives_no_host_figure(self):
        self.vulkan()
        profile.report(self.c)
        with open(os.path.join(self.profile_dir(), "PROFILE.md"), encoding="utf-8") as stream:
            text = stream.read()
        self.assertIn("# Profile of base (llama-vulkan)", text)
        self.assertIn(read_json(os.path.join(self.profile_dir(), "PROFILE.json"))["speed_note"], text)
        self.assertIn("nodes, not dispatches", text)
        self.assertIn("no stock llama.cpp output splits host time from GPU time", text)
        self.assertIn("2157", text)
        self.assertIn("MUL_MAT_VEC q5_K m=12288 n=1 k=2048", text)
        self.assertIn("1340", text)

    def test_the_report_is_in_the_journal(self):
        self.vulkan()
        profile.report(self.c)
        diary = self.diario()
        self.assertRegex(diary, r"(?m)^## \S+ profile$")
        self.assertIn("2157 nodes", diary)
        self.assertIn(os.path.join(self.profile_dir(), "PROFILE.json"), diary)

    def test_the_report_is_refused_while_the_series_has_no_result(self):
        self.plan()
        self.finish({}, result=False)
        with mock.patch.object(Campaign, "_running_job", return_value="j1"):  # the job is still alive
            with self.assertRaisesRegex(phases.PhaseError, r"^the profile series has not finished: scripts/overgear wait t1 j1$"):
                profile.report(self.c)
        self.assertFalse(os.path.exists(os.path.join(self.profile_dir(), "PROFILE.json")))
        with self.assertRaisesRegex(phases.PhaseError, r"^the profile series has not finished: scripts/overgear run t1 -- series run t1 profile$"):
            profile.report(self.c)  # no job runs and the series never started

    def test_a_series_that_ended_without_a_result_is_resumed_not_reported(self):
        self.plan()
        self.finish({}, result=False)
        with open(os.path.join(self.series_dir("profile"), "progress.json"), "w", encoding="utf-8") as stream:
            json.dump({}, stream)
        with self.assertRaisesRegex(phases.PhaseError, r"has not finished: scripts/overgear run t1 -- series resume t1 profile"):
            profile.report(self.c)

    def test_no_series_at_all_says_to_run_profile(self):
        with self.assertRaisesRegex(phases.PhaseError, r"there is no profile series: scripts/overgear profile t1 --arm <arm.json>"):
            profile.report(self.c)

    def test_a_companion_that_failed_is_said_and_the_report_is_written_from_the_other(self):
        self.vulkan(failed={"base-conc": "engine exited with code 1 before it was ready"})
        doc = profile.report(self.c)
        self.assertEqual(doc["llama"]["decode"]["nodes"], 2157)
        self.assertEqual(doc["llama"]["warnings"], ["arm base-conc failed: engine exited with code 1 before it was ready"])

    def test_a_strata_timing_companion_that_failed_leaves_the_stages_of_the_other_in_the_report(self):
        # 2026-12-08: base-timing was stopped by the memory guard, base-stages ran; its GPU stages must still be in PROFILE.md
        self.strata_series()
        text = read("strata-stages.engine.log").splitlines()
        self.finish({}, strata={"base-stages": [(True, "", "%s\n%s\n" % (text[0], text[1]))]},
                    failed={"base-timing": "memory guard stopped the engine (swap_in) before it was ready"})
        doc = profile.report(self.c)
        self.assertEqual(doc["strata"]["windows"], 0)  # the window split is read from the timing arm only
        self.assertEqual(doc["strata"]["stages"][0]["name"], "waitCPU")
        with open(os.path.join(self.profile_dir(), "PROFILE.md"), encoding="utf-8") as stream:
            markdown = stream.read()
        self.assertIn("No decode timing line was found in the logs.", markdown)
        self.assertIn("## GPU stages (STRATA_VERIFY_PROFILE)", markdown)
        self.assertIn("waitCPU", markdown)

    def test_a_companion_whose_log_has_nothing_gives_a_report_that_says_so(self):
        self.plan()
        self.finish({"base-perf": "loading the model\n", "base-conc": ""})
        doc = profile.report(self.c)
        self.assertIsNone(doc["llama"]["decode"])
        self.assertRegex(" ".join(doc["llama"]["warnings"]), "no graph repeats")

    def test_the_report_of_a_model_that_runs_in_splits_says_the_splits_and_the_time_off_the_gpu(self):
        self.plan()
        server = read("nano-vk-server.log")
        self.finish({"base-perf": server + nano_log(DRAFTS), "base-conc": nano_log(DRAFTS, NANO_CONC, CONC_VERIFY, 22, 24)})
        doc = profile.report(self.c)
        summary = doc["llama"]
        self.assertEqual((summary["splits"], summary["decode"]["nodes"], summary["barrier_intervals"]), (26, WITH_DRAFT, sum(CONC_VERIFY) + 22 + 24))
        off = summary["off_gpu"]
        self.assertAlmostEqual(off["step_ms"], 68.0735 * 160 / 105, places=2)
        self.assertEqual(off["source"], "the eval time lines of the engine's log")
        verify_us = sum(NANO_US[nodes] for nodes in VERIFY)
        steps_us = (7 * (verify_us + NANO_US[33] + NANO_US[37]) + 3 * (verify_us + NANO_US[33])) / 10
        self.assertAlmostEqual(off["gpu_ms"], steps_us / 1000, places=3)
        self.assertAlmostEqual(off["share"], 1 - steps_us / 1000 / off["step_ms"], places=4)
        with open(os.path.join(self.profile_dir(), "PROFILE.md"), encoding="utf-8") as stream:
            text = stream.read()
        self.assertIn("- splits: 26.", text)
        self.assertRegex(text, r"ms of a step of 103\.7 ms are not on the GPU \(\d+\.\d %; GPU \d+\.\d ms")
        self.assertIn("the only figure of it here is the difference", text)
        self.assertRegex(self.diario(), r"a step is 26 splits of the card; .* ms of a step of 103\.7 ms are not on the GPU")

    def test_a_model_that_runs_in_splits_without_a_wall_time_says_not_known(self):
        self.plan()
        self.finish({"base-perf": nano_log(DRAFTS), "base-conc": ""})
        doc = profile.report(self.c)
        self.assertIsNone(doc["llama"]["off_gpu"])
        with open(os.path.join(self.profile_dir(), "PROFILE.md"), encoding="utf-8") as stream:
            self.assertIn("the part of a step that is not on the GPU: not known", stream.read())

    def test_the_report_can_be_made_again_and_is_the_same(self):
        self.vulkan()
        first = profile.report(self.c)
        self.assertEqual(profile.report(self.c), first)

    def test_a_strata_profile_reads_the_server_log_and_the_engines_own_log(self):
        self.strata_series()
        text = read("strata-stages.engine.log").splitlines()
        # the timing arm: the window line is in the engine's own log, the server's log (engine.log) holds only its lines
        # the stages arm: its window line and its stage line, both of the engine's log
        self.finish({}, strata={"base-timing": [(True, "[strata] done: 128 tokens in 2 s (64.0 tok/s) (stop, cancel=False)\n", "x\n%s\n" % text[0])],
                                "base-stages": [(True, "", "%s\n%s\n" % (text[0], text[1]))]})
        doc = profile.report(self.c)
        self.assertEqual(sorted(doc), ["arm", "engine", "speed_note", "strata"])
        self.assertEqual((doc["arm"], doc["engine"], doc["speed_note"]), ("base", "strata-q4", profile.SPEED_NOTE))
        summary = doc["strata"]
        self.assertEqual((summary["requests"], summary["windows"], summary["gpu_wait_ms"]), (1, 175, 9.6))  # the windows of the timing arm
        self.assertEqual(summary["stages"][0]["name"], "waitCPU")  # the stages of the stages arm
        self.assertEqual(summary["warnings"], [])
        with open(os.path.join(self.profile_dir(), "PROFILE.md"), encoding="utf-8") as stream:
            markdown = stream.read()
        self.assertIn("# Profile of base (strata-q4)", markdown)
        self.assertIn("GPU-reach wait", markdown)
        self.assertIn("waitCPU", markdown)

    def test_the_windows_come_from_the_timing_arm_and_not_from_the_profiled_one(self):
        self.strata_series()
        line = read("strata-stages.engine.log").splitlines()[0]
        self.finish({}, strata={"base-timing": [(True, "", line + "\n")], "base-stages": [(True, "", line.replace("175 windows", "1 windows") + "\n")]})
        self.assertEqual(profile.report(self.c)["strata"]["windows"], 175)

    def test_the_warm_up_of_a_strata_profile_is_not_in_it(self):
        """The first request of a fresh engine ran on an expert cache that had not adapted: in the profile of qwen4-q8-1m (base-stages) its stage line had `waitCPU`
        at 4.69 ms a window against 0.31 in the timed ones, which made the stage total 20.45 ms, a fifth too much, and put that wait second in the table; and a job's goal
        was written from those numbers. The series warms up once (`warmup` 1) and the report leaves that request out."""
        self.strata_series()
        text = read("strata-stages.engine.log").splitlines()
        cold_window = text[0].replace("175 windows", "40 windows").replace("19.49 ms/window", "60.00 ms/window").replace("GPU-reach wait 9.60", "GPU-reach wait 50.00")
        cold_stages = text[1].replace("waitCPU 4.24", "waitCPU 40.24").replace("total 20.94 ms/window over 193 windows", "total 56.94 ms/window over 40 windows")
        self.assertNotEqual((cold_window, cold_stages), (text[0], text[1]))
        warm = [(True, "", "%s\n%s\n" % (text[0], text[1])), (True, "", "%s\n%s\n" % (text[0], text[1]))]
        cold = (False, "", "%s\n%s\n" % (cold_window, cold_stages))
        self.finish({}, strata={"base-timing": [cold] + warm, "base-stages": [cold] + warm})
        summary = profile.report(self.c)["strata"]
        self.assertEqual((summary["requests"], summary["windows"], summary["gpu_wait_ms"], summary["ms_per_window"]), (2, 350, 9.6, 19.49))
        self.assertEqual((summary["stages_windows"], summary["stages_total_ms"]), (386, 20.94))  # two timed lines, as the fixture has them
        waits = {(stage["kind"], stage["name"]): stage["ms"] for stage in summary["stages"]}
        self.assertEqual(waits[("gdn", "waitCPU")], 4.24)  # not (40 * 40.24 + 386 * 4.24) / 426

    def test_a_request_that_was_not_timed_is_left_out_wherever_it_is(self):
        self.strata_series()
        text = read("strata-stages.engine.log").splitlines()
        other = text[0].replace("175 windows", "5 windows")
        self.finish({}, strata={"base-timing": [(True, "", text[0] + "\n"), (False, "", other + "\n")], "base-stages": [(True, "", "%s\n%s\n" % (text[0], text[1]))]})
        self.assertEqual(profile.report(self.c)["strata"]["windows"], 175)

    def test_an_arm_that_does_not_say_where_its_lines_are_is_refused_with_the_reason(self):
        """An arm made before `log_spans` cannot be told from the warm-up: the report says so and does not guess."""
        self.strata_series()
        text = read("strata-stages.engine.log").splitlines()
        self.finish({}, strata={"base-timing": [(True, "", text[0] + "\n")], "base-stages": [(True, "", "%s\n%s\n" % (text[0], text[1]))]})
        path = os.path.join(self.series_dir("profile"), "arms", "base-timing", "arm.json")
        with open(path, encoding="utf-8") as stream:
            arm = json.load(stream)
        for record in arm["requests"]:
            del record["log_spans"]
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(arm, stream)
        with self.assertRaisesRegex(phases.PhaseError, r"arm base-timing: its requests do not say where in the engine's log their lines are \(`log_spans`"):
            profile.report(self.c)


NC_LOG = "strata-nemochonk-engine-m.log"


class NemochonkCompanionsTest(unittest.TestCase):
    """The profile arm of strata-nemochonk: `--step-times 64` for both companions, and the kernel recorder's library and file for the second, in the engine's own section of the configuration."""

    RECORDER = ("/lab/machine/bin/kprof-abc", "/c/t1/profile/kprof")

    def base(self, **fields) -> arms.ArmSpec:
        return arms.ArmSpec(**{"name": "base", "model_id": "m", "engine": "strata-nemochonk", "options": {"max_context": 1000}, "extra_argv": [], "env": {}, "workloads": ["u2"], **fields})

    def test_the_timing_companion_has_the_timers_and_the_kprof_companion_the_recorder_too(self):
        timing, kprof = profile.companion_specs(self.base(), ["u2", "u5"], self.RECORDER)
        self.assertEqual((timing.name, kprof.name), ("base-timing", "base-kprof"))
        self.assertEqual(timing.config_patch, {"strata_nemochonk": {"extra_args": ["--step-times", "64"]}})
        self.assertEqual(kprof.config_patch, {"strata_nemochonk": {"extra_args": ["--step-times", "64"],
                                                                   "env": {"LD_PRELOAD": "/lab/machine/bin/kprof-abc", "KPROF_OUT": "/c/t1/profile/kprof/base-kprof.records"}}})
        for companion in (timing, kprof):
            self.assertEqual(companion.workloads, ["u2", "u5"])
            arms.check_additions(companion, {})  # what the series checks when it is made: the engine accepts the flag and the variables

    def test_what_the_profiled_arm_has_stays_and_the_base_is_not_touched(self):
        base = self.base(env={"KEEP": "1"}, config_patch={"strata_nemochonk": {"extra_args": ["--promote", "8"], "env": {"A": "1"}}})
        timing, kprof = profile.companion_specs(base, ["u2"], self.RECORDER)
        self.assertEqual(timing.config_patch, {"strata_nemochonk": {"extra_args": ["--promote", "8", "--step-times", "64"], "env": {"A": "1"}}})
        self.assertEqual(kprof.config_patch["strata_nemochonk"]["env"]["A"], "1")
        self.assertEqual(kprof.config_patch["strata_nemochonk"]["extra_args"], ["--promote", "8", "--step-times", "64"])
        self.assertEqual((timing.env, kprof.env), ({"KEEP": "1"}, {"KEEP": "1"}))
        self.assertEqual(base.config_patch, {"strata_nemochonk": {"extra_args": ["--promote", "8"], "env": {"A": "1"}}})

    def test_the_recorder_is_loaded_into_the_second_companion_only(self):
        timing, kprof = profile.companion_specs(self.base(), ["u2"], self.RECORDER)
        self.assertNotIn("env", timing.config_patch["strata_nemochonk"])
        self.assertNotIn("LD_PRELOAD", timing.env)
        self.assertNotIn("LD_PRELOAD", kprof.env)  # the arm's own env reaches the Python server: a preload there would put the recorder in the server, not in the engine

    def test_without_the_recorder_the_companions_are_not_made(self):
        with self.assertRaisesRegex(phases.PhaseError, "the companion kprof needs the kernel recorder's library"):
            profile.companion_specs(self.base(), ["u2"])

    def test_the_other_engines_companions_are_not_asked_for_a_recorder(self):
        base = arms.ArmSpec(name="base", model_id="m", engine="strata-q4", options={"max_context": 1000}, extra_argv=[], env={}, workloads=["w1"])
        self.assertEqual([spec.name for spec in profile.companion_specs(base, ["w1"], self.RECORDER)], ["base-timing", "base-stages"])

    def test_the_companions_of_the_other_engines_are_the_same_table(self):
        self.assertNotIn("strata-nemochonk", profile.COMPANIONS)  # its companions are not environment variables only
        self.assertEqual(nemoprofile.COMPANION_SUFFIXES, ("timing", "kprof"))


class NemochonkPlanTest(ProfileSetupBase):
    def arm_file(self) -> str:
        with open(self.spec_file("base"), encoding="utf-8") as stream:
            data = json.load(stream)
        data.update({"engine": "strata-nemochonk", "options": {"max_context": CONTEXT}})
        path = os.path.join(self.root, "nc-arm.json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        return path

    def setUp(self):
        super().setUp()
        self.library = mock.patch.object(nemoprofile, "kprof_library", return_value="/lab/machine/bin/kprof-abc")
        self.library_mock = self.library.start()
        self.addCleanup(self.library.stop)
        patch = mock.patch.object(phases, "check_arms", return_value={})  # the fake machine's model is not a nemochonk one: the matrix is `check_arms`' own tests'
        patch.start()
        self.addCleanup(patch.stop)

    def test_without_workloads_it_is_the_owners_three(self):
        self.assertEqual(profile._workloads(None, CONTEXT, "strata-nemochonk"), ["u2", "u5", "ccn"])
        self.assertEqual(profile._workloads(None, CONTEXT, "strata-q4"), ["w1"])
        self.assertEqual(profile._workloads(["u5"], CONTEXT, "strata-nemochonk"), ["u5"])

    def test_a_sweep_of_the_two_companions_with_the_recorders_file_in_the_dossier(self):
        result = self.plan(arm_file=self.arm_file(), names=["u2", "u5"])
        self.assertEqual((result["sid"], result["arms"], result["workloads"]), ("profile", ["base-timing", "base-kprof"], ["u2", "u5"]))
        directory = os.path.join(self.c.dir, "profile", "kprof")
        self.assertTrue(os.path.isdir(directory))
        kprof = self.made()["arms"][1]
        self.assertEqual(kprof["config_patch"]["strata_nemochonk"]["env"], {"LD_PRELOAD": "/lab/machine/bin/kprof-abc", "KPROF_OUT": os.path.join(directory, "base-kprof.records")})
        self.assertEqual(self.made()["arms"][0]["config_patch"], {"strata_nemochonk": {"extra_args": ["--step-times", "64"]}})
        self.assertEqual(self.submitted, [["series", "run", "t1", "profile"]])
        self.assertEqual(self.library_mock.call_args.args[0], self.cfg)

    def test_a_machine_that_cannot_build_the_recorder_refuses_the_phase_before_it_starts(self):
        self.library_mock.side_effect = machine.MachineError("no hipcc at /opt/rocm/bin/hipcc: the kernel recorder (native/kprof.cpp) cannot be built")
        self.refused("no hipcc at /opt/rocm/bin/hipcc", arm_file=self.arm_file(), names=["u2"])
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "profile", "kprof")))


def graph(nodes: int, total_us: float) -> dict:
    return {"nodes": nodes, "total_us": total_us, "line": 1, "entries": [], "sum_us": total_us}


class RoundGraphsTest(unittest.TestCase):
    """The graphs of a decode step beside the verification's (the drafter's), and how many of each a step has."""

    def test_the_drafters_graphs_are_counted_by_the_steps_of_the_verification(self):
        blocks = [graph(1109, 13000.0)] + [graph(32, 440.0), graph(32, 450.0), graph(892, 7360.0), graph(27, 243.0)] * 5 + [graph(32, 460.0), graph(29, 788.0)]
        summary = {"cycle": [32, 892, 27], "decode": {"nodes": 892, "total_us": 7360.0}}
        self.assertEqual(profile.round_graphs(blocks, summary), [{"nodes": 32, "total_us": 450.0, "per_step": 2.2}, {"nodes": 892, "total_us": 7360.0, "per_step": 1.0}, {"nodes": 27, "total_us": 243.0, "per_step": 1.0}])

    def test_a_step_in_splits_and_a_log_with_no_decode_have_none(self):
        self.assertIsNone(profile.round_graphs([graph(40, 1.0)], {"cycle": [40], "decode": {"nodes": 40}, "splits": 24}))
        self.assertIsNone(profile.round_graphs([], {"cycle": [], "decode": None}))


def reading(products: int, first_us: float, n: int = 512) -> str:
    """A graph that reads `n` tokens as the logger prints it: `products` matrix products of the weights, the first of `first_us`, and as many small nodes."""
    return vk_text([("MUL_MAT q4_K m=19968 n=%d k=6656" % n, 1, first_us), ("MUL_MAT q4_K m=6656 n=%d k=19968" % n, products - 1, 100.0), ("ADD", products, 1.0)])


class ReadGraphTest(unittest.TestCase):
    @staticmethod
    def read(text: str, steps: tuple = (512,)):
        return profile.read_graph(profile.parse_vk_blocks(text), steps)

    def test_the_reading_is_the_graph_with_whole_micro_batches_that_took_the_most_time(self):
        texts = [reading(598, us) for us in (30000.0, 40000.0, 50000.0, 40000.0, 40000.0)] + [reading(11, 500.0) + vk_text([("MUL_MAT q4_K m=6656 n=1 k=6656", 9, 10.0)]) for _ in range(6)]
        texts += [vk_text([("ADD", 23, 1.0), ("CPY m=1 n=512 k=1", 1, 9e9)]) for _ in range(5)]  # not a product
        found = self.read("\n".join(texts))
        self.assertEqual((found["chunk"], found["nodes"], found["blocks"], found["ms"]), (512, 1196, 5, 100.298))
        self.assertEqual(found["top"], [{"name": "MUL_MAT q4_K m=6656 n=512 k=19968", "count": 597, "ms": 59.7, "share": 0.5952}, {"name": "MUL_MAT q4_K m=19968 n=512 k=6656", "count": 1, "ms": 40.0, "share": 0.3988},
                                        {"name": "ADD", "count": 598, "ms": 0.598, "share": 0.006}])
        self.assertEqual(found["by_op"], {"MUL_MAT": 0.994, "ADD": 0.006})

    def test_a_prompt_shorter_than_a_micro_batch_has_none(self):
        self.assertIsNone(self.read(reading(598, 40000.0, n=511) * 5))
        self.assertIsNone(self.read(reading(598, 40000.0, n=5120) * 5))
        self.assertIsNone(self.read(""))

    def test_a_start_that_reads_in_larger_steps_while_the_context_is_short_is_read_by_the_step_that_took_the_most_time(self):
        text = "\n".join([reading(598, 40000.0)] * 4 + [reading(598, 150000.0, n=2048)] * 3)  # graphs of as many nodes
        self.assertEqual([self.read(text, steps)[key] for steps in ((512, 1024, 2048), (512,)) for key in ("chunk", "blocks")], [2048, 3, 512, 4])

    def test_two_graphs_are_no_reading(self):
        self.assertIsNone(self.read(reading(598, 40000.0) * 2))
        self.assertIsNotNone(self.read(reading(598, 40000.0) * 3))

    def test_a_step_in_splits_has_none(self):
        text = "\n".join([reading(598, 40000.0)] * 5)
        self.assertIsNotNone(self.read(text))
        self.assertIsNone(self.read(text + nano_log(DRAFTS)))


class DecodeStepsTest(unittest.TestCase):
    def request(self, workload: str, tokens: int | None, accepted: int | None = None, drafted: int | None = None, timed: bool = True) -> dict:
        engine = {key: value for key, value in (("eval_tokens", tokens), ("draft_accepted", accepted), ("draft_generated", drafted)) if value is not None}
        return {"workload": workload, "timed": timed, "engine": engine}

    def test_a_step_makes_its_token_and_the_drafts_that_it_accepts(self):
        found = profile.decode_steps([self.request("w1", 500, 0, 9, timed=False), self.request("w1", 128, 59, 68), self.request("w1", 128, 59, 67), self.request("u5", 100)])
        self.assertEqual(found["w1"], {"requests": 2, "steps": 138, "tokens": 1.855, "drafts": 0.978, "accepted": 0.8741})
        self.assertEqual(found["u5"], {"requests": 1, "steps": 100, "tokens": 1.0, "drafts": 0.0, "accepted": None})  # no drafts

    def test_a_workload_whose_requests_have_no_figure_of_the_engine_has_none(self):
        self.assertEqual(profile.decode_steps([self.request("u2", None), {"workload": "u2", "timed": True}]), {"u2": None})


class NemochonkSeriesBase(FinishedSeriesBase):
    """A strata-nemochonk profile that has run, written by hand where an arm writes it, from logs and records of the real format: the engine's lines of the run `el`, requests of the pin's
    arm, and the recorder's slice."""

    def nemochonk_series(self) -> None:
        base = arms.ArmSpec(name="base", model_id=self.model_id, engine="strata-nemochonk", options={"max_context": CONTEXT}, extra_argv=[], env={}, workloads=["u5", "u2"])
        series.create(self.c, "profile", "sweep", profile.companion_specs(base, ["u5", "u2"], ("/lab/kprof-abc", os.path.join(self.c.dir, "profile", "kprof"))), [], profile.RULES)
        self.c.start_phase("profile")

    def write_arm(self, name: str, log: str, requests: list, loaded: bool = True) -> None:
        """The arm `name` as an arm of the series writes it: its state log (`log`: the start's lines, then the lines of each request in the order of `requests`) and `arm.json` whose requests
        say where in the log their lines are."""
        arm_dir = os.path.join(self.series_dir("profile"), "arms", name)
        os.makedirs(os.path.join(arm_dir, "state", "logs"))
        head, *chunks = log
        with open(os.path.join(arm_dir, "state", "logs", NC_LOG), "w", encoding="utf-8") as stream:
            stream.write(head + "".join(chunks))
        start, records = len(head.encode()), []
        for record, chunk in zip(requests, chunks):
            records.append({**record, "log_spans": {os.path.join("state", "logs", NC_LOG): [start, start + len(chunk.encode())]}})
            start += len(chunk.encode())
        with open(os.path.join(arm_dir, "arm.json"), "w", encoding="utf-8") as stream:
            json.dump({"name": name, "requests": records}, stream)

    def finish_nemochonk(self, kprof: bool = True, failed: dict | None = None, reading: bool = False) -> None:
        self.nemochonk_series()
        lines = fixture_text("nc-el.engine.log").splitlines(keepends=True)
        head, windows = "".join(lines[:6]), lines[6:]
        requests = [{"workload": "u5", "timed": False, "usage": {"prompt_tokens": 76}}, {"workload": "u5", "timed": True, "usage": {"prompt_tokens": 98}},
                    {"workload": "u2", "timed": True, "usage": {"prompt_tokens": 20335, "cached_tokens": 0}, "read": {"tokens": 20335, "seconds": 18.0, "tok_s": 1129.7, "source": "client"}},
                    {"workload": "u2", "timed": True, "usage": {"prompt_tokens": 29533, "cached_tokens": 20335}, "read": {"tokens": 9198, "seconds": 8.0, "tok_s": 1149.7, "source": "client"}}]
        log = [head, "".join(windows[:2]), "".join(windows[2:14]), "".join(windows[14:20]), "".join(windows[20:])]
        for name in ("base-timing", "base-kprof"):
            self.write_arm(name, log, requests)
        directory = os.path.join(self.c.dir, "profile", "kprof")
        if kprof:
            os.makedirs(directory, exist_ok=True)
            records, names = test_nemoprofile.decode_and_reading() if reading else (fixture_bytes("nc-kprof.records"), fixture_text("nc-kprof.records.names"))  # the reading: two chunks
            with open(os.path.join(directory, "base-kprof.records"), "wb") as stream:
                stream.write(records)
            with open(os.path.join(directory, "base-kprof.records.names"), "w", encoding="utf-8") as stream:
                stream.write(names)
        data = read_json(self.series_file("profile"))
        with open(os.path.join(self.series_dir("profile"), "RESULT.json"), "w", encoding="utf-8") as stream:
            json.dump({"sid": "profile", "kind": "sweep", "order": data["order"], "arms": {name: {"failed": (failed or {}).get(name), "disturbed": False, "summary": {}} for name in data["order"]},
                       "compare": []}, stream)
        self.params = mock.patch.object(profile, "_model_params", return_value=json.loads(fixture_text("nc-params.json")))
        self.params.start()
        self.addCleanup(self.params.stop)


class NemochonkReportTest(NemochonkSeriesBase):
    """The report of a strata-nemochonk profile."""

    def test_the_report_has_the_step_the_reading_the_card_memory_and_what_the_arm_started_with(self):
        self.finish_nemochonk(kprof=False)
        doc = profile.report(self.c)
        self.assertEqual(sorted(doc), ["arm", "engine", "nemochonk", "speed_note"])
        section = doc["nemochonk"]
        self.assertEqual((doc["arm"], doc["engine"]), ("base", "strata-nemochonk"))
        self.assertEqual(doc["speed_note"], profile.SPEED_NOTES["strata-nemochonk"])
        for word in ("STRATA_VERIFY_PROFILE", "llama"):  # the loggers of other engines are not this engine's
            self.assertNotIn(word, doc["speed_note"])
        for word in ("--step-times", "read the host's clock", "kprof", "was not measured"):
            self.assertIn(word, doc["speed_note"])
        self.assertEqual(set(section["workloads"]), {"u5", "u2"})
        self.assertEqual(section["workloads"]["u5"]["windows"], 12)
        self.assertEqual(section["workloads"]["u2"]["windows"], 10)
        self.assertEqual(section["step"]["windows"], 22)
        self.assertEqual(section["isa"]["mxfp4"], "avx512-bf16")
        self.assertEqual((section["start"]["elastic"], section["start"]["kv_init"]), (True, 32768))
        self.assertEqual(section["read"]["requests"], 2)
        self.assertEqual(section["prompts"]["u2"]["max"], 29533)
        self.assertEqual((section["vram"]["context"], section["vram"]["context_tokens"]), (0.15, 32768))
        self.assertEqual(len(section["warnings"]), 1)  # no recorder's file in this one
        self.assertIn("was not written", section["warnings"][0])

    def test_the_warm_up_is_not_in_the_profile(self):
        self.finish_nemochonk(kprof=False)
        # the request that is not timed answered while the first two windows were printed: they are in no workload's, and the 24 of the log are 22
        section = profile.report(self.c)["nemochonk"]
        self.assertEqual((section["workloads"]["u5"]["steps"], section["step"]["steps"]), (12 * 64, 22 * 64))

    def test_without_the_recorders_file_the_card_is_not_split_and_the_report_says_so(self):
        self.finish_nemochonk(kprof=False)
        section = profile.report(self.c)["nemochonk"]
        self.assertEqual((section["kernels"], section["gaps"], section["card"]), (None, None, None))
        self.assertEqual(len(section["warnings"]), 1)
        self.assertRegex(section["warnings"][0], r"the kernel recorder's file .*base-kprof\.records was not written: the card's kernels are not profiled")

    def test_with_the_recorders_file_the_kernels_are_in_the_report(self):
        self.finish_nemochonk()
        with mock.patch.object(nemoprofile, "SLOT_S", 0.002):  # the slice is a hundredth of a second; the real files' decode lasts a minute
            section = profile.report(self.c)["nemochonk"]
        self.assertEqual(section["kernels"][0]["name"], "k_kquant_gemv")
        self.assertEqual(section["card"]["queue"], 0)

    def test_the_markdown_and_the_journal_say_the_step_and_the_card(self):
        self.finish_nemochonk()
        with mock.patch.object(nemoprofile, "SLOT_S", 0.002):
            profile.report(self.c)
        with open(os.path.join(self.profile_dir(), "PROFILE.md"), encoding="utf-8") as stream:
            markdown = stream.read()
        self.assertIn("# Profile of base (strata-nemochonk)", markdown)
        for words in ("## Decode step (ms)", "## Reading", "## The card's memory (GiB)", "## The card", "### Largest kernels (a step)", "### Gaps between kernels (a step)", "k_kquant_gemv", "under_10us"):
            self.assertIn(words, markdown)
        self.assertRegex(self.diario(), r"profile of base \(strata-nemochonk\): \d+\.\d ms a step, \d\.\d\d tokens \(22 windows, 0 left out for a prompt and 0 for a stall\)")
        self.assertRegex(self.diario(), r"reading: 1136 tok/s \(a chunk of 1024 tokens in 902 ms\)")

    def test_the_markdown_and_the_journal_say_the_chunk_of_a_reading_with_its_kernels_and_waits(self):
        self.finish_nemochonk(reading=True)
        section = profile.report(self.c)["nemochonk"]
        self.assertEqual(section["read_card"]["chunks"], 2.0)
        with open(os.path.join(self.profile_dir(), "PROFILE.md"), encoding="utf-8") as stream:
            markdown = stream.read()
        for words in ("## The card, reading", "### Largest kernels (a chunk)", "### Gaps between kernels (a chunk)", "k_mxfp4_w2_accum_grouped", "over_1ms", "### Prompts read cold, by workload", "| u2 |"):
            self.assertIn(words, markdown)
        self.assertRegex(self.diario(), r"the card, reading: \d+ ms of kernels in \d+ launches a chunk; gaps under 10 us \d+ ms, waits over 1 ms \d+ ms")

    def test_a_companion_that_failed_is_said_and_the_other_one_is_read(self):
        self.finish_nemochonk(kprof=False, failed={"base-kprof": "engine exited with code 1 before it was ready"})
        section = profile.report(self.c)["nemochonk"]
        self.assertIn("arm base-kprof failed: engine exited with code 1 before it was ready", section["warnings"])

    def test_when_neither_companion_loaded_nothing_is_reported(self):
        self.nemochonk_series()
        for name in ("base-timing", "base-kprof"):
            self.write_arm(name, ["loading the model\n"], [])
        with open(os.path.join(self.series_dir("profile"), "RESULT.json"), "w", encoding="utf-8") as stream:
            json.dump({"sid": "profile", "kind": "sweep", "order": ["base-timing", "base-kprof"], "arms": {name: {"failed": None, "disturbed": False, "summary": {}} for name in ("base-timing", "base-kprof")},
                       "compare": []}, stream)
        with self.assertRaisesRegex(phases.PhaseError, "neither companion's log has the engine's load line"):
            profile.report(self.c)
        self.assertFalse(os.path.exists(os.path.join(self.profile_dir(), "PROFILE.json")))

    def test_the_report_can_be_made_again_and_is_the_same(self):
        self.finish_nemochonk(kprof=False)
        first = profile.report(self.c)
        self.assertEqual(profile.report(self.c), first)

    def test_a_model_whose_header_cannot_be_read_costs_the_split_of_the_cards_memory_only(self):
        self.finish_nemochonk(kprof=False)
        self.params.stop()
        with mock.patch.object(profile, "_model_params", return_value=None):
            section = profile.report(self.c)["nemochonk"]
        self.assertIsNone(section["vram"]["context"])
        self.assertRegex(section["warnings"][0], "the model's header could not be read from intake.json")


class NamedProfileTest(NemochonkSeriesBase):
    """A profile that is not the phase's (`improve` makes one of each base of its rounds): a series and a directory of its own name, and the phase's files untouched."""

    SID = "improve-r1-profile"

    def series_dir(self, sid: str = "s1") -> str:
        return super().series_dir(self.SID if sid == "profile" else sid)

    def nemochonk_series(self) -> None:
        base = arms.ArmSpec(name="base", model_id=self.model_id, engine="strata-nemochonk", options={"max_context": CONTEXT}, extra_argv=[], env={}, workloads=["w1"])
        with mock.patch.object(nemoprofile, "kprof_library", return_value="/lab/kprof-abc"):
            specs = profile.companions(self.c, self.cfg, base, None, self.SID)
        self.assertEqual([(spec.name, spec.workloads) for spec in specs], [("base-timing", ["u2", "u5", "ccn"]), ("base-kprof", ["u2", "u5", "ccn"])])
        self.specs = [dataclasses.replace(spec, workloads=["u5", "u2"]) for spec in specs]
        series.create(self.c, self.SID, "sweep", self.specs, [], profile.RULES)

    def test_its_report_is_in_a_directory_of_its_own_and_reads_its_own_series_and_records(self):
        self.finish_nemochonk(kprof=False)
        directory = os.path.join(self.c.dir, "profile", self.SID)
        self.assertEqual(self.specs[1].config_patch["strata_nemochonk"]["env"]["KPROF_OUT"], os.path.join(directory, "kprof", "base-kprof.records"))
        self.assertTrue(os.path.isdir(os.path.join(directory, "kprof")))
        doc = profile.report(self.c, self.SID)
        self.assertEqual((doc["arm"], doc["nemochonk"]["step"]["windows"]), ("base", 22))
        self.assertIn(os.path.join(directory, "kprof", "base-kprof.records"), doc["nemochonk"]["warnings"][0])
        self.assertEqual(profile.report_files(self.c, self.SID)[0], os.path.join(directory, "PROFILE.json"))
        self.assertEqual(read_json(os.path.join(directory, "PROFILE.json")), doc)
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "profile", "PROFILE.json")))
        self.assertEqual(self.stato()["phases"]["profile"]["status"], "pending")

    def test_a_named_profile_that_has_not_run_names_itself(self):
        with self.assertRaisesRegex(phases.PhaseError, "there is no series improve-r1-profile"):
            profile.report(self.c, self.SID)


class ReportCommandTest(FinishedSeriesBase):
    def test_it_prints_the_report_the_files_and_the_next_step(self):
        self.plan()
        self.finish({"base-perf": repeated(), "base-conc": CONC_BLOCK * 4})
        code, out, err = self.cli("profile-report", "t1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("# Profile of base (llama-vulkan)", out)
        self.assertIn("file: %s" % os.path.join(self.profile_dir(), "PROFILE.json"), out)
        self.assertIn("file: %s" % os.path.join(self.profile_dir(), "PROFILE.md"), out)
        self.assertTrue(out.rstrip().endswith('next: scripts/overgear decide t1 profile "<what you decided>"'))

    def test_a_series_that_has_not_finished_is_one_line_and_code_1(self):
        self.plan()
        self.finish({}, result=False)
        code, out, err = self.cli("profile-report", "t1")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: the profile series has not finished: scripts/overgear \S+.*\n$")


if __name__ == "__main__":
    unittest.main()
