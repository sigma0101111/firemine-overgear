"""Tests of phase 9, numerics: what an arm hands to `ref_tool`, the ids that come from llama-server, the processes that are started and stopped by group,
the plan, the run from its files and the report.

Nothing real runs: the ids server is tests/overgear/timing_engine.py (a llama-server that also answers /apply-template and /tokenize with a stand-in
template and tokenizer), `ref_tool` is tests/overgear/fake_ref_tool.py (rows of the real format made from a seed, an arm differing by the amount its
environment says), the machine is the fake sysfs of test_arms.py. No GPU, no model and no real launcher is touched.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
import zlib
from unittest import mock

from firemine import config as firemine_config, system
from firemine.registry import Registry
from firemine.supervisor import free_port
from overgear import arms, batch, campaign, cli, fsio, gate, handoff, jobs, kl, launcher, numerics, paths, phases, powerlog, rules, series, trees, variants, workloads
from overgear.campaign import Campaign
from tests.launcher import helpers

from . import fast, test_arms
from .test_arms import CONTEXT, PORT_BASE, TIMING_ENGINE, group_members
from .test_phases import PhasesBase
from .test_series import read_json, unused_port

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE_REF_TOOL = os.path.join(HERE, "fake_ref_tool.py")
FAKE_STRATA_Q4 = os.path.join(HERE, "fake_strata_q4.py")
ALL_PROMPTS = numerics.PROMPTS  # the real set, before NumericsBase makes it smaller
FEW_PROMPTS = ("quick.txt", "italiano.txt", "code.txt", "math.txt", "u2_01.txt", "u5_01.txt")
FAST_RULES = {"kl": {"bootstrap": 40}}  # 40 resamples instead of 2000: the same code, seconds less
CPU_VALUES = {"GGML_VK_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"}


def planned(*extra: str, env: dict | None = None) -> dict:
    """A planned launch (`arms.plan_launch`) of llama-server with `extra` words at the end. It has `-nr` (the matrix gives it to a model that does not fit the RAM), so that
    ref_tool is not told to repack the weights unless a test says so."""
    return {"argv": ["llama-server", "--model", "m.gguf", "--port", "21111", "-ngl", "all", "-c", "8192", "-nr", *extra], "env": {},
            "env_set": dict(env or {}), "entry": {}}


def kv_patch(kv_type: str) -> dict:
    return {"llama": {"llama-vulkan": {"kv_type": kv_type}}}


def tokens(text: str) -> list:
    """What the stand-in tokenizer of timing_engine.py gives for `text`: the id 1, then one id for each word."""
    return [1] + [100 + zlib.crc32(word.encode("utf-8")) % 50000 for word in text.split()]


def listening(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1.0)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def slurp(path: str) -> str:
    with open(path, encoding="utf-8") as stream:
        return stream.read()


def read_log_lines(path: str, tag: str) -> list:
    """The JSON after `tag` on each line of a log that starts with it."""
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line[len(tag) + 1:]) for line in stream if line.startswith(tag + " ")]


def cut_copy(file: str):
    """`shutil.copy2` patched to leave the first 20 bytes of `file` and unwind as a job that is killed there does (`jobs.sigterm_unwinds`); every other file is copied."""
    real = shutil.copy2

    def copy2(source: str, place: str) -> None:
        if os.path.basename(source) != file:
            real(source, place)
            return
        with open(source, "rb") as stream, open(place, "wb") as half:
            half.write(stream.read(20))
        raise SystemExit(143)

    return mock.patch.object(shutil, "copy2", copy2)


def waited(act):
    """`series.gpu_hold` patched to call `act` before the GPU is given: what the job that held it left while this one waited."""
    real = series.gpu_hold

    @contextlib.contextmanager
    def gpu_hold(*args, **kwargs):
        act()
        with real(*args, **kwargs) as rid:
            yield rid

    return mock.patch.object(series, "gpu_hold", gpu_hold)


# ------------------------------------------------------------------ what an arm hands to ref_tool

class RefArgsTest(unittest.TestCase):
    def test_ref_args_maps_the_kv_and_ub_of_the_arm(self):
        args, env = numerics.ref_args(planned("-ctk", "q4_0", "-ctv", "q4_0", "-ub", "512"),
                                      planned("-ctk", "q4_0", "-ctv", "q4_0", "-ub", "512", "-ctk", "f16", "-ctv", "f16"))
        self.assertEqual(args[args.index("--ctk") + 1], "f16")  # the last of a repeated flag is the one llama-server takes
        self.assertEqual(args[args.index("--ctv") + 1], "f16")
        self.assertEqual(args[args.index("--ubatch") + 1], "512")
        self.assertEqual(env, {})

    def test_every_mapped_flag_becomes_its_ref_tool_option_and_the_arms_env_is_the_environment(self):
        arm = planned("-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256", "--n-cpu-moe", "18", env={"GGML_VK_DISABLE_FUSION": "1", "GONE": None})
        args, env = numerics.ref_args(planned(), arm)
        self.assertEqual(args, ["--ctk", "q8_0", "--ctv", "q8_0", "--fa", "on", "--ubatch", "256", "--cpu-moe", "18"])
        self.assertEqual(env, {"GGML_VK_DISABLE_FUSION": "1", "GONE": None})  # None removes the variable, as in the launcher's env_set

    def test_the_other_spellings_of_the_flags_are_read_too(self):
        arm = planned("--cache-type-k", "q4_0", "--cache_type_v=q4_0", "--flash_attn", "on", "--ubatch-size", "128", "-ncmoe", "4")
        args, _ = numerics.ref_args(planned(), arm)
        self.assertEqual(args, ["--ctk", "q4_0", "--ctv", "q4_0", "--fa", "on", "--ubatch", "128", "--cpu-moe", "4"])

    def test_an_arm_without_a_flag_leaves_it_to_ref_tool_even_when_the_base_has_it(self):
        args, env = numerics.ref_args(planned("-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-ub", "512"), planned())
        self.assertEqual((args, env), ([], {}))  # the arm is f16, flash attention auto, ubatch 512: ref_tool's defaults

    def test_the_base_is_its_own_arm(self):
        base = planned("-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--n-cpu-moe", "18", env={"X": "1"})
        self.assertEqual(numerics.ref_args(base, base), (["--ctk", "q4_0", "--ctv", "q4_0", "--fa", "on", "--cpu-moe", "18"], {"X": "1"}))

    def test_a_draft_length_is_the_width_of_the_batch_that_verifies_the_drafts(self):
        """The finding of 2026-12-18 (05, 4): every arm decodes in verification batches of 1 + n tokens, and ref_tool decoded token by token. `--spec-draft-n-max N` of an arm
        that has drafts is `--window N + 1`, so a base and an arm of other lengths are each measured at their own width instead of being refused."""
        mtp = ("--spec-type", "draft-mtp")
        self.assertEqual(numerics.ref_args(planned(*mtp, "--spec-draft-n-max", "1"), planned(*mtp, "--spec-draft-n-max", "1"))[0], ["--window", "2"])
        self.assertEqual(numerics.ref_args(planned(*mtp, "--spec-draft-n-max", "1"), planned(*mtp, "--spec-draft-n-max", "3"))[0], ["--window", "4"])
        self.assertEqual(numerics.ref_args(planned(*mtp, "--spec-draft-n-max", "1"), planned(*mtp, "--spec_draft_n_max=7"))[0], ["--window", "8"])
        dflash = ("--spec-type", "draft-dflash2", "-md", "d.gguf", "-ngld", "all")
        self.assertEqual(numerics.ref_args(planned(*dflash, "--spec-draft-n-max", "3"), planned(*dflash, "--spec-draft-n-max", "3"))[0], ["--window", "4"])

    def test_an_arm_without_drafts_or_with_none_has_no_window_and_a_draft_length_alone_is_no_draft(self):
        self.assertEqual(numerics.ref_args(planned(), planned())[0], [])
        self.assertEqual(numerics.ref_args(planned("--spec-type", "draft-mtp", "--spec-draft-n-max", "0"), planned("--spec-type", "draft-mtp", "--spec-draft-n-max", "0"))[0], [])
        self.assertEqual(numerics.ref_args(planned("--spec-draft-n-max", "3"), planned("--spec-draft-n-max", "3"))[0], [])

    def test_drafts_without_a_length_and_a_length_that_is_no_number_are_refused_naming_the_arm(self):
        with self.assertRaisesRegex(numerics.NumericsError, "t8: it has drafts .* and no --spec-draft-n-max"):
            numerics.ref_args(planned("--spec-type", "draft-mtp"), planned("--spec-type", "draft-mtp"), "t8")
        with self.assertRaisesRegex(numerics.NumericsError, "--spec-draft-n-max x is not a number"):
            numerics.ref_args(planned("--spec-type", "draft-mtp", "--spec-draft-n-max", "x"), planned("--spec-type", "draft-mtp", "--spec-draft-n-max", "x"))

    def test_the_expert_cache_is_passed_on_and_an_arm_with_another_cache_than_the_base_is_measured_not_refused(self):
        """The finding of 2026-12-18 (09, 1) and the user's third point: the cache moves the experts kept on the CPU to the GPU, and ref_tool had no option for it, so an arm
        with `--moe-cache-mib` could only be refused (or, when the base had it too, silently scored without it)."""
        cache = ("--n-cpu-moe", "18", "--moe-cache-mib", "6000", "--moe-cache-cpu-share", "0.5")
        self.assertEqual(numerics.ref_args(planned("--n-cpu-moe", "18"), planned(*cache))[0], ["--cpu-moe", "18", "--moe-cache-mib", "6000", "--moe-cache-cpu-share", "0.5"])
        self.assertEqual(numerics.ref_args(planned(*cache), planned(*cache))[0], ["--cpu-moe", "18", "--moe-cache-mib", "6000", "--moe-cache-cpu-share", "0.5"])  # the base's own
        self.assertEqual(numerics.ref_args(planned(*cache), planned("--n-cpu-moe", "18"))[0], ["--cpu-moe", "18"])  # an arm without it is scored without it
        self.assertEqual(numerics.ref_args(planned(), planned("--moe_cache_mib=1100"))[0], ["--moe-cache-mib", "1100"])

    def test_the_load_mode_is_no_difference_between_a_base_and_an_arm_with_the_cache(self):
        """The finding of 2026-12-19 (fix2-knobs, 09-1): the matrix writes `-lm none` into every row that has an expert cache, so the arm that adds the cache to a base with none
        (`moe_cache`), the arm that takes it away (`moe_nocache`) and a base and an arm that load the host weights otherwise were all refused with `-lm is not measurable`. The
        load mode says where the host weights live, not what is computed."""
        cache = ("--n-cpu-moe", "38", "-lm", "none", "--moe-cache-mib", "1024")
        self.assertEqual(numerics.ref_args(planned("--n-cpu-moe", "31"), planned(*cache))[0], ["--cpu-moe", "38", "--moe-cache-mib", "1024"])
        self.assertEqual(numerics.ref_args(planned(*cache), planned("--n-cpu-moe", "38"))[0], ["--cpu-moe", "38"])
        self.assertEqual(numerics.ref_args(planned("-lm", "mmap"), planned("--load-mode", "none"))[0], [])
        self.assertEqual(numerics.ref_args(planned("--load_mode=none"), planned())[0], [])

    def test_the_size_of_the_prompt_cache_is_no_difference_either(self):
        """`-cram` is how much RAM the server keeps for the states of conversations it has left: the matrix sizes it to what a pinned plan leaves, so a cache arm and its base differ in it."""
        self.assertEqual(numerics.ref_args(planned("-cram", "8192"), planned("-cram", "1408", "--n-cpu-moe", "38"))[0], ["--cpu-moe", "38"])
        self.assertEqual(numerics.ref_args(planned(), planned("--cache-ram", "0"))[0], [])

    def test_a_cache_that_ref_tool_does_not_take_is_refused_here(self):
        for words, pattern in ((("--moe-cache-mib", "big"), "--moe-cache-mib big is not a number"), (("--moe-cache-mib", "-1"), "--moe-cache-mib -1 is not a number"),
                               (("--moe-cache-cpu-share", "2"), "--moe-cache-cpu-share 2 is not a share from 0 to 1"),
                               (("--moe-cache-cpu-share", "half"), "--moe-cache-cpu-share half is not a share from 0 to 1")):
            with self.subTest(words), self.assertRaisesRegex(numerics.NumericsError, pattern):
                numerics.ref_args(planned(), planned(*words))

    def test_an_arm_without_no_repack_is_repacked_as_llama_server_does_and_one_with_it_is_not(self):
        argv = planned()["argv"]
        repacking = {**planned(), "argv": [word for word in argv if word != "-nr"]}
        self.assertEqual(numerics.ref_args(planned(), repacking)[0], ["--repack", "on"])
        self.assertEqual(numerics.ref_args(repacking, repacking)[0], ["--repack", "on"])
        self.assertEqual(numerics.ref_args(repacking, planned())[0], [])
        self.assertEqual(numerics.ref_args(planned(), {**repacking, "argv": argv + ["--no-repack"]})[0], [])

    def test_the_refusal_names_the_arm_and_says_what_ref_tool_measures(self):
        with self.assertRaises(numerics.NumericsError) as caught:
            numerics.ref_args(planned(), planned("-t", "8"), "t8")
        self.assertEqual(str(caught.exception), "t8: -t is not measurable by teacher forcing: ref_tool scores the target model with K/V type, flash attention, ubatch, "
                                                "experts on the CPU, the expert cache, the width of the batch that verifies drafts, repacking and environment")

    def test_a_flag_that_only_the_base_has_is_refused_too(self):
        with self.assertRaisesRegex(numerics.NumericsError, "-t is not measurable"):
            numerics.ref_args(planned("-t", "8"), planned())

    def test_a_flag_both_have_alike_is_not_a_difference_and_a_port_never_is(self):
        base = planned("--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "-t", "8")
        arm = planned("-ctk", "q8_0", "-ctv", "q8_0", "-t", "8", "--spec-draft-n-max", "3", "--spec-type", "draft-mtp")  # the order is not one
        arm["argv"][arm["argv"].index("--port") + 1] = "21999"
        self.assertEqual(numerics.ref_args(base, arm)[0], ["--ctk", "q8_0", "--ctv", "q8_0", "--window", "4"])

    def test_a_flag_one_has_twice_and_the_other_once_is_a_difference(self):
        with self.assertRaisesRegex(numerics.NumericsError, "-t is not measurable"):
            numerics.ref_args(planned("-t", "8"), planned("-t", "8", "-t", "8"))

    def test_a_value_that_ref_tool_does_not_take_is_refused_here_and_not_hours_into_the_run(self):
        for words, pattern in ((("-ctk", "turbo"), "K/V type turbo is not one ref_tool takes"), (("-fa", "maybe"), "flash attention maybe"),
                               (("-ub", "big"), "--ubatch big is not a number"), (("--n-cpu-moe", "x"), "--cpu-moe x is not a number")):
            with self.subTest(words), self.assertRaisesRegex(numerics.NumericsError, pattern):
                numerics.ref_args(planned(), planned(*words))

    def test_the_floor_keeps_the_experts_on_the_cpu_and_the_repacking_and_nothing_else(self):
        self.assertEqual(numerics.floor_args(["--ctk", "q4_0", "--ctv", "q4_0", "--fa", "on", "--ubatch", "256", "--cpu-moe", "18"]), ["--cpu-moe", "18"])
        self.assertEqual(numerics.floor_args(["--ctk", "q4_0", "--cpu-moe", "18", "--moe-cache-mib", "6000", "--moe-cache-cpu-share", "0.5", "--window", "2", "--repack", "on"]),
                         ["--cpu-moe", "18", "--repack", "on"])  # the cache and the window are changes, not the floor
        self.assertEqual(numerics.floor_args(["--ctk", "q4_0"]), [])
        self.assertEqual(numerics.floor_args([]), [])


class UbatchTest(unittest.TestCase):
    """The finding of 2026-12-18 (05, 4c): the 24 prompts are 37 to 141 tokens, so an arm that differs from the base in a ubatch of 142 or more decodes every prompt in one
    batch like the base and scores exactly its numbers."""

    ROWS = [{"name": "a", "ids": list(range(40))}, {"name": "b", "ids": list(range(141))}]

    def entries(self, base_args, arm_args, base_env=None, arm_env=None) -> list:
        return [{"name": "base", "args": base_args, "env": base_env or {}}, {"name": "ub", "args": arm_args, "env": arm_env or {}}]

    def test_two_ubatches_that_both_hold_the_longest_prompt_are_refused_with_the_arm_and_the_widths(self):
        with self.assertRaisesRegex(numerics.NumericsError, r"ub: its ubatch \(1024\) and the base's \(512\) are both at least as long as the longest prompt \(141 tokens\)"):
            numerics.check_ubatch(self.entries(["--ubatch", "512"], ["--ubatch", "1024"]), self.ROWS)
        with self.assertRaisesRegex(numerics.NumericsError, r"\(256\) and the base's \(512\)"):  # the default ubatch is 512
            numerics.check_ubatch(self.entries([], ["--ubatch", "256"]), self.ROWS)

    def test_a_ubatch_below_the_longest_prompt_is_measured(self):
        numerics.check_ubatch(self.entries(["--ubatch", "512"], ["--ubatch", "128"]), self.ROWS)  # the 141-token prompt is cut in two
        numerics.check_ubatch(self.entries(["--ubatch", "512"], ["--ubatch", "141"]), [{"name": "a", "ids": list(range(142))}])

    def test_an_arm_that_differs_in_anything_else_too_is_measured_whatever_its_ubatch(self):
        numerics.check_ubatch(self.entries(["--ubatch", "512"], ["--ubatch", "1024", "--fa", "on"]), self.ROWS)
        numerics.check_ubatch(self.entries(["--ubatch", "512"], ["--ubatch", "1024"], arm_env={"X": "1"}), self.ROWS)
        numerics.check_ubatch(self.entries(["--ubatch", "512"], ["--ubatch", "512", "--fa", "on"]), self.ROWS)  # no difference of ubatch at all

    def test_the_larger_steps_of_a_short_context_are_widths_too(self):
        """An arm that has them, or lacks those of its base, reads every prompt that is shorter than both in the base's one batch: the numbers would pass, and nothing would be measured."""
        steps, args = {"LLAMA_UBATCH_SHORT": "1024:65536,2048:8192"}, ["--ubatch", "512"]
        self.assertEqual([numerics.widths(entry) for entry in self.entries([], args, arm_env=steps)], [[512], [512, 1024, 2048]])
        for entries in (self.entries(args, args, arm_env=steps), self.entries(args, args, base_env=steps), self.entries(args, args, base_env={"LLAMA_UBATCH_SHORT": "2048:8192"}, arm_env=steps)):
            with self.assertRaisesRegex(numerics.NumericsError, "both at least as long as the longest prompt"):
                numerics.check_ubatch(entries, self.ROWS)
        numerics.check_ubatch(self.entries(args, args, arm_env=steps), [{"name": "long", "ids": list(range(3072))}])
        numerics.check_ubatch(self.entries(args, args, arm_env={**steps, "X": "1"}), self.ROWS)
        numerics.check_ubatch(self.entries(args, args, base_env=steps, arm_env=steps), self.ROWS)

    def test_the_tool_takes_each_step_for_its_whole_context(self):
        """The cells of a step are how far the card has room for it, and no part of what it computes: with the 2,048 of a small card the tool would read the long prompt in the base's batches."""
        self.assertEqual(numerics.tool_env({"X": "1", "LLAMA_UBATCH_SHORT": "1024:65536,2048:2048"}), {"X": "1", "LLAMA_UBATCH_SHORT": "1024:65536,2048:4608"})
        for env in ({}, {"X": "1"}, {"LLAMA_UBATCH_SHORT": None}):
            self.assertEqual(numerics.tool_env(env), env)


# ------------------------------------------------------------------ the server that makes the ids

class CpuServerArgvTest(unittest.TestCase):
    ARGV = ["/b/llama-server", "--model", "/m/a.gguf", "--host", "127.0.0.1", "--port", "%d", "--alias", "a", "--offline", "-np", "1", "--jinja",
            "-ngl", "all", "-c", "262144", "-ub", "512", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--n-cpu-moe", "20", "--spec-type", "draft-dflash2",
            "-md", "/d.gguf", "-ngld", "all", "--spec-draft-n-max", "3", "-ctkd", "q4_0", "-ctvd", "q4_0", "--device", "Vulkan0", "--no-mmap", "-cram", "6144"]

    def made(self, argv=None) -> list:
        port = free_port(PORT_BASE + 110)
        return numerics.cpu_server_argv([word % port if word == "%d" else word for word in (argv or self.ARGV)])

    def test_the_gpu_and_draft_flags_go_with_their_values_and_the_cpu_flags_come_last(self):
        found = self.made()
        for flag in ("-ngl", "--device", "--spec-type", "-md", "-ngld", "--spec-draft-n-max", "-ctkd", "-ctvd", "--n-cpu-moe", "-cram"):
            self.assertEqual(found[:-10].count(flag), 0, flag)
        self.assertEqual(found[-10:], ["--device", "none", "-ngl", "0", "--no-repack", "--no-warmup", "-c", "8192", "-cram", "0"])
        for word in ("draft-dflash2", "/d.gguf", "Vulkan0", "262144", "20", "6144"):  # the base's prompt cache is the planned one, and the ids need none
            self.assertNotIn(word, found)

    def test_every_other_word_is_kept_in_its_place(self):
        found = self.made()
        self.assertEqual(found[:found.index("--port")], ["/b/llama-server", "--model", "/m/a.gguf", "--host", "127.0.0.1"])
        tail = found[found.index("--port") + 2:-10]
        self.assertEqual(tail, ["--alias", "a", "--offline", "-np", "1", "--jinja", "-ub", "512", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--no-mmap"])

    def test_the_port_is_a_free_one_from_the_planned_one(self):
        planned_port = free_port(PORT_BASE + 112)
        found = numerics.cpu_server_argv(["/b/s", "--port", str(planned_port), "--model", "m"])
        self.assertEqual(found[1:3], ["--port", str(planned_port)])  # nothing holds it: the same port
        with socket.socket() as holder:
            holder.bind(("127.0.0.1", planned_port))
            held = numerics.cpu_server_argv(["/b/s", "--port", str(planned_port), "--model", "m"])
        self.assertNotEqual(held[2], str(planned_port))

    def test_spellings_and_equals_forms_are_dropped_as_well(self):
        found = numerics.cpu_server_argv(["/b/s", "--port", "%d" % free_port(PORT_BASE + 114), "--spec_type", "draft-mtp", "--spec-draft-n-max=3",
                                          "--n_cpu_moe", "9", "--ctx_size=4096", "--gpu-layers", "-1", "-t", "4"])
        self.assertEqual(found[3:-10], ["-t", "4"])


class MakeIdsBase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="numerics-ids-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name, value in fast.NUMERICS.items():
            patch = mock.patch.object(numerics, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(arms, "KILL_GRACE_S", 1.0)
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        for name in CPU_VALUES:
            os.environ.pop(name, None)
        self.out = os.path.join(self.dir, "ids.jsonl")
        self.port = free_port(PORT_BASE + 120)
        self.root = os.path.join(self.dir, "root")
        self.guard_notes: list = []
        self.memory()

    def memory(self, available_gib: float = 40.0, swap_gib: float = 0.0, swapped_in_pages: int = 0) -> None:
        """What the guard reads: /proc/meminfo of a machine with `available_gib` of MemAvailable and `swap_gib` of swap in use (of 8 GiB), and /proc/vmstat
        with `swapped_in_pages` pages swapped in since boot. Each file is written through a rename: a test may do it while the guard reads."""
        os.makedirs(os.path.join(self.root, "proc"), exist_ok=True)
        for name, text in (("meminfo", "MemTotal: 65536000 kB\nMemFree: %d kB\nMemAvailable: %d kB\nSwapTotal: %d kB\nSwapFree: %d kB\n"
                                       % (available_gib * (1 << 20), available_gib * (1 << 20), 8 << 20, (8 - swap_gib) * (1 << 20))),
                           ("vmstat", "pswpin %d\npswpout 0\n" % swapped_in_pages)):
            path = os.path.join(self.root, "proc", name)
            with open(path + ".new", "w", encoding="utf-8") as stream:
                stream.write(text)
            os.replace(path + ".new", path)

    def guard(self, **limits):
        """The `guard` argument of `make_ids` and `run_ref_tool`, made from the rules' `guard` numbers (the defaults: 3 GiB, 256 MiB/s over 15 s below 6 GiB)."""
        return numerics.memory_guard({**rules.DEFAULTS["guard"], **limits}, self.root, self.guard_notes.append)

    def guard_threads(self) -> list:
        return [thread for thread in threading.enumerate() if thread.name.startswith("overgear-guard-")]

    def server(self, *args: str) -> list:
        return [sys.executable, TIMING_ENGINE, "--port", str(self.port), *args]

    def logged(self, tag: str) -> list:
        return read_log_lines(self.out + ".log", tag)


class MakeIdsTest(MakeIdsBase):
    PROMPTS = [{"file": "a.txt", "text": "hello world"}, {"file": "b.txt", "text": "one two three four"}]

    def test_the_ids_are_what_the_servers_template_and_tokenizer_give_and_are_written_one_row_each(self):
        found = numerics.make_ids(self.server(), self.PROMPTS, self.out)
        self.assertEqual(found, [{"name": "a", "file": "a.txt", "ids": tokens("<user>hello world<end><assistant>")},
                                 {"name": "b", "file": "b.txt", "ids": tokens("<user>one two three four<end><assistant>")}])
        with open(self.out, encoding="utf-8") as stream:
            self.assertEqual([json.loads(line) for line in stream], found)
        self.assertEqual(len(found[0]["ids"]), 3)  # the BOS the tokenizer adds, and two words: the stand-in template is one tag around the text

    def test_the_server_is_asked_the_way_llama_server_is_asked(self):
        numerics.make_ids(self.server(), self.PROMPTS[:1], self.out)
        messages = [{"role": "user", "content": "hello world"}]
        self.assertEqual(self.logged("APPLY"), [{"messages": messages, "chat_template_kwargs": {"enable_thinking": False}}])
        self.assertEqual(self.logged("PROPS"), [{}])  # the template is read from the running server first, then the two markers of the reasoning are tokenized as special tokens
        self.assertEqual(self.logged("TOKENIZE"), [{"content": "<think>", "add_special": False, "parse_special": True}, {"content": "</think>", "add_special": False, "parse_special": True},
                                                   {"content": "<user>hello world<end><assistant>", "add_special": True, "parse_special": True}])
        self.assertEqual(self.logged("REQUEST"), [{"messages": messages, "max_tokens": 1, "temperature": 0, "stream": False, "cache_prompt": False,
                                                   "chat_template_kwargs": {"enable_thinking": False}}])

    NANO_TEMPLATE = os.path.join(HERE, "fixtures", "templates", "nemochonk.jinja")

    def record(self) -> dict:
        with open(os.path.join(self.dir, numerics.THINKING_FILE), encoding="utf-8") as stream:
            return json.load(stream)

    def test_what_the_template_says_about_thinking_is_recorded_beside_the_ids_before_them(self):
        """A template with an `enable_thinking` switch (the stand-in of the timing engine has one, as Qwen's) is asked to turn thinking off, and the record says so."""
        numerics.make_ids(self.server(), self.PROMPTS, self.out, header_template=None)
        found = self.record()
        self.assertEqual((found["mode"], found["switch"], found["off"], found["open"], found["close"]), ("off", "enable_thinking", {"enable_thinking": False}, "<think>", "</think>"))
        self.assertEqual((found["open_id"], found["close_id"]), (tokens("<think>")[1], tokens("</think>")[1]))  # the ids the server's tokenizer gives them
        self.assertEqual(found["thought_tokens_max"], 0)  # a model that can be asked not to think is not waited for
        self.assertEqual(numerics.read_thinking(self.dir), found)

    def test_a_template_with_no_switch_is_not_asked_for_one_and_the_record_says_that_the_model_thinks(self):
        """The finding of 2026-12-18 (05, 1; 07, 2): Mistral 5 Nano's template has no `enable_thinking`, only `reasoning_effort` with low, high and max, so asking for thinking
        off gave 24 reference continuations that all start with [THINK]. The requests carry nothing, and the record says that thinking cannot be turned off."""
        numerics.make_ids(self.server("--template-file", self.NANO_TEMPLATE), self.PROMPTS[:1], self.out)
        messages = [{"role": "user", "content": "hello world"}]
        self.assertEqual(self.logged("APPLY"), [{"messages": messages, "chat_template_kwargs": {}}])
        self.assertEqual(self.logged("REQUEST")[0]["chat_template_kwargs"], {})
        found = self.record()
        self.assertEqual((found["mode"], found["switch"], found["off"], found["efforts"], found["open"], found["close"]),
                         ("forced", None, None, ["low", "high", "max"], "[THINK]", "[/THINK]"))
        self.assertEqual((found["open_id"], found["close_id"], found["thought_tokens_max"]), (tokens("[THINK]")[1], tokens("[/THINK]")[1], numerics.THOUGHT_TOKENS_MAX))
        with open(self.NANO_TEMPLATE, encoding="utf-8") as stream:
            self.assertEqual(found["template_sha256"], hashlib.sha256(stream.read().encode("utf-8")).hexdigest())

    def test_a_template_that_says_nothing_about_thinking_has_no_markers_and_no_switch(self):
        plain = os.path.join(self.dir, "plain.jinja")
        with open(plain, "w", encoding="utf-8") as stream:
            stream.write("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant:")
        numerics.make_ids(self.server("--template-file", plain), self.PROMPTS[:1], self.out)
        found = self.record()
        self.assertEqual((found["mode"], found["off"], found["open"], found["open_id"], found["thought_tokens_max"]), ("none", None, None, None, 0))
        self.assertEqual(self.logged("APPLY")[0]["chat_template_kwargs"], {})

    def test_the_efforts_are_llama_cpps_own_list_when_the_server_gives_it(self):
        numerics.make_ids(self.server("--template-file", self.NANO_TEMPLATE, "--caps", json.dumps({"reasoning_effort_levels": ["low", "high"], "supports_reasoning_effort": True})),
                          self.PROMPTS[:1], self.out)
        self.assertEqual(self.record()["efforts"], ["low", "high"])

    def test_the_record_says_which_template_it_read_the_header_the_servers_or_both(self):
        with open(self.NANO_TEMPLATE, encoding="utf-8") as stream:
            nano = stream.read()
        for header, source in ((nano, "the GGUF header and the server's /props (the same template)"), (None, "the server's /props: the GGUF header has no chat template"),
                               ("{{ another }}", "the server's /props: it is not the GGUF header's template")):
            with self.subTest(source):
                numerics.make_ids(self.server("--template-file", self.NANO_TEMPLATE), self.PROMPTS[:1], self.out, header_template=header)
                self.assertTrue(self.record()["source"].startswith(source), self.record()["source"])
                os.unlink(self.out)

    def test_a_server_that_answers_no_template_is_an_error_and_writes_nothing(self):
        with self.assertRaisesRegex(numerics.NumericsError, "ids.jsonl: /props answered no chat_template"):
            numerics.make_ids(self.server("--no-props-template"), self.PROMPTS, self.out)
        self.assertEqual([name for name in os.listdir(self.dir) if name != "ids.jsonl.log"], ["root"])

    def test_a_model_that_thinks_whatever_the_request_says_needs_markers_that_are_one_token_each(self):
        with mock.patch.object(numerics, "_marker_id", lambda port, marker, file: None):
            with self.assertRaisesRegex(numerics.NumericsError, r"does not read them as one token each, so nothing says where the thought ends"):
                numerics.make_ids(self.server("--template-file", self.NANO_TEMPLATE), self.PROMPTS[:1], self.out)
        self.assertFalse(os.path.exists(self.out))

    def test_ids_made_before_the_record_existed_are_refused_naming_what_to_delete(self):
        with open(self.out, "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"name": "a", "file": "a.txt", "ids": [1, 2]}) + "\n")
        with self.assertRaisesRegex(numerics.NumericsError, r"THINKING\.json is missing: .*ids\.jsonl was made before the numerics recorded what the chat template says about thinking, "
                                                           r".*; delete ids\.jsonl, ref-gen\.tsv and ref\.tsv"):
            numerics.read_thinking(self.dir)

    def test_ids_that_disagree_with_the_servers_own_count_are_refused_and_nothing_is_written(self):
        with self.assertRaises(numerics.NumericsError) as caught:
            numerics.make_ids(self.server("--prompt-offset", "1"), self.PROMPTS, self.out)
        self.assertEqual(str(caught.exception), "a.txt: 3 ids from /tokenize, the server reads 4 tokens for the same chat request: the ids would not be "
                                                "what the model sees")
        self.assertFalse(os.path.exists(self.out))
        self.assertFalse(os.path.exists(self.out + ".part"))
        self.assertFalse(listening(self.port))  # and the server was stopped

    def test_a_server_that_reads_one_token_less_is_refused_too(self):
        with self.assertRaisesRegex(numerics.NumericsError, "3 ids from /tokenize, the server reads 2 tokens"):
            numerics.make_ids(self.server("--prompt-offset", "-1"), self.PROMPTS, self.out)

    def test_the_count_is_read_from_usage_when_the_answer_has_no_timings_prompt_n(self):
        numerics.make_ids(self.server("--usage-only"), self.PROMPTS, self.out)
        os.unlink(self.out)
        with self.assertRaisesRegex(numerics.NumericsError, "the server reads 4 tokens"):
            numerics.make_ids(self.server("--usage-only", "--prompt-offset", "1"), self.PROMPTS, self.out)

    def test_it_is_skipped_when_the_file_exists_and_the_rows_are_the_files(self):
        numerics.make_ids(self.server(), self.PROMPTS, self.out)
        before = os.stat(self.out).st_mtime_ns
        found = numerics.make_ids([os.path.join(self.dir, "no-such-server"), "--port", "1"], [], self.out)  # nothing is started
        self.assertEqual([row["name"] for row in found], ["a", "b"])
        self.assertEqual(os.stat(self.out).st_mtime_ns, before)

    def test_the_server_is_stopped_by_its_group_when_the_ids_are_made(self):
        numerics.make_ids(self.server(), self.PROMPTS, self.out)
        self.assertFalse(listening(self.port))

    def test_the_server_gets_the_environment_given_and_a_value_of_none_removes_a_variable(self):
        os.environ["KEPT_FOR_TEST"] = "1"
        numerics.make_ids(self.server(), self.PROMPTS[:1], self.out, numerics.CPU_ONLY_ENV)
        self.assertEqual(self.logged("CPUENV"), [CPU_VALUES])
        os.unlink(self.out)
        numerics.make_ids(self.server(), self.PROMPTS[:1], self.out)
        self.assertEqual(self.logged("CPUENV"), [{name: None for name in CPU_VALUES}])
        os.unlink(self.out)
        os.environ["GGML_VK_VISIBLE_DEVICES"] = "0"
        numerics.make_ids(self.server(), self.PROMPTS[:1], self.out, {"GGML_VK_VISIBLE_DEVICES": None})
        self.assertIsNone(self.logged("CPUENV")[0]["GGML_VK_VISIBLE_DEVICES"])

    def test_a_server_that_exits_before_it_is_ready_is_an_error_naming_its_log(self):
        argv = [sys.executable, "-c", "import sys; print('no model'); sys.exit(3)", "--port", str(self.port)]
        with self.assertRaisesRegex(numerics.NumericsError, r"exited with code 3 before it was ready: .*ids\.jsonl\.log \(no model\)"):
            numerics.make_ids(argv, self.PROMPTS, self.out)

    def test_a_server_that_is_never_ready_is_stopped_by_its_group_and_an_error(self):
        pids = os.path.join(self.dir, "pgid")
        code = "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpgrp())); time.sleep(%d)" % fast.LIVES_S

        def asked_when_started(*args):  # the first question waits until the program has said its group, however long the machine takes to start it
            self.assertTrue(fast.until(lambda: os.path.exists(pids) and os.path.getsize(pids)))
            raise ConnectionRefusedError()

        with mock.patch.object(numerics, "READY_TIMEOUT_S", 0.4), mock.patch.object(numerics, "_call", asked_when_started):
            with self.assertRaisesRegex(numerics.NumericsError, "was not ready after 0.4 s"):
                numerics.make_ids([sys.executable, "-c", code, pids, "--port", str(self.port)], self.PROMPTS, self.out)
        with open(pids, encoding="utf-8") as stream:
            self.assertEqual(group_members(int(stream.read())), [])

    def test_a_command_without_a_port_and_a_program_that_cannot_start_are_errors(self):
        with self.assertRaisesRegex(numerics.NumericsError, "no --port"):
            numerics.make_ids([sys.executable, "-c", "pass"], self.PROMPTS, self.out)
        with self.assertRaisesRegex(numerics.NumericsError, "cannot start .*no-such-server"):
            numerics.make_ids([os.path.join(self.dir, "no-such-server"), "--port", str(self.port)], self.PROMPTS, self.out)

    def test_a_guard_that_does_not_trip_changes_nothing_and_its_thread_ends(self):
        found = numerics.make_ids(self.server(), self.PROMPTS, self.out, guard=self.guard())
        self.assertEqual([row["name"] for row in found], ["a", "b"])
        self.assertEqual(self.guard_threads(), [])

    def test_a_guard_that_trips_stops_the_server_by_its_group_and_nothing_is_written(self):
        self.memory(available_gib=1.0)  # below the guard's 3 GiB at its first sample
        with self.assertRaises(numerics.NumericsError) as caught:
            numerics.make_ids(self.server(), self.PROMPTS, self.out, guard=self.guard())
        self.assertEqual(str(caught.exception), "ids.jsonl: stopped by the memory guard: MemAvailable 1.00 GiB is below 3.00 GiB")  # not "exited with code -15"
        self.assertFalse(os.path.exists(self.out))
        self.assertFalse(listening(self.port))
        self.assertEqual(self.guard_threads(), [])
        self.assertEqual(len(self.guard_notes), 1)
        self.assertRegex(self.guard_notes[0], r"^guard: MemAvailable 1\.00 GiB is below 3\.00 GiB: stopping process group \d+$")  # the trip is said where the job's log is
        self.memory()
        self.assertEqual(len(numerics.make_ids(self.server(), self.PROMPTS, self.out, guard=self.guard())), 2)  # and the step is made when run again

    def test_a_server_that_answers_an_error_is_an_error_naming_the_prompt(self):
        argv = self.server("--probe-http-error")
        with self.assertRaisesRegex(numerics.NumericsError, "a.txt: /v1/chat/completions answered 500: .*the probe is refused"):
            numerics.make_ids(argv, self.PROMPTS, self.out)


# ------------------------------------------------------------------ one run of ref_tool

class RunRefToolTest(MakeIdsBase):
    def setUp(self):
        super().setUp()
        self.tool = os.path.join(self.dir, "ref_tool")
        with open(self.tool, "w", encoding="utf-8") as stream:
            stream.write("#!/bin/sh\nexec '%s' '%s' \"$@\"\n" % (sys.executable, FAKE_REF_TOOL))
        os.chmod(self.tool, 0o755)
        self.calls = os.path.join(self.dir, "calls.jsonl")
        os.environ["FAKE_REF_CALLS"] = self.calls
        self.input = os.path.join(self.dir, "in.tsv")
        with open(self.input, "w", encoding="utf-8") as stream:
            stream.write("quick\t4\t1,2,3\t\t0\n")
        self.result = os.path.join(self.dir, "out.tsv")

    def run_tool(self, env=None, mode="gen", **kwargs):
        numerics.run_ref_tool(self.tool, ["--model", "m.gguf", "--dev", "cpu", "--mode", mode, "--in", self.input], env or {}, self.result, **kwargs)

    def calls_made(self) -> list:
        return [json.loads(line) for line in slurp(self.calls).splitlines()] if os.path.exists(self.calls) else []

    def test_the_output_appears_whole_and_the_tool_wrote_its_log_beside_it(self):
        self.run_tool()
        with open(self.result, encoding="utf-8") as stream:
            self.assertRegex(stream.read(), r"^quick\t\d+(,\d+){3}\n$")
        self.assertFalse(os.path.exists(self.result + ".part"))
        with open(self.result + ".log", encoding="utf-8") as stream:
            self.assertIn("model loaded", stream.read())  # the tool's stderr is in the log
        args = self.calls_made()[0]["args"]
        self.assertEqual(args[-2:], ["--out", self.result + ".part"])  # the tool writes a file that is not the result until it has finished
        self.assertEqual(args[:2], ["--model", "m.gguf"])

    def test_it_is_skipped_when_the_output_exists(self):
        self.run_tool()
        self.run_tool()
        self.assertEqual(len(self.calls_made()), 1)

    def test_the_environment_is_set_over_ours_and_none_removes_a_variable(self):
        os.environ["FAKE_SHIFT"] = "9"
        self.run_tool({"GGML_VK_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1", "FAKE_SHIFT": None})
        self.assertEqual(self.calls_made()[0]["env"], {"GGML_VK_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": None,
                                                       "FAKE_SHIFT": None})

    def test_a_tool_that_fails_is_an_error_naming_the_log_and_its_meaning_and_leaves_no_output(self):
        os.environ["FAKE_FAIL"] = "gen"
        with self.assertRaises(numerics.NumericsError) as caught:
            self.run_tool()
        self.assertRegex(str(caught.exception), r"ref_tool exited with code 6 \(a decode failed\): .*out\.tsv\.log \(.*decode failed\)")
        self.assertFalse(os.path.exists(self.result))
        self.assertFalse(os.path.exists(self.result + ".part"))
        os.environ.pop("FAKE_FAIL")
        self.run_tool()  # and the next run makes it
        self.assertTrue(os.path.exists(self.result))

    def test_a_tool_that_cannot_start_is_an_error(self):
        with self.assertRaisesRegex(numerics.NumericsError, "cannot start .*no-such-tool"):
            numerics.run_ref_tool(os.path.join(self.dir, "no-such-tool"), [], {}, self.result)

    def hang(self) -> str:
        os.environ["FAKE_HANG"] = "gen"
        os.environ["FAKE_PIDS"] = os.path.join(self.dir, "pids.json")
        return os.environ["FAKE_PIDS"]

    def wait_for(self, path: str) -> dict:
        self.assertTrue(fast.until(lambda: os.path.exists(path) and os.path.getsize(path)), "the tool did not start")
        time.sleep(0.05)
        return read_json(path)

    def gone(self, pids: dict) -> bool:
        return bool(fast.until(lambda: not group_members(pids["pgid"])))

    def test_sigterm_stops_the_tools_whole_group_and_leaves_no_output(self):
        pids_file = self.hang()
        threading.Thread(target=lambda: (self.wait_for(pids_file), os.kill(os.getpid(), signal.SIGTERM)), daemon=True).start()
        with jobs.sigterm_unwinds():
            with self.assertRaises(SystemExit) as caught:
                self.run_tool()
        self.assertEqual(caught.exception.code, jobs.TERM_CODE)
        pids = read_json(pids_file)
        self.assertNotEqual(pids["pgid"], os.getpgrp())  # a group of its own
        self.assertTrue(self.gone(pids), "the tool or its child is still running")
        self.assertFalse(os.path.exists(self.result + ".part"))
        self.assertFalse(os.path.exists(self.result))

    def test_a_guard_that_trips_stops_the_tools_group_and_raises_with_its_reason_and_no_output(self):
        pids_file = self.hang()
        threading.Thread(target=lambda: (self.wait_for(pids_file), self.memory(available_gib=1.0)), daemon=True).start()
        with self.assertRaises(numerics.NumericsError) as caught:
            self.run_tool(guard=self.guard())
        self.assertEqual(str(caught.exception), "out.tsv: stopped by the memory guard: MemAvailable 1.00 GiB is below 3.00 GiB")
        self.assertTrue(self.gone(read_json(pids_file)), "the tool or its child is still running")
        self.assertFalse(os.path.exists(self.result))
        self.assertFalse(os.path.exists(self.result + ".part"))
        self.assertEqual(self.guard_threads(), [])

    def test_the_guard_says_a_swap_in_too(self):
        pids_file = self.hang()
        stop = threading.Event()

        def swap_in():  # once the tool runs, the machine has 4 GiB available and swaps pages back in at 512 MiB/s (256 pages of 4 KiB to the MiB)
            self.wait_for(pids_file)
            started = time.monotonic()
            while not stop.is_set():
                self.memory(available_gib=4.0, swapped_in_pages=int((time.monotonic() - started) * 512 * 256))
                stop.wait(0.005)

        thread = threading.Thread(target=swap_in, daemon=True)
        thread.start()
        self.addCleanup(lambda: (stop.set(), thread.join(5)))
        with self.assertRaisesRegex(numerics.NumericsError, r"^out\.tsv: stopped by the memory guard: swapped in \d+ MiB/s over the last 0\.2 s with "
                                                          r"MemAvailable 4\.00 GiB \(limits 256 MiB/s and 6 GiB\)$"):
            self.run_tool(guard=self.guard(swap_in_window_s=0.2))

    def test_a_tool_run_again_after_a_trip_makes_its_file_and_a_guard_that_holds_changes_nothing(self):
        os.environ["FAKE_HANG"] = "gen"
        os.environ["FAKE_PIDS"] = os.path.join(self.dir, "pids.json")
        threading.Thread(target=lambda: (self.wait_for(os.environ["FAKE_PIDS"]), self.memory(available_gib=1.0)), daemon=True).start()
        with self.assertRaisesRegex(numerics.NumericsError, "stopped by the memory guard"):
            self.run_tool(guard=self.guard())
        del os.environ["FAKE_HANG"]
        self.memory()
        self.run_tool(guard=self.guard())
        self.assertTrue(os.path.exists(self.result))
        self.assertEqual(self.guard_threads(), [])

    def test_an_error_on_the_way_stops_the_group_too(self):
        # The test sends itself SIGINT and needs Python's KeyboardInterrupt. Python installs its handler only when SIGINT is not ignored at start-up, and a job that a
        # non-interactive shell starts with `&` has it ignored: without this the signal is dropped and the test waits 600 s for a tool that sleeps.
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        pids_file = self.hang()
        threading.Thread(target=lambda: (self.wait_for(pids_file), os.kill(os.getpid(), signal.SIGINT)), daemon=True).start()
        with self.assertRaises(KeyboardInterrupt):
            self.run_tool()
        self.assertTrue(self.gone(read_json(pids_file)))


# ------------------------------------------------------------------ the plan and the run

class NumericsBase(PhasesBase):
    """The fake machine, the timing engine as llama-server, the fake ref_tool, a campaign whose earlier phases are closed and a submit that starts
    nothing."""

    def setUp(self):
        super().setUp()
        for name, value in fast.NUMERICS.items():
            self.patch(numerics, name, value)
        self.patch(numerics, "PROMPTS", FEW_PROMPTS)
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        for name in list(os.environ):
            if name.startswith("FAKE_") or name in CPU_VALUES or name == "LD_LIBRARY_PATH":
                del os.environ[name]
        self.calls = os.path.join(self.work, "ref-calls.jsonl")
        os.environ["FAKE_REF_CALLS"] = self.calls
        self.tool = self.script("ref_tool", FAKE_REF_TOOL)
        self.library = os.path.join(self.work, "pinned-build", "libllama.so")  # a directory of its own, as the real one is: every file in it is part of the engine's identity
        self.backend = os.path.join(self.work, "pinned-build", "libggml-vulkan.so")
        self.source = os.path.join(self.work, "ref_tool.cpp")
        os.makedirs(os.path.dirname(self.library))
        for path in (self.library, self.backend, self.source):
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("x")
            os.utime(path, (time.time() - 100, time.time() - 100))
        self.patch(numerics, "REF_TOOL", {engine: self.tool for engine in trees.LLAMA_ENGINES})
        self.patch(numerics, "LIBLLAMA", {engine: self.library for engine in trees.LLAMA_ENGINES})
        self.patch(numerics, "REF_SOURCE", self.source)
        self.cfg = self.timing_config()
        self.cfg["port"] = unused_port()
        self.submitted: list = []

        def fake_submit(campaign_, argv):
            self.submitted.append(list(argv))
            campaign_.add_job("j%d" % len(self.submitted))
            return "j%d" % len(self.submitted)

        self.patch(jobs, "submit", fake_submit)
        self.patch(jobs, "announce", lambda campaign_, job_id: print("announced %s" % job_id))
        self.open_phase("numerics")

    def patch(self, target, name, value):
        patch = mock.patch.object(target, name, value)
        patch.start()
        self.addCleanup(patch.stop)

    # the arms of the usual run: the base, an arm that is the base's numbers again and one that is far from them
    def arm_file(self, name: str, shift: float, kv: str | None = None, **fields) -> str:
        return self.spec_file(name, env={"FAKE_SHIFT": str(shift)}, options=self.arm_options(), **({"config_patch": kv_patch(kv)} if kv else {}), **fields)

    @staticmethod
    def arm_options(**more) -> dict:
        """The start options of an arm: the campaign's context and the experts of 3 layers on the CPU (`--n-cpu-moe 3`: ref_tool takes it as `--cpu-moe`). An arm file says them in
        `options`: a flag that a start option sets is refused in `extra_argv` (`arms.OPTION_FLAGS`)."""
        return {"max_context": CONTEXT, "cpu_moe_layers": 3, **more}

    def files(self) -> tuple:
        return self.arm_file("base", 0.1), [self.arm_file("kvq8", 0.1, "q8_0"), self.arm_file("kvf16", 0.5)]

    def plan(self, base=None, arm_files=None, rules_=None, **kwargs) -> dict:
        if base is None or arm_files is None:
            usual_base, usual_arms = self.files()
            base, arm_files = usual_base if base is None else base, usual_arms if arm_files is None else arm_files
        return numerics.plan(self.c, kwargs.pop("config", self.cfg), base, arm_files, FAST_RULES if rules_ is None else rules_, root=self.root, **kwargs)

    def run_job(self, **kwargs) -> dict:
        return numerics.run(self.c, kwargs.pop("config", self.cfg), root=self.root, note=self.notes.append, **kwargs)

    def directory(self, *names: str, name: str = "numerics") -> str:
        return os.path.join(self.c.dir, name, *names)

    def wait_for_file(self, path: str) -> None:
        self.assertTrue(fast.until(lambda: os.path.exists(path) and os.path.getsize(path)), "%s was not written" % path)
        time.sleep(0.05)

    def guard_threads(self) -> list:
        return [thread for thread in threading.enumerate() if thread.name.startswith("overgear-guard-")]

    def build_again(self, what: str = "the next pin") -> None:
        """The pinned build and its `ref_tool` as `bump adopt`, or a person, leaves them after another pin or patch: other bytes, and a tool that is newer than the libraries (`check_tool`)."""
        with open(self.backend, "w", encoding="utf-8") as stream:
            stream.write(what)
        with open(self.tool, "a", encoding="utf-8") as stream:
            stream.write("# linked to %s\n" % what)
        os.utime(self.backend, (time.time() - 50, time.time() - 50))

    def engine_now(self) -> dict:
        """The files of the pinned build and its `ref_tool` that `build_again` changes, as they are now: `put_back` writes them again."""
        return {path: slurp(path) for path in (self.backend, self.tool)}

    def put_back(self, engine: dict) -> None:
        for path, content in engine.items():  # the tool last: it is newer than the libraries (`check_tool`)
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(content)

    def fake_calls(self) -> list:
        if not os.path.exists(self.calls):
            return []
        with open(self.calls, encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]

    @staticmethod
    def option(call: dict, name: str) -> str | None:
        args = call["args"]
        return args[args.index(name) + 1] if name in args else None

    def kinds(self) -> list:
        """(--dev, --mode) of every call of the fake ref_tool, in order."""
        return [(self.option(call, "--dev"), self.option(call, "--mode")) for call in self.fake_calls()]

    def refused(self, pattern: str, exception=numerics.ERRORS, **kwargs) -> None:
        with self.assertRaisesRegex(exception, pattern):
            self.plan(**kwargs)
        self.assertFalse(os.path.exists(self.directory(name=kwargs.get("name", "numerics"))))
        self.assertEqual((self.submitted, self.stato()["jobs"], self.stato()["phases"]["numerics"]["status"]), ([], [], "pending"))


class PlanTest(NumericsBase):
    def test_the_plan_is_written_with_what_each_arm_hands_to_ref_tool_and_the_job_is_submitted(self):
        result = self.plan()
        self.assertEqual((result["job"], result["base"], result["arms"]), ("j1", "base", ["kvq8", "kvf16"]))
        self.assertEqual(self.submitted, [["numerics-run", "t1"]])
        self.assertEqual((self.stato()["phases"]["numerics"]["status"], self.stato()["jobs"]), ("running", ["j1"]))
        doc = read_json(self.directory("PLAN.json"))
        self.assertEqual(sorted(doc), ["arms", "base", "files", "model", "prompts"])
        self.assertEqual((doc["base"]["name"], doc["base"]["engine"], doc["base"]["args"]), ("base", "llama-vulkan", ["--cpu-moe", "3", "--repack", "on"]))
        self.assertEqual(doc["base"]["env"]["FAKE_SHIFT"], "0.1")
        self.assertEqual([entry["name"] for entry in doc["arms"]], ["kvq8", "kvf16"])
        self.assertEqual(doc["arms"][0]["args"], ["--ctk", "q8_0", "--ctv", "q8_0", "--fa", "on", "--cpu-moe", "3", "--repack", "on"])
        self.assertEqual(doc["arms"][1]["args"], ["--cpu-moe", "3", "--repack", "on"])
        self.assertEqual(doc["arms"][1]["env"]["FAKE_SHIFT"], "0.5")
        for entry in [doc["base"]] + doc["arms"]:
            self.assertEqual(sorted(entry), ["args", "argv", "engine", "env", "name", "tool", "variant"])
            self.assertIsNone(entry["variant"])
            self.assertEqual(entry["argv"][entry["argv"].index("--model") + 1], doc["model"])
        self.assertEqual(os.path.realpath(doc["model"]), os.path.realpath(self.model))
        self.assertEqual(doc["files"], self.c.state["invariants"]["files"])

    def test_the_prompts_are_recorded_with_their_hashes(self):
        self.plan()
        found = read_json(self.directory("PLAN.json"))["prompts"]
        self.assertEqual([entry["file"] for entry in found], list(FEW_PROMPTS))
        sums = {line.split()[1]: line.split()[0] for line in slurp(os.path.join(workloads.PROMPT_DIR, "SHA256SUMS")).splitlines()}
        self.assertEqual({entry["file"]: entry["sha256"] for entry in found}, {file: sums[file] for file in FEW_PROMPTS})

    def test_the_rules_are_the_defaults_with_the_overrides_and_are_not_frozen_yet(self):
        self.plan(rules_={"kl": {"bootstrap": 40, "continuation_tokens": 8}})
        written = read_json(self.directory("RULES.json"))
        self.assertEqual((written["kl"]["bootstrap"], written["kl"]["continuation_tokens"], written["kl"]["topk"]), (40, 8, 20))
        self.assertFalse(os.path.exists(self.directory("RULES.lock")))

    def test_a_rule_that_is_refused_leaves_the_phase_pending(self):
        self.refused("bootstrap", exception=rules.RulesError, rules_={"kl": {"bootstrap": 0}})

    def test_a_llama_plan_refuses_a_strata_q4_arm_whether_it_is_the_base_or_an_arm(self):
        self.refused(r"^arm 'a' runs llama-vulkan, the base runs strata-q4: a plan measures one engine, so every arm must have the base's engine$", exception=phases.PhaseError,
                     base=self.spec_file("base", engine="strata-q4"), arm_files=[self.arm_file("a", 0.1)])
        self.refused(r"^arm 'a' runs strata-q4, the base runs llama-vulkan: ref_tool is built for one backend, so every arm must have the base's engine$",
                     exception=phases.PhaseError, base=self.arm_file("base", 0.1), arm_files=[self.spec_file("a", engine="strata-q4")])

    def test_the_engine_that_has_a_check_of_its_own_is_sent_to_it(self):
        """strata-nemochonk's phase 9 is `ncnumerics`: a refusal that said "not built" sent a driver to skip the phase, after which adopt refuses the engine for good."""
        self.refused(r"^numerics of strata-nemochonk are `scripts/overgear ncnumerics <slug> --arm <arm.json>` .*leaves `adopt` refusing the engine$", exception=phases.PhaseError,
                     base=self.spec_file("base", engine="strata-nemochonk"), arm_files=[self.spec_file("a", engine="strata-nemochonk")])

    def test_inkling_is_refused_with_its_reason(self):
        for engine in ("strata-inkling", "strata"):
            with self.subTest(engine=engine, role="base"):
                self.refused(r"^numerics for %s is not built: the engine has no STRATA_FOLLOW$" % engine, exception=phases.PhaseError,
                             base=self.spec_file("base", engine=engine), arm_files=[self.arm_file("a", 0.1)])
            with self.subTest(engine=engine, role="arm"):
                self.refused(r"^numerics for %s is not built: the engine has no STRATA_FOLLOW$" % engine, exception=phases.PhaseError,
                             base=self.arm_file("base", 0.1), arm_files=[self.spec_file("a", engine=engine)])

    def test_an_engine_that_is_not_a_language_engine_is_refused_by_name(self):
        self.refused("comfyui", base=self.arm_file("base", 0.1), arm_files=[self.spec_file("a", engine="comfyui")])

    def test_an_arm_that_breaks_what_the_campaign_promised_is_refused_as_a_phase_refusal_before_anything_is_written(self):
        """`phases.check_arms` takes the campaign, so the arm's planned launch is held to the campaign's context with the other checks of the plan, as `confirm` does."""
        self.refused(r"^context: .* is %d, the campaign's context is %d$" % (CONTEXT * 2, CONTEXT), exception=phases.PhaseError, base=self.arm_file("base", 0.1),
                     arm_files=[self.spec_file("wide", options={"max_context": CONTEXT * 2, "cpu_moe_layers": 3})])

    def test_an_arm_of_another_llama_cpp_backend_than_the_bases_is_refused(self):
        self.refused("arm 'hip' runs llama-hip, the base runs llama-vulkan", exception=phases.PhaseError, base=self.arm_file("base", 0.1),
                     arm_files=[self.spec_file("hip", engine="llama-hip")])

    def test_numerics_refuses_a_stale_ref_tool_with_the_command_that_builds_it(self):
        later = time.time() + 100
        os.utime(self.library, (later, later))
        self.refused(r"ref_tool is older than .*libllama\.so: rebuild it: scripts/build-ref-tool\.sh llama vulkan", exception=numerics.NumericsError)
        os.utime(self.library, (time.time() - 100, time.time() - 100))
        os.utime(self.source, (later, later))
        self.refused(r"is older than .*ref_tool\.cpp: rebuild it: scripts/build-ref-tool\.sh llama vulkan", exception=numerics.NumericsError)
        os.unlink(self.tool)
        self.refused(r"ref_tool is missing: rebuild it: scripts/build-ref-tool\.sh llama vulkan", exception=numerics.NumericsError)

    def elf(self, name: str, *tags: int) -> str:
        """A minimal ELF64 little-endian file at `work/name` whose only program header is a PT_DYNAMIC with entries of the given tags (and DT_NULL), executable and
        newer than the library and the source: what `check_tool` reads of a real binary."""
        entries = b"".join(struct.pack("<qQ", tag, 1) for tag in (*tags, 0))
        header = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8) + struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0, 64, 0, 0, 64, 56, 1, 64, 0, 0)
        phdr = struct.pack("<IIQQQQQQ", 2, 6, 64 + 56, 0, 0, len(entries), len(entries), 8)
        path = os.path.join(self.work, name)
        with open(path, "wb") as stream:
            stream.write(header + phdr + entries)
        os.chmod(path, 0o755)
        return path

    def test_a_ref_tool_with_an_rpath_is_refused_because_the_variants_libraries_would_not_load(self):
        """A DT_RPATH is looked at before `LD_LIBRARY_PATH`: every arm would load the pinned libraries and a variant would pass its numerics against itself. A
        DT_RUNPATH (what the build script links with), a binary with neither, and a file that is not an ELF (the script of the other tests) are accepted."""
        for tags, refused in (((1, 29, 12), False), ((1, 12), False), ((1, 15, 12), True), ((15, 29), True)):
            with self.subTest(tags=tags):
                tool = self.elf("elf-ref-tool", *tags)
                self.patch(numerics, "REF_TOOL", {"llama-vulkan": tool, "llama-hip": tool})
                if refused:
                    with self.assertRaisesRegex(numerics.NumericsError, r"elf-ref-tool has a DT_RPATH.*LD_LIBRARY_PATH.*rebuild it: rm .*elf-ref-tool && "
                                                                        r"scripts/build-ref-tool\.sh llama vulkan"):
                        numerics.check_tool("llama-vulkan")
                else:
                    self.assertEqual(numerics.check_tool("llama-vulkan"), tool)
        self.patch(numerics, "REF_TOOL", {"llama-vulkan": self.tool, "llama-hip": self.tool})
        self.assertEqual(numerics.check_tool("llama-vulkan"), self.tool)  # a script has no dynamic section

    def test_a_ref_tool_whose_dynamic_section_cannot_be_read_is_refused(self):
        tool = self.elf("cut-ref-tool", 29)
        with open(tool, "r+b") as stream:
            stream.truncate(64 + 56 + 8)  # the entries are cut in the middle
        self.patch(numerics, "REF_TOOL", {"llama-vulkan": tool, "llama-hip": tool})
        with self.assertRaisesRegex(numerics.NumericsError, r"cut-ref-tool: its dynamic section cannot be read.*rebuild it"):
            numerics.check_tool("llama-vulkan")

    def test_the_numerics_of_a_plan_refuse_a_ref_tool_with_an_rpath_before_anything_is_made(self):
        tool = self.elf("rpath-ref-tool", 15)
        self.patch(numerics, "REF_TOOL", {"llama-vulkan": tool, "llama-hip": tool})
        self.refused(r"rpath-ref-tool has a DT_RPATH", exception=numerics.NumericsError)

    def test_the_ref_tool_of_a_llama_next_engine_names_the_build_and_the_tool_of_its_own_family(self):
        no_tool, no_library = os.path.join(self.work, "no-tool"), os.path.join(self.work, "no-library")
        self.patch(numerics, "REF_TOOL", {"llama-next-vulkan": no_tool, "llama-next-hip": self.tool})
        self.patch(numerics, "LIBLLAMA", {"llama-next-vulkan": self.library, "llama-next-hip": no_library})
        self.assertRaisesRegex(numerics.NumericsError, r"no-tool is missing: rebuild it: scripts/build-ref-tool\.sh llama-next vulkan$", numerics.check_tool, "llama-next-vulkan")
        self.assertRaisesRegex(numerics.NumericsError, r"no-library is missing: scripts/build-llama-next\.sh --backend hip builds llama\.cpp, then rebuild it: "
                                                       r"scripts/build-ref-tool\.sh llama-next hip$", numerics.check_tool, "llama-next-hip")
        self.patch(numerics, "LIBLLAMA", {"llama-vulkan": no_library})
        self.patch(numerics, "REF_TOOL", {"llama-vulkan": self.tool})
        self.assertRaisesRegex(numerics.NumericsError, r"no-library is missing: scripts/build-llama\.sh --backend vulkan builds llama\.cpp, then rebuild it: "
                                                       r"scripts/build-ref-tool\.sh llama vulkan$", numerics.check_tool, "llama-vulkan")

    def test_the_ref_tool_of_hip_names_its_own_flavour(self):
        self.patch(numerics, "REF_TOOL", {"llama-vulkan": self.tool, "llama-hip": os.path.join(self.work, "no-hip-tool")})
        self.assertRaisesRegex(numerics.NumericsError, "rebuild it: scripts/build-ref-tool.sh llama hip", numerics.check_tool, "llama-hip")

    def test_an_arm_that_differs_in_what_ref_tool_cannot_measure_is_refused_before_anything_is_made(self):
        self.refused("^kvt: -t is not measurable by teacher forcing", base=self.arm_file("base", 0.1),
                     arm_files=[self.spec_file("kvt", options=self.arm_options(threads=8), env={"FAKE_SHIFT": "0.1"})])
        self.refused("^batch: -b is not measurable", base=self.arm_file("base", 0.1),
                     arm_files=[self.spec_file("batch", "-b", "512", options=self.arm_options(), env={"FAKE_SHIFT": "0.1"})])

    def test_names_must_be_distinct_because_the_files_are_named_after_them(self):
        self.refused("arm name 'kvq8' is used twice", exception=phases.PhaseError, base=self.arm_file("base", 0.1),
                     arm_files=[self.arm_file("kvq8", 0.1), self.arm_file("kvq8", 0.2)])
        self.refused("arm name 'base' is used twice", exception=phases.PhaseError, base=self.arm_file("base", 0.1), arm_files=[self.arm_file("base", 0.2)])

    def test_a_name_that_is_not_one_file_name_and_what_run_arm_would_refuse_are_refused(self):
        self.refused("arm name '../evil' is not one directory name", base=self.arm_file("base", 0.1), arm_files=[self.spec_file("../evil")])
        self.refused("DRI_PRIME", base=self.arm_file("base", 0.1), arm_files=[self.spec_file("dri", env={"DRI_PRIME": "1"})])

    def test_an_arm_that_the_first_hold_would_refuse_is_refused(self):
        self.refused("no usable registered model 'nonexistent'", base=self.arm_file("base", 0.1),
                     arm_files=[self.spec_file("a", model_id="nonexistent")])
        self.refused("options: unknown llama-vulkan option 'nope'", base=self.arm_file("base", 0.1),
                     arm_files=[self.spec_file("a", options={"max_context": CONTEXT, "nope": 1})])

    def test_an_arm_that_breaks_the_campaigns_context_is_refused(self):
        self.refused("context", base=self.arm_file("base", 0.1), arm_files=[self.spec_file("a", options={"max_context": CONTEXT * 2})])

    def test_files_that_cannot_be_read_are_refused(self):
        self.refused("cannot read .*missing.json", base=os.path.join(self.work, "missing.json"), arm_files=[self.arm_file("a", 0.1)])

    def test_the_own_model_as_driver_is_refused_before_anything_else(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}):
            self.refused("the model that drives you", exception=handoff.HandoffError)

    def test_an_earlier_phase_without_a_decision_refuses_and_makes_nothing(self):
        c = self.second_campaign("other")
        phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        with self.assertRaisesRegex(campaign.CampaignError, "intake has no decision"):
            numerics.plan(c, self.cfg, *self.files(), FAST_RULES, root=self.root)
        self.assertEqual(self.submitted, [])

    def test_a_second_plan_is_refused_and_says_how_to_continue(self):
        self.plan()
        with self.assertRaisesRegex(phases.PhaseError, r"PLAN\.json exists: numerics is planned once; `scripts/overgear run t1 -- numerics-run t1` continues it"):
            self.plan()
        self.assertEqual(self.submitted, [["numerics-run", "t1"]])

    def test_no_arm_at_all_is_a_refusal(self):
        self.refused("at least one --arm", exception=phases.PhaseError, base=self.arm_file("base", 0.1), arm_files=[])  # [] is "no files": the base alone

    def test_what_the_memory_left_now_says_against_an_arm_refuses_it_when_the_card_is_free_and_is_a_warning_when_it_is_not(self):
        self.short_of_memory()
        self.refused("llama-vulkan cannot run .*: .* of weights do not fit")
        self.card_in_use()
        result = self.plan()
        self.assertEqual(sorted(result["warnings"]), ["base", "kvf16", "kvq8"])
        self.assertEqual(self.stato()["phases"]["numerics"]["status"], "running")


# The compiler that `scripts/build-ref-tool.sh` finds: it adds its arguments to a file and makes the fake `ref_tool`, or says what FAKE_GXX_FAIL says (in the language of the machine unless it is asked for the
# plain one, as the real compiler does) and makes nothing.
FAKE_GXX = """#!/bin/sh
printf '%s\\n' "$*" >> "$FAKE_COMPILES"
if [ -n "$FAKE_GXX_FAIL" ]; then
    [ "$LC_ALL" = C ] || FAKE_GXX_FAIL="ref_tool.cpp:157:21: errore: non dichiarato"
    printf '%s\\n' "$FAKE_GXX_FAIL" >&2
    exit 1
fi
while [ "$1" != -o ]; do shift; done
cp "$FAKE_TOOL" "$2"
"""


class VariantBase(NumericsBase):
    """A lab with variants that are directories as `variants.build` leaves them (the server of each is the timing engine behind a wrapper), and a pinned
    checkout whose `include/llama.h` is `PINNED_HEADER`: a variant's tree has its own copy, the same or not. The compiler is `FAKE_GXX`, and the script that calls it is the repository's."""

    PINNED_HEADER, OTHER_HEADER = "// llama.h of the pinned checkout\n", "// llama.h of a tree that changed it\n"
    PINNED_GGML = {"ggml.h": "// ggml.h of the pinned checkout\n", "ggml-backend.h": "// ggml-backend.h of the pinned checkout\n"}
    # What the real compiler says of a function that the new headers do not have, and the line of it that a refusal ends with.
    COMPILE_ERROR = "/repo/ref_tool.cpp:157:21: error: 'llama_batch_init' was not declared in this scope"
    COMPILE_FAILS = "/repo/ref_tool.cpp: In function 'int main(int, char**)':\n%s\n  157 |     llama_batch b = llama_batch_init(ctx, 0, 1);\n/repo/ref_tool.cpp:161:5: error: another" % COMPILE_ERROR

    def setUp(self):
        super().setUp()
        self.lab = os.path.join(self.work, "lab")
        self.patch(paths, "lab_root", lambda: self.lab)
        self.pinned = os.path.join(self.work, "pinned")
        self.header(self.pinned, self.PINNED_HEADER)
        self.patch(trees, "FAMILIES", {"llama": trees.Family("llama", self.pinned, "build-llama.sh", "llama-patches")})
        compiler = os.path.join(self.work, "compiler", "g++")
        os.mkdir(os.path.dirname(compiler))
        with open(compiler, "w", encoding="utf-8") as stream:
            stream.write(FAKE_GXX)
        os.chmod(compiler, 0o755)
        os.environ.update({"PATH": os.path.dirname(compiler) + os.pathsep + os.environ["PATH"], "FAKE_COMPILES": os.path.join(self.work, "compiles.txt"), "FAKE_TOOL": self.tool})

    def compiles(self) -> list:
        """The arguments of each compile, one string for each."""
        return slurp(os.environ["FAKE_COMPILES"]).splitlines() if os.path.exists(os.environ["FAKE_COMPILES"]) else []

    @staticmethod
    def own_tool(variant_id: str) -> str:
        return os.path.join(variants.variant_dir(variant_id), "ref_tool")

    def build_variant_again(self, record: dict) -> dict:
        """The variant of `record` after another build: other libraries, and the record that says so."""
        with open(os.path.join(self.library_dir(record), "libggml-vulkan.so"), "a", encoding="utf-8") as stream:
            stream.write("rebuilt\n")
        again = {**record, "sha256": variants.identity("llama", record["binaries"])}
        fsio.write_json(os.path.join(variants.variant_dir(record["id"]), "VARIANT.json"), again)
        return again

    def tools_run(self, **kwargs) -> list:
        """The tool of each run of `ref_tool` that a job starts, in order: which program it is, a call of the fake does not say."""
        ran, real = [], numerics.run_ref_tool

        def run_ref_tool(tool, args, env, out_path, **more):
            ran.extend([] if os.path.exists(out_path) else [tool])  # a file that is there is not made again
            real(tool, args, env, out_path, **more)

        with mock.patch.object(numerics, "run_ref_tool", run_ref_tool):
            self.run_job(**kwargs)
        return ran

    @staticmethod
    def header(tree: str, text: str, ggml: dict | None = None) -> None:
        """`include/llama.h` of `tree` with `text`, and its `ggml/include/*.h`: the files of `ggml` (name -> text; a name that maps to None is not there)."""
        os.makedirs(os.path.join(tree, "include"), exist_ok=True)
        with open(os.path.join(tree, "include", "llama.h"), "w", encoding="utf-8") as stream:
            stream.write(text)
        os.makedirs(os.path.join(tree, "ggml", "include"), exist_ok=True)
        for name, content in (VariantBase.PINNED_GGML if ggml is None else ggml).items():
            if content is not None:
                with open(os.path.join(tree, "ggml", "include", name), "w", encoding="utf-8") as stream:
                    stream.write(content)

    def variant(self, variant_id: str, header: str | None = None, ggml: dict | None = None) -> dict:
        """The variant `variant_id`, its tree holding `include/llama.h` and `ggml/include/*.h` (the pinned checkout's unless `header` and `ggml` say another)."""
        tree = os.path.join(self.work, "tree-" + variant_id)
        self.header(tree, self.PINNED_HEADER if header is None else header, ggml)
        return test_arms.VariantArmTest.make_variant(self, variant_id, tree={"dest": tree})

    @staticmethod
    def library_dir(record: dict) -> str:
        return os.path.dirname(record["binaries"]["server_bin"])


class VariantPlanTest(VariantBase):
    def test_plan_accepts_a_llama_variant_and_sets_its_library_path(self):
        old, new = self.variant("v0"), self.variant("v1")
        self.plan(base=self.arm_file("base", 0.1, variant="v0"), arm_files=[self.arm_file("new", 0.1, variant="v1"), self.arm_file("pinned", 0.2)])
        doc = read_json(self.directory("PLAN.json"))
        self.assertEqual(doc["base"]["env"]["LD_LIBRARY_PATH"], self.library_dir(old))  # the pinned ref_tool loads the variant's libllama and libggml
        self.assertEqual(doc["arms"][0]["env"]["LD_LIBRARY_PATH"], self.library_dir(new))
        self.assertNotEqual(self.library_dir(old), self.library_dir(new))
        self.assertNotIn("LD_LIBRARY_PATH", doc["arms"][1]["env"])  # an arm of the pinned build runs the tool's own libraries
        self.assertEqual([entry["variant"] for entry in [doc["base"]] + doc["arms"]], ["v0", "v1", None])
        self.assertEqual(doc["arms"][0]["argv"][0], new["binaries"]["server_bin"])  # what the arm's launch is: its variant's server
        self.assertEqual(doc["arms"][0]["env"]["FAKE_SHIFT"], "0.1")  # the arm's own environment is kept beside it
        self.assertEqual(self.submitted, [["numerics-run", "t1"]])

    def test_the_variant_of_a_llama_next_engine_is_compared_with_the_headers_of_the_second_checkout(self):
        """`ref_tool` of each family is compiled against its own checkout's headers: a variant of `llama-next-vulkan` is judged by that checkout's, not the first one's."""
        second = os.path.join(self.work, "pinned-next")
        self.header(second, "// llama.h of the second pin\n", {"ggml.h": "// ggml.h of the second pin\n"})
        self.patch(trees, "FAMILIES", {**trees.FAMILIES, "llama-next": trees.Family("llama-next", second, "build-llama-next.sh", "llama-next-patches", "llama")})
        self.assertNotEqual(numerics._pinned_headers("llama-vulkan"), numerics._pinned_headers("llama-next-vulkan"))
        self.assertEqual(numerics._pinned_headers("llama-next-hip"), numerics._headers(second))
        next_header, next_ggml = "// llama.h of the second pin\n", {"ggml.h": "// ggml.h of the second pin\n"}
        self.variant("nx1", header=next_header, ggml=next_ggml)  # the second checkout's headers: what a variant of its family has
        self.variant("nx2")  # the first checkout's: the headers of the other family
        missing = os.path.join(self.work, "no-next-tool")
        self.patch(numerics, "REF_TOOL", {**numerics.REF_TOOL, "llama-next-vulkan": missing})
        base = self.arm_file("base", 0.1, engine="llama-next-vulkan")
        # the headers pass: what is left to refuse is the tool of the family, which this lab has not built
        self.refused(r"no-next-tool is missing: rebuild it: scripts/build-ref-tool\.sh llama-next vulkan$", exception=numerics.NumericsError, base=base,
                     arm_files=[self.arm_file("new", 0.1, engine="llama-next-vulkan", variant="nx1")])
        self.assertEqual(self.compiles(), [])
        os.environ["FAKE_GXX_FAIL"] = self.COMPILE_FAILS
        self.refused(r"^arm 'new' runs variant nx2, which changes include/llama\.h: its numerics needs a ref_tool built from its tree, and it does not compile: ", exception=phases.PhaseError,
                     base=base, arm_files=[self.arm_file("new", 0.1, engine="llama-next-vulkan", variant="nx2")])

    def test_a_variant_that_has_the_pinned_checkouts_header_is_accepted_whatever_its_path_and_a_base_without_a_variant_needs_no_check(self):
        self.variant("v1")
        self.plan(base=self.arm_file("base", 0.1), arm_files=[self.arm_file("new", 0.1, variant="v1")])
        self.assertIsNone(read_json(self.directory("PLAN.json"))["base"]["env"].get("LD_LIBRARY_PATH"))

    def test_plan_refuses_a_variant_that_changes_llama_h(self):
        """Only when the tool does not compile, because the new header does not have what the source uses: the refusal ends with the first error of the compiler."""
        self.variant("v1", header=self.OTHER_HEADER)
        os.environ["FAKE_GXX_FAIL"] = self.COMPILE_FAILS
        message = r"^arm '%s' runs variant v1, which changes include/llama\.h: its numerics needs a ref_tool built from its tree, and it does not compile: " + re.escape(self.COMPILE_ERROR) + "$"
        self.refused(message % "new", exception=phases.PhaseError, base=self.arm_file("base", 0.1), arm_files=[self.arm_file("new", 0.1, variant="v1")])
        self.refused(message % "base", exception=phases.PhaseError, base=self.arm_file("base", 0.1, variant="v1"), arm_files=[self.arm_file("new", 0.1)])
        self.assertEqual(self.fake_calls(), [])  # ref_tool was not run

    def test_plan_refuses_a_variant_that_changes_a_ggml_header_and_names_the_first_header_that_differs(self):
        """`ref_tool` is built against `include/llama.h` and every `ggml/include/*.h`: a header present on one side only is a difference too."""
        os.environ["FAKE_GXX_FAIL"] = self.COMPILE_FAILS
        message = r"^arm 'new' runs variant %s, which changes %s: its numerics needs a ref_tool built from its tree, and it does not compile: "
        changed = {**self.PINNED_GGML, "ggml-backend.h": "// ggml-backend.h with another layout\n"}
        added = {**self.PINNED_GGML, "ggml-new.h": "// a header the pinned checkout has not\n"}
        removed = {"ggml.h": self.PINNED_GGML["ggml.h"]}  # no ggml-backend.h
        for index, (what, header, ggml, first) in enumerate((("a changed ggml header", None, changed, "ggml/include/ggml-backend.h"),
                                                             ("a header only the variant has", None, added, "ggml/include/ggml-new.h"),
                                                             ("a header only the pinned checkout has", None, removed, "ggml/include/ggml-backend.h"),
                                                             ("llama.h and a ggml header: llama.h is first", "// llama.h that changed\n", changed, "include/llama.h"))):
            with self.subTest(what):
                variant_id = "v%d" % (index + 1)
                self.variant(variant_id, header=header, ggml=ggml)
                self.refused(message % (variant_id, re.escape(first)), exception=phases.PhaseError, base=self.arm_file("base", 0.1),
                             arm_files=[self.arm_file("new", 0.1, variant=variant_id)])
        self.assertEqual(self.fake_calls(), [])

    def test_a_variants_empty_ggml_include_is_a_difference_and_files_that_are_not_headers_are_not_compared(self):
        self.variant("v1", ggml={})  # `ggml/include` is there and empty
        os.environ["FAKE_GXX_FAIL"] = self.COMPILE_FAILS
        self.refused(r"which changes ggml/include/ggml-backend\.h: ", exception=phases.PhaseError, base=self.arm_file("base", 0.1),
                     arm_files=[self.arm_file("new", 0.1, variant="v1")])
        extra = {**self.PINNED_GGML, "README.md": "notes of the variant\n", "ggml-note.txt": "a note\n"}
        self.variant("v2", ggml=extra)  # not `*.h`
        with open(os.path.join(self.pinned, "ggml", "include", "README.md"), "w", encoding="utf-8") as stream:
            stream.write("notes of the pinned checkout\n")  # another text, so a comparison of it would differ
        self.plan(base=self.arm_file("base", 0.1), arm_files=[self.arm_file("new", 0.1, variant="v2")])
        self.assertEqual(read_json(self.directory("PLAN.json"))["arms"][0]["variant"], "v2")

    def test_a_variant_whose_header_cannot_be_read_and_a_pinned_checkout_whose_header_cannot_be_read_are_refused_with_the_reason(self):
        record = self.variant("v1")
        os.unlink(os.path.join(record["tree"]["dest"], "include", "llama.h"))
        self.refused(r"^arm 'new': variant v1: cannot read the header of its tree \(.*llama\.h\): ", exception=phases.PhaseError,
                     base=self.arm_file("base", 0.1), arm_files=[self.arm_file("new", 0.1, variant="v1")])
        os.unlink(os.path.join(self.pinned, "include", "llama.h"))
        self.header(record["tree"]["dest"], self.PINNED_HEADER)
        self.refused(r"^cannot read the pinned checkout's header \(.*llama\.h\): ", exception=phases.PhaseError, base=self.arm_file("base", 0.1),
                     arm_files=[self.arm_file("new", 0.1, variant="v1")])

    def test_a_variant_that_does_not_exist_or_changed_since_it_was_built_is_refused(self):
        self.refused("^arm 'new': no variant v9", exception=phases.PhaseError, base=self.arm_file("base", 0.1),
                     arm_files=[self.arm_file("new", 0.1, variant="v9")])
        record = self.variant("v1")
        with open(os.path.join(self.library_dir(record), "libggml-vulkan.so"), "a", encoding="utf-8") as stream:
            stream.write("changed\n")
        self.refused("^arm 'new': variant v1 changed since it was built", exception=phases.PhaseError, base=self.arm_file("base", 0.1),
                     arm_files=[self.arm_file("new", 0.1, variant="v1")])

    def test_a_variant_with_the_pinned_headers_has_no_tool(self):
        self.variant("v1")
        self.plan(base=self.arm_file("base", 0.1), arm_files=[self.arm_file("new", 0.1, variant="v1"), self.arm_file("pinned", 0.2)])
        doc = read_json(self.directory("PLAN.json"))
        self.assertEqual([entry["tool"] for entry in [doc["base"]] + doc["arms"]], [None, None, None])
        self.assertEqual(set(self.tools_run()), {self.tool})
        self.assertEqual((self.compiles(), os.path.exists(self.own_tool("v1"))), ([], False))

    def test_the_tool_is_made_once_and_again_after_another_build_or_another_source(self):
        """A tool is of one build of the variant and of one source, and `ref_tool.json` beside it says which. The times of the files say nothing: a source that was put back has the time that it had."""
        record = self.variant("v1", header=self.OTHER_HEADER)
        spec, pinned, own = self.spec(name="new", variant="v1"), numerics._pinned_headers("llama-vulkan"), self.own_tool("v1")
        self.assertEqual(os.path.dirname(own), os.path.join(self.lab, "variants", "v1", "variant"))

        def made_of() -> dict:
            self.assertEqual(numerics.variant_tool(spec, pinned, self.notes.append), own)
            self.assertTrue(os.access(own, os.X_OK))
            return read_json(own + ".json")

        first = {"variant": record["sha256"], "source": hashlib.sha256(b"x").hexdigest()}
        self.assertEqual((made_of(), made_of(), len(self.compiles())), (first, first, 1))
        for word in ("-I%s/include" % record["tree"]["dest"], "-I%s/ggml/include" % record["tree"]["dest"], "-L" + self.library_dir(record)):
            self.assertIn(word, self.compiles()[0].split(" "))
        self.assertEqual(variants.load("v1"), record)  # the variant is what it was: its identity is that of the folder of its server
        again = self.build_variant_again(record)
        self.assertEqual((made_of(), made_of(), len(self.compiles())), ({**first, "variant": again["sha256"]}, {**first, "variant": again["sha256"]}, 2))
        with open(self.source, "w", encoding="utf-8") as stream:
            stream.write("another source")
        os.utime(self.source, (1000, 1000))
        last = {"variant": again["sha256"], "source": hashlib.sha256(b"another source").hexdigest()}
        self.assertEqual((made_of(), made_of(), len(self.compiles())), (last, last, 3))
        os.unlink(own)
        self.assertEqual((made_of(), len(self.compiles())), (last, 4))
        with open(own + ".json", "w", encoding="utf-8") as stream:
            stream.write('{"variant": ')  # a record that a power-off cut
        self.assertEqual((made_of(), len(self.compiles())), (last, 5))

    def test_a_compile_that_fails_leaves_no_record_of_a_tool(self):
        """The script leaves the tool of before in its place, and a record beside it would give it to the next arm for the tool of the new build."""
        record = self.variant("v1", header=self.OTHER_HEADER)
        spec, pinned, own = self.spec(name="new", variant="v1"), numerics._pinned_headers("llama-vulkan"), self.own_tool("v1")
        numerics.variant_tool(spec, pinned, self.notes.append)
        self.build_variant_again(record)
        for says, line in ((self.COMPILE_FAILS, self.COMPILE_ERROR),
                           ("/usr/bin/ld: cannot find -lggml-cpu: No such file or directory\ncollect2: error: ld returned 1 exit status", "/usr/bin/ld: cannot find -lggml-cpu: No such file or directory"),
                           ("/usr/bin/ld: /tmp/x.o: in function `main':\nref_tool.cpp:(.text+0x1): undefined reference to `llama_decode'\ncollect2: error: ld returned 1 exit status",
                            "ref_tool.cpp:(.text+0x1): undefined reference to `llama_decode'"),
                           ("Segmentation fault", "Segmentation fault")):
            with self.subTest(says=line):
                os.environ["FAKE_GXX_FAIL"] = says
                with self.assertRaisesRegex(phases.PhaseError, "and it does not compile: %s$" % re.escape(line)):
                    numerics.variant_tool(spec, pinned, self.notes.append)
                self.assertEqual((os.path.exists(own), os.path.exists(own + ".json")), (True, False))
        del os.environ["FAKE_GXX_FAIL"]
        before = len(self.compiles())
        self.assertEqual((numerics.variant_tool(spec, pinned, self.notes.append), len(self.compiles()) - before), (own, 1))

    def test_the_arms_a_batch_makes_for_a_speed_entry_are_a_plan_numerics_accepts(self):
        """`batch.numerics_arms` makes the base and the arm of an entry's numerics: the entry's old variant (a variant, or the pinned build) against the job's own."""
        self.variant_records = {name: self.variant(name) for name in ("v0", "v1")}
        for index, old_variant in enumerate(("v0", None)):
            with self.subTest(old_variant=old_variant):
                entry = batch.speed_entry("v1", "t1", "s1", old_variant, self.model_id, "llama-vulkan", {"max_context": CONTEXT}, ["u2"])
                base, arm = batch.numerics_arms(entry)
                self.assertEqual((base.name, base.variant, arm.name, arm.variant), ("base", old_variant, "v1", "v1"))
                self.assertEqual((base.workloads, arm.workloads), (numerics.PLACEHOLDER_WORKLOADS, numerics.PLACEHOLDER_WORKLOADS))
                name = "numerics-v1-%d" % index
                found = numerics.write_plan(self.c, self.cfg, base, [arm], {**FAST_RULES, "deep": {"prompt_tokens": 600, "scored_tokens": 64, "bootstrap": 40}}, root=self.root, name=name)
                self.assertEqual((found["base"], found["arms"]), ("base", ["v1"]))
                self.assertEqual(read_json(self.directory("PLAN.json", name=name))["arms"][0]["variant"], "v1")
                before = len(self.fake_calls())
                with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the batch's turn holds the GPU")):
                    done = numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append, name=name, held=True)  # what the batch runner does next
                self.assertEqual((done["base_name"], list(done["arms"]), done["arms"]["v1"]["pass"]), ("base", ["v1"], True))  # the same code twice: the ratio is 1
                libraries = [call["library_path"] for call in self.fake_calls()[before:]]
                old_dir = self.library_dir(self.variant_records["v0"]) if old_variant else None
                reference = [None, None] if index == 0 else []  # the pinned build's whatever the arms run: the second plan takes that of the first
                new_dir = self.library_dir(self.variant_records["v1"])
                deep_runs = [old_dir, new_dir] * 2 if index == 0 else [old_dir] * 2  # the job's build on the deep texts, each path: the arm's runs of the first plan are the second's too (a base with an f16 cache is its own reference)
                self.assertEqual(libraries, reference + [old_dir, old_dir, old_dir, new_dir] + deep_runs)
                self.assertEqual((read_json(self.directory("PLAN.json", name=name))["deep"]["arms"], done["deep"]["windows"]), (["v1"], 1))
        self.assertEqual(self.submitted, [])  # `write_plan` submits nothing: the caller runs it


    def test_a_plan_with_a_patch_has_the_deep_texts_and_says_what_they_cost(self):
        self.variant("v1")
        spec = {name: arms.ArmSpec(name=name, model_id=self.model_id, engine="llama-vulkan", options={"max_context": CONTEXT}, extra_argv=[], env={}, workloads=["u2"], variant=variant)
                for name, variant in (("base", None), ("new", "v1"), ("same", None))}
        found = numerics.write_plan(self.c, self.cfg, spec["base"], [spec["new"], spec["same"]], FAST_RULES, root=self.root, name="numerics-a")
        doc = read_json(self.directory("PLAN.json", name="numerics-a"))
        self.assertEqual((doc["deep"]["arms"], found["deep"]), (["new"], doc["deep"]["note"]))
        self.assertIn("5 deep texts are scored too, 12288 tokens of each and the 512 after them", found["deep"])
        with open(os.path.join(workloads.PROMPT_DIR, "SHA256SUMS"), encoding="utf-8") as stream:
            sums = {file: sha for sha, file in (line.split() for line in stream)}
        self.assertEqual(doc["deep"]["texts"], [{"file": file, "sha256": sums[file]} for file in ("deep_prose.txt", "deep_procedure.txt", "deep_python.txt", "deep_javascript.txt", "deep_italian.txt")])


class VariantRunTest(VariantBase):
    def setUp(self):
        super().setUp()
        self.old, self.new = self.variant("v0"), self.variant("v1")
        self.plan(base=self.arm_file("base", 0.1, variant="v0"), arm_files=[self.arm_file("new", 0.1, variant="v1"), self.arm_file("pinned", 0.1)])

    def test_each_run_loads_the_libraries_of_its_arm_and_the_cpu_reference_the_pinned_ones(self):
        self.run_job()
        calls = self.fake_calls()
        self.assertEqual([(self.option(call, "--dev"), self.option(call, "--mode")) for call in calls],
                         [("cpu", "gen"), ("cpu", "score"), ("gpu", "score"), ("gpu", "score1"), ("gpu", "score1"), ("gpu", "score1"), ("gpu", "score1")])
        old, new = self.library_dir(self.old), self.library_dir(self.new)
        # the reference is the pinned build's, on the CPU; the floor and the base are the base's build, each arm its own
        self.assertEqual([call["library_path"] for call in calls], [None, None, old, old, old, new, None])

    def test_a_plan_of_before_the_deep_texts_goes_on_without_them_and_says_so(self):
        plan = self.directory("PLAN.json")
        doc = read_json(plan)
        for entry in [doc["base"], *doc["arms"]]:
            entry["args"] = [word for index in range(0, len(entry["args"]), 2) if entry["args"][index] != "--cpu-moe" for word in entry["args"][index:index + 2]]
        fsio.write_json(plan, doc)
        found = self.run_job()
        self.assertTrue(found["arms"]["new"]["pass"])
        self.assertEqual(found["not_in_depth"], {"new": "not judged in the depth: the plan was made before the deep texts were"})

    def test_a_variant_that_changed_since_the_plan_is_refused_before_anything_runs(self):
        with open(os.path.join(self.library_dir(self.new), "libggml-vulkan.so"), "a", encoding="utf-8") as stream:
            stream.write("rebuilt\n")
        with self.assertRaisesRegex(numerics.NumericsError, "^arm 'new': variant v1 changed since it was built"):
            self.run_job()
        self.assertEqual(self.fake_calls(), [])

    def test_a_variant_that_was_built_again_since_the_run_began_is_refused(self):
        """Its record says that it is as it was built, and the files that the run goes on from are of the build before."""
        os.environ["FAKE_FAIL"] = "score1"
        with self.assertRaisesRegex(numerics.NumericsError, "ref_tool exited with code 6"):
            self.run_job()
        del os.environ["FAKE_FAIL"]
        self.assertEqual(sorted(read_json(self.directory("ENGINE.json"))), ["ref_tool", "the pinned build", "variant v0", "variant v1"])
        before = len(self.fake_calls())
        with open(os.path.join(self.library_dir(self.new), "libggml-vulkan.so"), "a", encoding="utf-8") as stream:
            stream.write("rebuilt\n")
        fsio.write_json(os.path.join(variants.variant_dir("v1"), "VARIANT.json"), {**self.new, "sha256": variants.identity("llama", self.new["binaries"])})
        with self.assertRaisesRegex(numerics.NumericsError, "^variant v1 changed since the run began: "):
            self.run_job()
        self.assertEqual(len(self.fake_calls()), before)

    def test_plans_of_different_variants_share_one_cpu_reference(self):
        """The CPU steps run the pinned build whatever the arms run, so the variants that a plan names say nothing of its reference."""
        self.run_job()
        before = len(self.fake_calls())
        self.variant("v2")
        self.plan(name="numerics-v2", base=self.arm_file("base", 0.1), arm_files=[self.arm_file("new", 0.1, variant="v2")])
        found = self.run_job(name="numerics-v2")
        self.assertEqual([kind for kind in self.kinds()[before:] if kind[0] == "cpu"], [])
        self.assertEqual(found["reference_from"], {"reference": self.directory()})
        # each plan still names the builds of its own arms: the two are not of the same engines, and their reference is
        self.assertEqual([sorted(read_json(self.directory("ENGINE.json", name=name))) for name in ("numerics", "numerics-v2")],
                         [["ref_tool", "the pinned build", "variant v0", "variant v1"], ["ref_tool", "the pinned build", "variant v2"]])

    def own_plan(self, base: str | None = None) -> tuple:
        """The plan `numerics-own`: `v2`, whose tree changes a header, beside an arm of `v1`, whose tree does not, and the base of the variant `base`. Returns the record of `v2` and its tool."""
        record = self.variant("v2", header=self.OTHER_HEADER)
        self.plan(name="numerics-own", base=self.arm_file("base", 0.1, variant=base), arm_files=[self.arm_file("new", 0.1, variant="v2"), self.arm_file("same", 0.1, variant="v1")])
        return record, self.own_tool("v2")

    def test_a_variant_that_changes_a_header_is_scored_by_its_own_tool(self):
        """The pinned tool passes the structures of the pinned headers, so a variant that changes one has a tool that is compiled from its tree. What the variant is compared with stays the pinned tool's: the
        reference, the floor and the base."""
        record, own = self.own_plan()
        doc = read_json(self.directory("PLAN.json", name="numerics-own"))
        self.assertEqual([entry["tool"] for entry in [doc["base"]] + doc["arms"]], [None, own, None])
        self.assertEqual(self.tools_run(name="numerics-own"), [self.tool] * 5 + [own, self.tool])
        self.assertEqual([call["library_path"] for call in self.fake_calls()], [None] * 5 + [self.library_dir(record), self.library_dir(self.new)])
        self.assertEqual(len(self.compiles()), 1)  # the plan made it, and the run found it
        self.assertTrue(read_json(self.directory("NUMERICS.json", name="numerics-own"))["arms"]["new"]["pass"])

    def test_the_floor_has_the_tool_of_a_base_that_has_its_own(self):
        own = self.own_plan(base="v2")[1]
        self.assertEqual(self.tools_run(name="numerics-own"), [self.tool] * 2 + [own] * 4 + [self.tool])
        self.assertEqual(len(self.compiles()), 1)

    def test_a_saved_reference_is_still_taken(self):
        """The reference is the pinned tool's whatever scores the arms: one that a plan has made is that of a variant with a tool of its own, and no plan makes its own again for it."""
        self.run_job()
        self.own_plan()
        self.assertEqual(self.tools_run(name="numerics-own"), [self.tool] * 3 + [self.own_tool("v2"), self.tool])
        self.assertEqual(read_json(self.directory("NUMERICS.json", name="numerics-own"))["reference_from"], {"reference": self.directory()})
        self.plan(name="numerics-after", base=self.arm_file("base", 0.1), arm_files=[self.arm_file("new", 0.1, variant="v0")])
        self.assertEqual(self.tools_run(name="numerics-after"), [self.tool] * 4)  # and what that plan has serves the next one

    def test_a_tool_that_is_gone_is_made_again_before_the_card_is_asked_for(self):
        """A run may start days after its plan. A tool that cannot be made any more is said before the hours of the reference and before the launcher's model is stopped."""
        own = self.own_plan()[1]
        os.unlink(own)
        os.environ["FAKE_GXX_FAIL"] = self.COMPILE_FAILS
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the card was asked for")), self.assertRaisesRegex(phases.PhaseError, "and it does not compile: "):
            self.run_job(name="numerics-own")
        self.assertEqual(self.fake_calls(), [])
        del os.environ["FAKE_GXX_FAIL"]
        self.assertEqual(self.tools_run(name="numerics-own")[-2:], [own, self.tool])

    def test_a_variant_that_is_built_again_while_the_run_waits_has_the_tool_of_its_new_build(self):
        """With nothing made yet the run goes on with the engines that it finds in the hold, and a tool that was compiled before the wait would be of the headers of another build."""
        record, own = self.own_plan()
        self.write_meminfo(avail_kb=3 * (1 << 20) + 10)  # no room beside the launcher's model: the CPU steps are placed in the hold
        with waited(lambda: self.build_variant_again(record)):
            self.assertEqual(self.tools_run(name="numerics-own")[-2:], [own, self.tool])
        self.assertEqual((len(self.compiles()), read_json(own + ".json")["variant"]), (2, variants.load("v2")["sha256"]))

    def test_a_pin_that_moved_after_the_plan_changes_who_scores_an_arm(self):
        """`bump adopt` puts the headers of the new commit under the pinned tool while a plan waits for its run: its variant needs no tool any more, and one of the pin before, that had none, needs one now."""
        self.own_plan()
        self.header(self.pinned, self.OTHER_HEADER)
        self.assertEqual(self.tools_run(name="numerics-own")[-2:], [self.tool, self.own_tool("v1")])


class NamedPlanTest(NumericsBase):
    def test_plan_writes_its_named_directory(self):
        result = self.plan(name="numerics-c1")
        self.assertEqual((result["job"], result["base"], result["arms"]), ("j1", "base", ["kvq8", "kvf16"]))
        self.assertEqual(sorted(os.listdir(self.directory(name="numerics-c1"))), ["PLAN.json", "RULES.json"])
        self.assertFalse(os.path.exists(self.directory()))  # the campaign's phase 9 has its own directory
        self.assertEqual(self.submitted, [["numerics-run", "t1", "--name", "numerics-c1"]])
        self.assertEqual(sorted(read_json(self.directory("PLAN.json", name="numerics-c1"))), ["arms", "base", "files", "model", "prompts"])

    def test_a_named_plan_is_not_phase_9_it_starts_none_and_needs_none_closed(self):
        self.plan(name="numerics-c1")
        self.assertEqual(self.stato()["phases"]["numerics"]["status"], "pending")
        other = self.second_campaign("other")  # the earlier phases of this one are open
        with self.assertRaisesRegex(campaign.CampaignError, "intake has no decision"):
            numerics.plan(other, self.cfg, *self.files(), FAST_RULES, root=self.root)
        self.assertEqual(self.submitted, [["numerics-run", "t1", "--name", "numerics-c1"]])
        self.plan()  # and phase 9 itself is made in the campaign after it
        self.assertEqual(self.stato()["phases"]["numerics"]["status"], "running")
        self.assertTrue(os.path.isfile(self.directory("PLAN.json")) and os.path.isfile(self.directory("PLAN.json", name="numerics-c1")))

    def test_a_second_plan_of_a_name_is_refused_and_says_how_to_continue_it(self):
        self.plan(name="numerics-c1")
        with self.assertRaisesRegex(phases.PhaseError, r"numerics-c1/PLAN\.json exists: numerics is planned once; "
                                                      r"`scripts/overgear run t1 -- numerics-run t1 --name numerics-c1` continues it"):
            self.plan(name="numerics-c1")
        self.plan(name="numerics-c2")  # another name is another plan
        self.assertEqual(len(self.submitted), 2)

    def test_a_name_is_numerics_or_numerics_and_dash_words_so_it_is_never_another_directory_of_the_dossier(self):
        for name in ("series", "numerics-", "numerics_c1", "Numerics-c1", "numerics-C1", "numerics/../x", "numerics-c1/x", "numerics--c1", "", "../numerics"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(numerics.NumericsError, "is not a name of a numerics directory"):
                    self.plan(name=name)
        self.assertEqual((self.submitted, self.stato()["phases"]["numerics"]["status"]), ([], "pending"))
        self.plan(name="numerics-llama-vulkan-0a1b2c")

    def test_the_command_takes_a_name_and_the_run_reads_and_reports_in_it(self):
        self.patch(firemine_config, "load", lambda *args, **kwargs: self.cfg)
        base, arm_files = self.files()
        code, out, err = self.cli("numerics", "t1", "--base", base, "--arm", arm_files[0], "--rule", "kl.bootstrap=40", "--name", "numerics-c1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("file: %s" % self.directory("PLAN.json", name="numerics-c1"), out)
        self.assertEqual(self.submitted, [["numerics-run", "t1", "--name", "numerics-c1"]])
        code, out, err = self.cli("numerics-run", "t1", "--name", "numerics-c1", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("file: %s" % self.directory("NUMERICS.json", name="numerics-c1"), out)
        self.assertIn("file: %s" % self.directory("NUMERICS.md", name="numerics-c1"), out)
        self.assertNotIn("next:", out)  # it is not phase 9: nothing of the campaign's procedure follows it
        self.assertFalse(os.path.exists(self.directory()))
        self.assertEqual(self.stato()["phases"]["numerics"]["status"], "pending")

    def test_the_run_of_a_named_plan_reads_its_own_files_and_the_reports_are_apart(self):
        self.plan(name="numerics-c1")
        found = numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append, name="numerics-c1")
        self.assertEqual(sorted(found["arms"]), ["kvf16", "kvq8"])
        self.assertTrue(os.path.exists(self.directory("NUMERICS.json", name="numerics-c1")))
        self.assertEqual(numerics.report_files(self.c, "numerics-c1"),
                         (self.directory("NUMERICS.json", name="numerics-c1"), self.directory("NUMERICS.md", name="numerics-c1")))
        self.assertEqual(numerics.report_files(self.c), (self.directory("NUMERICS.json"), self.directory("NUMERICS.md")))
        self.assertFalse(os.path.exists(self.directory()))

    def test_a_run_whose_name_has_no_plan_says_so(self):
        with self.assertRaisesRegex(phases.PhaseError, r"numerics-c9/PLAN\.json is missing"):
            numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append, name="numerics-c9")

    def test_a_run_inside_the_callers_hold_takes_no_hold_of_its_own_and_every_step_runs_in_it(self):
        """`held=True`: the caller holds the GPU (the batch runner's turn), so the run asks the launcher for nothing and takes no lock (it would wait for its caller's)."""
        self.plan(name="numerics-c1")
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the run took a hold of its own")):
            found = numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append, name="numerics-c1", held=True)
        self.assertEqual(len(self.fake_calls()), 7)
        self.assertEqual(read_json(self.directory("PLACEMENT.json", name="numerics-c1"))["cpu_steps"], numerics.INSIDE)  # the CPU steps ran in the caller's hold
        self.assertEqual(found["cpu_steps"], numerics.INSIDE)


class OldPlanTest(NumericsBase):
    """A `PLAN.json` made before its entries had `variant` (the two finished campaigns of the lab have one): a pinned arm never had a variant, so an absent
    key is none, and the plan runs, or resumes, as a pinned one."""

    def strip_variants(self) -> None:
        path = self.directory("PLAN.json")
        doc = read_json(path)
        for entry in [doc["base"]] + doc["arms"]:
            del entry["variant"]
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(doc, stream)

    def test_a_plan_without_variant_keys_runs_like_a_pinned_plan(self):
        self.plan()
        self.strip_variants()
        found = self.run_job()
        self.assertEqual(sorted(found["arms"]), ["kvf16", "kvq8"])
        self.assertTrue(found["arms"]["kvq8"]["pass"])
        self.assertEqual([call["library_path"] for call in self.fake_calls()], [None] * 7)  # the pinned libraries, as before

    def test_a_half_run_old_plan_resumes(self):
        self.plan()
        os.environ["FAKE_FAIL"] = "score1"
        with self.assertRaisesRegex(numerics.NumericsError, "ref_tool exited with code 6"):
            self.run_job()
        self.strip_variants()
        del os.environ["FAKE_FAIL"]
        found = self.run_job()
        self.assertTrue(os.path.exists(self.directory("NUMERICS.json")))
        self.assertEqual(sorted(found["arms"]), ["kvf16", "kvq8"])

    def test_a_step_of_an_old_plan_that_fails_says_its_own_error(self):
        self.plan()
        self.strip_variants()
        os.environ["FAKE_FAIL"] = "gen"
        with self.assertRaisesRegex(numerics.NumericsError, "^ref_tool exited with code 6 "):
            self.run_job()


class KvTypeRouteTest(NumericsBase):
    """The K/V type of an arm is read from the planned argv, where its `config_patch` is already."""

    def test_an_arm_whose_config_patch_sets_the_kv_type_gives_ctk_and_ctv_of_it(self):
        base = arms.plan_launch(self.spec(name="base"), os.path.join(self.work, "a"), self.cfg, self.root, None)
        arm = arms.plan_launch(self.spec(name="kv", config_patch=kv_patch("q8_0")), os.path.join(self.work, "b"), self.cfg, self.root, None)
        args, env = numerics.ref_args(base, arm, "kv")
        self.assertEqual(args[:4], ["--ctk", "q8_0", "--ctv", "q8_0"])
        self.assertEqual(args[args.index("--fa") + 1], "on")  # llama-server needs flash attention for a quantized K/V cache, and the adapter adds it
        self.assertEqual(numerics.ref_args(base, base)[0], ["--repack", "on"])  # the configured type is f16: ref_tool's own; the launch has no `-nr`: llama-server repacks

    def test_the_configured_kv_type_of_the_launcher_is_the_arms_when_the_patch_says_nothing(self):
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "q4_0"
        arm = arms.plan_launch(self.spec(name="kv"), os.path.join(self.work, "b"), self.cfg, self.root, None)
        self.assertEqual(numerics.ref_args(arm, arm)[0][:4], ["--ctk", "q4_0", "--ctv", "q4_0"])


class KvTypeRouteWithDraftsTest(NumericsBase):
    """The K/V type route for a model that stores an MTP head: the drafts are on with a `spec`, which a model with nothing to draft with is refused."""

    MODEL_METADATA = {"llama.nextn_predict_layers": 1}

    def test_a_quantized_kv_arm_of_a_model_with_mtp_drafts_is_measured_and_its_draft_kv_flags_are_not_compared(self):
        """The adapter writes `-ctkd T -ctvd T` itself when the target's K/V is not f16 and drafts are on, so every K/V arm of an MTP model differs from its f16
        base in those two flags and in no way the arm could avoid (`check_additions` forbids adding them by hand). They are the draft's cache, not the target's."""
        options = {"max_context": CONTEXT, "spec": 3}
        base = arms.plan_launch(self.spec(name="base", options=options), os.path.join(self.work, "a"), self.cfg, self.root, None)
        arm = arms.plan_launch(self.spec(name="kv", options=options, config_patch=kv_patch("q8_0")), os.path.join(self.work, "b"), self.cfg, self.root, None)
        self.assertIn("draft-mtp", arm["argv"])  # drafts are on (the real launch of the adapter with the option `spec`)
        self.assertEqual(arm["argv"][-4:], ["-ctkd", "q8_0", "-ctvd", "q8_0"])
        self.assertNotIn("-ctkd", base["argv"])
        args, env = numerics.ref_args(base, arm, "kv")
        self.assertEqual(args[:4], ["--ctk", "q8_0", "--ctv", "q8_0"])
        # nothing of the draft's cache goes to ref_tool; the draft length 3 is a verification batch of 4; the launch has no `-nr`
        self.assertEqual((args[4:], env), (["--fa", "on", "--window", "4", "--repack", "on"], arm["env_set"]))
        self.assertEqual(numerics.ref_args(arm, arm, "kv")[0], args)


class RunBase(NumericsBase):
    def setUp(self):
        super().setUp()
        self.plan()

    def hold_spy(self) -> list:
        """Patch `series.gpu_hold` to log when it is entered and left, with how many ref_tool calls had been made; returns the log."""
        entered = []
        real = series.gpu_hold

        @contextlib.contextmanager
        def spy(*args, **kwargs):
            entered.append(("in", len(self.fake_calls())))
            with real(*args, **kwargs):
                yield
            entered.append(("out", len(self.fake_calls())))

        patch = mock.patch.object(series, "gpu_hold", spy)
        patch.start()
        self.addCleanup(patch.stop)
        return entered

    def guard_for(self):
        return numerics.memory_guard(rules.DEFAULTS["guard"], self.root, self.notes.append)

    def rerun(self) -> dict:
        return self.run_job()

    def read(self, name: str):
        return read_json(self.directory(name))


class ProveTest(NumericsBase):
    """`prove`: the numerics of one arm against one base in the caller's own process (a step of `improve`, which is a job already), with the CPU reference of an earlier plan taken when it is the same."""

    NAME = "numerics-improve-r1-best"

    def spec(self, name: str, shift: float, **fields) -> arms.ArmSpec:
        return arms.ArmSpec(**{"name": name, "model_id": self.model_id, "engine": "llama-vulkan", "options": self.arm_options(), "extra_argv": [], "env": {}, "workloads": ["u2"],
                               "config_patch": {"llama": {"llama-vulkan": {"env": {"FAKE_SHIFT": str(shift)}}}}, **fields})

    def prove(self, name: str = NAME, shift: float = 0.1, c: Campaign | None = None, **fields) -> dict:
        return numerics.prove(c or self.c, self.cfg, self.spec("base", 0.1), self.spec("improve-r1-best", shift, **fields), name, FAST_RULES, root=self.root, note=self.notes.append)

    def another(self, slug: str = "t2") -> Campaign:
        """Another campaign of the model's file as it is now, with the phases before the numerics closed."""
        c = Campaign.create(paths.campaign_root(), self.model, "Q8_0", CONTEXT, slug)
        c.record_files(self.model_files())
        self.open_phase("numerics", c)
        return c

    def cpu_steps(self, before: int) -> list:
        """The CPU steps of `ref_tool` after its first `before` calls."""
        return [kind for kind in self.kinds()[before:] if kind[0] == "cpu"]

    MADE = [("cpu", "gen"), ("cpu", "score")]  # the CPU steps of a plan that makes its reference
    TAKEN = ("THINKING.json", "ids.jsonl", "ref-gen.tsv", "ref.tsv")  # the files of a reference, in the order they are copied

    def test_the_arm_is_judged_against_the_base_in_a_plan_of_its_own_and_no_phase_starts(self):
        found = self.prove()
        self.assertTrue(found["arms"]["improve-r1-best"]["pass"])
        self.assertEqual(found, read_json(self.directory("NUMERICS.json", name=self.NAME)))
        self.assertEqual((self.submitted, self.stato()["phases"]["numerics"]["status"]), ([], "pending"))
        sentence = numerics.figures_sentence(found, "improve-r1-best")
        self.assertRegex(sentence, r"^mean KL20 [\d.]+ against the base's [\d.]+ \(1\.000 times, at most 1\.\d+\), top-1 [\d.]+ % against [\d.]+ %$")

    def test_an_arm_that_is_far_does_not_pass_and_its_sentence_is_the_gates_reasons(self):
        found = self.prove(shift=0.5)
        self.assertFalse(found["arms"]["improve-r1-best"]["pass"])
        self.assertIn("times the baseline's", numerics.figures_sentence(found, "improve-r1-best"))

    def test_a_proof_that_is_there_is_not_made_again_and_one_of_another_arm_is_refused(self):
        found = self.prove()
        calls = len(self.fake_calls())
        self.assertEqual(self.prove(), found)
        self.assertEqual(len(self.fake_calls()), calls)
        with self.assertRaisesRegex(numerics.NumericsError, "is the plan of other arms"):
            self.prove(shift=0.5)

    def test_the_reference_of_an_earlier_plan_of_the_model_is_taken_and_one_of_another_tool_is_not(self):
        self.prove()
        self.assertEqual(self.kinds()[:2], [("cpu", "gen"), ("cpu", "score")])
        before = len(self.fake_calls())
        self.prove("numerics-improve-r2-best")
        self.assertEqual([kind for kind in self.kinds()[before:] if kind[0] == "cpu"], [])  # two CPU steps, which are hours for a large model, are not made again
        self.assertTrue(any(self.directory(name=self.NAME) in note for note in self.notes), self.notes)
        self.assertEqual(slurp(self.directory("ref.tsv", name="numerics-improve-r2-best")), slurp(self.directory("ref.tsv", name=self.NAME)))
        self.build_again()  # another program's reference
        before = len(self.fake_calls())
        self.prove("numerics-improve-r3-best")
        self.assertEqual([kind for kind in self.kinds()[before:] if kind[0] == "cpu"], [("cpu", "gen"), ("cpu", "score")])
        later = time.time() + 50
        os.utime(self.tool, (later, later))  # the tool was built again and is the same: its time says nothing
        before = len(self.fake_calls())
        self.prove("numerics-improve-r4-best")
        self.assertEqual([kind for kind in self.kinds()[before:] if kind[0] == "cpu"], [])
        self.assertTrue(any("the reference's files are those of %s:" % self.directory(name="numerics-improve-r3-best") in note for note in self.notes), self.notes)  # the engine of now made it, not the other two

    def test_a_reference_that_says_nothing_of_its_engine_is_not_taken(self):
        self.prove()
        os.unlink(self.directory("ENGINE.json", name=self.NAME))
        before = len(self.fake_calls())
        self.prove("numerics-improve-r2-best")
        self.assertEqual([kind for kind in self.kinds()[before:] if kind[0] == "cpu"], [("cpu", "gen"), ("cpu", "score")])

    def test_a_proof_that_another_engine_made_is_not_the_proof_of_this_one(self):
        self.prove()
        self.build_again()
        before = len(self.fake_calls())
        with self.assertRaisesRegex(numerics.NumericsError, r"^ref_tool and the pinned build changed since the run began: .*move that directory away and plan the numerics again: .* --name %s$" % self.NAME):
            self.prove()
        self.assertEqual(len(self.fake_calls()), before)

    def test_a_reference_whose_text_is_of_the_tool_before_is_not_taken(self):
        """The tool was built again, and the plan that has the reference is to make its distributions again on the text that it has: the tool of now would have written another. The plan is refused, so there is
        never a reference of two tools, and nothing is taken from a plan of the tool before, however new its files are."""
        self.prove()
        self.build_again()
        distributions, before = self.directory("ref.tsv", name=self.NAME), len(self.fake_calls())
        os.rename(distributions, distributions + ".x")
        with self.assertRaisesRegex(numerics.NumericsError, r"^ref_tool and the pinned build changed since the run began: ids\.jsonl, ref-gen\.tsv, floor-batch\.tsv"):
            self.prove()
        self.assertEqual((len(self.fake_calls()), os.path.exists(distributions)), (before, False))
        os.rename(distributions + ".x", distributions)
        later = time.time() + 50
        for file in self.TAKEN:
            os.utime(self.directory(file, name=self.NAME), (later, later))  # newer than the tool of now, and not made by it
        self.assertEqual(self.prove("numerics-improve-r2-best")["reference_from"], {})
        self.assertEqual(self.cpu_steps(before), self.MADE)

    def test_a_build_that_was_put_back_with_its_old_times_takes_only_what_it_made(self):
        """No time says that this engine did not make the reference: its files are older than all of it."""
        self.prove()
        first, old = self.engine_now(), time.time() - 1000
        with open(self.backend, "w", encoding="utf-8") as stream:
            stream.write("the build of last week")
        os.utime(self.backend, (old, old))
        other, before = self.another(), len(self.fake_calls())
        self.assertEqual(self.prove(c=other)["reference_from"], {})
        self.assertEqual(self.cpu_steps(before), self.MADE)
        self.put_back(first)
        found = self.prove("numerics-improve-r2-best", c=other)
        self.assertEqual(found["reference_from"], {"reference": self.directory(name=self.NAME)})  # the first campaign's: its own is of the build of last week

    def test_a_reference_of_other_prompts_another_length_or_another_engine_is_not_taken(self):
        self.prove()
        files = ("PLAN.json", "RULES.json", "ENGINE.json")
        plan, frozen, engine = (read_json(self.directory(file, name=self.NAME)) for file in files)
        changed = [{**plan["prompts"][0], "sha256": "0" * 64}, *plan["prompts"][1:]]
        for what, there in (("prompts", ({**plan, "prompts": changed}, frozen, engine)), ("length", (plan, {**frozen, "kl": {**frozen["kl"], "continuation_tokens": 65}}, engine)),
                            ("engine", ({**plan, "base": {**plan["base"], "engine": "llama-hip"}}, frozen, dict.fromkeys(engine, "0" * 64))),  # it has a tool and a build of its own
                            ("the tool alone", (plan, frozen, {**engine, "ref_tool": "0" * 64})), ("the build alone", (plan, frozen, {**engine, "the pinned build": "0" * 64}))):
            with self.subTest(what):
                for file, doc in zip(files, there):
                    fsio.write_json(self.directory(file, name=self.NAME), doc)
                before = len(self.fake_calls())
                self.prove("numerics-improve-r2-best")
                self.assertEqual(self.cpu_steps(before), self.MADE)
                shutil.rmtree(self.directory(name="numerics-improve-r2-best"))  # it has the reference that the next one would make

    def test_the_reference_of_another_campaign_of_the_file_is_taken(self):
        self.assertEqual(self.prove()["reference_from"], {})  # its own
        other, source, before = self.another(), self.directory(name=self.NAME), len(self.fake_calls())
        found, directory = self.prove(c=other), os.path.join(other.dir, self.NAME)
        self.assertEqual(self.cpu_steps(before), [])
        self.assertEqual(len(self.fake_calls()) - before, 4)  # the floor's two runs, the base and the arm are made here
        self.assertEqual((found["reference_from"], read_json(os.path.join(directory, "REFERENCE-FROM.json"))), ({"reference": source}, {"reference": source}))
        for file in self.TAKEN:
            self.assertEqual(slurp(os.path.join(directory, file)), slurp(os.path.join(source, file)))
            self.assertEqual(os.stat(os.path.join(directory, file)).st_mtime_ns, os.stat(os.path.join(source, file)).st_mtime_ns)  # when it was made, and not when it was copied
        for text in (slurp(os.path.join(directory, "NUMERICS.md")), slurp(os.path.join(other.dir, "DIARIO.md")), "\n".join(self.notes)):
            self.assertIn("the reference's files are those of %s: the same model, prompts and tool" % source, text)
        before = len(self.fake_calls())
        with mock.patch.object(shutil, "copy2", side_effect=AssertionError("copied again")):
            self.assertEqual(self.prove(c=other), found)  # the report is made again, and still says where the reference came from
        self.assertEqual(len(self.fake_calls()), before)

    def test_phase_nine_takes_it_too(self):
        def phase_nine(c: Campaign) -> dict:
            numerics.plan(c, self.cfg, *self.files(), FAST_RULES, root=self.root)
            return numerics.run(c, self.cfg, root=self.root, note=self.notes.append)

        self.assertEqual(phase_nine(self.c)["cpu_steps"], "outside the hold")
        other, before = self.another(), len(self.fake_calls())
        self.notes.clear()
        found = phase_nine(other)
        self.assertEqual((self.cpu_steps(before), found["reference_from"]), ([], {"reference": self.directory()}))  # a directory of the plan's own name, in another campaign
        self.assertEqual((found["cpu_steps"], found["mem_available_bytes"]), (None, None))  # no CPU step ran, so nothing was placed
        self.assertFalse(os.path.exists(os.path.join(other.dir, "numerics", "PLACEMENT.json")))
        self.assertFalse([note for note in self.notes if "the CPU steps run" in note], self.notes)
        self.assertIn("No CPU step ran here", slurp(os.path.join(other.dir, "numerics", "NUMERICS.md")))

    def test_a_copy_that_was_cut_is_made_again(self):
        self.prove()
        source = self.directory(name=self.NAME)
        for number, file in enumerate(self.TAKEN):
            with self.subTest(file):
                other = self.another("u%d" % number)
                directory = os.path.join(other.dir, self.NAME)
                with cut_copy(file), self.assertRaises(SystemExit):
                    self.prove(c=other)
                self.assertFalse(os.path.exists(os.path.join(directory, file)))  # a file that was cut is not there under its name
                self.assertFalse(os.path.exists(os.path.join(directory, "ref.tsv")))  # the last one: what is there is no reference yet
                before = len(self.fake_calls())
                self.assertEqual(self.prove(c=other)["reference_from"], {"reference": source})
                self.assertEqual(self.cpu_steps(before), [])
                self.assertEqual([slurp(os.path.join(directory, each)) for each in self.TAKEN], [slurp(os.path.join(source, each)) for each in self.TAKEN])

    def test_a_copy_that_was_cut_and_whose_source_is_gone_is_a_reference_of_the_plans_own(self):
        self.prove()
        source, away = {"reference": self.directory(name=self.NAME)}, os.path.join(self.work, "away")
        for number, (file, taken, made) in enumerate((("THINKING.json", {}, self.MADE), ("ref-gen.tsv", {}, self.MADE),  # the ids are here, and the continuations are not
                                                      ("ref.tsv", source, self.MADE[1:]))):  # the whole text is here: only its distributions are made
            with self.subTest(file):
                other = self.another("u%d" % number)
                with cut_copy(file), self.assertRaises(SystemExit):
                    self.prove(c=other)
                self.assertEqual(numerics.taken_from(os.path.join(other.dir, self.NAME)), source)  # written down before the first copy
                os.rename(self.c.dir, away)
                before = len(self.fake_calls())
                self.assertEqual(self.prove(c=other)["reference_from"], taken)
                self.assertEqual(self.cpu_steps(before), made)
                shutil.rmtree(other.dir)  # it has the reference that the next one would take
                os.rename(away, self.c.dir)

    def test_a_text_that_is_made_again_here_is_the_plans_own(self):
        self.prove()
        other = self.another()
        directory = os.path.join(other.dir, self.NAME)
        self.assertNotEqual(self.prove(c=other)["reference_from"], {})
        shutil.rmtree(self.directory(name=self.NAME))  # there is none to take any more, and the user deletes the continuations here and all that was made from them
        for file in os.listdir(directory):
            if file.startswith(("ref", "floor", "arm")) and file.endswith(".tsv"):
                os.unlink(os.path.join(directory, file))
        before = len(self.fake_calls())
        self.assertEqual(self.prove(c=other)["reference_from"], {})
        self.assertEqual(self.cpu_steps(before), self.MADE)

    def test_what_another_job_made_while_this_one_waited_for_the_hold_is_taken(self):
        self.write_meminfo(avail_kb=3 * (1 << 20) + 10)  # no room beside the launcher's model: the CPU steps are placed in the hold
        self.prove()
        distributions = self.directory("ref.tsv", name=self.NAME)
        os.rename(distributions, distributions + ".x")  # the job of the first campaign, which holds the GPU, is making them
        other, before = self.another(), len(self.fake_calls())
        with waited(lambda: os.rename(distributions + ".x", distributions)):
            found = self.prove(c=other)
        self.assertEqual(self.cpu_steps(before), [])
        self.assertEqual((found["reference_from"], found["cpu_steps"], found["mem_available_bytes"]), ({"reference": self.directory(name=self.NAME)}, None, None))
        self.assertFalse(os.path.exists(os.path.join(other.dir, self.NAME, "PLACEMENT.json")))

    def test_what_is_taken_in_the_hold_is_of_the_engine_of_now(self):
        """The engine is built again while this run waits for the GPU with nothing made: what the one before made is not taken any more, and what the one of now made is."""
        self.prove()
        first = self.engine_now()
        self.build_again()
        now, third = self.engine_now(), self.another("t3")
        self.prove(c=third)
        self.put_back(first)
        distributions = self.directory("ref.tsv", name=self.NAME)
        os.rename(distributions, distributions + ".x")  # the job of the first campaign, which holds the GPU, is making them with the engine that this run begins with
        self.write_meminfo(avail_kb=3 * (1 << 20) + 10)  # the CPU steps are placed in the hold
        other, before = self.another(), len(self.fake_calls())
        with waited(lambda: (os.rename(distributions + ".x", distributions), self.put_back(now))):
            found = self.prove(c=other)
        self.assertEqual((self.cpu_steps(before), found["reference_from"]), ([], {"reference": os.path.join(third.dir, self.NAME)}))
        self.assertEqual(*(read_json(os.path.join(c.dir, self.NAME, "ENGINE.json")) for c in (other, third)))

    def test_a_run_that_took_its_whole_reference_goes_on_only_with_the_engine_that_made_it(self):
        """What was taken is a file of the run like one that was made: an engine that is built again after it stops the run before the card's first step, and before the report when it comes after the last."""
        self.prove()
        engine, taken = self.engine_now(), numerics.take_reference
        for slug, runs in (("u0", 0), ("u4", 4)):  # after the copy, after the four runs on the card
            with self.subTest(runs=runs):
                other, before = self.another(slug), len(self.fake_calls())
                real = numerics.run_ref_tool

                def take_reference(*args):
                    taken(*args)
                    if not runs:
                        self.build_again()

                def run_ref_tool(*args, **kwargs):
                    real(*args, **kwargs)
                    if len(self.fake_calls()) == before + runs:
                        self.build_again()

                with mock.patch.object(numerics, "take_reference", take_reference), mock.patch.object(numerics, "run_ref_tool", run_ref_tool), \
                        self.assertRaisesRegex(numerics.NumericsError, r"^ref_tool and the pinned build changed since the run began: ids\.jsonl, ref-gen\.tsv, ref\.tsv"):
                    self.prove(c=other)
                with self.assertRaisesRegex(numerics.NumericsError, "changed since the run began"):  # and so is the next run, whether a file is missing or not
                    self.prove(c=other)
                self.assertEqual((self.cpu_steps(before), len(self.fake_calls()) - before), ([], runs))
                self.assertFalse(os.path.exists(os.path.join(other.dir, self.NAME, "NUMERICS.json")))
                self.put_back(engine)

    def test_what_a_try_that_was_stopped_left_goes_when_the_whole_reference_is_taken(self):
        other = self.another()
        directory = os.path.join(other.dir, self.NAME)
        with mock.patch.dict(os.environ, {"FAKE_FAIL": "score"}), self.assertRaises(numerics.NumericsError):
            self.prove(c=other)  # stopped in the last CPU step: the text is here, and the log of every step
        self.assertEqual(read_json(os.path.join(directory, "PLACEMENT.json"))["cpu_steps"], "outside the hold")
        self.prove()  # another campaign makes the reference meanwhile
        with cut_copy(self.TAKEN[0]), self.assertRaises(SystemExit):
            self.prove(c=other)
        self.assertFalse(os.path.exists(os.path.join(directory, "PLACEMENT.json")))  # before the first copy: a run after a kill that came after the last one takes nothing
        found = self.prove(c=other)
        self.assertEqual((found["reference_from"], found["cpu_steps"], found["mem_available_bytes"]), ({"reference": self.directory(name=self.NAME)}, None, None))
        self.assertIn("No CPU step ran here", slurp(os.path.join(directory, "NUMERICS.md")))
        for file in self.TAKEN:
            self.assertFalse(os.path.exists(os.path.join(directory, file + ".log")), file)  # the stopped try's: a file that was taken has none here
        self.assertTrue(os.path.exists(self.directory("ref.tsv.log", name=self.NAME)))  # it is beside the original

    def test_a_reference_deleted_after_the_card_scored_its_text_is_made_again_on_that_text(self):
        self.prove()
        other = self.another()
        self.prove(c=other)
        directory = os.path.join(other.dir, self.NAME)
        os.unlink(os.path.join(directory, "ref.tsv"))
        before = len(self.fake_calls())
        found = self.prove(c=other)
        self.assertEqual(self.kinds()[before:], [("cpu", "score")])
        self.assertEqual((found["reference_from"], found["cpu_steps"]), ({"reference": self.directory(name=self.NAME)}, "outside the hold"))  # where the text came from, and where the step ran
        self.assertEqual(self.prove(c=other), found)

    def test_another_file_at_the_same_path_is_not_taken(self):
        self.prove()
        status = os.stat(self.model)
        with open(self.model, "r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            stream.write(b"\1")
        os.utime(self.model, ns=(status.st_atime_ns, status.st_mtime_ns))
        other, before = self.another(), len(self.fake_calls())
        (was,), (now,) = self.stato()["invariants"]["files"], other.state["invariants"]["files"]
        self.assertEqual({key: was[key] for key in ("path", "size", "mtime_ns")}, {key: now[key] for key in ("path", "size", "mtime_ns")})  # only its bytes say that it is another file
        self.assertEqual(self.prove(c=other)["reference_from"], {})
        self.assertEqual(self.cpu_steps(before), self.MADE)

    def test_the_same_file_at_another_path_is_taken(self):
        self.assertEqual(numerics.sha256s([{"path": "b", "sha256": "2"}, {"path": "a", "sha256": "1"}]), ["2", "1"])  # the parts, in the order of the shards
        self.prove()
        path = self.directory("PLAN.json", name=self.NAME)
        doc = read_json(path)
        doc["model"], doc["files"][0]["path"], doc["files"][0]["mtime_ns"] = "/elsewhere/m.gguf", "/elsewhere/m.gguf", 1
        fsio.write_json(path, doc)
        before = len(self.fake_calls())
        self.prove("numerics-improve-r2-best")
        self.assertEqual(self.cpu_steps(before), [])

    def test_a_campaign_that_is_gone_or_unreadable_is_passed_over(self):
        self.prove()
        root = paths.campaign_root()
        for slug, file, text in (("a-junk", "PLAN.json", "{"), ("a-list", "PLAN.json", "[]"), ("a-no-files", "PLAN.json", json.dumps({**read_json(self.directory("PLAN.json", name=self.NAME)), "files": None})),
                                 ("b-junk", "ENGINE.json", "{"), ("b-list", "ENGINE.json", "[]"), ("b-no-tool", "ENGINE.json", '{"the pinned build": "%s"}' % ("0" * 64))):  # the last is of strata-q4
            shutil.copytree(self.c.dir, os.path.join(root, slug))
            with open(os.path.join(root, slug, self.NAME, file), "w", encoding="utf-8") as stream:
                stream.write(text)
        for slug, file in (("a-old", "THINKING.json"), ("b-old", "ENGINE.json")):  # a reference of before that record: it is not whole, or it does not say which engine made it
            shutil.copytree(self.c.dir, os.path.join(root, slug))
            os.unlink(os.path.join(root, slug, self.NAME, file))
        shutil.copytree(self.c.dir, os.path.join(root, "a-lab"))
        os.unlink(os.path.join(root, "a-lab", "stato.json"))  # a directory of the root that is no campaign
        other, real, before = self.another(), numerics.campaign_dirs, len(self.fake_calls())
        self.assertEqual(real(other.dir), [other.dir] + [os.path.join(root, slug) for slug in ("a-junk", "a-list", "a-no-files", "a-old", "b-junk", "b-list", "b-no-tool", "b-old", "t1")])  # its own first, then the others by name
        with mock.patch.object(numerics, "campaign_dirs", lambda first: [os.path.join(root, "a-gone")] + real(first)):  # deleted since it was listed
            self.assertEqual(self.prove(c=other)["reference_from"], {"reference": self.directory(name=self.NAME)})
        self.assertEqual(self.cpu_steps(before), [])

    def test_the_campaigns_own_is_taken_first(self):
        self.prove()
        other = self.another()
        self.prove(c=other)
        found = self.prove("numerics-improve-r2-best", c=other)
        self.assertEqual(found["reference_from"], {"reference": os.path.join(other.dir, self.NAME)})


class RunTest(RunBase):
    def test_a_full_run_writes_the_gate_per_arm_and_resumes_from_its_files(self):
        found = self.run_job()
        doc = self.read("NUMERICS.json")
        self.assertEqual(json.loads(json.dumps(found)), doc)
        self.assertTrue(doc["arms"]["kvq8"]["pass"])
        self.assertFalse(doc["arms"]["kvf16"]["pass"])
        calls = self.fake_calls()
        self.rerun()  # every output exists: no ref_tool call
        self.assertEqual(self.fake_calls(), calls)

    def test_reference_steps_are_the_cpu_steps_of_any_caller_in_any_directory_and_say_its_label(self):
        """What `numerics-run` and `duel-run` share: the ids, the reference's continuations and its distributions, for a model, a directory and a
        continuation length they are given."""
        doc = self.read("PLAN.json")
        scratch = os.path.join(self.work, "steps")
        os.makedirs(scratch)
        statuses = []
        with mock.patch.object(jobs, "set_status", statuses.append):
            rows = numerics.reference_steps("duel", self.tool, doc["model"], numerics.cpu_server_argv(doc["base"]["argv"]), numerics.load_prompts(doc["prompts"]),
                                            scratch, 5, self.guard_for(), self.notes.append)
        self.assertEqual([row["file"] for row in rows], list(FEW_PROMPTS))
        self.assertTrue(all(len(row["cont"]) == 5 for row in rows))
        self.assertEqual(sorted(os.listdir(scratch)), sorted(["ids.jsonl", "ids.jsonl.log", "THINKING.json", "gen-in.tsv", "ref-gen.tsv", "ref-gen.tsv.log", "score-in.tsv",
                                                              "ref.tsv", "ref.tsv.log"]))
        self.assertEqual(self.kinds(), [("cpu", "gen"), ("cpu", "score")])
        self.assertEqual({line.split("\t")[1] for line in slurp(os.path.join(scratch, "gen-in.tsv")).splitlines()}, {"5"})
        said = [note for note in self.notes if note.startswith(("duel:", "numerics:"))]
        self.assertEqual(len(said), 4)  # the ids, what the template says about thinking, the continuations, the distributions
        self.assertIn("duel: thinking is turned off with enable_thinking=false", said)
        self.assertTrue(all(note.startswith("duel: ") for note in said), said)
        self.assertEqual(statuses, ["duel: the ids", "duel: the reference's continuations", "duel: the reference's distributions"])
        again = numerics.reference_steps("duel", self.tool, doc["model"], numerics.cpu_server_argv(doc["base"]["argv"]), numerics.load_prompts(doc["prompts"]),
                                         scratch, 5, self.guard_for(), self.notes.append)
        self.assertEqual(again, rows)
        self.assertEqual(len(self.fake_calls()), 2)  # every file exists: nothing runs again

    def test_an_empty_continuation_of_the_reference_names_its_prompt(self):
        doc = self.read("PLAN.json")
        scratch = os.path.join(self.work, "steps")
        os.makedirs(scratch)
        os.environ["FAKE_EMPTY_GEN"] = "math"
        with self.assertRaisesRegex(numerics.NumericsError, r"math\.txt: the reference wrote an empty continuation"):
            numerics.reference_steps("duel", self.tool, doc["model"], numerics.cpu_server_argv(doc["base"]["argv"]), numerics.load_prompts(doc["prompts"]),
                                     scratch, 5, None, self.notes.append)

    def test_the_arm_that_is_the_bases_numbers_has_a_ratio_of_one_and_the_far_one_fails_on_the_mean(self):
        self.run_job()
        doc = self.read("NUMERICS.json")
        self.assertEqual((doc["arms"]["kvq8"]["ratio"], doc["arms"]["kvq8"]["p95_ratio"], doc["arms"]["kvq8"]["reasons"]), (1.0, 1.0, []))
        far = doc["arms"]["kvf16"]
        self.assertGreater(far["ratio"], 1.1)
        self.assertTrue(any("mean KL20" in reason for reason in far["reasons"]))

    def test_the_files_of_the_run_and_what_each_is_made_by(self):
        self.run_job()
        for name in ("ids.jsonl", "gen-in.tsv", "ref-gen.tsv", "score-in.tsv", "ref.tsv", "floor-batch.tsv", "floor-decode.tsv", "arm-base.tsv",
                     "arm-kvq8.tsv", "arm-kvf16.tsv", "NUMERICS.json", "NUMERICS.md", "ids.jsonl.log", "ref.tsv.log", "arm-kvf16.tsv.log"):
            self.assertTrue(os.path.exists(self.directory(name)), name)
        self.assertEqual(os.path.exists(self.directory("ref.tsv.part")), False)
        self.assertEqual(self.kinds(), [("cpu", "gen"), ("cpu", "score"), ("gpu", "score"), ("gpu", "score1"), ("gpu", "score1"), ("gpu", "score1"),
                                        ("gpu", "score1")])

    def test_ids_json_has_the_prompts_ids_and_the_references_continuation(self):
        self.run_job()
        with open(self.directory("ids.jsonl"), encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        self.assertEqual([row["file"] for row in rows], list(FEW_PROMPTS))
        self.assertEqual([row["name"] for row in rows], [os.path.splitext(file)[0] for file in FEW_PROMPTS])
        with open(os.path.join(workloads.PROMPT_DIR, "quick.txt"), encoding="utf-8") as stream:
            self.assertEqual(rows[0]["ids"], tokens("<user>%s<end><assistant>" % stream.read()))
        self.assertTrue(all(len(row["cont"]) == 64 for row in rows))  # the rule's continuation_tokens
        with open(self.directory("score-in.tsv"), encoding="utf-8") as stream:
            first = stream.readline().rstrip("\n").split("\t")
        self.assertEqual((first[0], first[1], first[4]), ("quick", "0", "0"))
        self.assertEqual(first[3], ",".join(str(token) for token in rows[0]["cont"]))

    def test_each_run_has_the_arms_own_flags_and_the_floor_has_the_defaults_and_the_bases_experts(self):
        self.run_job()
        by_kind = self.fake_calls()
        gen, ref, floor_batch, floor_decode, base, kvq8, kvf16 = by_kind
        self.assertEqual([self.option(call, "--mode") for call in (floor_batch, floor_decode)], ["score", "score1"])
        for call in (floor_batch, floor_decode):
            self.assertEqual(call["args"][:6], ["--model", self.read("PLAN.json")["model"], "--dev", "gpu", "--mode", call["args"][5]])
            self.assertEqual([self.option(call, name) for name in ("--ctk", "--ctv", "--fa", "--ubatch", "--cpu-moe", "--repack", "--window")], [None, None, None, None, "3", "on", None])
        self.assertEqual([self.option(base, name) for name in ("--ctk", "--fa", "--cpu-moe")], [None, None, "3"])
        self.assertEqual([self.option(kvq8, name) for name in ("--ctk", "--ctv", "--fa", "--cpu-moe")], ["q8_0", "q8_0", "on", "3"])
        self.assertEqual([self.option(kvf16, name) for name in ("--ctk", "--cpu-moe")], [None, "3"])
        self.assertEqual([call["env"]["FAKE_SHIFT"] for call in (floor_batch, floor_decode, base, kvq8, kvf16)], ["0.1", "0.1", "0.1", "0.1", "0.5"])
        for call in (gen, ref):
            self.assertEqual([self.option(call, name) for name in ("--dev", "--ctk", "--cpu-moe", "--repack", "--think")], ["cpu", None, None, None, None])  # the CPU reference: no repack
        self.assertEqual(self.option(gen, "--in"), self.directory("gen-in.tsv"))
        self.assertEqual(self.option(ref, "--in"), self.directory("score-in.tsv"))

    def test_ref_tool_is_not_given_a_topk_so_every_row_has_the_same_width(self):
        self.run_job()
        self.assertTrue(all("--topk" not in call["args"] for call in self.fake_calls()))

    def test_the_three_cpu_steps_carry_the_variables_that_hide_the_gpus_and_the_gpu_steps_do_not(self):
        self.run_job()
        calls = self.fake_calls()
        for call in calls[:2]:
            self.assertEqual({name: call["env"][name] for name in CPU_VALUES}, CPU_VALUES)
        for call in calls[2:]:
            self.assertEqual({name: call["env"][name] for name in CPU_VALUES}, {name: None for name in CPU_VALUES})
        ids_env = read_log_lines(self.directory("ids.jsonl.log"), "CPUENV")
        self.assertEqual(ids_env, [CPU_VALUES])
        self.assertEqual(numerics.CPU_ONLY_ENV, CPU_VALUES)

    def test_the_ids_server_is_the_base_arms_command_line_on_the_cpu_only(self):
        self.run_job()
        (argv,) = read_log_lines(self.directory("ids.jsonl.log"), "ARGV")
        plan_argv = self.read("PLAN.json")["base"]["argv"][1:]
        self.assertEqual(argv[-10:], ["--device", "none", "-ngl", "0", "--no-repack", "--no-warmup", "-c", "8192", "-cram", "0"])
        self.assertNotIn("--n-cpu-moe", argv)
        self.assertEqual(argv[:argv.index("--port")], plan_argv[:plan_argv.index("--port")])
        self.assertFalse(listening(int(argv[argv.index("--port") + 1])))  # stopped by its group

    def test_the_gpu_is_held_for_the_gpu_steps_only(self):
        entered = []
        real = series.gpu_hold

        @contextlib.contextmanager
        def spy(*args, **kwargs):
            entered.append(("in", len(self.fake_calls()), args[2]))
            with real(*args, **kwargs):
                yield
            entered.append(("out", len(self.fake_calls())))

        with mock.patch.object(series, "gpu_hold", spy):
            self.run_job()
        self.assertEqual(entered, [("in", 2, "numerics of t1"), ("out", 7)])  # after the two CPU runs, around the five GPU ones
        with mock.patch.object(series, "gpu_hold", spy):
            self.rerun()
        self.assertEqual(len(entered), 2)  # nothing is missing: the GPU is not asked for

    LOST = "the launcher holds no GPU reservation for this command any more (test)"

    def losing_hold(self, after_calls: int):
        """(the holds that were taken, the patches): `series.gpu_hold` yields a `launcher.Hold`, and the tool marks it lost once it has made `after_calls` calls, as the renewal
        thread does when the launcher answers a renewal that it holds no such reservation."""
        holds = []
        real_hold, real_run = series.gpu_hold, numerics.run_ref_tool

        @contextlib.contextmanager
        def holding(*args, **kwargs):
            with real_hold(*args, **kwargs):
                holds.append(launcher.Hold("r1"))
                yield holds[-1]

        def run_ref_tool(*args, **kwargs):
            out = real_run(*args, **kwargs)
            if len(self.fake_calls()) == after_calls:
                holds[0].why = self.LOST
                holds[0].lost.set()
            return out

        return holds, (mock.patch.object(series, "gpu_hold", holding), mock.patch.object(numerics, "run_ref_tool", run_ref_tool))

    def test_a_reservation_lost_between_the_gpu_runs_stops_the_run_before_the_next_one_and_the_next_run_goes_on_from_the_files(self):
        """The launcher drops the reservation of a job that lives (it restarted, or a ttl ran out): the next request that it gets loads a model beside the run, and the card
        that the next GPU run waits for is not free. The run stops where it asks, with the files of the runs made kept."""
        holds, (hold_patch, tool_patch) = self.losing_hold(after_calls=4)  # the two CPU runs, then the floor in one batch and the floor token by token
        with hold_patch, tool_patch, self.assertRaises(launcher.LauncherError) as raised:
            self.run_job()
        self.assertEqual((raised.exception.status, raised.exception.code), (409, "reservation_lost"))
        self.assertIn(self.LOST, str(raised.exception))
        self.assertEqual(len(self.fake_calls()), 4)  # the third GPU run did not start
        self.assertFalse(os.path.exists(self.directory("NUMERICS.json")))
        self.run_job()  # a new reservation: the three runs that are missing
        self.assertEqual(len(self.fake_calls()), 7)
        self.assertTrue(os.path.exists(self.directory("NUMERICS.json")))

    def test_a_reservation_lost_during_the_cpu_steps_inside_the_hold_stops_between_them(self):
        """A model of a size that does not fit beside the launcher's own is made inside the hold (`PLACEMENT.json`): the CPU steps are three, and the launcher is asked between."""
        with mock.patch.object(numerics, "placement", return_value={"cpu_steps": numerics.INSIDE, "mem_available_bytes": 1, "model_bytes": 2}):
            holds, (hold_patch, tool_patch) = self.losing_hold(after_calls=1)  # the continuations are made, the distributions are not
            with hold_patch, tool_patch, self.assertRaises(launcher.LauncherError):
                self.run_job()
        self.assertEqual(self.kinds(), [("cpu", "gen")])
        self.assertFalse(os.path.exists(self.directory("ref.tsv")))

    def test_the_card_is_waited_for_before_each_gpu_run(self):
        waits = []
        real = series.wait_for_card
        with mock.patch.object(series, "wait_for_card", lambda root, note: (waits.append(len(self.fake_calls())), real(root, note))[1]):
            self.run_job()
        self.assertEqual(waits, [2, 3, 4, 5, 6])

    def test_a_card_that_does_not_become_free_stops_the_run_with_the_cpu_files_kept_and_the_hold_let_go(self):
        self.write_vram(21_000_000_000)
        with self.assertRaisesRegex(series.SeriesError, "card not free"):
            self.run_job()
        self.assertEqual(self.kinds(), [("cpu", "gen"), ("cpu", "score")])
        self.assertTrue(self.lock_is_free())
        self.write_vram(700_000_000)
        self.rerun()
        self.assertEqual(len(self.fake_calls()), 7)

    def test_a_failed_run_is_continued_where_it_stopped(self):
        os.environ["FAKE_FAIL"] = "score1"
        with self.assertRaisesRegex(numerics.NumericsError, "ref_tool exited with code 6"):
            self.run_job()
        self.assertTrue(self.lock_is_free())
        for name in ("ids.jsonl", "ref-gen.tsv", "ref.tsv", "floor-batch.tsv"):
            self.assertTrue(os.path.exists(self.directory(name)), name)
        for name in ("floor-decode.tsv", "arm-base.tsv", "NUMERICS.json"):
            self.assertFalse(os.path.exists(self.directory(name)), name)
        before = len(self.fake_calls())
        del os.environ["FAKE_FAIL"]
        self.rerun()
        self.assertEqual(self.kinds()[before:], [("gpu", "score1")] * 4)  # the floor's token by token run and the three arms: nothing before them again
        self.assertTrue(os.path.exists(self.directory("NUMERICS.json")))

    def test_a_job_killed_in_a_tool_leaves_no_partial_file_for_the_next_run_to_take(self):
        os.environ["FAKE_HANG"] = "score"
        os.environ["FAKE_PIDS"] = os.path.join(self.work, "pids.json")
        threading.Thread(target=lambda: (self.wait_for_file(os.environ["FAKE_PIDS"]), os.kill(os.getpid(), signal.SIGTERM)), daemon=True).start()
        with jobs.sigterm_unwinds():
            with self.assertRaises(SystemExit):
                self.run_job()
        self.assertFalse(os.path.exists(self.directory("ref.tsv")))
        self.assertFalse(os.path.exists(self.directory("ref.tsv.part")))
        self.assertTrue(os.path.exists(self.directory("ref-gen.tsv")))  # the step before it is kept

    def test_the_references_empty_continuation_is_an_error_naming_the_prompt_file(self):
        os.environ["FAKE_EMPTY_GEN"] = "quick"
        with self.assertRaisesRegex(numerics.NumericsError, r"^quick\.txt: the reference wrote an empty continuation \(the model ended at once\)"):
            self.run_job()
        self.assertEqual(self.kinds(), [("cpu", "gen")])  # and nothing was scored
        self.assertFalse(os.path.exists(self.directory("ref.tsv")))

    def test_the_report_is_made_again_from_the_files_at_every_run(self):
        self.run_job()
        os.unlink(self.directory("NUMERICS.json"))
        os.unlink(self.directory("NUMERICS.md"))
        calls = self.fake_calls()
        self.rerun()
        self.assertEqual(self.fake_calls(), calls)
        self.assertTrue(os.path.exists(self.directory("NUMERICS.json")) and os.path.exists(self.directory("NUMERICS.md")))

    def test_numerics_json_has_the_floor_the_base_and_a_gate_for_each_arm_and_no_infinity(self):
        self.run_job()
        text = slurp(self.directory("NUMERICS.json"))
        self.assertNotIn("Infinity", text)
        self.assertNotIn("NaN", text)
        doc = json.loads(text)
        self.assertEqual(sorted(doc), ["arms", "base", "base_name", "cpu_steps", "floor", "floor_gate", "limits_changed", "mem_available_bytes", "model_bytes", "reference_from", "thinking"])
        self.assertEqual(doc["reference_from"], {})  # made here
        self.assertEqual(doc["base_name"], "base")
        self.assertEqual(sorted(doc["floor"]), ["batch", "decode", "mean", "p95", "top1"])
        self.assertGreater(doc["floor"]["top1"], 90)
        self.assertEqual(doc["floor"]["mean"], (doc["floor"]["batch"]["mean"] + doc["floor"]["decode"]["mean"]) / 2)
        summary_keys = ["first", "flips", "max", "mean", "median", "n", "outside_mass", "p95", "ref_outside_mass", "target_lp_change", "top1"]
        self.assertEqual(sorted(doc["floor"]["batch"]), summary_keys)
        self.assertEqual(sorted(doc["base"]), sorted(summary_keys + ["floor", "parts"]))
        self.assertEqual(doc["base"]["floor"], "within")
        self.assertEqual(list(doc["arms"]), ["kvq8", "kvf16"])
        for gate in doc["arms"].values():
            self.assertEqual(set(gate), {"pass", "reasons", "ratio", "p95_ratio", "top1_points", "flips", "paired", "floor", "arm", "base", "limits", "spread", "within_noise", "exact",
                                         "parts"})
        self.assertEqual(doc["arms"]["kvq8"]["base"], {key: value for key, value in doc["base"].items() if key not in ("floor", "parts")})

    def test_the_points_are_the_runs_against_the_reference_over_the_rules_ids(self):
        self.run_job()
        ref = kl.read_rows(self.directory("ref.tsv"))
        lengths = {row["name"]: len(row["ids"]) for row in (json.loads(line) for line in slurp(self.directory("ids.jsonl")).splitlines())}
        points = kl.positions(ref, kl.read_rows(self.directory("arm-base.tsv")), lengths, 1.0)
        doc = self.read("NUMERICS.json")
        self.assertEqual(doc["base"]["mean"], kl.summary(points)["mean"])
        self.assertEqual(doc["base"]["n"], len(FEW_PROMPTS) * 63)  # 64 tokens of continuation: 63 rows after the first-token row

    def test_the_rules_are_frozen_by_the_first_run_and_an_edit_after_it_is_refused(self):
        self.run_job()
        self.assertTrue(os.path.exists(self.directory("RULES.lock")))
        self.assertIn("numerics rules frozen", slurp(os.path.join(self.c.dir, "DIARIO.md")))
        with open(self.directory("RULES.json"), "a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(rules.RulesError, "rules changed after the first arm"):
            self.rerun()

    def test_the_journal_says_what_the_report_found(self):
        self.run_job()
        diary = slurp(os.path.join(self.c.dir, "DIARIO.md"))
        self.assertRegex(diary, r"numerics: base base mean KL20 [0-9.]+ \(floor [0-9.]+, within\)")
        self.assertIn("kvq8: PASS, ratio 1.000", diary)
        self.assertRegex(diary, r"kvf16: FAIL: the mean KL20 is [0-9.]+ times the baseline's")


class EngineRecordTest(RunBase):
    """`ENGINE.json`. A job of hours goes on from its files, and `bump adopt` may move the pin between two of its runs: the reference and the floor of the old engine beside the arms of the new one give a
    PASS or a FAIL for a pair that never ran, and the campaign's `adopt` reads it."""

    MADE = ("ids.jsonl", "ref-gen.tsv", "ref.tsv", "floor-batch.tsv")

    def stop_after_the_first_floor(self) -> int:
        """A run that stops after the CPU reference and the floor in one batch; returns how many calls of ref_tool there have been."""
        os.environ["FAKE_FAIL"] = "score1"
        with self.assertRaisesRegex(numerics.NumericsError, "ref_tool exited with code 6"):
            self.run_job()
        del os.environ["FAKE_FAIL"]
        self.assertEqual([os.path.exists(self.directory(file)) for file in self.MADE + ("floor-decode.tsv",)], [True] * 4 + [False])
        return len(self.fake_calls())

    def test_the_record_is_the_content_of_the_tool_and_of_every_library_of_the_pinned_build(self):
        self.run_job()
        with open(self.tool, "rb") as stream:
            tool = hashlib.sha256(stream.read()).hexdigest()
        self.assertEqual(self.read("ENGINE.json"), {"ref_tool": tool, "the pinned build": variants.identity("llama", {"server_bin": self.library})})

    def test_a_run_that_would_go_on_with_another_engine_is_refused_and_says_to_plan_again(self):
        before = self.stop_after_the_first_floor()
        self.build_again()
        with self.assertRaisesRegex(numerics.NumericsError, r"^ref_tool and the pinned build changed since the run began: ids\.jsonl, ref-gen\.tsv, ref\.tsv, floor-batch\.tsv of \S+/numerics were made by another "
                                                            r"engine than the one that is there now, .*; move that directory away and plan the numerics again: scripts/overgear numerics t1 --base "):
            self.run_job()
        self.assertEqual((len(self.fake_calls()), os.path.exists(self.directory("NUMERICS.json"))), (before, False))
        os.rename(self.directory(), self.directory(name="numerics-old"))  # what it says to do
        self.plan()
        self.assertTrue(self.run_job()["arms"]["kvq8"]["pass"])
        self.assertEqual(len(self.fake_calls()), before + 7)  # nothing of the old engine was taken

    def test_a_build_put_back_with_its_old_times_is_another_engine_and_one_that_was_built_again_the_same_is_not(self):
        before = self.stop_after_the_first_floor()
        with open(self.backend, "w", encoding="utf-8") as stream:
            stream.write("the build of last week")
        old = time.time() - 1000
        os.utime(self.backend, (old, old))  # older than the tool and than every file of the run: no time says that it changed
        with self.assertRaisesRegex(numerics.NumericsError, "^the pinned build changed since the run began: "):
            self.run_job()
        self.assertEqual(len(self.fake_calls()), before)
        with open(self.backend, "w", encoding="utf-8") as stream:
            stream.write("x")  # the bytes that the run began with, written now
        self.run_job()
        self.assertEqual(self.kinds()[before:], [("gpu", "score1")] * 4)

    def test_an_engine_that_is_built_again_while_the_run_lives_stops_it_before_its_next_step_and_before_the_report(self):
        real = numerics.run_ref_tool
        for name, steps in (("numerics-a", 1), ("numerics-b", 4), ("numerics-c", 7)):  # between two CPU steps, between two runs on the card, after the last one
            with self.subTest(steps=steps):
                self.plan(name=name)
                last = len(self.fake_calls()) + steps

                def run_ref_tool(*args, **kwargs):
                    real(*args, **kwargs)
                    if len(self.fake_calls()) == last:
                        self.build_again("the build that came during " + name)

                with mock.patch.object(numerics, "run_ref_tool", run_ref_tool), self.assertRaisesRegex(numerics.NumericsError, "the pinned build changed since the run began"):
                    numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append, name=name)
                with self.assertRaisesRegex(numerics.NumericsError, "the pinned build changed since the run began.* --name %s$" % name):  # and so is the next run, whether a file is missing or not
                    numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append, name=name)
                self.assertEqual((len(self.fake_calls()), os.path.exists(self.directory("NUMERICS.json", name=name))), (last, False))

    def test_a_first_step_that_failed_left_no_file_and_the_engine_that_was_mended_makes_it(self):
        with mock.patch.object(numerics, "make_ids", side_effect=numerics.NumericsError("llama-server exited before it was ready")), self.assertRaisesRegex(numerics.NumericsError, "exited"):
            self.run_job()
        broken = self.read("ENGINE.json")
        self.build_again()
        self.run_job()
        self.assertNotEqual(self.read("ENGINE.json"), broken)
        self.assertTrue(os.path.exists(self.directory("NUMERICS.json")))

    def test_files_that_say_nothing_of_their_engine_are_refused(self):
        before = self.stop_after_the_first_floor()
        os.unlink(self.directory("ENGINE.json"))
        with self.assertRaisesRegex(numerics.NumericsError, r"/numerics has ids\.jsonl, ref-gen\.tsv, ref\.tsv, floor-batch\.tsv and no ENGINE\.json: nothing says which engine made them, .*plan the numerics again"):
            self.run_job()
        self.assertEqual((len(self.fake_calls()), os.path.exists(self.directory("ENGINE.json"))), (before, False))


class BrokenEngineTest(VariantBase):
    """An update of the system takes a library from under the engine after the plan of the numerics was made, at once or hours into the run. The ids server and `ref_tool` are started by `numerics` itself and
    not by `arms.run_arm`, and all that they say is code 127: the state of the machine, which a batch would write down as the `failed` numerics of a change."""

    BROKEN = r"^Il motore %s non parte dopo l'aggiornamento: manca la libreria libvulkan\.so\.1\.$"

    def setUp(self):
        super().setUp()
        self.lost = os.path.join(self.work, "lost")  # while this file is there the library is gone: the two programs end as the loader ends them
        self.server = self.cfg["llama"]["llama-vulkan"]["server_bin"]
        for path in (self.tool, self.server):
            shebang, rest = slurp(path).split("\n", 1)
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("%s\nif [ -e '%s' ]; then echo 'error while loading shared libraries: libvulkan.so.1' >&2; exit 127; fi\n%s" % (shebang, self.lost, rest))
        self.broken = [self.server]  # the builds that the launcher's look finds without it then, by their servers
        problem = {"part": "libraries", "names": ["libvulkan.so.1"], "changed": ["Mesa da 26.2.4 a 26.3.0"]}
        self.patch(system.Health, "problems", lambda health: {"llama-vulkan": problem} if os.path.exists(self.lost) and health._adapters["llama-vulkan"].server_bin in self.broken else {})

    def plan_anew(self) -> None:
        """The plan with nothing made, and with no other plan beside it whose files a run could take."""
        shutil.rmtree(self.directory(), ignore_errors=True)
        self.plan()

    def run_through_the_update(self, made: int) -> None:
        """A run of the plan in which the library goes once `made` runs of `ref_tool` are done (0 is before its first step, the ids server's) and after which it is back."""
        real, last = numerics.run_ref_tool, len(self.fake_calls()) + made

        def update() -> None:
            if len(self.fake_calls()) == last:
                fsio.write_text(self.lost, "")

        update()
        try:
            with mock.patch.object(numerics, "run_ref_tool", lambda *args, **kwargs: (real(*args, **kwargs), update())):
                self.run_job()
        finally:
            with contextlib.suppress(FileNotFoundError):  # a run that ended before the update came: its own error is what the test says
                os.unlink(self.lost)

    def test_a_step_that_fails_for_a_broken_engine_is_the_machines_error_and_the_next_run_goes_on_once_it_is_mended(self):
        for made, missing in ((0, "ids.jsonl"), (1, "ref.tsv"), (2, "floor-batch.tsv"), (6, "arm-kvf16.tsv")):  # the ids server, the tool on the CPU, its first and its last run on the card
            with self.subTest(missing):
                self.plan_anew()
                before = len(self.fake_calls())
                with self.assertRaisesRegex(arms.EngineBroken, self.BROKEN % "llama-vulkan") as raised:
                    self.run_through_the_update(made)
                self.assertIsInstance(raised.exception, gate.GateError)  # what the batch and `improve` take for the state of the machine
                self.assertEqual([os.path.exists(self.directory(file)) for file in (missing, "NUMERICS.json")], [False, False])
                self.assertTrue(self.run_job()["arms"]["kvq8"]["pass"])
                self.assertEqual(len(self.fake_calls()), before + 7)  # what was made before the update is not made again

    def test_a_step_that_fails_while_the_engine_is_whole_is_an_error_of_the_run(self):
        self.broken.clear()
        for made, said in ((0, "^the ids server exited with code 127 before it was ready: "), (1, r"^ref_tool exited with code 127 \(see its log\): \S+/ref\.tsv\.log "),
                           (2, r"^ref_tool exited with code 127 \(see its log\): \S+/floor-batch\.tsv\.log ")):
            with self.subTest(said):
                self.plan_anew()
                with self.assertRaisesRegex(numerics.NumericsError, said):
                    self.run_through_the_update(made)

    def test_the_builds_looked_at_are_those_of_the_base_and_of_the_arms_and_the_pinned_one_that_the_tool_is_of(self):
        """The plan of a batch has a variant on both sides, and what fails first is the reference, which is the pinned build's."""
        old, new = (self.variant(variant_id)["binaries"]["server_bin"] for variant_id in ("v0", "v1"))
        self.plan(base=self.arm_file("base", 0.1, variant="v0"), arm_files=[self.arm_file("new", 0.1, variant="v1")])
        for server, whose in ((old, "della variante v0"), (new, "della variante v1"), (self.server, "llama-vulkan")):
            self.broken = [server]
            with self.subTest(whose), self.assertRaisesRegex(arms.EngineBroken, self.BROKEN % whose):
                self.run_through_the_update(0)

    def test_a_variant_that_is_gone_when_a_step_fails_does_not_hide_the_steps_own_error(self):
        self.variant("v1")
        self.plan(base=self.arm_file("base", 0.1), arm_files=[self.arm_file("new", 0.1, variant="v1")])
        real = numerics.run_ref_tool
        os.environ["FAKE_FAIL"] = "gen"
        with mock.patch.object(numerics, "run_ref_tool", lambda *args, **kwargs: (shutil.rmtree(variants.variant_dir("v1")), real(*args, **kwargs))):
            with self.assertRaisesRegex(numerics.NumericsError, "^ref_tool exited with code 6 "):
                self.run_job()


class ForcedThinkingTest(NumericsBase):
    """The finding of 2026-12-18 (05, 1; 07, 2), reproduced with the real chat template of Mistral 5 Nano (tests/overgear/fixtures/templates/nemochonk.jinja: no
    `enable_thinking`, `reasoning_effort` with low, high and max). The duel nano2 scored 64 tokens of reasoning for each of 24 prompts and reported them under the names
    `italiano` and `code`. Now the reference is generated past the closing marker, the answer tokens are scored as their own part, and the report says what each part is."""

    TEMPLATE = os.path.join(HERE, "fixtures", "templates", "nemochonk.jinja")

    def files(self) -> tuple:
        def spec(name: str, shift: float) -> str:
            return self.spec_file(name, "--template-file", self.TEMPLATE, options=self.arm_options(), env={"FAKE_SHIFT": str(shift)})

        return spec("base", 0.1), [spec("same", 0.1), spec("far", 0.5)]

    def setUp(self):
        super().setUp()
        self.plan()

    def rows(self) -> list:
        with open(self.directory("ids.jsonl"), encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]

    def record(self) -> dict:
        with open(self.directory("THINKING.json"), encoding="utf-8") as stream:
            return json.load(stream)

    def test_the_reference_is_asked_to_go_on_past_the_closing_marker_and_the_cap_is_the_thought_and_the_answer(self):
        self.run_job()
        record = self.record()
        gen = self.fake_calls()[0]
        self.assertEqual(self.option(gen, "--think"), "%d,%d" % (record["open_id"], record["close_id"]))
        self.assertEqual(self.option(gen, "--answer"), "64")  # the rules' continuation_tokens are now the answer
        self.assertEqual(self.option(gen, "--thought"), str(numerics.THOUGHT_TOKENS_MAX))
        self.assertEqual({line.split("\t")[1] for line in slurp(self.directory("gen-in.tsv")).splitlines()}, {str(numerics.THOUGHT_TOKENS_MAX + 1 + 64)})  # the thought, its marker, the answer
        self.assertTrue(all(option is None for option in (self.option(call, "--think") for call in self.fake_calls()[1:])))  # only the continuation is cut at the marker
        for line in self.notes:
            if "thinking" in line or "thinks" in line:
                break
        else:
            self.fail("the run does not say what the template says about thinking: %s" % self.notes)

    def test_the_requests_that_made_the_ids_carry_no_switch_that_the_template_does_not_have(self):
        self.run_job()
        for body in read_log_lines(self.directory("ids.jsonl.log"), "APPLY") + read_log_lines(self.directory("ids.jsonl.log"), "REQUEST"):
            self.assertEqual(body["chat_template_kwargs"], {})

    def test_every_continuation_is_a_thought_then_the_marker_then_the_answer(self):
        self.run_job()
        record = self.record()
        for row in self.rows():
            cont = row["cont"]
            self.assertEqual(cont[0], record["open_id"], row["name"])
            self.assertEqual(cont.count(record["close_id"]), 1, row["name"])
            self.assertEqual(len(cont) - cont.index(record["close_id"]) - 1, 64, row["name"])  # the answer's tokens, and no more

    def test_the_report_has_the_thought_and_the_answer_as_two_parts_that_make_the_whole(self):
        found = self.run_job()
        scored = found["thinking"]
        self.assertEqual((scored["mode"], scored["open"], scored["close"], scored["thought_prompts"], scored["unfinished"], scored["closed_here"], scored["unanswered"]),
                         ("forced", "[THINK]", "[/THINK]", 6, [], [], []))
        self.assertEqual(scored["positions"]["answer"], 6 * 64)
        self.assertEqual(scored["positions"]["thought"] + scored["positions"]["answer"], found["base"]["n"])
        for run in (found["base"], *found["arms"].values()):
            self.assertEqual(sorted(run["parts"]), ["answer", "thought"])
            self.assertEqual(run["parts"]["answer"]["n"], 6 * 64)
            self.assertEqual(run["parts"]["thought"]["n"] + run["parts"]["answer"]["n"], run["n"] if "n" in run else found["base"]["n"])
        self.assertEqual(json.loads(json.dumps(found)), self.read_json("NUMERICS.json"))

    def read_json(self, name: str):
        return read_json(self.directory(name))

    def test_the_report_names_the_parts_for_what_they_hold_and_never_calls_a_thought_an_answer(self):
        self.run_job()
        text = slurp(self.directory("NUMERICS.md"))
        self.assertIn("## What was scored", text)
        self.assertIn("Thinking cannot be turned off", text)
        self.assertIn("`[THINK]` and `[/THINK]`", text)
        self.assertIn("(`reasoning_effort` takes low, high, max; the prompt carries the template's default)", text)
        self.assertRegex(text, r"\| base \| thought \| \d+ \|")
        self.assertRegex(text, r"\| base \| answer \| 384 \|")
        self.assertNotIn("Thinking is off", text)
        self.assertNotIn("closed by the tool", text)

    def test_every_answer_is_scored_when_no_thought_closes(self):
        """The duel nano3 of 2026-12-18: the thought of 22 of its 24 prompts went past the 1024 tokens, and nothing of their answers was scored."""
        names = [os.path.splitext(file)[0] for file in FEW_PROMPTS]
        os.environ["FAKE_NO_CLOSE"] = ",".join(names)
        found = self.run_job()
        self.assertEqual(self.option(self.fake_calls()[0], "--thought"), "1024")
        self.assertEqual({line.split("\t")[1] for line in slurp(self.directory("gen-in.tsv")).splitlines()}, {"1089"})
        close = self.record()["close_id"]
        self.assertEqual({row["name"]: (row["cont"].index(close), len(row["cont"])) for row in self.rows()}, dict.fromkeys(names, (1024, 1089)))
        scored = found["thinking"]
        self.assertEqual((scored["closed_here"], scored["unfinished"], scored["positions"]), (names, [], {"thought": 6 * 1024, "answer": 6 * 64}))
        words = "the thought of 6 of 6 prompts was closed by the tool after 1024 tokens, and the answer after it is scored"
        for text in (slurp(self.directory("NUMERICS.md")), "\n".join(numerics.summary_lines(found))):
            self.assertIn(words, text)
            self.assertNotIn("not scored", text)

    def test_the_marker_that_the_tool_wrote_is_in_no_change_of_the_references_own_token(self):
        """`target_lp_change` is about the token that the reference chose. In the row of a marker that `ref_tool` wrote, the reference chose another one."""
        os.environ["FAKE_NO_CLOSE"] = "math,code"
        found = self.run_job()
        self.assertEqual(sorted(found["thinking"]["closed_here"]), ["code", "math"])
        ref, first = kl.read_rows(self.directory("ref.tsv")), {row["name"]: len(row["ids"]) - 1 for row in self.rows()}
        for file, summary in (("arm-base.tsv", found["base"]), ("floor-batch.tsv", found["floor"]["batch"]), ("arm-far.tsv", found["arms"]["far"]["arm"])):
            run = kl.read_rows(self.directory(file))
            moved = [mine.lp_target - its.lp_target for name in ref for its, mine in zip(ref[name], run[name]) if its.pos > first[name] and not (name in ("math", "code") and its.pos == first[name] + 1024)]
            self.assertEqual(len(moved), summary["n"] - 2, file)
            self.assertAlmostEqual(summary["target_lp_change"], math.fsum(moved) / len(moved), places=12, msg=file)

    def test_a_thought_that_closes_gives_the_same_reference(self):
        """A model that closes its thoughts in time loses nothing to the limit: its continuations are the same bytes as those of a tool that was given none."""
        self.run_job()
        args = self.fake_calls()[0]["args"]
        self.assertEqual(args[args.index("--thought"):][:2] + args[-2:-1], ["--thought", "1024", "--out"])
        without = [word for index, word in enumerate(args[:-2]) if index not in (args.index("--thought"), args.index("--thought") + 1)]
        again = os.path.join(self.work, "again.tsv")
        numerics.run_ref_tool(self.tool, without, numerics.CPU_ONLY_ENV, again)
        self.assertEqual(slurp(again), slurp(self.directory("ref-gen.tsv")))

    def test_a_thought_that_never_closes_has_no_answer_and_the_report_names_the_prompt(self):
        """The model wrote its end-of-generation token inside the thought: there is nothing after it."""
        os.environ["FAKE_ENDS_IN_THOUGHT"] = "math"
        found = self.run_job()
        self.assertEqual((found["thinking"]["unfinished"], found["thinking"]["closed_here"]), (["math"], []))
        self.assertEqual(found["thinking"]["positions"]["answer"], 5 * 64)
        self.assertIn("**1 prompts never closed their thought, so their answer is not scored:** math.", slurp(self.directory("NUMERICS.md")))

    def test_a_prompt_whose_model_ended_at_the_marker_is_named_and_is_not_among_the_scored(self):
        """The model wrote its end-of-generation token right after the marker, the tool's (`math`) or its own (`code`): the report said that the answer after it was scored."""
        os.environ["FAKE_NO_CLOSE"], os.environ["FAKE_ENDS_AT_MARKER"] = "quick,math", "code,math"
        found = self.run_job()
        scored = found["thinking"]
        self.assertEqual((scored["closed_here"], scored["unanswered"], scored["unfinished"], scored["positions"]["answer"]), (["quick", "math"], ["code", "math"], [], 4 * 64))
        text = slurp(self.directory("NUMERICS.md"))
        words = "the thought of 1 of 6 prompts was closed by the tool after 1024 tokens, and the answer after it is scored"
        self.assertIn(words, text)
        self.assertIn(words, "\n".join(numerics.summary_lines(found)))
        self.assertIn("**2 prompts have no answer, because the model ended right after the closing marker of their thought: code, math.**", text)

    def test_a_prompt_whose_continuation_is_no_thought_is_all_answer(self):
        os.environ["FAKE_NO_THOUGHT"] = "code"
        found = self.run_job()
        self.assertEqual(found["thinking"]["thought_prompts"], 5)
        self.assertEqual(found["thinking"]["unfinished"], [])
        row = next(row for row in self.rows() if row["name"] == "code")
        self.assertEqual(len(row["cont"]), 64)  # the answer's tokens: no wait for a thought that was not begun
        self.assertEqual(found["thinking"]["positions"]["answer"], 5 * 64 + 63)  # the first row of a prompt is never judged

    def test_the_verdicts_judge_all_the_positions_together(self):
        found = self.run_job()
        self.assertTrue(found["arms"]["same"]["pass"])
        self.assertFalse(found["arms"]["far"]["pass"])
        self.assertIn("The verdicts below judge all the positions together", slurp(self.directory("NUMERICS.md")))

    def test_a_context_that_cannot_hold_the_thought_and_the_answer_is_refused_naming_the_prompt(self):
        with mock.patch.object(numerics, "REF_CONTEXT", 100):
            with self.assertRaisesRegex(numerics.NumericsError, r"does not fit|do not fit ref_tool's context of 100"):
                self.run_job()
        self.assertEqual(self.kinds(), [])


class ThinkingOffTest(NumericsBase):
    """A template with a switch is asked to turn thinking off, and a reference that starts with the opening marker anyway is refused."""

    def setUp(self):
        super().setUp()
        self.plan()

    def test_the_continuation_is_the_answer_and_ref_tool_is_not_asked_to_think(self):
        found = self.run_job()
        self.assertEqual(found["thinking"]["mode"], "off")
        self.assertEqual((found["thinking"]["positions"], found["thinking"]["closed_here"]), ({}, []))
        self.assertEqual([self.option(self.fake_calls()[0], name) for name in ("--think", "--answer", "--thought")], [None] * 3)
        self.assertEqual({line.split("\t")[1] for line in slurp(self.directory("gen-in.tsv")).splitlines()}, {"64"})
        text = slurp(self.directory("NUMERICS.md"))
        self.assertIn("Thinking is off: the chat template turns it off (`enable_thinking=false`), and the reference's continuations are answers.", text)
        self.assertEqual(found["base"]["parts"], {})

    def test_a_reference_that_starts_with_the_opening_marker_although_thinking_was_turned_off_is_refused(self):
        os.environ["FAKE_OPEN_FIRST"] = str(tokens("<think>")[1])
        with self.assertRaisesRegex(numerics.NumericsError, r"quick\.txt: the reference's continuation starts with <think> \(id %d\) although the request turned thinking off with "
                                                           r"enable_thinking=false: the template's switch does not turn it off" % tokens("<think>")[1]):
            self.run_job()
        self.assertEqual(self.kinds(), [("cpu", "gen")])  # before the distributions of an answer that was not one are scored for hours


class LimitsTest(NumericsBase):
    """The limits of the gate are the user's, model by model, with the reason. A plan that sets one without a reason is refused; the report shows what each arm was held to."""

    def test_a_limit_that_differs_from_the_default_needs_its_reason(self):
        for rule in ({"kl": {"max_ratio": 1.2}}, {"kl": {"zero_floor_kl_max": 0.05}}, {"kl": {"top1_points": 1.0, "bootstrap": 40}}):
            with self.subTest(rule):
                self.refused(r"differs? from the defaults and the rules say no reason: a limit of the gate is set for a model by the user", rules_=rule)

    def test_the_refusal_names_every_limit_that_was_set(self):
        self.refused(r"kl\.max_ratio, kl\.top1_points differ from the defaults and the rules say no reason", rules_={"kl": {"max_ratio": 1.2, "top1_points": 1.0}})

    def test_a_reason_in_the_notes_lets_the_limit_through_and_the_report_says_both(self):
        self.plan(rules_={"kl": {"bootstrap": 40, "max_ratio": 1.3}, "notes": "this model's own floor-batch and floor-decode differ by 15 %"})
        found = numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(found["limits_changed"], {"rules": {"kl.max_ratio": {"value": 1.3, "default": 1.1}}, "reason": "this model's own floor-batch and floor-decode differ by 15 %"})
        text = slurp(self.directory("NUMERICS.md"))
        self.assertIn("Limits set for this model: kl.max_ratio 1.3 (default 1.1). Reason: this model's own floor-batch and floor-decode differ by 15 %", text)

    def test_a_rule_that_is_not_a_limit_needs_no_reason(self):
        self.plan(rules_={"kl": {"bootstrap": 40, "continuation_tokens": 32, "flip_margin_nats": 1.5}})
        self.assertIsNone(numerics.limits_changed(rules.resolve({"kl": {"flip_margin_nats": 1.5}})))

    def test_the_defaults_have_no_limit_changed_and_the_report_says_nothing_of_it(self):
        self.plan()
        found = numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertIsNone(found["limits_changed"])
        self.assertNotIn("Limits set for this model", slurp(self.directory("NUMERICS.md")))

    def test_the_report_has_each_check_of_each_arm_with_its_limit_and_its_rule(self):
        self.plan()
        found = numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        text = slurp(self.directory("NUMERICS.md"))
        self.assertIn("## The limits", text)
        self.assertIn("| arm | check | value | limit | rule | holds |", text)
        self.assertRegex(text, r"\| kvf16 \| mean \| [0-9.]+ \| <= 1\.1000 \| kl\.max_ratio \| \*\*no\*\* \|")
        self.assertRegex(text, r"\| kvq8 \| top1 \| 0\.0000 \| <= 0\.5000 \| kl\.top1_points \| yes \|")
        self.assertEqual([item["check"] for item in found["arms"]["kvq8"]["limits"]], ["mean", "p95", "top1", "flips"])

    def test_the_report_shows_how_far_apart_the_floors_two_correct_runs_are_and_where_each_arm_lies(self):
        self.plan()
        found = numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        spread = found["arms"]["kvq8"]["spread"]
        self.assertAlmostEqual(spread["mean"], abs(found["floor"]["batch"]["mean"] - found["floor"]["decode"]["mean"]), places=12)
        text = slurp(self.directory("NUMERICS.md"))
        self.assertIn("The file's own two correct runs on the GPU, in one batch and token by token, differ from each other by", text)
        self.assertRegex(text, r"per arm: kvq8 (yes|no), kvf16 (yes|no)\. It is a reading and it decides nothing")

    def test_the_gate_is_tried_on_the_files_own_two_correct_runs_each_as_the_arm_and_as_the_base(self):
        self.plan()
        found = numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(sorted(found["floor_gate"]), ["batch as the arm", "token by token as the arm"])
        for line in found["floor_gate"].values():
            self.assertEqual(sorted(line), ["p95_ratio", "pass", "ratio", "reasons", "top1_points", "within_noise"])
        self.assertEqual(found["floor_gate"]["batch as the arm"]["pass"], numerics.kl.gate(*self.floor_points(), found["floor"], rules.resolve(FAST_RULES)["kl"])["pass"])
        self.assertIn("the gate", slurp(self.directory("NUMERICS.md")).lower())

    def floor_points(self) -> tuple:
        """(floor-batch points, floor-decode points) of the plan's files."""
        rules_kl = rules.resolve(FAST_RULES)["kl"]
        with open(self.directory("ids.jsonl"), encoding="utf-8") as stream:
            lengths = {row["name"]: len(row["ids"]) for row in map(json.loads, stream)}
        ref = kl.read_rows(self.directory("ref.tsv"))
        return tuple(kl.positions(ref, kl.read_rows(self.directory(file)), lengths, rules_kl["flip_margin_nats"], rules_kl["topk"]) for file in ("floor-batch.tsv", "floor-decode.tsv"))

    def test_a_gate_that_fails_the_floors_own_runs_is_said_in_the_report_and_the_journal(self):
        """Gemma-4-26b's numbers (05, 3): its floor-batch, as the arm against its floor-decode, fails the gate with a ratio of 1.154."""
        floor = {"mean": 0.043, "p95": 0.19, "top1": 95.1}
        found = {"base_name": "base", "cpu_steps": "outside the hold", "mem_available_bytes": 1 << 30, "model_bytes": 1 << 30, "reference_from": {}, "floor": floor,
                 "thinking": {"mode": "off", "text": "Thinking is off.", "source": "x", "closed_here": [], "unanswered": []}, "limits_changed": None,
                 "floor_gate": {"batch as the arm": {"pass": False, "reasons": ["the mean KL20 is 1.154 times the baseline's (at most 1.1)"], "ratio": 1.154, "p95_ratio": 1.142,
                                                    "top1_points": -0.2, "within_noise": True},
                                "token by token as the arm": {"pass": True, "reasons": [], "ratio": 0.87, "p95_ratio": 0.88, "top1_points": 0.2, "within_noise": True}},
                 "base": {"n": 10, "mean": 0.04, "median": 0.0, "p95": 0.2, "max": 1.0, "top1": 95.0, "flips": 0, "floor": "within", "parts": {}}, "arms": {}}
        lines = numerics.summary_lines(found)
        self.assertIn("numerics: the gate fails the file's own two correct runs (batch as the arm): FAIL: the mean KL20 is 1.154 times the baseline's (at most 1.1)", lines)
        self.assertFalse(any("token by token as the arm" in line for line in lines))


class ExpertCacheRunTest(NumericsBase):
    """The user's third point: an arm with `--moe-cache-mib` is scored with the cache. The catalog cleared the arm without numerics because ref_tool had no option for it."""

    def setUp(self):
        super().setUp()
        self.cfg["llama"]["llama-vulkan"]["moe_cache"] = True  # the build has the expert cache: the options that start one are the adapter's (`LlamaAdapter.check_options`)

    def spec(self, name: str, shift: float = 0.1, **options) -> str:
        return self.spec_file(name, options=self.arm_options(**options), env={"FAKE_SHIFT": str(shift)})

    def test_an_arm_with_the_cache_is_run_with_the_cache_and_the_base_and_the_floor_without_it(self):
        self.plan(base=self.spec("base"), arm_files=[self.spec("cache", moe_cache_mib=6000, moe_cache_cpu_share=0.5)])
        doc = read_json(self.directory("PLAN.json"))
        self.assertEqual(doc["arms"][0]["args"], ["--cpu-moe", "3", "--moe-cache-mib", "6000", "--moe-cache-cpu-share", "0.5", "--repack", "on"])
        found = numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(sorted(found["arms"]), ["cache"])
        floor_batch, floor_decode, base, cache = self.fake_calls()[2:]
        for call in (floor_batch, floor_decode, base):
            self.assertIsNone(self.option(call, "--moe-cache-mib"))
            self.assertIsNone(self.option(call, "--moe-cache-cpu-share"))
        self.assertEqual((self.option(cache, "--moe-cache-mib"), self.option(cache, "--moe-cache-cpu-share"), self.option(cache, "--dev"), self.option(cache, "--mode")),
                         ("6000", "0.5", "gpu", "score1"))

    def test_a_base_that_has_the_cache_is_run_with_it_and_the_floor_is_not(self):
        self.plan(base=self.spec("base", moe_cache_mib=6000), arm_files=[self.spec("same", moe_cache_mib=6000)])
        numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        floor_batch, floor_decode, base, same = self.fake_calls()[2:]
        self.assertEqual([self.option(call, "--moe-cache-mib") for call in (floor_batch, floor_decode, base, same)], [None, None, "6000", "6000"])

    def test_the_cpu_reference_never_has_the_cache(self):
        self.plan(base=self.spec("base", moe_cache_mib=6000), arm_files=[self.spec("same", moe_cache_mib=6000)])
        numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        for call in self.fake_calls()[:2]:
            self.assertEqual(self.option(call, "--dev"), "cpu")
            self.assertIsNone(self.option(call, "--moe-cache-mib"))

    def test_an_arm_with_a_smaller_ubatch_alone_when_both_hold_every_prompt_is_refused_before_the_reference_is_generated(self):
        self.plan(base=self.spec("base", ubatch=1024), arm_files=[self.spec("ub", ubatch=512)])
        with self.assertRaisesRegex(numerics.NumericsError, r"ub: its ubatch \(512\) and the base's \(1024\) are both at least as long as the longest prompt \(\d+ tokens\)"):
            numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(self.fake_calls(), [])  # the ids exist and no continuation was generated
        self.assertTrue(os.path.exists(self.directory("ids.jsonl")))

    def test_a_small_ubatch_is_measured(self):
        self.plan(base=self.spec("base", ubatch=512), arm_files=[self.spec("ub", ubatch=16)])
        found = numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(sorted(found["arms"]), ["ub"])


class ExpertCacheDraftsRunTest(NumericsBase):
    """The expert cache's run for a model that stores an MTP head: the drafts of the base and of the arm, which a model with nothing to draft with is refused."""

    MODEL_METADATA = {"llama.nextn_predict_layers": 1}

    def setUp(self):
        super().setUp()
        self.cfg["llama"]["llama-vulkan"]["moe_cache"] = True

    def spec(self, name: str, shift: float = 0.1, **options) -> str:
        return self.spec_file(name, options=self.arm_options(**options), env={"FAKE_SHIFT": str(shift)})

    def test_the_drafts_of_the_base_and_the_arm_are_a_window_of_the_arms_own_width_and_the_floor_stays_one_token_at_a_time(self):
        self.plan(base=self.spec("base", spec=1), arm_files=[self.spec("wide", spec=3)])
        numerics.run(self.c, self.cfg, root=self.root, note=self.notes.append)
        floor_batch, floor_decode, base, wide = self.fake_calls()[2:]
        self.assertEqual([self.option(call, "--window") for call in (floor_batch, floor_decode, base, wide)], [None, None, "2", "4"])


class WideBatchTest(NumericsBase):
    """An arm that reads a prompt in wider batches than the base: every prompt of the set is 37 to 141 tokens, one batch in both, so the plan has one more, the beginning of a long text, of the shortest length that the two
    cut differently to the end."""

    def arm(self, name: str, ubatch: int | None, **env) -> arms.ArmSpec:
        return arms.ArmSpec(name=name, model_id=self.model_id, engine="llama-vulkan", options=self.arm_options(**({"ubatch": ubatch} if ubatch else {})), extra_argv=[], env={}, workloads=["u2"],
                            config_patch={"llama": {"llama-vulkan": {"env": env}}} if env else None)

    def prove(self, name: str, base: int | None = 512, wide: int = 1024, rules_: dict | None = None, shared: dict | None = None, **env) -> dict:
        return numerics.prove(self.c, self.cfg, self.arm("base", base, **(shared or {})), self.arm("wide", wide, **(shared or {}), **env), name, {"kl": {"bootstrap": 40}, **(rules_ or {})}, root=self.root, note=self.notes.append)

    def test_the_length_is_the_shortest_over_the_wider_batch_whose_last_batches_differ(self):
        self.assertEqual(numerics.long_tokens(512, [1024]), 1537)  # 512, 512, 512, 1 against 1024, 513
        self.assertEqual(numerics.long_tokens(1024, [2048]), 3073)
        self.assertEqual(numerics.long_tokens(512, [2048]), 2561)
        self.assertEqual(numerics.long_tokens(512, [1024, 2048]), 2561)  # longer than the widest, and different for each
        self.assertEqual(numerics.long_tokens(256, [512]), 769)
        for base, wider in ((512, [1024]), (512, [2048]), (96, [128, 512])):
            found = numerics.long_tokens(base, wider)
            self.assertTrue(all((found - 1) % width != (found - 1) % base for width in wider) and found > max(wider))

    def test_the_plan_of_a_wider_arm_has_the_long_prompt_and_what_it_costs_and_no_other_plan_has(self):
        numerics.write_plan(self.c, self.cfg, self.arm("base", None), [self.arm("same", None, FAKE_SHIFT="0.1"), self.arm("wide", 1024)], FAST_RULES, root=self.root, name="numerics-a")
        doc = read_json(self.directory("PLAN.json", name="numerics-a"))
        self.assertEqual({key: value for key, value in doc["long"]["prompt"].items() if key != "sha256"}, {"file": "long64k.txt", "tokens": 1537, "continuation": 64})  # no `-ub`: ref_tool's 512
        self.assertEqual(len(doc["prompts"]), len(FEW_PROMPTS))
        for words in ("wide (1024)", "the base (512)", "1537 tokens", "1601 tokens more on the CPU"):
            self.assertIn(words, doc["long"]["note"])
        for name, arm in (("numerics-b", self.arm("env", None, FAKE_SHIFT="0.1")), ("numerics-c", self.arm("narrow", 128))):
            numerics.write_plan(self.c, self.cfg, self.arm("base", None), [arm], FAST_RULES, root=self.root, name=name)
            self.assertNotIn("long", read_json(self.directory("PLAN.json", name=name)))

    def test_a_wider_arm_is_measured_on_the_long_prompt_too(self):
        found = self.prove("numerics-a")
        self.assertTrue(found["arms"]["wide"]["pass"])
        calls = self.fake_calls()
        self.assertEqual(self.kinds(), [("cpu", "score"), ("cpu", "gen"), ("cpu", "score"), ("gpu", "score"), ("gpu", "score1"), ("gpu", "score1"), ("gpu", "score1")])  # no continuation of the long one is generated
        with open(self.option(calls[-1], "--in"), encoding="utf-8") as stream:
            read = {line.split("\t")[0]: len(line.split("\t")[2].split(",")) for line in stream}
        self.assertEqual((len(read), read["long64k"]), (len(FEW_PROMPTS) + 1, 1537))
        with open(os.path.join(self.directory(name="numerics-a"), "long", "ids.jsonl"), encoding="utf-8") as stream:
            (row,) = [json.loads(line) for line in stream]
        with open(os.path.join(workloads.PROMPT_DIR, "long64k.txt"), encoding="utf-8") as stream:
            self.assertEqual(row["ids"] + row["cont"], tokens(stream.read())[:1601])  # the text's own next tokens are what is forced
        self.assertEqual((found["long"]["tokens"], found["long"]["positions"], found["long"]["arms"]["wide"]["says"]), (1537, 63, "within"))
        self.assertIn("1537 tokens", slurp(self.directory("NUMERICS.md", name="numerics-a")))
        self.assertIn("on the long prompt (1537 tokens", numerics.figures_sentence(found, "wide"))
        self.assertTrue(any("1601 tokens more" in note for note in self.notes), self.notes)

    def test_an_arm_whose_wide_batch_is_wrong_does_not_pass_even_where_the_other_prompts_hide_it(self):
        loose = {"kl": {"bootstrap": 40, "max_ratio": 1000.0, "max_p95_ratio": 1000.0, "top1_points": 100.0}, "notes": "only the long prompt judges here"}
        found = self.prove("numerics-a", rules_=loose, FAKE_WIDE="1024:2.5")
        self.assertFalse(found["arms"]["wide"]["pass"])
        self.assertEqual(found["long"]["arms"]["wide"]["says"], "degraded")
        self.assertRegex(numerics.figures_sentence(found, "wide"), r"^on the long prompt \(1537 tokens, the one that shows a wider micro-batch\) mean KL20 .* it is degraded")
        self.assertTrue(self.prove("numerics-b", rules_=loose)["arms"]["wide"]["pass"])

    def test_an_arm_with_larger_steps_in_a_short_context_is_measured_on_a_prompt_that_each_step_reads(self):
        """2048 and then 1024 tokens beside six times 512. The steps are the start option of the arm, and the cells of the second are fewer than the prompt has."""
        base = self.arm("base", None)
        steps = lambda name, **env: dataclasses.replace(self.arm(name, None, **env), options={**base.options, "short_ubatch": "1024:65536,2048:2048"})  # noqa: E731
        prove = lambda plan, *pair: numerics.prove(self.c, self.cfg, *pair, plan, FAST_RULES, root=self.root, note=self.notes.append)  # noqa: E731
        found = prove("numerics-a", base, steps("wide"))
        self.assertEqual((found["arms"]["wide"]["pass"], found["long"]["tokens"], found["long"]["arms"]["wide"]["says"]), (True, 3072, "within"))
        plan = read_json(self.directory("PLAN.json", name="numerics-a"))
        self.assertEqual(plan["arms"][0]["env"]["LLAMA_UBATCH_SHORT"], "1024:65536,2048:2048")  # the launch of the arm, which `adopt` compares with the start
        self.assertIn("wide (2048)", plan["long"]["note"])
        wrong = {"FAKE_WIDE": "2048:2.5"}
        found = prove("numerics-b", self.arm("base", None, **wrong), steps("wide", **wrong))
        self.assertEqual((found["arms"]["wide"]["pass"], found["long"]["arms"]["wide"]["says"]), (False, "degraded"))
        with self.assertRaisesRegex(numerics.NumericsError, "off: its ubatch .* nothing would be measured"):
            prove("numerics-c", steps("base"), self.arm("off", None))

    def test_the_floor_has_the_librarys_own_steps(self):
        """A step of the base may be no larger than the micro-batch of the floor, which the library refuses."""
        base = dataclasses.replace(self.arm("base", 256), options={**self.arm("base", 256).options, "short_ubatch": "512:8192"})
        seen, real = [], numerics.run_ref_tool
        with mock.patch.object(numerics, "run_ref_tool", side_effect=lambda tool, args, env, out, **more: seen.append((os.path.basename(out), env.get("LLAMA_UBATCH_SHORT"))) or real(tool, args, env, out, **more)):
            numerics.prove(self.c, self.cfg, base, dataclasses.replace(base, name="other", config_patch={"llama": {"llama-vulkan": {"env": {"FAKE_SHIFT": "0"}}}}), "numerics-a", FAST_RULES, root=self.root,
                           note=self.notes.append)
        self.assertEqual({out: steps for out, steps in seen if out.startswith(("floor", "arm"))},
                         {"floor-batch.tsv": None, "floor-decode.tsv": None, "arm-base.tsv": "512:8192", "arm-other.tsv": "512:8192"})

    def test_the_other_cures_of_the_bundle_do_not_hide_the_wider_batch(self):
        found = self.prove("numerics-a", FAKE_WIDE="1024:2.5", GGML_VK_FORCE_MMVQ="1")
        self.assertFalse(found["arms"]["wide"]["pass"])

    def test_each_part_of_the_reference_is_taken_from_the_plan_that_has_it(self):
        numerics.prove(self.c, self.cfg, self.arm("base", None), self.arm("env", None, FAKE_SHIFT="0"), "numerics-a", FAST_RULES, root=self.root, note=self.notes.append)
        made = len(self.fake_calls())
        found = self.prove("numerics-b", base=None)
        self.assertEqual([kind for kind in self.kinds()[made:] if kind[0] == "cpu"], [("cpu", "score")])  # the long prompt alone: the 24 are those of the first plan
        self.assertEqual((found["reference_from"], found["cpu_steps"]), ({"reference": self.directory(name="numerics-a")}, "outside the hold"))
        self.assertIn("The CPU steps ran outside the hold (those that the files below left to make): MemAvailable", slurp(self.directory("NUMERICS.md", name="numerics-b")))
        made = len(self.fake_calls())
        found = self.prove("numerics-c")
        self.assertEqual([kind for kind in self.kinds()[made:] if kind[0] == "cpu"], [])
        self.assertEqual((found["reference_from"], found["cpu_steps"]), ({"reference": self.directory(name="numerics-a"), "long": self.directory("long", name="numerics-b")}, None))
        self.assertIn("the reference's files for the long prompt are those of %s: the same model, prompts and tool" % self.directory("long", name="numerics-b"),
                      slurp(self.directory("NUMERICS.md", name="numerics-c")))
        made = len(self.fake_calls())
        self.prove("numerics-d", base=1024, wide=2048)
        self.assertEqual([kind for kind in self.kinds()[made:] if kind[0] == "cpu"], [("cpu", "score")])  # another length is another prompt

    def test_a_part_that_was_made_here_keeps_its_placement_when_the_other_is_taken_in_the_hold(self):
        numerics.prove(self.c, self.cfg, self.arm("base", None), self.arm("env", None, FAKE_SHIFT="0"), "numerics-a", FAST_RULES, root=self.root, note=self.notes.append)
        distributions = self.directory("ref.tsv", name="numerics-a")
        os.rename(distributions, distributions + ".x")  # another job, which holds the GPU, is making them
        with mock.patch.dict(os.environ, {"FAKE_FAIL": "gen"}), self.assertRaises(numerics.NumericsError):
            self.prove("numerics-b")  # its long prompt is scored, outside the hold, and it stops in the other part
        self.write_meminfo(avail_kb=3 * (1 << 20) + 10)  # there is no room any more: what is left is placed in the hold
        made = len(self.fake_calls())
        with waited(lambda: os.rename(distributions + ".x", distributions)):
            found = self.prove("numerics-b")
        self.assertEqual([kind for kind in self.kinds()[made:] if kind[0] == "cpu"], [])
        self.assertEqual((found["reference_from"], found["cpu_steps"], found["mem_available_bytes"]), ({"reference": self.directory(name="numerics-a")}, "outside the hold", 40 << 30))

    def test_distributions_that_were_made_here_on_a_text_that_was_taken_keep_their_placement_too(self):
        self.prove("numerics-b")
        first, long = self.directory("ref.tsv", name="numerics-b"), self.directory("long", "ref.tsv", name="numerics-b")
        with mock.patch.dict(os.environ, {"FAKE_FAIL": "gen"}):
            os.rename(first, first + ".x")  # another job is making them: only the long prompt can be taken, and the run stops in the other part
            self.assertRaises(numerics.NumericsError, self.prove, "numerics-c")
            os.unlink(self.directory("long", "ref.tsv", name="numerics-c"))
            os.rename(long, long + ".x")  # and there is none to take now: they are made here, before the run stops again
            self.assertRaises(numerics.NumericsError, self.prove, "numerics-c")
        os.rename(first + ".x", first)
        found = self.prove("numerics-c")
        self.assertEqual((found["reference_from"], found["cpu_steps"]), ({"reference": os.path.dirname(first), "long": os.path.dirname(long)}, "outside the hold"))

    def test_a_width_that_no_prompt_of_the_tools_context_can_tell_is_refused(self):
        with self.assertRaisesRegex(numerics.NumericsError, r"wide: its ubatch \(4096\) and the base's \(2048\) need a prompt of 6145 tokens"):
            self.prove("numerics-a", base=2048, wide=4096)
        self.assertFalse(os.path.exists(self.directory(name="numerics-a")))


class PlacementTest(RunBase):
    """Where the CPU steps run: beside the launcher's model when the machine has room for the whole file and the guard's minimum, else in the hold
    that stops it; and the guard that watches them."""

    GIB = 1 << 30

    def model_bytes(self) -> int:
        return sum(entry["size"] for entry in self.read("PLAN.json")["files"])

    def tight(self, margin_kb: int = 10) -> None:
        """MemAvailable of the guard's 3 GiB and `margin_kb` more: the guard does not trip, and the model's files (68 kB here) do not fit beside it."""
        self.write_meminfo(avail_kb=3 * (1 << 20) + margin_kb)

    def test_the_cpu_steps_fit_when_memavailable_is_the_size_of_the_files_plus_the_guards_minimum_and_not_a_byte_less(self):
        files = [{"size": 10 * self.GIB}, {"size": 5 * self.GIB}]  # a model of two shards
        fits = numerics.placement(files, 18 * self.GIB, 3.0)
        self.assertEqual(fits, {"cpu_steps": "outside the hold", "mem_available_bytes": 18 * self.GIB, "model_bytes": 15 * self.GIB})
        self.assertEqual(numerics.placement(files, 18 * self.GIB - 1, 3.0), {"cpu_steps": "inside the hold", "mem_available_bytes": 18 * self.GIB - 1,
                                                                             "model_bytes": 15 * self.GIB})
        self.assertEqual(numerics.placement(files, 18 * self.GIB, 3.5)["cpu_steps"], "inside the hold")  # the guard's minimum is the rules'

    def test_with_room_the_cpu_steps_run_outside_the_hold_and_the_report_says_so(self):
        entered = self.hold_spy()
        self.run_job()
        self.assertEqual(entered, [("in", 2), ("out", 7)])  # after the two CPU runs, around the five GPU ones
        doc = self.read("NUMERICS.json")
        self.assertEqual((doc["cpu_steps"], doc["mem_available_bytes"], doc["model_bytes"]), ("outside the hold", 40 * self.GIB, self.model_bytes()))
        self.assertEqual(self.read("PLACEMENT.json"), {"cpu_steps": "outside the hold", "mem_available_bytes": 40 * self.GIB, "model_bytes": self.model_bytes()})
        self.assertTrue(any(line.startswith("numerics: the CPU steps run outside the hold: MemAvailable 40.0 GiB, the model's files ") for line in self.notes), self.notes)
        self.assertIn("The CPU steps ran outside the hold", slurp(self.directory("NUMERICS.md")))

    def test_the_cpu_reference_outside_the_hold_is_a_step_of_its_own_for_the_load_log_and_is_refused_by_it_after_a_power_off(self):
        """Review 8, finding 4: hours of every core outside any hold, with no step in the load log."""
        seen = []

        @contextlib.contextmanager
        def watching(step, campaign=None, note=print, **more):
            seen.append(("in", step, campaign, more.get("gpu"), len(self.fake_calls())))
            yield
            seen.append(("out", len(self.fake_calls())))

        with mock.patch.object(powerlog, "watching", watching):
            self.run_job()
        self.assertEqual(seen, [("in", "numerics reference of t1", "t1", False, 0), ("out", 2),  # around the two CPU runs and not the five on the GPU, which are the hold's
                                ("in", "numerics of t1", "t1", None, 2), ("out", 7)])

    def test_a_reference_that_the_machine_went_off_with_is_not_started_again_by_itself(self):
        def refused(step, campaign=None, note=print, **more):
            raise powerlog.PowerOffError("the machine went off at 01:05 with this step under way: %s" % step)

        with mock.patch.object(powerlog, "watching", refused), self.assertRaisesRegex(powerlog.PowerOffError, "under way: numerics reference of t1"):
            self.run_job()
        self.assertEqual(self.fake_calls(), [])  # no process of the reference was started

    def test_the_reference_inside_the_hold_and_one_that_is_made_have_no_step_of_their_own(self):
        seen = []

        @contextlib.contextmanager
        def watching(step, campaign=None, note=print, **more):
            seen.append(step)
            yield

        self.tight()
        with mock.patch.object(powerlog, "watching", watching):
            self.run_job()  # in the hold of the run: the hold is the step
            self.assertEqual(seen, ["numerics of t1"])
            self.run_job()  # nothing is missing
        self.assertEqual(seen, ["numerics of t1"])

    def test_without_room_the_cpu_steps_run_in_the_one_hold_before_the_floor_and_the_arms(self):
        self.tight()
        entered = self.hold_spy()
        self.run_job()
        self.assertEqual(entered, [("in", 0), ("out", 7)])  # one hold, not two: it opens before the first CPU run and closes after the last GPU one
        self.assertEqual(self.kinds(), [("cpu", "gen"), ("cpu", "score"), ("gpu", "score"), ("gpu", "score1"), ("gpu", "score1"), ("gpu", "score1"), ("gpu", "score1")])
        for call in self.fake_calls()[:2]:  # inside the hold they are still the CPU steps with every GPU hidden
            self.assertEqual({name: call["env"][name] for name in CPU_VALUES}, CPU_VALUES)
        doc = self.read("NUMERICS.json")
        self.assertEqual((doc["cpu_steps"], doc["mem_available_bytes"], doc["model_bytes"]),
                         ("inside the hold", 3 * (1 << 30) + 10 * 1024, self.model_bytes()))
        self.assertTrue(any(line.startswith("numerics: the CPU steps run inside the hold: MemAvailable 3.0 GiB") and "launcher's model" in line for line in self.notes), self.notes)
        self.assertIn("The CPU steps ran inside the hold", slurp(self.directory("NUMERICS.md")))
        self.assertTrue(self.lock_is_free())

    def test_the_ids_server_runs_inside_the_hold_too_and_the_hold_is_taken_when_only_cpu_steps_are_missing(self):
        self.run_job()
        for name in ("ref.tsv", "NUMERICS.json"):
            os.unlink(self.directory(name))
        self.tight()
        entered = self.hold_spy()
        before = len(self.fake_calls())
        self.run_job()
        self.assertEqual(entered, [("in", before), ("out", before + 1)])  # the reference is the one step that was missing: one hold around it
        self.assertEqual(self.kinds()[before:], [("cpu", "score")])
        self.assertEqual(self.read("NUMERICS.json")["cpu_steps"], "inside the hold")

    def test_a_guard_that_trips_in_a_cpu_step_stops_the_run_and_a_resume_makes_only_what_is_missing_and_decides_the_placement_again(self):
        os.environ["FAKE_HANG"] = "score"
        os.environ["FAKE_PIDS"] = os.path.join(self.work, "pids.json")
        threading.Thread(target=lambda: (self.wait_for_file(os.environ["FAKE_PIDS"]), self.write_meminfo(avail_kb=1 << 20)), daemon=True).start()
        with self.assertRaisesRegex(numerics.NumericsError, r"^ref\.tsv: stopped by the memory guard: MemAvailable 1\.00 GiB is below 3\.00 GiB$"):
            self.run_job()
        self.assertEqual(self.kinds(), [("cpu", "gen"), ("cpu", "score")])
        self.assertTrue(os.path.exists(self.directory("ids.jsonl")) and os.path.exists(self.directory("ref-gen.tsv")))
        self.assertFalse(os.path.exists(self.directory("ref.tsv")))
        self.assertFalse(os.path.exists(self.directory("ref.tsv.part")))
        self.assertEqual(self.read("PLACEMENT.json")["cpu_steps"], "outside the hold")
        del os.environ["FAKE_HANG"]
        self.tight()  # the launcher's model is back: there is no room now
        entered = self.hold_spy()
        before = len(self.fake_calls())
        self.run_job()
        self.assertEqual(self.kinds()[before:], [("cpu", "score"), ("gpu", "score"), ("gpu", "score1"), ("gpu", "score1"), ("gpu", "score1"), ("gpu", "score1")])
        self.assertEqual(entered, [("in", before), ("out", before + 6)])  # the ids and the continuations are not made again; the missing reference goes in the hold
        self.assertEqual(self.read("NUMERICS.json")["cpu_steps"], "inside the hold")

    def test_a_placement_that_was_made_stays_when_no_cpu_step_is_missing(self):
        self.run_job()
        os.unlink(self.directory("ref.tsv.log"))  # nor does it need the log, which only a run that takes a part of the reference looks at
        self.tight()
        entered = self.hold_spy()
        self.run_job()
        self.assertEqual(entered, [])  # nothing is missing: no hold, and the first run's placement is the one reported
        self.assertEqual(self.read("NUMERICS.json")["cpu_steps"], "outside the hold")


class RulesReachTheCodeTest(NumericsBase):
    """The frozen rules decide what the run asks of ref_tool and of the arithmetic."""

    def test_continuation_tokens_is_the_n_gen_of_the_reference_and_topk_is_the_k_of_the_points(self):
        self.plan(rules_={"kl": {"bootstrap": 40, "continuation_tokens": 8, "topk": 5}})
        with mock.patch.object(kl, "positions", wraps=kl.positions) as spy:
            self.run_job()
        with open(self.directory("gen-in.tsv"), encoding="utf-8") as stream:
            self.assertEqual({line.split("\t")[1] for line in stream}, {"8"})
        with open(self.directory("ids.jsonl"), encoding="utf-8") as stream:
            self.assertEqual({len(json.loads(line)["cont"]) for line in stream}, {8})
        self.assertGreater(spy.call_count, 0)
        for call in spy.call_args_list:
            self.assertEqual((call.args[3], call.args[4]), (1.0, 5))  # the margin of a confident flip, then the ids KL20 looks at
        self.assertEqual(self.read_json("NUMERICS.json")["base"]["n"], len(FEW_PROMPTS) * 7)

    def read_json(self, name: str):
        return read_json(self.directory(name))

    def test_a_guard_is_made_for_the_ids_server_and_every_ref_tool_run_from_the_rules_numbers(self):
        made = []

        class Spy(gate.Guard):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                made.append(self)

        self.plan(rules_={"kl": {"bootstrap": 40}, "guard": {"mem_available_min_gib": 5.0, "swap_in_max_mib_s": 48, "swap_in_window_s": 20, "swap_in_mem_gib": 7.0}})
        with mock.patch.object(gate, "Guard", Spy):
            self.run_job()
        self.assertEqual(len(made), 8)  # the ids server and the seven ref_tool runs, the CPU steps and the GPU ones
        self.assertEqual({(guard.mem_min_gib, guard.swap_in_max_mib_s, guard.swap_in_window_s, guard.swap_in_mem_gib, guard.root) for guard in made},
                         {(5.0, 48, 20, 7.0, self.root)})
        self.assertEqual(self.guard_threads(), [])


class RunRefusalTest(NumericsBase):
    def test_a_run_without_a_plan_says_how_to_make_one(self):
        with self.assertRaisesRegex(phases.PhaseError, r"PLAN\.json is missing: `overgear numerics` writes it: scripts/overgear numerics t1 --base"):
            self.run_job()

    def test_a_model_file_that_changed_since_the_intake_is_refused_before_anything_runs(self):
        self.plan()
        later = time.time() + 1000
        os.utime(self.model, (later, later))
        with self.assertRaisesRegex(numerics.NumericsError, "files: .* changed since intake"):
            self.run_job()
        self.assertEqual((self.fake_calls(), os.path.exists(self.directory("ids.jsonl"))), ([], False))

    def test_a_ref_tool_that_went_stale_after_the_plan_is_refused_at_the_run(self):
        self.plan()
        later = time.time() + 100
        os.utime(self.library, (later, later))
        with self.assertRaisesRegex(numerics.NumericsError, "rebuild it: scripts/build-ref-tool.sh llama vulkan"):
            self.run_job()
        self.assertEqual(self.fake_calls(), [])

    def test_a_prompt_that_changed_since_the_plan_is_refused(self):
        self.plan()
        copy = os.path.join(self.work, "prompts")
        shutil.copytree(workloads.PROMPT_DIR, copy)
        with open(os.path.join(copy, "quick.txt"), "a", encoding="utf-8") as stream:
            stream.write("changed")
        with mock.patch.object(workloads, "PROMPT_DIR", copy):
            with self.assertRaisesRegex(numerics.NumericsError, r"quick\.txt changed since the plan was made"):
                self.run_job()
        self.assertEqual(self.fake_calls(), [])

    def test_ids_that_the_server_does_not_read_alike_stop_the_run_before_any_ref_tool(self):
        self.cfg = self.timing_config("--prompt-offset", "1")
        self.plan()
        with self.assertRaisesRegex(numerics.NumericsError, r"quick\.txt: \d+ ids from /tokenize, the server reads \d+ tokens for the same chat request"):
            self.run_job()
        self.assertEqual(self.fake_calls(), [])
        self.assertFalse(os.path.exists(self.directory("ids.jsonl")))

    def test_ids_made_for_other_prompts_than_the_plans_are_refused(self):
        self.plan()
        numerics.check_engine(self.c, self.cfg, read_json(self.directory("PLAN.json")), "numerics")  # the engine of now made them: they are wrong for another reason
        with open(self.directory("ids.jsonl"), "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"name": "other", "file": "other.txt", "ids": [1, 2]}) + "\n")
        with self.assertRaisesRegex(numerics.NumericsError, "ids.jsonl does not hold the prompts of the plan"):
            self.run_job()

    def test_a_prompt_too_long_for_ref_tools_context_is_refused(self):
        self.plan()
        with mock.patch.object(numerics, "REF_CONTEXT", 40):
            with self.assertRaisesRegex(numerics.NumericsError, r"quick\.txt: \d+ tokens and a continuation of 64 do not fit ref_tool's context of 40"):
                self.run_job()

    def test_the_own_model_as_driver_is_refused_before_the_cpu_steps_too(self):
        self.plan()
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}):
            with self.assertRaisesRegex(handoff.HandoffError, "the model that drives you"):
                self.run_job()
        self.assertEqual(self.fake_calls(), [])
        self.assertFalse(os.path.exists(self.directory("RULES.lock")))


# ------------------------------------------------------------------ the report

class MarkdownTest(unittest.TestCase):
    def summary(self, mean=0.02, p95=0.08, top1=96.0, flips=3) -> dict:
        return {"n": 100, "mean": mean, "median": 0.0004, "p95": p95, "max": 1.0, "top1": top1, "flips": flips, "target_lp_change": -0.01, "outside_mass": 0.012,
                "ref_outside_mass": 0.01, "first": {"n": 6, "mean": 0.05, "top1": 95.0}}

    def gate(self, ratio, p95_ratio, passes=True, reasons=()) -> dict:
        return {"pass": passes, "reasons": list(reasons), "ratio": ratio, "p95_ratio": p95_ratio, "top1_points": -0.25,
                "flips": {"arm": 4.0, "base": 3.0, "diff": 1.0, "low": -2.0, "high": 4.0}, "paired": {"mean": 0.001, "low": 0.0, "high": 0.002},
                "floor": "within", "arm": self.summary(0.021), "base": self.summary(), "parts": {},
                "limits": [{"check": "mean", "value": ratio, "op": "<=", "limit": 1.1, "pass": passes, "rule": "kl.max_ratio"},
                           {"check": "top1", "value": 0.25, "op": "<=", "limit": 0.5, "pass": True, "rule": "kl.top1_points"}],
                "spread": {"mean": 0.002, "p95": 0.007, "top1": 0.4}, "within_noise": True, "exact": None}

    OFF = {"mode": "off", "source": "the GGUF header and the server's /props (the same template)", "text": "Thinking is off: the chat template turns it off (`enable_thinking=false`), "
           "and the reference's continuations are answers.", "open": "<think>", "close": "</think>", "efforts": [], "thought_tokens_max": 0, "answer_tokens": 64, "thought_prompts": 0,
           "unfinished": [], "closed_here": [], "unanswered": [], "positions": {}}
    PASSING = {"batch as the arm": {"pass": True, "reasons": [], "ratio": 0.95, "p95_ratio": 0.96, "top1_points": 0.1, "within_noise": True},
               "token by token as the arm": {"pass": True, "reasons": [], "ratio": 1.05, "p95_ratio": 1.04, "top1_points": -0.1, "within_noise": True}}

    def found(self, arms: dict, **more) -> dict:
        return {"base_name": "base", "cpu_steps": "outside the hold", "mem_available_bytes": 40 << 30, "model_bytes": 37 << 30, "reference_from": {}, "thinking": self.OFF,
                "floor": {"mean": 0.02, "p95": 0.08, "top1": 96.0, "batch": self.summary(0.019), "decode": self.summary(0.021)}, "floor_gate": self.PASSING, "limits_changed": None,
                "base": {**self.summary(), "floor": "within", "parts": {}}, "arms": arms, **more}

    PLAN = {"model": "/models/m.gguf", "base": {"engine": "llama-vulkan"}, "prompts": [{}] * 24}

    def test_one_row_for_each_arm_with_the_numbers_the_verdict_and_the_reasons(self):
        text = numerics.markdown(self.found({"ok": self.gate(1.05, 1.02), "bad": self.gate(1.4, 1.3, False, ["the mean KL20 is 1.400 times the baseline's (at most 1.1)",
                                                                                                         "the p95 KL20 is 1.300 times the baseline's (at most 1.1)"])}),
                                 self.PLAN)
        self.assertIn("# Numerics of m.gguf on llama-vulkan", text)
        self.assertIn("| ok | 0.02100 | 1.050 | 1.020 | -0.25 | +1 (-2 to 4) | within | PASS |", text)
        self.assertIn("| bad | 0.02100 | 1.400 | 1.300 | -0.25 | +1 (-2 to 4) | within | FAIL: the mean KL20 is 1.400 times the baseline's (at most 1.1); the p95 KL20 "
                      "is 1.300 times the baseline's (at most 1.1) |", text)
        self.assertIn("| arm | mean KL20 | ratio | p95 ratio | top-1 points |", text)
        self.assertIn("**floor** (the two) | 0.02000 | 0.08000 | 96.00", text)
        self.assertIn("against the floor it is **within**", text)

    def test_the_report_says_where_the_cpu_steps_ran_and_with_what_memory(self):
        text = numerics.markdown(self.found({"ok": self.gate(1.0, 1.0)}), self.PLAN)
        self.assertIn("The CPU steps ran outside the hold (the ids, the reference's continuations and its distributions): MemAvailable was 40.0 GiB and the model's files are 37.0 GiB.", text)
        inside = {**self.found({"ok": self.gate(1.0, 1.0)}), "cpu_steps": "inside the hold"}
        self.assertIn("The CPU steps ran inside the hold (", numerics.markdown(inside, self.PLAN))

    def test_an_undefined_ratio_is_written_n_a(self):
        text = numerics.markdown(self.found({"x": self.gate(None, None, False, ["the baseline's mean KL20 is 0 and the arm's is 0.01: the ratio is undefined, "
                                                                               "so the arm does not pass"])}), self.PLAN)
        self.assertIn("| x | 0.02100 | n/a | n/a | -0.25 |", text)
        self.assertNotIn("None", text)

    def test_the_report_that_fails_the_floors_own_runs_says_so_and_what_it_means_for_the_arms(self):
        failing = {"batch as the arm": {"pass": False, "reasons": ["the mean KL20 is 1.154 times the baseline's (at most 1.1)", "the p95 KL20 is 1.142 times the baseline's (at most 1.1)"],
                                        "ratio": 1.154, "p95_ratio": 1.142, "top1_points": -0.2, "within_noise": True}, "token by token as the arm": self.PASSING["token by token as the arm"]}
        text = numerics.markdown(self.found({"ok": self.gate(1.05, 1.02)}, floor_gate=failing), self.PLAN)
        self.assertIn("**The gate fails the file's own two correct runs** (batch as the arm: FAIL: the mean KL20 is 1.154 times the baseline's (at most 1.1); the p95 KL20 is 1.142 times "
                      "the baseline's (at most 1.1)). Its limits are tighter than this model's own noise", text)
        self.assertIn("widening them is the user's decision", text)
        passing = numerics.markdown(self.found({"ok": self.gate(1.05, 1.02)}), self.PLAN)
        self.assertIn("The gate passes the file's own two correct runs, each as the arm and as the base", passing)

    def test_the_limits_section_has_each_check_the_spread_of_the_floor_and_the_reading_of_each_arm(self):
        text = numerics.markdown(self.found({"ok": self.gate(1.05, 1.02), "bad": self.gate(1.4, 1.3, False, ["x"])}), self.PLAN)
        self.assertIn("| arm | check | value | limit | rule | holds |", text)
        self.assertIn("| bad | mean | 1.4000 | <= 1.1000 | kl.max_ratio | **no** |", text)
        self.assertIn("| ok | top1 | 0.2500 | <= 0.5000 | kl.top1_points | yes |", text)
        self.assertIn("differ from each other by 0.00200 in the mean KL20, 0.00700 in the p95 and 0.40 points of top-1", text)
        self.assertIn("per arm: ok yes, bad yes. It is a reading and it decides nothing.", text)

    def test_the_distributions_have_what_kl20_does_not_see(self):
        text = numerics.markdown(self.found({"ok": self.gate(1.05, 1.02)}), self.PLAN)
        self.assertIn("| run | mean KL20 | median | p95 | max | top-1 % | confident flips | change of the reference token's logprob | mass outside the reference's top ids (the reference's own) |", text)
        self.assertIn("| ok | 0.02100 | 0.00040 | 0.08000 | 1.000 | 96.00 | 3 | -0.0100 | 0.0120 (0.0100) |", text)

    def test_a_model_that_thinks_has_its_two_parts_in_a_table_and_the_prompts_that_did_not_finish_named_and_those_that_the_tool_closed_counted(self):
        parts = {"thought": {**self.summary(0.03), "n": 40}, "answer": {**self.summary(0.01), "n": 60}}
        forced = {**self.OFF, "mode": "forced", "text": "Thinking cannot be turned off: the chat template has no switch for it, and the reference writes its reasoning between `[THINK]` and "
                  "`[/THINK]` before the answer.", "open": "[THINK]", "close": "[/THINK]", "thought_tokens_max": 1024, "thought_prompts": 5, "unfinished": ["math"],
                  "closed_here": ["code", "quick"], "positions": {"thought": 40, "answer": 60}}
        arm = {**self.gate(1.0, 1.0), "parts": parts}
        text = numerics.markdown(self.found({"ok": arm}, thinking=forced, base={**self.summary(), "floor": "within", "parts": parts}), self.PLAN)
        self.assertIn("Thinking cannot be turned off", text)
        self.assertIn("5 of the prompts start with `[THINK]`; the positions scored are 40 of thought and 60 of answer", text)
        self.assertIn("; the thought of 2 of 5 prompts was closed by the tool after 1024 tokens, and the answer after it is scored.", text)
        self.assertIn("**1 prompts never closed their thought, so their answer is not scored:** math.", text)
        self.assertIn("| base | thought | 40 | 0.03000 |", text)
        self.assertIn("| ok | answer | 60 | 0.01000 |", text)
        self.assertNotIn("Thinking is off", text)

    def test_a_limit_that_was_changed_is_shown_with_its_reason(self):
        changed = {"rules": {"kl.max_ratio": {"value": 1.3, "default": 1.1}}, "reason": "the file's own two runs differ by 18 %"}
        text = numerics.markdown(self.found({"ok": self.gate(1.05, 1.02)}, limits_changed=changed), self.PLAN)
        self.assertIn("Limits set for this model: kl.max_ratio 1.3 (default 1.1). Reason: the file's own two runs differ by 18 %", text)


# ------------------------------------------------------------------ the commands

class CommandTest(NumericsBase):
    def setUp(self):
        super().setUp()
        self.patch(firemine_config, "load", lambda *args, **kwargs: self.cfg)

    def test_both_commands_are_registered_and_the_run_is_one_a_job_can_run(self):
        cli.build_parser()
        self.assertIn("numerics", cli.COMMANDS)
        self.assertIn("numerics-run", cli.COMMANDS)
        self.assertEqual(self.cli("run", "t1", "--", "numerics-run", "t1")[0], 0)  # `run` refuses a command that is not registered; the submit is patched
        self.assertEqual(self.submitted, [["numerics-run", "t1"]])

    def test_numerics_plans_and_prints_what_it_made_and_the_next_step(self):
        base, arm_files = self.files()
        code, out, err = self.cli("numerics", "t1", "--base", base, "--arm", arm_files[0], "--arm", arm_files[1], "--rule", "kl.bootstrap=40")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("planned numerics: base base, arms kvq8 kvf16", out)
        self.assertIn("file: %s" % self.directory("PLAN.json"), out)
        self.assertIn("announced j1", out)
        self.assertEqual(read_json(self.directory("RULES.json"))["kl"]["bootstrap"], 40)

    def test_numerics_needs_a_base_and_an_arm(self):
        base, _ = self.files()
        for argv in (("numerics", "t1", "--arm", base), ("numerics", "t1", "--base", base)):
            code, out, err = self.cli(*argv)
            self.assertEqual(code, 2)

    def test_a_refusal_is_one_line_and_exit_1(self):
        code, out, err = self.cli("numerics", "t1", "--base", self.spec_file("base", engine="strata-inkling"), "--arm", self.arm_file("a", 0.1))
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, "overgear: numerics for strata-inkling is not built: the engine has no STRATA_FOLLOW\n")

    def test_the_run_exits_5_when_an_arm_does_not_pass_and_prints_the_report(self):
        self.plan()
        code, out, err = self.cli("numerics-run", "t1", "--root", self.root)  # the fake card: the real one may hold the launcher's model
        self.assertEqual((code, err), (numerics.NOT_PASSED_CODE, ""))
        self.assertEqual(numerics.NOT_PASSED_CODE, 5)
        self.assertIn("# Numerics of", out)
        self.assertIn("| kvq8 |", out)
        self.assertRegex(out, r"\| kvf16 \|.*FAIL")
        self.assertIn("file: %s" % self.directory("NUMERICS.json"), out)
        self.assertIn("next: scripts/overgear decide t1 numerics", out)

    def test_a_plan_whose_rules_were_written_before_the_limits_of_an_exact_baseline_is_refused_in_one_line(self):
        """No-compat policy, as for the guard keys: the rules of an older overgear have no `kl.zero_floor_*`; the run says what to do, with no traceback, no job, no tool call."""
        self.plan()
        path = self.directory("RULES.json")
        older = read_json(path)
        del older["kl"]["zero_floor_kl_max"], older["kl"]["zero_floor_top1_min_pct"]
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(older, stream)
        code, out, err = self.cli("numerics-run", "t1", "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*RULES\.json: RULES\.json was frozen by an older overgear \(it has no kl\.zero_floor_kl_max and kl\.zero_floor_top1_min_pct\): "
                              r"what it was frozen for cannot be resumed; make it again\n$")
        self.assertNotIn("Traceback", err)
        self.assertEqual(self.fake_calls(), [])
        self.assertFalse(os.path.exists(self.directory("RULES.lock")))

    def test_the_run_exits_0_when_every_arm_passes(self):
        base = self.arm_file("base", 0.1)
        self.plan(base=base, arm_files=[self.arm_file("same", 0.1, "q8_0")])
        code, out, err = self.cli("numerics-run", "t1", "--root", self.root)  # the fake card: the real one may hold the launcher's model
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"\| same \|.*\| PASS \|")

    def test_the_run_exits_1_on_an_error_with_the_message_on_stderr(self):
        self.plan()
        os.environ["FAKE_FAIL"] = "gen"
        code, out, err = self.cli("numerics-run", "t1", "--root", self.root)  # the fake card: the real one may hold the launcher's model
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: ref_tool exited with code 6 \(a decode failed\): .*ref-gen\.tsv\.log")

    def test_next_names_the_job_the_report_and_then_the_decision(self):
        self.assertEqual(self.c.next_step(), "scripts/overgear numerics t1 --base <arm.json> --arm <arm.json>")
        self.plan()  # the job it submits is patched: it never ran, and has no job file that says it runs
        self.assertEqual(self.stato()["phases"]["numerics"]["status"], "running")
        self.assertEqual(Campaign.open(os.path.dirname(self.c.dir), "t1").next_step(), "scripts/overgear run t1 -- numerics-run t1")
        self.run_job()
        self.assertEqual(Campaign.open(os.path.dirname(self.c.dir), "t1").next_step(), 'scripts/overgear decide t1 numerics "<what you decided>"')


class PromptsTest(unittest.TestCase):
    def test_the_prompts_are_the_24_frozen_ones_in_the_order_of_the_brief(self):
        self.assertEqual(len(ALL_PROMPTS), 24)
        self.assertEqual(ALL_PROMPTS[:4], ("quick.txt", "italiano.txt", "code.txt", "math.txt"))
        self.assertEqual(ALL_PROMPTS[4:14], tuple("u2_%02d.txt" % number for number in range(1, 11)))
        self.assertEqual(ALL_PROMPTS[14:], tuple("u5_%02d.txt" % number for number in range(1, 11)))
        sums = {line.split()[1] for line in slurp(os.path.join(workloads.PROMPT_DIR, "SHA256SUMS")).splitlines() if line.strip()}
        self.assertTrue(set(ALL_PROMPTS) <= sums)

    def test_the_prompt_record_is_the_files_and_their_hashes_and_the_run_loads_what_it_hashed(self):
        record = numerics.prompt_record()
        self.assertEqual([entry["file"] for entry in record], list(ALL_PROMPTS))
        loaded = numerics.load_prompts(record)
        self.assertEqual([entry["file"] for entry in loaded], list(ALL_PROMPTS))
        self.assertEqual(loaded[0]["text"], slurp(os.path.join(workloads.PROMPT_DIR, "quick.txt")))
        self.assertTrue(all(len(entry["sha256"]) == 64 for entry in record))

    def test_the_tools_are_the_flavours_of_every_llama_cpp_build_each_in_the_directory_of_its_family(self):
        self.assertEqual({engine: os.path.relpath(path, numerics.REPO_ROOT) for engine, path in numerics.REF_TOOL.items()},
                         {"llama-vulkan": "build-ref-tool/llama/vulkan/ref_tool", "llama-hip": "build-ref-tool/llama/hip/ref_tool",
                          "llama-next-vulkan": "build-ref-tool/llama-next/vulkan/ref_tool", "llama-next-hip": "build-ref-tool/llama-next/hip/ref_tool",
                          "llama-fm-vulkan": "build-ref-tool/llama-fm/vulkan/ref_tool", "llama-fm-hip": "build-ref-tool/llama-fm/hip/ref_tool"})
        self.assertEqual({engine: os.path.relpath(path, numerics.REPO_ROOT) for engine, path in numerics.LIBLLAMA.items()},
                         {"llama-vulkan": "build-llama/vulkan/bin/libllama.so", "llama-hip": "build-llama/hip/bin/libllama.so",
                          "llama-next-vulkan": "build-llama-next/vulkan/bin/libllama.so", "llama-next-hip": "build-llama-next/hip/bin/libllama.so",
                          "llama-fm-vulkan": "build-llama-fm/vulkan/bin/libllama.so", "llama-fm-hip": "build-llama-fm/hip/bin/libllama.so"})
        self.assertEqual(set(numerics.REF_TOOL), set(trees.LLAMA_ENGINES))

    def test_the_cpu_only_environment_hides_vulkan_and_hip_devices(self):
        self.assertEqual(numerics.CPU_ONLY_ENV, {"GGML_VK_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"})


# ------------------------------------------------------------------ strata-q4: teacher forcing in the engine itself

Q4_CONTEXT = 65536
REPRODUCIBLE_ARGS = ["--prompt-cache", "0", "--adapt-swaps", "0", "--pcie-frac", "0"]


def logpos(pos, target, lp_target, top, lp_top, pairs, extra="-9.000000000", without="-3.000000000") -> str:
    """One row of STRATA_FOLLOW_LOGPOS as `Verifier::window_logprobs` writes it: position, forced token, its logprob, argmax, its logprob, whether they are the same, the logprob
    of the extra id and the target's without it, then `id:logprob` for the most likely ids."""
    return "\t".join(["%d" % pos, "%d" % target, "%.9f" % lp_target, "%d" % top, "%.9f" % lp_top, "%d" % (top == target), extra, without]
                     + ["%d:%.6f" % pair for pair in pairs])


class StrataRowsTest(unittest.TestCase):
    """`numerics.strata_rows`: what the engine writes into STRATA_FOLLOW_LOGPOS, read as the rows `kl.read_rows` returns."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="logpos-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def write(self, *lines: str) -> str:
        path = os.path.join(self.dir, "x.logpos")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("".join(line + "\n" for line in lines))
        return path

    @staticmethod
    def span(name="quick", first=0, end=1, prompt_tokens=10) -> dict:
        return {"name": name, "first_line": first, "end_line": end, "prompt_tokens": prompt_tokens}

    def test_a_row_becomes_the_row_the_gate_reads_with_the_ids_in_the_order_the_engine_printed_them(self):
        path = self.write(logpos(9, 5, -0.7, 5, -0.7, [(5, -0.7), (8, -1.2), (3, -2.5)]))
        found = numerics.strata_rows(path, [self.span()])
        self.assertEqual(found, {"quick": [kl.Row(9, 5, -0.7, 5, -0.7, {5: -0.7, 8: -1.2, 3: -2.5})]})
        self.assertEqual(list(found["quick"][0].top), [5, 8, 3])

    def test_the_columns_after_the_match_are_not_read_so_a_nan_there_does_no_harm(self):
        path = self.write(logpos(9, 5, -0.7, 5, -0.7, [(5, -0.7)], extra="nan", without="nan"), logpos(10, 6, -0.4, 6, -0.4, [(6, -0.4)], extra="-nan", without="-nan"))
        self.assertEqual([row.pos for row in numerics.strata_rows(path, [self.span(end=2)])["quick"]], [9, 10])

    def test_rows_are_cut_by_the_spans_of_the_requests_in_file_order(self):
        path = self.write(logpos(9, 5, -0.7, 5, -0.7, [(5, -0.7)]), logpos(10, 6, -0.4, 6, -0.4, [(6, -0.4)]), logpos(3, 2, -0.1, 2, -0.1, [(2, -0.1)]))
        found = numerics.strata_rows(path, [self.span("a", 0, 2), self.span("b", 2, 3, prompt_tokens=4)])
        self.assertEqual({name: [row.pos for row in rows] for name, rows in found.items()}, {"a": [9, 10], "b": [3]})

    def test_a_row_whose_forced_token_is_negative_is_left_out_and_the_positions_are_those_of_the_forced_text(self):
        """A window row past the forced text has the target -1 (`fol_tg[i] = -1`); a build that writes it must not give a run more positions than another has."""
        row = [(5, -0.7), (8, -1.2)]
        forced = [logpos(9, 5, -0.7, 5, -0.7, row), logpos(10, 6, -0.4, 6, -0.4, [(6, -0.4)])]
        short = self.write(*forced)
        long = self.write(*forced, logpos(11, -1, -9.0, 5, -0.7, row), logpos(12, -1, -9.0, 5, -0.7, row), logpos(13, -1, -9.0, 5, -0.7, row))
        found = numerics.strata_rows(short, [self.span(end=2)]), numerics.strata_rows(long, [self.span(end=5)])
        self.assertEqual([[row_.pos for row_ in rows["quick"]] for rows in found], [[9, 10], [9, 10]])
        points = [kl.positions(found[0], rows, {"quick": 10}, 1.0, 2) for rows in found]
        self.assertEqual([point["pos"] for point in points[1]], [9, 10])

    def test_rows_of_the_prompt_itself_that_a_merged_window_writes_are_left_out(self):
        path = self.write(logpos(7, 90, -1.0, 90, -1.0, [(90, -1.0)]), logpos(8, 91, -1.0, 91, -1.0, [(91, -1.0)]), logpos(9, 5, -0.7, 5, -0.7, [(5, -0.7)]),
                          logpos(10, 6, -0.4, 6, -0.4, [(6, -0.4)]))
        self.assertEqual([row.pos for row in numerics.strata_rows(path, [self.span(end=4)])["quick"]], [9, 10])  # the prompt has 10 tokens: the first row is at 9

    def test_a_row_without_ids_says_that_the_topk_was_not_given(self):
        path = self.write("\t".join(["9", "5", "-0.7", "5", "-0.7", "1", "-9.0", "-3.0"]))
        with self.assertRaisesRegex(numerics.NumericsError, r"x\.logpos:1: a row has 8 fields.*STRATA_LOGPOS_TOPK"):
            numerics.strata_rows(path, [self.span()])

    def test_a_row_that_is_not_a_row_is_refused_with_its_line(self):
        for text, pattern in (("9\t5\t-0.7\t5\t-0.7\t1\t-9\t-3\t5=-0.7", r"x\.logpos:2: '5=-0\.7' is not id:logprob"),
                              ("9\t5\t-0.7\t5\t-0.7\t1\t-9\t-3\t5:nan", r"x\.logpos:2: the logprob in '5:nan' is not a finite number"),
                              ("9\t5\t-0.7\t5\t-inf\t1\t-9\t-3\t5:-0.7", r"x\.logpos:2: the argmax's logprob is not a finite number"),
                              ("nine\t5\t-0.7\t5\t-0.7\t1\t-9\t-3\t5:-0.7", r"x\.logpos:2: .*nine"),
                              ("9\t5\t-0.7\t5\t-0.7\t1\t-9\t-3\t5:-0.7\t5:-0.7", r"x\.logpos:2: id 5 is listed twice")):
            with self.subTest(text):
                path = self.write(logpos(9, 5, -0.7, 5, -0.7, [(5, -0.7)]), text)
                with self.assertRaisesRegex(numerics.NumericsError, pattern):
                    numerics.strata_rows(path, [self.span(end=2)])

    def test_a_prompt_with_no_row_names_itself_and_what_may_be_missing(self):
        path = self.write(logpos(9, 5, -0.7, 5, -0.7, [(5, -0.7)]))
        with self.assertRaisesRegex(numerics.NumericsError, r"x\.logpos: no row of prompt math: the engine wrote none for it \(a build with no STRATA_FOLLOW_LOGPOS"):
            numerics.strata_rows(path, [self.span(), self.span("math", 1, 1)])

    def test_the_first_row_is_at_the_last_prompt_token_and_the_rest_follow_one_by_one(self):
        path = self.write(logpos(10, 5, -0.7, 5, -0.7, [(5, -0.7)]))
        with self.assertRaisesRegex(numerics.NumericsError, r"x\.logpos: the first row of prompt quick is at position 10, the prompt has 10 tokens, so it should be at 9"):
            numerics.strata_rows(path, [self.span()])
        path = self.write(logpos(9, 5, -0.7, 5, -0.7, [(5, -0.7)]), logpos(11, 6, -0.4, 6, -0.4, [(6, -0.4)]))
        with self.assertRaisesRegex(numerics.NumericsError, r"x\.logpos: prompt quick: position 11 follows position 9"):
            numerics.strata_rows(path, [self.span(end=2)])
        path = self.write(logpos(9, 5, -0.7, 5, -0.7, [(5, -0.7)]), logpos(9, 5, -0.7, 5, -0.7, [(5, -0.7)]))
        with self.assertRaisesRegex(numerics.NumericsError, r"x\.logpos: prompt quick: position 9 follows position 9"):
            numerics.strata_rows(path, [self.span(end=2)])

    def test_strata_rows_feed_the_gate(self):
        """Rows of the engine, as they are, go through `kl.positions` and `kl.gate` like the rows of ref_tool: the row at the last prompt token is the first
        token (reported, never judged), the others are the continuation, an engine whose argmax differs is a flip, and the same rows are exactly 0."""
        def rows(shift: float, flip: bool) -> list:
            found = []
            for index in range(12):
                top = [(5, -0.5 + shift), (8, -1.4), (3, -2.5), (4, -4.0)]
                if flip and index % 4 == 1:
                    top = [(8, -0.3), (5, -2.4 + shift), (3, -2.5), (4, -4.0)]
                found.append(logpos(9 + index, 5, dict(top)[5], top[0][0], top[0][1], top))
            return found

        directory = {}
        for name, lines in (("ref", rows(0.0, False)), ("same", rows(0.0, False)), ("moved", rows(0.2, False)), ("flipped", rows(0.0, True))):
            directory[name] = numerics.strata_rows(self.write(*lines), [self.span(end=12)])
        ref, lengths = directory["ref"], {"quick": 10}
        points = {name: kl.positions(ref, found, lengths, 0.5, 4) for name, found in directory.items()}  # a margin of 0.5 nats: the reference prefers 5 to 8 by 0.9
        self.assertEqual([point["first"] for point in points["same"]], [True] + [False] * 11)
        self.assertEqual({point["kl"] for point in points["same"]}, {0.0})
        self.assertGreater(kl.summary(points["moved"])["mean"], 0.0)
        self.assertEqual(kl.summary(points["same"])["top1"], 100.0)
        self.assertEqual(kl.summary(points["flipped"])["top1"], 100.0 * 8 / 11)  # positions 10, 14 and 18 of the 11 continuation ones part from the reference
        self.assertEqual(kl.summary(points["flipped"])["flips"], 3)
        rules_kl = rules.DEFAULTS["kl"]
        floor = kl.summary(points["same"])
        passed = kl.gate(points["same"], points["same"], floor, rules_kl)
        self.assertEqual((passed["pass"], passed["ratio"], passed["p95_ratio"]), (True, 1.0, 1.0))
        moved = kl.gate(points["moved"], points["same"], floor, rules_kl)
        self.assertIsNone(moved["ratio"])  # the floor is 0 and the arm's mean is not: the ratio is undefined, and the absolute limits judge
        self.assertEqual(moved["pass"], kl.summary(points["moved"])["mean"] <= rules_kl["zero_floor_kl_max"])


class StrataBase(NumericsBase):
    """strata-q4 for the numerics: a registered Qwen4 file with its prepared files, a campaign `q4` for it whose earlier phases are closed, and the adapter's python is
    tests/overgear/fake_strata_q4.py, which honours the engine's measurement variables and logs each start (the engine's flags and variables) to a file."""

    def setUp(self):
        super().setUp()
        self.patch(numerics, "REF_TOOL", {})  # a Strata plan has no ref_tool: a lookup of one would be a KeyError
        self.patch(numerics, "LIBLLAMA", {})
        self.write_meminfo(avail_kb=56 * 1024 * 1024)  # strata-q4 needs more of the RAM than the llama.cpp rows do
        fake = helpers.q4_adapter(self.work)
        directory = os.path.join(self.work, "qwen4")
        os.makedirs(directory)
        model = helpers.q4_model(directory, **{"general.file_type": 12})  # Q3_K_M in the header
        Registry(os.path.join(self.work, "data")).add(model["descriptor"])
        self.q4_id, self.q4_path = model["id"], model["path"]
        self.start_log = os.path.join(self.work, "strata-starts.jsonl")
        os.environ["FAKE_STRATA_CALLS"] = self.start_log
        self.cfg4 = copy.deepcopy(self.cfg)
        self.cfg4["strata_q4"].update(exe=fake.exe, root=fake.root, python=self.script("python-strata-q4", FAKE_STRATA_Q4))
        self.c4 = Campaign.create(paths.campaign_root(), self.q4_path, "Q3_K_M", Q4_CONTEXT, "q4")
        self.c4.record_files([test_arms.stat_record(path) for path in model["descriptor"]["files"]])  # the files are sparse and tens of gigabytes: no hash
        self.open_phase("numerics", self.c4)

    def q4_file(self, name: str, shift: float | None = None, noise: float | None = None, env: dict | None = None, extra_args: list | None = None,
                server_env: dict | None = None, **fields) -> str:
        """The arm file of an arm of strata-q4: `shift` and `noise` are what the fake engine reads of its environment, `env` (the engine's variables) and `extra_args`
        (its flags) are the arm's `config_patch`, `server_env` the arm's own `env` (the server's)."""
        patch = {"env": {**({"FAKE_SHIFT": str(shift)} if shift is not None else {}), **({"FAKE_NOISE": str(noise)} if noise is not None else {}), **(env or {})}}
        if extra_args:
            patch["extra_args"] = extra_args
        data = {"name": name, "model_id": self.q4_id, "engine": "strata-q4", "options": {"max_context": Q4_CONTEXT},
                **({"config_patch": {"strata_q4": patch}} if patch["env"] or extra_args else {}), **({"env": server_env} if server_env else {}), **fields}
        path = os.path.join(self.work, name + ".json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        return path

    def usual(self) -> tuple:
        """The base, an arm that is the base's numbers again, one that moves them a little and one that moves them far."""
        return self.q4_file("base"), [self.q4_file("same"), self.q4_file("near", 0.05), self.q4_file("far", 0.5)]

    def plan4(self, base=None, arm_files=None, rules_=None, **kwargs) -> dict:
        if base is None or arm_files is None:
            usual_base, usual_arms = self.usual()
            base, arm_files = usual_base if base is None else base, usual_arms if arm_files is None else arm_files
        return numerics.plan(self.c4, kwargs.pop("config", self.cfg4), base, arm_files, FAST_RULES if rules_ is None else rules_, root=self.root, **kwargs)

    def run4(self, **kwargs) -> dict:
        return numerics.run(self.c4, kwargs.pop("config", self.cfg4), root=self.root, note=self.notes.append, **kwargs)

    def dir4(self, *names: str, name: str = "numerics") -> str:
        return os.path.join(self.c4.dir, name, *names)

    def starts(self) -> list:
        """Every start of the fake engine, in order: `{"args", "env", "argv"}` of its run config."""
        if not os.path.exists(self.start_log):
            return []
        with open(self.start_log, encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]

    def refused4(self, pattern: str, exception=numerics.ERRORS, **kwargs) -> None:
        with self.assertRaisesRegex(exception, pattern):
            self.plan4(**kwargs)
        self.assertFalse(os.path.exists(self.dir4(name=kwargs.get("name", "numerics"))))
        self.assertEqual(self.submitted, [])
        self.assertEqual(Campaign.open(os.path.dirname(self.c4.dir), "q4").state["phases"]["numerics"]["status"], "pending")


class StrataPlanTest(StrataBase):
    def test_plan_accepts_strata_q4(self):
        result = self.plan4()
        self.assertEqual((result["base"], result["arms"]), ("base", ["same", "near", "far"]))
        self.assertEqual(self.submitted, [["numerics-run", "q4"]])
        self.assertEqual(Campaign.open(os.path.dirname(self.c4.dir), "q4").state["phases"]["numerics"]["status"], "running")
        doc = read_json(self.dir4("PLAN.json"))
        self.assertEqual(sorted(doc), ["arms", "base", "files", "model", "prompts"])
        for entry in [doc["base"]] + doc["arms"]:
            self.assertEqual(sorted(entry), ["argv", "engine", "env", "name", "spec", "variant"])  # no `args`: nothing of it is handed to ref_tool
            self.assertEqual((entry["engine"], entry["variant"]), ("strata-q4", None))
            self.assertEqual(entry["spec"]["model_id"], self.q4_id)
        self.assertEqual(doc["arms"][1]["spec"]["config_patch"], {"strata_q4": {"env": {"FAKE_SHIFT": "0.05"}}})  # the arm as it was given, not as a run starts it
        self.assertEqual(doc["arms"][1]["env"]["FAKE_SHIFT"], "0.05")
        self.assertEqual(doc["base"]["argv"][1:3], [os.path.join(self.cfg4["strata_q4"]["root"], "terminal", "serve", "server.py"), "--engine"])
        self.assertEqual([entry["file"] for entry in doc["prompts"]], list(FEW_PROMPTS))
        self.assertEqual(os.path.realpath(doc["model"]), os.path.realpath(self.q4_path))
        self.assertEqual(doc["files"], self.c4.state["invariants"]["files"])
        self.assertEqual(self.starts(), [])  # planned, nothing started
        self.assertFalse(os.path.exists(self.dir4("tokens")))

    def test_the_rules_are_written_with_the_plan_and_the_topk_is_theirs(self):
        self.plan4(rules_={"kl": {"bootstrap": 40, "topk": 8}})
        self.assertEqual(read_json(self.dir4("RULES.json"))["kl"]["topk"], 8)

    def test_plan_accepts_a_strata_q4_variant(self):
        """The variant's engine and tree replace the pinned ones in the arm's launch; nothing of ref_tool's headers is looked at."""
        tree = os.path.join(self.work, "tree-q41")
        os.makedirs(os.path.join(tree, "terminal", "serve"))
        open(os.path.join(tree, "terminal", "serve", "server.py"), "w").close()
        record = test_arms.VariantArmTest.make_variant(self, "q41", family="strata-q4", flavour=None, tree={"dest": tree})
        os.chmod(record["binaries"]["exe"], 0o755)
        self.plan4(base=self.q4_file("base", variant="q41"), arm_files=[self.q4_file("new", variant="q41"), self.q4_file("pinned")])
        doc = read_json(self.dir4("PLAN.json"))
        self.assertEqual([entry["variant"] for entry in [doc["base"]] + doc["arms"]], ["q41", "q41", None])
        self.assertEqual(doc["base"]["argv"][1], os.path.join(tree, "terminal", "serve", "server.py"))  # the variant's server
        self.assertEqual(doc["arms"][1]["argv"][1], os.path.join(self.cfg4["strata_q4"]["root"], "terminal", "serve", "server.py"))

    def test_a_variant_that_is_not_there_is_refused(self):
        self.refused4("variant q4x", base=self.q4_file("base", variant="q4x"), arm_files=[self.q4_file("a")])

    def test_inkling_is_refused_with_its_reason_in_a_strata_q4_plan_too(self):
        for engine in ("strata-inkling", "strata"):
            with self.subTest(engine=engine):
                self.refused4(r"^numerics for %s is not built: the engine has no STRATA_FOLLOW$" % engine, exception=phases.PhaseError,
                              base=self.q4_file("base"), arm_files=[self.q4_file("a", engine=engine)])

    def test_a_plan_has_one_engine(self):
        self.refused4(r"^arm 'a' runs llama-vulkan, the base runs strata-q4: a plan measures one engine, so every arm must have the base's engine$",
                      exception=phases.PhaseError, base=self.q4_file("base"), arm_files=[self.q4_file("a", engine="llama-vulkan")])

    def test_an_arm_may_not_set_what_the_measurement_sets(self):
        for name in ("STRATA_FOLLOW", "STRATA_FOLLOW_DIR", "STRATA_FOLLOW_LOGPOS", "STRATA_LOGPOS", "STRATA_LOGPOS_TOPK", "STRATA_DUMP_TOKENS_DIR"):
            for where, arm in (("config_patch", self.q4_file("a", env={name: "x"})), ("env", self.q4_file("a", server_env={name: "x"}))):
                with self.subTest(name=name, where=where):
                    self.refused4(r"^arm 'a': %s is set by the numerics themselves: it is how the engine is made to follow the reference$" % name,
                                  exception=phases.PhaseError, base=self.q4_file("base"), arm_files=[arm])

    def test_an_arm_that_the_first_hold_would_refuse_is_refused(self):
        self.refused4("no usable registered model 'nonexistent'", base=self.q4_file("base"), arm_files=[self.q4_file("a", model_id="nonexistent")])
        self.refused4("context", base=self.q4_file("base"), arm_files=[self.q4_file("a", options={"max_context": Q4_CONTEXT * 2})])
        self.refused4("--max-context is refused", base=self.q4_file("base"), arm_files=[self.q4_file("a", extra_args=["--max-context", "4096"])])

    def test_an_arm_that_differs_from_the_base_in_the_pcie_mode_alone_is_refused_at_the_reproducible_share(self):
        """The finding of 2026-12-19 (fix2-knobs, 09-5): the reproducible mode runs every arm at `--pcie-frac 0`, where the link carries none of the misses, so direct mode has nothing
        to move and the arm reads exactly 0 against the base whatever the mode does. The knob `pcie_direct` could not fail its check."""
        direct = self.q4_file("direct", extra_args=["--pcie-mode", "direct"])
        self.refused4(r"^arm 'direct' differs from the base in --pcie-mode alone, and the reproducible mode runs both at --pcie-frac 0, .*cannot fail\. Give the base and the arm "
                      r"the same --pcie-frac \(0\.15, say\)", exception=phases.PhaseError, base=self.q4_file("base"), arm_files=[direct])
        self.refused4(r"^arm 'auto' differs from the base in --pcie-mode alone", exception=phases.PhaseError,
                      base=self.q4_file("base", extra_args=["--pcie-mode", "direct"]), arm_files=[self.q4_file("auto")])  # the arm that leaves the mode out is the same difference

    def test_the_same_share_on_both_sides_makes_the_pcie_mode_measurable(self):
        share = ["--pcie-frac", "0.15"]
        self.plan4(base=self.q4_file("base", extra_args=share), arm_files=[self.q4_file("direct", extra_args=share + ["--pcie-mode", "direct"])])
        self.assertEqual(read_json(self.dir4("PLAN.json"))["arms"][0]["name"], "direct")

    def test_an_arm_that_changes_something_else_beside_the_pcie_mode_is_measured(self):
        self.plan4(base=self.q4_file("base"), arm_files=[self.q4_file("both", 0.05, extra_args=["--pcie-mode", "direct"])])  # the shift is a difference that the check can see
        self.assertEqual([entry["name"] for entry in read_json(self.dir4("PLAN.json"))["arms"]], ["both"])

    def test_the_plan_needs_no_ref_tool(self):
        self.assertEqual(numerics.REF_TOOL, {})  # StrataBase emptied them: this plan was made without a lookup
        self.plan4()

    def test_names_must_be_distinct(self):
        self.refused4("arm name 'a' is used twice", exception=phases.PhaseError, base=self.q4_file("base"), arm_files=[self.q4_file("a"), self.q4_file("a", 0.1)])

    def test_a_named_plan_is_a_measurement_of_its_own(self):
        self.plan4(name="numerics-c1")
        self.assertEqual(self.submitted, [["numerics-run", "q4", "--name", "numerics-c1"]])
        self.assertEqual(Campaign.open(os.path.dirname(self.c4.dir), "q4").state["phases"]["numerics"]["status"], "pending")
        self.assertTrue(os.path.exists(self.dir4("PLAN.json", name="numerics-c1")))


class StrataRunTest(StrataBase):
    def run_usual(self) -> dict:
        self.plan4()
        return self.run4()

    def test_reference_tokens_are_dumped_in_the_reproducible_mode(self):
        self.run_usual()
        first = self.starts()[0]
        env = first["env"]
        self.assertEqual(env["STRATA_DUMP_TOKENS_DIR"], self.dir4("tokens"))
        self.assertEqual((env["STRATA_IQ_MT_MIN"], env["STRATA_PREFILL_CPU_SHARE"]), ("1", "0"))
        self.assertEqual([name for name in env if name.startswith(("STRATA_FOLLOW", "STRATA_LOGPOS"))], [])  # the dump run is not forced and writes no row
        self.assertEqual(first["args"][-6:], REPRODUCIBLE_ARGS)  # last: the engine takes the last of a repeated flag
        self.assertEqual(first["args"][first["args"].index("--expert-cache") + 1], "auto")  # the arm's own, the adapter's
        files = sorted(os.listdir(self.dir4("tokens")))
        self.assertEqual(len(files), len(FEW_PROMPTS))
        for name in files:
            self.assertEqual(len(slurp(self.dir4("tokens", name)).strip().split(",")), 64)  # the rules' continuation_tokens
        dump = read_json(self.dir4("dump.json"))
        self.assertEqual([entry["file"] for entry in dump["prompts"]], list(FEW_PROMPTS))
        self.assertEqual([entry["name"] for entry in dump["prompts"]], [os.path.splitext(file)[0] for file in FEW_PROMPTS])
        self.assertEqual(sorted(entry["key"] + ".txt" for entry in dump["prompts"]), files)
        self.assertEqual([entry["tokens"] for entry in dump["prompts"]], [64] * len(FEW_PROMPTS))
        self.assertEqual(dump["prompts"][0]["prompt_tokens"], len(tokens("<user>%s<end><assistant>" % slurp(os.path.join(workloads.PROMPT_DIR, "quick.txt")))))

    def test_the_prompts_are_asked_greedy_with_the_thinking_off_in_the_order_of_the_plan(self):
        self.run_usual()
        with open(self.dir4("arms", "dump", "engine.log"), encoding="utf-8") as stream:
            bodies = [json.loads(line[len("REQUEST "):]) for line in stream if line.startswith("REQUEST ")]
        self.assertEqual([body["messages"] for body in bodies], [[{"role": "user", "content": slurp(os.path.join(workloads.PROMPT_DIR, file))}] for file in FEW_PROMPTS])
        for body in bodies:
            self.assertEqual((body["max_tokens"], body["temperature"], body["stream"]), (64, 0, False))
            self.assertEqual((body["chat_template_kwargs"], body["reasoning_effort"]), ({"enable_thinking": False}, "off"))

    def test_scored_runs_follow_the_reference(self):
        self.run_usual()
        starts = self.starts()
        self.assertEqual(len(starts), 6)  # the dump, the base, the base again (the floor) and the three arms
        for index, name in enumerate(("base", "floor", "arm-same", "arm-near", "arm-far"), 1):
            env = starts[index]["env"]
            self.assertEqual(env["STRATA_FOLLOW_DIR"], self.dir4("tokens"), name)
            self.assertEqual(env["STRATA_FOLLOW_LOGPOS"], self.dir4(name + ".logpos"), name)
            self.assertEqual(env["STRATA_LOGPOS_TOPK"], "20", name)  # the rules' kl.topk
            self.assertNotIn("STRATA_DUMP_TOKENS_DIR", env, name)
            self.assertEqual((env["STRATA_IQ_MT_MIN"], env["STRATA_PREFILL_CPU_SHARE"]), ("1", "0"), name)
            self.assertEqual(starts[index]["args"][-6:], REPRODUCIBLE_ARGS, name)
            lines = slurp(self.dir4(name + ".logpos")).splitlines()
            self.assertEqual(len(lines), 64 * len(FEW_PROMPTS), name)
            self.assertEqual(len(lines[0].split("\t")), 8 + 20, name)
            spans = read_json(self.dir4(name + ".spans.json"))
            self.assertEqual([(span["name"], span["first_line"], span["end_line"]) for span in spans["prompts"]],
                             [(os.path.splitext(file)[0], 64 * number, 64 * (number + 1)) for number, file in enumerate(FEW_PROMPTS)], name)
        self.assertEqual([starts[index]["env"].get("FAKE_SHIFT") for index in range(2, 6)], [None, None, "0.05", "0.5"])  # the arms' own variables are there too
        again = read_json(self.dir4("dump.json"))["prompts"]
        self.assertEqual([span["prompt_tokens"] for span in read_json(self.dir4("floor.spans.json"))["prompts"]], [entry["prompt_tokens"] for entry in again])

    def test_the_topk_of_the_rules_is_what_the_engine_is_asked_and_what_the_gate_reads(self):
        self.plan4(rules_={"kl": {"bootstrap": 40, "topk": 8}})
        self.run4()
        self.assertEqual({start["env"].get("STRATA_LOGPOS_TOPK") for start in self.starts()[1:]}, {"8"})
        self.assertEqual(len(slurp(self.dir4("base.logpos")).splitlines()[0].split("\t")), 8 + 8)

    def test_every_run_is_one_arm_of_the_arms_machinery_with_its_own_directory_and_record(self):
        self.run_usual()
        self.assertEqual(sorted(os.listdir(self.dir4("arms"))), ["arm-far", "arm-near", "arm-same", "base", "dump", "floor"])
        for name in os.listdir(self.dir4("arms")):
            record = read_json(self.dir4("arms", name, "arm.json"))
            self.assertIsNone(record["failed"], name)
            self.assertEqual((record["engine"], record["name"], record["requests"]), ("strata-q4", name, []))  # no workload: the session asked

    def test_an_arms_own_flags_come_after_the_reproducible_mode_and_win(self):
        arm = self.q4_file("swaps", extra_args=["--adapt-swaps", "12"], env={"STRATA_IQ_MT_MIN": "0"})
        self.plan4(base=self.q4_file("base"), arm_files=[arm])
        self.run4()
        starts = self.starts()
        self.assertEqual(starts[3]["args"][-8:], REPRODUCIBLE_ARGS + ["--adapt-swaps", "12"])  # the engine takes the last
        self.assertEqual((starts[3]["env"]["STRATA_IQ_MT_MIN"], starts[3]["env"]["STRATA_PREFILL_CPU_SHARE"]), ("0", "0"))
        self.assertEqual(starts[1]["args"][-6:], REPRODUCIBLE_ARGS)  # the base's own are the mode's

    def test_the_owners_configured_flags_and_variables_are_every_runs(self):
        self.cfg4["strata_q4"]["extra_args"] = ["--spec", "3"]
        self.cfg4["strata_q4"]["env"] = {"STRATA_OWNERS": "1"}
        self.plan4()
        self.run4()
        for start in self.starts():
            self.assertEqual(start["args"][-8:-6], ["--spec", "3"])
            self.assertEqual(start["env"]["STRATA_OWNERS"], "1")

    def test_a_variant_runs_its_tree_and_its_engine(self):
        tree = os.path.join(self.work, "tree-q41")
        os.makedirs(os.path.join(tree, "terminal", "serve"))
        open(os.path.join(tree, "terminal", "serve", "server.py"), "w").close()
        record = test_arms.VariantArmTest.make_variant(self, "q41", family="strata-q4", flavour=None, tree={"dest": tree})
        os.chmod(record["binaries"]["exe"], 0o755)
        self.plan4(base=self.q4_file("base"), arm_files=[self.q4_file("new", variant="q41")])
        self.run4()
        starts = self.starts()
        self.assertEqual([start["argv"][0] for start in starts[:3]], [os.path.join(self.cfg4["strata_q4"]["root"], "terminal", "serve", "server.py")] * 3)
        self.assertEqual(starts[3]["argv"][0], os.path.join(tree, "terminal", "serve", "server.py"))
        self.assertEqual(read_json(self.dir4("arms", "arm-new", "arm.json"))["variant"], "q41")

    def test_a_variant_that_changed_since_the_plan_is_refused_before_anything_starts(self):
        tree = os.path.join(self.work, "tree-q41")
        os.makedirs(os.path.join(tree, "terminal", "serve"))
        open(os.path.join(tree, "terminal", "serve", "server.py"), "w").close()
        record = test_arms.VariantArmTest.make_variant(self, "q41", family="strata-q4", flavour=None, tree={"dest": tree})
        os.chmod(record["binaries"]["exe"], 0o755)
        self.plan4(base=self.q4_file("base"), arm_files=[self.q4_file("new", variant="q41")])
        with open(record["binaries"]["exe"], "a", encoding="utf-8") as stream:
            stream.write("rebuilt\n")
        with self.assertRaisesRegex(numerics.NumericsError, r"arm 'new': .*q41"):
            self.run4()
        self.assertEqual(self.starts(), [])

    # ---- the gate

    def test_the_report_is_the_gate_of_each_arm_against_the_bases_second_start(self):
        found = self.run_usual()
        doc = read_json(self.dir4("NUMERICS.json"))
        self.assertEqual(json.loads(json.dumps(found)), doc)
        self.assertEqual(sorted(doc), ["arms", "base_name", "floor", "limits_changed", "slots"])
        self.assertEqual(doc["base_name"], "base")
        self.assertEqual(sorted(doc["arms"]), ["far", "near", "same"])
        self.assertEqual(doc["floor"]["n"], (64 - 1) * len(FEW_PROMPTS))  # the first row of a prompt is its first token, which is never judged
        self.assertEqual(doc["floor"]["first"]["n"], len(FEW_PROMPTS))
        for gate_ in doc["arms"].values():
            self.assertEqual(gate_["arm"]["n"], doc["floor"]["n"])

    def test_zero_floor_ruling(self):
        """Ruling (the controller's): the base reproduced itself bit for bit (KL 0, top-1 100 %), so the noise has no scale and a ratio to it means nothing. The gate judges
        the arm by the absolute limits of the rules instead (`kl.zero_floor_kl_max` 0.01 nats of mean KL20 and `kl.zero_floor_top1_min_pct` 97 % of top-1, the gate of the user's
        route-prior study of 2026-11-29), and the confident flips as always; the ratios stay `null` for an arm that is not exact (never Infinity). An exact arm passes."""
        found = self.run_usual()
        self.assertEqual((found["floor"]["mean"], found["floor"]["p95"], found["floor"]["max"], found["floor"]["top1"], found["floor"]["flips"]), (0.0, 0.0, 0.0, 100.0, 0))
        same, near, far = (found["arms"][name] for name in ("same", "near", "far"))
        self.assertEqual((same["pass"], same["ratio"], same["p95_ratio"], same["reasons"], same["top1_points"]), (True, 1.0, 1.0, [], 0.0))
        self.assertTrue(0.0 < near["arm"]["mean"] < 0.01 and near["arm"]["top1"] >= 97.0, near["arm"])  # inside both limits
        self.assertEqual((near["pass"], near["reasons"], near["ratio"], near["p95_ratio"], near["floor"]), (True, [], None, None, "within"))
        self.assertGreater(far["arm"]["mean"], 0.01)  # above the limit of the mean; its top-1 is just inside the other
        self.assertGreaterEqual(far["arm"]["top1"], 97.0)
        self.assertFalse(far["pass"])
        self.assertEqual(far["reasons"], ["the mean KL20 is %.4g, above the limit of 0.01 that a baseline that reproduced itself exactly has (kl.zero_floor_kl_max)"
                                          % far["arm"]["mean"]])
        self.assertEqual((far["ratio"], far["p95_ratio"], far["floor"]), (None, None, "degraded"))
        self.assertLess(far["top1_points"], 0.0)
        json.dumps(found, allow_nan=False)  # a file never holds Infinity or NaN
        text = slurp(self.dir4("NUMERICS.md"))
        self.assertIn("The base reproduced itself exactly", text)
        self.assertIn("a mean KL20 of at most 0.01 and a top-1 agreement of at least 97 %", text)
        self.assertRegex(text, r"\| same \| 0\.00000 \| 1\.000 \| 1\.000 \| \+0\.00 \|")
        self.assertRegex(text, r"\| near \| 0\.000\d+ \| n/a \| n/a \|.*\| within \| PASS \|")
        self.assertRegex(text, r"\| far \| 0\.0\d+ \| n/a \| n/a \|.*\| degraded \| FAIL: the mean KL20 is ")

    def test_the_absolute_limits_are_the_rules_of_the_plan(self):
        """`--rule kl.zero_floor_kl_max=0.0001` makes the arm that was inside the limit fail, and the reason names the limit that the rules say."""
        self.plan4(base=self.q4_file("base"), arm_files=[self.q4_file("near", 0.05)],
                   rules_={"kl": {"bootstrap": 40, "zero_floor_kl_max": 0.0001}, "notes": "a limit that makes the arm that was inside fail"})
        found = self.run4()
        self.assertFalse(found["arms"]["near"]["pass"])
        self.assertRegex(found["arms"]["near"]["reasons"][0], r"above the limit of 0.0001 that a baseline that reproduced itself exactly has \(kl.zero_floor_kl_max\)")

    def test_the_report_says_when_an_arm_ran_with_another_number_of_experts_in_the_cache_than_the_base(self):
        """The finding of 2026-12-18 (05, 5): in numerics-1217 the arm pin33 ran with 4717 experts in the cache against the base's 4718 and 1 of its 1536 rows differed by
        a rounding (logprob -0.0000162 against -0.0000165); the report printed 0.00000, `n/a` and PASS, and engines/README.md makes the same number a condition of a result
        that is claimed to be bitwise."""
        slots = lambda number: {"FAKE_SLOTS": str(number)}
        self.plan4(base=self.q4_file("base", env=slots(4718)), arm_files=[self.q4_file("same", env=slots(4718)), self.q4_file("pin", env=slots(4717)),
                                                                            self.q4_file("near", 0.05, env=slots(4718))])
        found = self.run4()
        self.assertEqual(found["slots"], {"base": 4718, "floor": 4718})
        self.assertEqual(found["arms"]["same"]["slots"], {"arm": 4718, "base": 4718, "same": True})
        self.assertEqual((found["arms"]["same"]["bitwise"], found["arms"]["same"]["exact"]), ("exact", True))
        self.assertEqual(found["arms"]["pin"]["slots"], {"arm": 4717, "base": 4718, "same": False})
        self.assertEqual(found["arms"]["pin"]["bitwise"], "not comparable: the expert cache held 4717 experts, the base's 4718")
        self.assertTrue(found["arms"]["pin"]["pass"])  # the rows are the base's: the verdict is the gate's and does not change
        self.assertRegex(found["arms"]["near"]["bitwise"], r"^not exact \(max KL20 [0-9.e-]+\)$")
        text = slurp(self.dir4("NUMERICS.md"))
        self.assertIn("The base ran with 4718 experts, its second start with 4718.", text)
        self.assertIn("| pin | not comparable: the expert cache held 4717 experts, the base's 4718 | 4717 |", text)
        self.assertIn("| same | exact | 4718 |", text)
        lines = numerics.summary_lines(found)
        self.assertIn("pin: PASS, ratio 1.000; bitwise: not comparable: the expert cache held 4717 experts, the base's 4718", lines)

    def test_a_log_without_the_cache_line_leaves_the_count_unknown_and_says_so(self):
        found = self.run_usual()
        self.assertEqual(found["slots"], {"base": None, "floor": None})
        self.assertEqual(found["arms"]["same"]["slots"], {"arm": None, "base": None, "same": None})
        self.assertEqual(found["arms"]["same"]["bitwise"], "exact (the experts in the cache were not found in the log)")
        self.assertIn("| same | exact (the experts in the cache were not found in the log) | n/a |", slurp(self.dir4("NUMERICS.md")))
        self.assertNotIn("None", slurp(self.dir4("NUMERICS.md")))

    def test_the_report_has_the_checks_of_the_absolute_limits_and_what_to_do_about_them(self):
        found = self.run_usual()
        self.assertEqual([item["rule"] for item in found["arms"]["far"]["limits"]], ["kl.zero_floor_kl_max", "kl.zero_floor_top1_min_pct", "the low end of the 95 % interval of the flips' difference"])
        text = slurp(self.dir4("NUMERICS.md"))
        self.assertRegex(text, r"\| far \| mean \| 0\.0\d+ \| <= 0\.0100 \| kl\.zero_floor_kl_max \| \*\*no\*\* \|")
        self.assertIn("can measure above them on a model that is sensitive to any reordering, whatever the size of the change, so they are for the user to set for a model, with the reason", text)

    def test_trailing_rows_that_have_no_forced_token_do_not_change_the_positions(self):
        """A build that writes the rows of a window past the forced text (target -1, as many as the drafts leave, other counts in other starts) gives the same positions."""
        trailing = {"FAKE_TRAILING": "3"}
        self.plan4(base=self.q4_file("base", env=trailing), arm_files=[self.q4_file("same", env=trailing), self.q4_file("near", 0.05, env=trailing)])
        found = self.run4()
        counts = {name: len(slurp(self.dir4(name + ".logpos")).splitlines()) for name in ("base", "floor", "arm-same", "arm-near")}
        self.assertGreater(len(set(counts.values())), 1, counts)  # the runs have not the same number of lines
        self.assertTrue(all(count >= 64 * len(FEW_PROMPTS) for count in counts.values()), counts)
        self.assertEqual(found["floor"]["n"], 63 * len(FEW_PROMPTS))  # and the same positions: the forced text's
        self.assertEqual({gate_["arm"]["n"] for gate_ in found["arms"].values()}, {found["floor"]["n"]})
        self.assertEqual((found["floor"]["mean"], found["arms"]["same"]["pass"], found["arms"]["same"]["ratio"], found["arms"]["near"]["pass"]), (0.0, True, 1.0, True))

    def test_a_floor_that_is_not_zero_gives_ratios(self):
        """A base that does not repeat itself (the fake's noise: the same arm moves with each start): the ratios are numbers and the report says no word of exactness."""
        self.plan4(base=self.q4_file("base", noise=0.05), arm_files=[self.q4_file("same", noise=0.05), self.q4_file("far", 0.5, noise=0.05)])
        found = self.run4()
        self.assertGreater(found["floor"]["mean"], 0.0)
        self.assertLess(found["floor"]["top1"], 100.0 + 1e-9)
        for arm in found["arms"].values():
            self.assertIsInstance(arm["ratio"], float)
            self.assertIsInstance(arm["p95_ratio"], float)
            self.assertFalse(any("undefined" in reason or "zero_floor" in reason for reason in arm["reasons"]))  # the ratio rules, not the limits of an exact baseline
        self.assertGreater(found["arms"]["far"]["ratio"], found["arms"]["same"]["ratio"])
        self.assertNotIn("reproduced itself exactly", slurp(self.dir4("NUMERICS.md")))

    def test_the_markdown_of_a_strata_report(self):
        self.run_usual()
        text = slurp(self.dir4("NUMERICS.md"))
        self.assertIn("# Numerics of %s on strata-q4" % os.path.basename(self.q4_path), text)
        self.assertIn("| arm | mean KL20 | ratio | p95 ratio | top-1 points |", text)
        for name in ("same", "near", "far"):
            self.assertIn("| %s |" % name, text)
        self.assertIn("## Floor", text)
        self.assertIn("`base` again", text)
        self.assertNotIn("CPU steps", text)  # nothing ran on the CPU
        self.assertNotIn("None", text)

    def test_the_journal_has_the_floor_and_each_arm(self):
        self.run_usual()
        text = slurp(os.path.join(self.c4.dir, "DIARIO.md"))
        self.assertIn("numerics: base base against itself again, mean KL20 0.00000", text)
        self.assertIn("same: PASS, ratio 1.000", text)
        self.assertIn("far: FAIL", text)

    # ---- the run from its files

    def test_a_run_that_is_done_starts_nothing_again(self):
        self.run_usual()
        starts = self.starts()
        again = self.run4()
        self.assertEqual(self.starts(), starts)
        self.assertEqual(sorted(again["arms"]), ["far", "near", "same"])

    def test_an_engine_that_dies_stops_the_run_and_the_next_run_goes_on_from_the_files(self):
        self.plan4()
        os.environ["FAKE_STRATA_DIE_AT"] = "3"  # the fourth start, the arm `same`
        with self.assertRaisesRegex(numerics.NumericsError, r"^arm-same: the engine run failed: engine exited with code 3 during the session"):
            self.run4()
        self.assertEqual(len(self.starts()), 4)
        self.assertFalse(os.path.exists(self.dir4("arm-same.spans.json")))
        self.assertTrue(all(os.path.exists(self.dir4(name)) for name in ("dump.json", "base.spans.json", "floor.spans.json")))
        del os.environ["FAKE_STRATA_DIE_AT"]
        found = self.run4()
        self.assertEqual(len(self.starts()), 4 + 3)  # the dump, the base and the floor are not run again: `same` (again), `near`, `far`
        self.assertEqual(sorted(found["arms"]), ["far", "near", "same"])
        self.assertEqual(len(slurp(self.dir4("arm-same.logpos")).splitlines()), 64 * len(FEW_PROMPTS))  # the rows of the run that died are not in it
        self.assertIsNone(read_json(self.dir4("arms", "arm-same", "arm.json"))["failed"])

    def test_a_dump_that_died_is_made_again_whole(self):
        self.plan4()
        os.environ["FAKE_STRATA_DIE_AT"] = "0"
        with self.assertRaisesRegex(numerics.NumericsError, r"^dump: the engine run failed"):
            self.run4()
        self.assertFalse(os.path.exists(self.dir4("dump.json")))
        del os.environ["FAKE_STRATA_DIE_AT"]
        self.run4()
        self.assertEqual(len(os.listdir(self.dir4("tokens"))), len(FEW_PROMPTS))

    def test_an_engine_that_died_and_is_broken_now_is_the_machines_error_and_the_pinned_one_that_the_plan_does_not_run_is_none(self):
        """`arms.run_arm` looks at an engine that did not become ready; this one was, and died after an update of the system took a library from it."""
        tree = os.path.join(self.work, "tree-q41")
        os.makedirs(os.path.join(tree, "terminal", "serve"))
        open(os.path.join(tree, "terminal", "serve", "server.py"), "w").close()
        record = test_arms.VariantArmTest.make_variant(self, "q41", family="strata-q4", flavour=None, tree={"dest": tree})
        os.chmod(record["binaries"]["exe"], 0o755)
        self.plan4(base=self.q4_file("base", variant="q41"), arm_files=[self.q4_file("new", variant="q41")])
        real, lost = numerics._strata_run, {"part": "libraries", "names": ["libamdhip64.so.7"], "changed": []}
        for exe, error, said in ((self.cfg4["strata_q4"]["exe"], numerics.NumericsError, "^dump: the engine run failed: engine exited with code 3 during the session"),
                                 (record["binaries"]["exe"], arms.EngineBroken, r"^Il motore della variante q41 non parte: manca la libreria libamdhip64\.so\.7\.$")):
            broken: list = []

            def run(*args) -> None:
                try:
                    real(*args)
                finally:
                    broken.append(exe)

            os.environ["FAKE_STRATA_DIE_AT"] = str(len(self.starts()))
            with self.subTest(said), mock.patch.object(system.Health, "problems", lambda health: {"strata-q4": lost} if health._adapters["strata-q4"].exe in broken else {}):
                with mock.patch.object(numerics, "_strata_run", run), self.assertRaisesRegex(error, said):
                    self.run4()
        del os.environ["FAKE_STRATA_DIE_AT"]
        self.assertEqual(sorted(self.run4()["arms"]), ["new"])  # mended

    def test_an_engine_that_writes_no_row_is_refused_with_the_prompt(self):
        self.plan4(base=self.q4_file("base", env={"FAKE_NO_ROWS": "1"}), arm_files=[self.q4_file("a")])
        with self.assertRaisesRegex(numerics.NumericsError, r"^base: the engine run failed: session failed: prompt quick: the engine wrote no row to .*base\.logpos "
                                                           r"\(a build with no STRATA_FOLLOW_LOGPOS, or no token file of the reference for this prompt\)"):
            self.run4()
        self.assertFalse(os.path.exists(self.dir4("base.spans.json")))

    def test_the_prompt_rows_of_a_merged_window_do_not_change_the_numbers(self):
        self.plan4(base=self.q4_file("base"), arm_files=[self.q4_file("merged", env={"FAKE_MERGED": "3"})])
        found = self.run4()
        self.assertEqual((found["floor"]["mean"], found["arms"]["merged"]["pass"], found["arms"]["merged"]["ratio"]), (0.0, True, 1.0))

    def test_a_row_in_the_wrong_place_is_refused(self):
        self.plan4(base=self.q4_file("base"), arm_files=[self.q4_file("a")])
        self.run4()
        with open(self.dir4("arm-a.logpos"), "a", encoding="utf-8") as stream:
            stream.write("999999\t2\t-1.0\t2\t-1.0\t1\t-9.0\t-3.0\t2:-1.0\n")
        spans = read_json(self.dir4("arm-a.spans.json"))
        spans["prompts"][-1]["end_line"] += 1
        with open(self.dir4("arm-a.spans.json"), "w", encoding="utf-8") as stream:
            json.dump(spans, stream)
        with self.assertRaisesRegex(numerics.NumericsError, r"arm-a\.logpos: prompt u5_01: position 999999 follows position \d+"):
            self.run4()

    def test_a_prompt_that_reads_as_another_length_in_a_run_is_refused(self):
        self.plan4(base=self.q4_file("base"), arm_files=[self.q4_file("a")])
        self.run4()
        spans = read_json(self.dir4("arm-a.spans.json"))
        spans["prompts"][0]["prompt_tokens"] += 1
        with open(self.dir4("arm-a.spans.json"), "w", encoding="utf-8") as stream:
            json.dump(spans, stream)
        with self.assertRaisesRegex(numerics.NumericsError, r"quick: .* tokens in the dump, .* in arm-a"):
            self.run4()

    # ---- the hold and the files

    def test_the_gpu_is_held_once_for_every_start_and_not_at_all_when_the_caller_holds_it(self):
        entered = []
        real = series.gpu_hold

        @contextlib.contextmanager
        def spy(*args, **kwargs):
            entered.append(("in", len(self.starts())))
            with real(*args, **kwargs):
                yield
            entered.append(("out", len(self.starts())))

        self.plan4()
        with mock.patch.object(series, "gpu_hold", spy):
            self.run4()
        self.assertEqual(entered, [("in", 0), ("out", 6)])
        self.plan4(name="numerics-c1")
        entered.clear()
        with mock.patch.object(series, "gpu_hold", spy):
            self.run4(name="numerics-c1", held=True)
        self.assertEqual(entered, [])
        self.assertEqual(len(self.starts()), 12)

    def test_a_reservation_lost_between_two_starts_of_the_engine_stops_the_run_before_the_next(self):
        self.plan4(base=self.q4_file("base"), arm_files=[self.q4_file("a")])
        holds = []
        real_hold = series.gpu_hold

        @contextlib.contextmanager
        def holding(*args, **kwargs):
            with real_hold(*args, **kwargs):
                holds.append(launcher.Hold("r1"))
                yield holds[-1]

        made = []

        def run(campaign, config, frozen, prompts, directory, name, entry, root, note):
            made.append(name)
            fsio.write_json(numerics._strata_marker(directory, name), {"prompts": []})
            if len(made) == 2:
                holds[0].why = "the launcher holds no GPU reservation (test)"
                holds[0].lost.set()

        with mock.patch.object(series, "gpu_hold", holding), mock.patch.object(numerics, "_strata_run", run), self.assertRaises(launcher.LauncherError) as raised:
            self.run4()
        self.assertEqual(raised.exception.code, "reservation_lost")
        self.assertEqual(made, ["dump", "base"])  # the floor and the arm did not start
        made.clear()
        with mock.patch.object(numerics, "_strata_run", run), mock.patch.object(numerics, "_report_strata", return_value={}):
            self.run4()
        self.assertEqual(made, ["floor", "arm-a"])  # the runs that were made are not made again

    def test_a_run_goes_on_only_with_the_engine_and_the_server_that_began_it(self):
        self.plan4(base=self.q4_file("base"), arm_files=[self.q4_file("a")])
        real = numerics._strata_run

        def run(campaign, config, frozen, prompts, directory, name, entry, root, note):
            if name == "floor":
                raise numerics.NumericsError("the floor: the engine run failed (test)")
            real(campaign, config, frozen, prompts, directory, name, entry, root, note)

        with mock.patch.object(numerics, "_strata_run", run), self.assertRaisesRegex(numerics.NumericsError, "^the floor: "):
            self.run4()
        self.assertEqual(list(read_json(self.dir4("ENGINE.json"))), ["the pinned build"])  # no ref_tool
        server = os.path.join(self.cfg4["strata_q4"]["root"], "terminal", "serve", "server.py")
        for path in (self.cfg4["strata_q4"]["exe"], server):
            with self.subTest(path=path):
                before = slurp(path)
                with open(path, "a", encoding="utf-8") as stream:
                    stream.write("# built again\n")
                with self.assertRaisesRegex(numerics.NumericsError, r"^the pinned build changed since the run began: dump\.json, base\.spans\.json of \S+/numerics were made by another engine .*"
                                                                    r"plan the numerics again: scripts/overgear numerics q4 "):
                    self.run4()
                self.assertEqual(len(self.starts()), 2)
                with open(path, "w", encoding="utf-8") as stream:
                    stream.write(before)
        self.run4()
        self.assertEqual(len(self.starts()), 4)  # the floor and the arm: the engine is the one that began it

    def test_a_run_waits_for_the_card_before_each_start(self):
        waits = []
        self.plan4(base=self.q4_file("base"), arm_files=[self.q4_file("a")])
        with mock.patch.object(series, "wait_for_card", lambda root, note: waits.append(len(self.starts()))):
            self.run4()
        self.assertEqual(waits, [0, 1, 2, 3])

    def test_the_files_of_a_strata_run(self):
        self.run_usual()
        names = sorted(os.listdir(self.dir4()))
        self.assertEqual(names, ["ENGINE.json", "NUMERICS.json", "NUMERICS.md", "PLAN.json", "RULES.json", "RULES.lock", "arm-far.logpos", "arm-far.spans.json", "arm-near.logpos",
                                 "arm-near.spans.json", "arm-same.logpos", "arm-same.spans.json", "arms", "base.logpos", "base.spans.json", "dump.json", "floor.logpos",
                                 "floor.spans.json", "tokens"])

    def test_the_model_that_drives_the_run_is_refused_first(self):
        self.plan4()
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.q4_id}):
            with self.assertRaisesRegex(handoff.HandoffError, "the model that drives you"):
                self.run4()
        self.assertEqual(self.starts(), [])

    def test_the_rules_are_frozen_by_the_first_run_and_checked_by_the_next(self):
        self.plan4()
        self.run4()
        self.assertTrue(os.path.exists(self.dir4("RULES.lock")))
        with open(self.dir4("RULES.json"), "a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaises(rules.RulesError):
            self.run4()

    def test_a_model_file_that_changed_since_the_intake_is_refused(self):
        self.plan4()
        os.utime(self.q4_path, (time.time() + 1000, time.time() + 1000))
        with self.assertRaisesRegex(numerics.NumericsError, "changed since intake"):
            self.run4()
        self.assertEqual(self.starts(), [])


if __name__ == "__main__":
    unittest.main()
