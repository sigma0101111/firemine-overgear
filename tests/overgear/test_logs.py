"""Tests of the engine log parsers against real logs saved in fixtures/.

s-d0-a.engine.log is the engine log of the Qwen4-35B-A3B Q8 speed lab's arm s-d0-a (Strata 0.2.26, DFlash2, six
requests, five pauses of the graphics driver). llama-vulkan-q8.server.log is the launcher's capture of two llama-server
starts of the same model (the adoption verification: four requests each, MTP drafts).
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

from overgear import logs, trees

HERE = os.path.dirname(os.path.abspath(__file__))


def fixture(name: str) -> str:
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return handle.read()


def lines_of(text: str, first: int, last: int) -> str:
    """Lines `first`..`last` (1-based, inclusive) of a text."""
    return "\n".join(text.splitlines()[first - 1:last]) + "\n"


class StrataLogTest(unittest.TestCase):
    def setUp(self):
        self.text = fixture("s-d0-a.engine.log")

    def test_parse_strata_decode_timing(self):
        d = logs.parse("strata-q4", self.text)
        self.assertGreater(d["windows"], 0)
        self.assertIn("wait_ms", d)

    def test_whole_log_aggregates(self):
        d = logs.parse("strata-q4", self.text)
        self.assertEqual(d["requests"], 6)
        self.assertEqual(d["windows"], 189 + 198 + 193 + 111 + 104 + 111)
        # window-weighted mean of the six "ms/window" and "adapt wait" values
        self.assertAlmostEqual(d["ms_per_window"], 25.041, places=3)
        self.assertAlmostEqual(d["wait_ms"], 2.439, places=3)
        self.assertEqual((d["draft_accepted"], d["draft_generated"]), (1398, 1813))
        self.assertAlmostEqual(d["draft_acceptance"], 1398 / 1813, places=4)
        # a pause that the engine says came between requests slowed none of them: it is counted apart (1083 ms, the first line of the log)
        self.assertEqual(d["kfd_pauses"], {"count": 4, "total_ms": 2145 + 1045 + 503 + 1209})
        self.assertEqual(d["kfd_between"], {"count": 1, "total_ms": 1083})

    def test_one_request_gives_its_own_numbers(self):
        # the second request: from its decode timing line (330) to its conversation cache line (335)
        d = logs.parse("strata-q4", lines_of(self.text, 330, 335))
        self.assertEqual(d["requests"], 1)
        self.assertEqual((d["prompt_tokens"], d["prompt_reused"], d["prompt_read"]), (66, 61, 5))
        self.assertEqual(d["prompt_eval_tok_s"], 9.3)
        self.assertEqual((d["eval_tokens"], d["eval_tok_s"]), (256, 69.0))
        self.assertEqual((d["draft_accepted"], d["draft_generated"]), (58, 144))
        self.assertEqual(d["windows"], 198)
        self.assertEqual(d["avg_t"], 1.73)
        self.assertEqual(d["tokens_per_window"], 1.29)
        self.assertEqual(d["ms_per_window"], 18.74)
        # the split: adapt wait + verify (GPU-reach wait + per-layer host + stage) + commit/emit + draft + adapt join + other
        self.assertEqual((d["wait_ms"], d["verify_ms"], d["gpu_wait_ms"], d["host_ms"], d["stage_ms"]),
                         (0.29, 16.40, 10.79, 4.77, 4.05))
        self.assertEqual((d["commit_ms"], d["draft_ms"], d["join_ms"], d["other_ms"]), (0.02, 2.01, 0.02, 0.00))
        self.assertEqual(d["swaps_per_window"], 2.4)
        self.assertEqual(d["kfd_pauses"], {"count": 1, "total_ms": 1045})
        self.assertEqual(d["kfd_between"], {"count": 0, "total_ms": 0})

    def test_a_log_with_no_timing_lines_has_no_windows(self):
        d = logs.parse("strata", "strata: gfx11 (RDNA3): 24 exact speed switches on by default\nsomething else\n")
        self.assertEqual(d["requests"], 0)
        self.assertEqual(d["windows"], 0)
        self.assertNotIn("wait_ms", d)
        self.assertEqual(d["kfd_pauses"], {"count": 0, "total_ms": 0})

    def test_the_inkling_engine_is_not_read_through_the_strata_engines_lines(self):
        # Inkling's engine prints no `strata serve: prompt ...` line and no window line: its requests are the server's `[strata] done:`
        # lines (test_profile.InklingDoneLinesTest); a Strata engine's log has none of those, so it holds no request of Inkling's
        found = logs.parse("strata-inkling", self.text)
        self.assertEqual(found["requests"], 0)
        self.assertNotIn("eval_tokens", found)

    def test_the_inkling_engine_has_no_line_for_the_pauses_of_the_graphics_driver_and_so_no_count(self):
        """Only the `strata` program prints the pause line (`gpu_pause_request_line` of generate.cpp): `strata-inkling` is another binary, and its
        eight arms of 2026-12 said 0 pauses, a figure nobody measured, where the table of RESULT.md says `-` for an engine that is not measured.
        Even a log that holds the line, which is a Strata engine's, gives Inkling no pause."""
        for text in ("", self.text):
            with self.subTest(lines=len(text.splitlines())):
                found = logs.parse("strata-inkling", text)
                self.assertNotIn("kfd_pauses", found)
                self.assertNotIn("kfd_between", found)

    def test_a_pause_between_requests_is_not_a_pause_of_a_request(self):
        """Ten of the 21 pause lines of the arm pin33/base1 (3,430 of 11,112 ms) came between requests: they slowed no request."""
        text = ("strata serve: the graphics driver paused the GPU for 539 ms between requests while Linux moved memory the GPU uses\n"
                "strata serve: the graphics driver paused the GPU for 424 ms during this request while Linux moved memory the GPU uses; "
                "the request was slower by up to that much\n")
        found = logs.parse("strata-q4", text)
        self.assertEqual((found["kfd_pauses"], found["kfd_between"]), ({"count": 1, "total_ms": 424}, {"count": 1, "total_ms": 539}))


class ThinkingBudgetTest(unittest.TestCase):
    """A request whose thinking reaches the server's budget is two lines of the engine's log: strata-thinking-budget.engine.log is the engine's own log of the
    arm qwen4-q8-1m/series/pin33/arms/base2 from its request 23 (92 tokens) to its request 25 (85 tokens); the middle one is request 24 of the brain's
    workload `cc`, which thought to 512 tokens (lines 11 and 20 of the file), was closed with a sentence and went on for 93 tokens more: the stream counted
    623 tokens, the server said `done: 623 tokens in 8 s (138.5 tok/s)`. 41 of the 1,045 timed `cc` requests of the 33 arms of strata-q4 were such."""

    def setUp(self):
        self.text = fixture("strata-thinking-budget.engine.log")

    def test_the_two_lines_are_one_request_with_the_sum_of_their_tokens_and_milliseconds(self):
        found = logs.parse("strata-q4", lines_of(self.text, 11, 20))
        self.assertEqual(found["requests"], 1)
        self.assertEqual(found["eval_tokens"], 512 + 93)
        self.assertEqual(found["eval_tok_s"], 138.5)  # (512 + 93) tokens in (3750 + 618) ms: the server's own `done` figure of the request
        self.assertEqual((found["draft_accepted"], found["draft_generated"]), (308 + 66, 404 + 72))
        self.assertEqual((found["continuations"], found["wrapup_tokens"]), (1, 18))  # the second line read 19 tokens: the 512th and the 18 of the sentence

    def test_the_prompt_is_the_first_lines_what_the_client_sent(self):
        found = logs.parse("strata-q4", lines_of(self.text, 11, 20))
        self.assertEqual((found["prompt_tokens"], found["prompt_reused"], found["prompt_read"]), (31888, 21288, 10600))
        self.assertEqual(found["prompt_eval_tok_s"], 2875.5)

    def test_the_requests_around_it_stay_single(self):
        found = logs.parse("strata-q4", self.text)
        self.assertEqual(found["requests"], 3)
        self.assertEqual(found["eval_tokens"], 92 + 605 + 85)
        self.assertEqual(found["eval_tok_s"], round((116.4 + 138.5 + 154.6) / 3, 2))
        self.assertEqual(found["continuations"], 1)
        self.assertEqual(logs.parse("strata-q4", lines_of(self.text, 1, 9))["requests"], 1)
        single = logs.parse("strata-q4", lines_of(self.text, 1, 9))
        self.assertEqual((single["eval_tokens"], single["eval_tok_s"]), (92, 116.4))
        self.assertNotIn("continuations", single)
        self.assertNotIn("wrapup_tokens", single)

    def test_a_line_that_came_late_is_no_second_line_of_the_request_before_it(self):
        """The window of a request that holds the second line of the one before (it came after the window was read) holds that line first: nothing in the
        window is the first line of its request, so it is a request of its own and the window holds two requests, which is why it has no figure."""
        late = logs.parse("strata-q4", lines_of(self.text, 20, 28))
        self.assertEqual(late["requests"], 2)
        self.assertNotIn("continuations", late)
        self.assertEqual(late["eval_tokens"], 93 + 85)

    def test_a_second_line_is_exact_about_what_it_reused_and_what_it_read(self):
        first = ("strata serve: prompt 1000 tokens = 0 reused + 1000 read in 100 ms (10000.0 tok/s), 512 generated in 4000 ms (128.0 tok/s), "
                 "drafts accepted 300 of 400, 2 checkpoints\n")
        for reused, read, joined in ((1000 + 512 - 1, 19, True), (1000 + 512, 19, False), (1000 + 512 - 2, 19, False),
                                     (1000 + 512 - 1, logs.WRAPUP_READ_MAX, True), (1000 + 512 - 1, logs.WRAPUP_READ_MAX + 1, False)):
            second = ("strata serve: prompt %d tokens = %d reused + %d read in 10 ms (1900.0 tok/s), 50 generated in 400 ms (125.0 tok/s), "
                      "drafts accepted 30 of 40, 2 checkpoints\n" % (reused + read, reused, read))
            with self.subTest(reused=reused, read=read):
                found = logs.parse("strata-q4", first + second)
                self.assertEqual(found["requests"], 1 if joined else 2)
                self.assertEqual(found["eval_tokens"], 562)

    def test_llama_cpp_lines_are_not_joined(self):
        text = fixture("llama-vulkan-q8.server.log")
        self.assertNotIn("continuations", logs.parse("llama-vulkan", text))


class LlamaLogTest(unittest.TestCase):
    def setUp(self):
        self.text = fixture("llama-vulkan-q8.server.log")

    def test_one_request(self):
        d = logs.parse("llama-vulkan", lines_of(self.text, 17, 22))
        self.assertEqual(d["requests"], 1)
        self.assertEqual((d["prompt_eval_tokens"], d["prompt_eval_tok_s"]), (47, 77.55))
        self.assertEqual((d["eval_tokens"], d["eval_tok_s"]), (128, 34.85))
        self.assertEqual((d["draft_accepted"], d["draft_generated"]), (55, 71))
        self.assertAlmostEqual(d["draft_acceptance"], 55 / 71, places=4)
        self.assertEqual(d["draft_mean_len"], 1.77)

    def test_whole_log_has_eight_requests_and_sums_counts(self):
        d = logs.parse("llama-hip", self.text)
        self.assertEqual(d["requests"], 8)
        self.assertEqual(d["eval_tokens"], 8 * 128)
        self.assertEqual(d["prompt_eval_tokens"], 2 * (47 + 3 * 4))
        # the rate is the mean of the eight printed rates
        rates = [34.85, 40.93, 41.77, 41.43, 39.33, 43.37, 43.62, 43.81]
        self.assertAlmostEqual(d["eval_tok_s"], sum(rates) / 8, places=2)

    def test_prompt_eval_line_is_not_taken_for_the_eval_line(self):
        d = logs.parse("llama-vulkan", lines_of(self.text, 17, 17))
        self.assertEqual(d["prompt_eval_tok_s"], 77.55)
        self.assertNotIn("eval_tok_s", d)
        self.assertNotIn("eval_tokens", d)

    def test_a_server_without_drafts_has_no_acceptance(self):
        d = logs.parse("llama-vulkan", lines_of(self.text, 17, 18))
        self.assertEqual(d["requests"], 1)
        self.assertNotIn("draft_acceptance", d)

    def test_unknown_lines_are_ignored(self):
        self.assertEqual(logs.parse("llama-vulkan", "hello\nfatal: nothing to see\n\n"), {"requests": 0})


class DrafterTest(unittest.TestCase):
    """Whether a Strata engine's own log says its drafter started: the lines of the real logs, and the line of the Inkling engine that
    lost its drafter on 2026-12-09 ("DFlash 2: the unembed format 106 is not supported by the HIP drafter: no drafter")."""

    NO_DRAFTER = "DFlash 2: the unembed format 106 is not supported by the HIP drafter: no drafter\n"

    def test_the_dflash2_drafter_of_a_strata_q4_start_is_on(self):
        text = fixture("s-d0-a.engine.log")
        self.assertIn("DFlash2 drafter on (", text)
        self.assertIs(logs.drafter("strata-q4", text), True)

    def test_a_log_that_says_neither_leaves_it_unknown(self):
        for name, engine in (("inkling.server.log", "strata-inkling"), ("strata-stages.engine.log", "strata")):
            with self.subTest(name):
                self.assertIsNone(logs.drafter(engine, fixture(name)))
        self.assertIsNone(logs.drafter("strata-q4", ""))
        self.assertIsNone(logs.drafter("strata-q4", "strata serve: windows up to 8 tokens; no MTP layer is loaded (--draft-fallback none)\n"))

    def test_no_drafter_is_off(self):
        self.assertIs(logs.drafter("strata-inkling", "[strata] starting the engine\n[strata] " + self.NO_DRAFTER + "ready\n"), False)

    def test_off_wins_over_a_line_that_says_it_is_on(self):
        text = "[strata] DFlash 2 drafter: loading its weights\n[strata] " + self.NO_DRAFTER
        self.assertIs(logs.drafter("strata-inkling", text), False)

    def test_the_dflash_2_line_of_the_inkling_engine_is_on(self):
        self.assertIs(logs.drafter("strata-inkling", "[strata] DFlash 2 drafter: 551.6 MB, block 16\n"), True)

    LOADED = "strata mtp: draft layer loaded (native Q8_0/Q8_0), 912 MiB of VRAM (experts 816, dense 66), files read in 1.83 s (483 MiB/s)\n"
    SHORT = ("strata generate: short of GPU memory: 0.31 GiB is free, and the draft layer (0.84 GiB), the head (0.13 GiB) and a working cache need about 1.52 GiB: this start runs "
             "without the draft layer (decode is slower; STRATA_MTP_KEEP=1 keeps it)\n")
    IGNORED = "strata generate: --mtp is ignored without --spec T (T >= 2)\n"
    START = "[strata] 2026-12-05 09:54:10 engine started: /b/strata --serve --pack /m/pack --mtp /m/rt --spec 4 --spec-min-p 0.5\n"

    def test_the_mtp_drafter_is_on_when_the_engine_says_it_loaded_the_draft_layer(self):
        """The engine's own line, `strata mtp: draft layer loaded (...)` of v0.2.31 and v0.2.33, says it: 51 of 51 strata-q4 arms that loaded the layer recorded `drafter_active: true` from the
        command line, and so did `bump-mtp-b/bump1`, whose engine had not got past `native dense:` and whose log holds no such line."""
        self.assertIs(logs.drafter("strata-q4", self.START + "native dense: blk.3.attn_q.weight is BF16 in the file: served as Q8_0 like its siblings (#4741)\n" + self.LOADED), True)
        self.assertIs(logs.drafter("strata", self.LOADED), True)  # the line is the loader's, with or without the start line

    def test_the_command_line_alone_says_nothing_of_the_drafter(self):
        """`--mtp <dir>` is what was asked for: the engine drops the layer when the card is short of memory and ignores the flag without `--spec`, and a log that stops at the start line (an engine
        that never got further, as bump1's) has not said that anything loaded."""
        self.assertIsNone(logs.drafter("strata-q4", self.START))
        no_layer = "[strata] 2026-12-05 09:54:10 engine started: /b/strata --serve --mtp-draft-vocab /m/draft_vocab.bin --spec 8\n"
        self.assertIsNone(logs.drafter("strata-q4", no_layer))  # `--mtp-draft-vocab` is not the MTP layer either
        self.assertIs(logs.drafter("strata-q4", self.START + "strata: " + self.NO_DRAFTER), False)

    def test_a_start_that_goes_on_without_the_draft_layer_says_so_and_is_off(self):
        """generate.cpp prints the first line when the card is short of memory for the layer (`o.mtp.clear()`) and the second when `--mtp` came without `--spec` of two or more."""
        for line in (self.SHORT, self.IGNORED):
            with self.subTest(line[:40]):
                self.assertIs(logs.drafter("strata-q4", self.START + line), False)
                self.assertIs(logs.drafter("strata", line), False)

    def test_another_drafter_that_started_keeps_it_on_when_the_layer_was_dropped(self):
        """`--draft auto` keeps both drafters: the layer dropped for want of memory leaves the DFlash 2 drafter, which still drafts."""
        self.assertIs(logs.drafter("strata-q4", self.START + self.SHORT + "strata serve: DFlash2 drafter on (/p/pack, graphs captured in 38 ms); windows up to 8 tokens; no MTP layer is loaded\n"), True)
        self.assertIs(logs.drafter("strata-q4", self.START + self.SHORT + self.NO_DRAFTER), False)  # a line that says there is none still wins

    def test_the_lines_of_the_layer_are_kept_in_the_record_of_the_arm(self):
        text = self.START + self.SHORT + self.LOADED
        self.assertEqual(logs.drafter_lines("strata-q4", text), [self.SHORT.strip(), self.LOADED.strip()])

    def test_llama_cpp_says_nothing_in_its_log_lines(self):
        for engine in ("llama-vulkan", "llama-hip"):
            self.assertIsNone(logs.drafter(engine, fixture("llama-vulkan-q8.server.log") + self.NO_DRAFTER))

    def test_an_engine_with_no_parser_is_refused(self):
        with self.assertRaises(ValueError):
            logs.drafter("sdcpp", "")


class RequantizedTest(unittest.TestCase):
    """strata-q4 serves a BF16 matrix of the dense part as Q8_0 and says so, one line each: 250 for the Qwen4-35B-A3B UD-Q8_K_XL file at every start."""

    LINE = "native dense: blk.%d.%s.weight is BF16 in the file: served as Q8_0 like its siblings (#4741)"

    def test_the_lines_of_one_start_are_counted_by_tensor(self):
        text = "\n".join(["[strata] boot"] + [self.LINE % (layer, kind) for layer in range(3) for kind in ("attn_q", "ssm_out")] + ["strata serve: ready"])
        self.assertEqual(logs.requantized("strata-q4", text), {"tensors": 6, "from": "BF16", "to": "Q8_0"})

    def test_a_log_of_two_starts_counts_each_tensor_once(self):
        start = "\n".join(self.LINE % (layer, "attn_q") for layer in range(4))
        self.assertEqual(logs.requantized("strata-q4", start + "\nrestart\n" + start), {"tensors": 4, "from": "BF16", "to": "Q8_0"})

    def test_a_log_without_the_lines_and_llama_cpp_say_nothing(self):
        self.assertIsNone(logs.requantized("strata-q4", "[strata] boot\nstrata serve: ready\n"))
        self.assertIsNone(logs.requantized("llama-vulkan", self.LINE % (0, "attn_q")))

    def test_the_real_log_of_the_qwen4_start_has_250(self):
        path = os.path.expanduser("~/.local/state/firemine/logs/strata-q4-engine-qwen4-35b-a3b-ud-q8-k-xl-heretic-4243e7.log")
        if not os.path.exists(path):
            self.skipTest("the production log of the Qwen4 UD-Q8_K_XL start is not on this machine")
        with open(path, encoding="utf-8", errors="replace") as stream:
            self.assertEqual(logs.requantized("strata-q4", stream.read()), {"tensors": 250, "from": "BF16", "to": "Q8_0"})


class EngineStartTest(unittest.TestCase):
    """`logs.engine_command` and `logs.drafter_lines`: what a Strata engine's own log says of the start of the engine."""

    START = "[strata] 2026-12-17 22:27:32 engine started: /b/strata --serve --pack /m/pack --max-context 1048576 --mtp /m/rt --spec 4"

    def test_the_command_line_of_the_last_start_is_the_executable_and_its_arguments(self):
        text = "[strata] 2026-12-17 20:00:00 engine started: /b/strata --serve --max-context 4096\nstrata serve: x\n" + self.START + "\nstrata serve: y\n"
        self.assertEqual(logs.engine_command("strata-q4", text), ["/b/strata", "--serve", "--pack", "/m/pack", "--max-context", "1048576", "--mtp", "/m/rt", "--spec", "4"])

    def test_the_real_start_line_of_the_fixture(self):
        command = logs.engine_command("strata-q4", fixture("s-d0-a.engine.log"))
        self.assertEqual(command[1], "--serve")
        self.assertEqual(command[command.index("--max-context") + 1], "1048576")
        self.assertEqual(command[command.index("--draft") + 1], "dflash2")  # the group a DFlash 2 start adds to the run config's arguments

    def test_a_log_with_no_start_line_and_an_engine_that_is_not_strata_have_none(self):
        self.assertIsNone(logs.engine_command("strata-q4", "strata serve: nothing\n"))
        self.assertIsNone(logs.engine_command("llama-vulkan", self.START))  # the process of a llama.cpp arm is its command line
        with self.assertRaises(ValueError):
            logs.engine_command("sdcpp", self.START)

    def test_the_lines_that_say_what_the_drafter_is_are_kept_and_the_start_line_is_not_one_of_them(self):
        text = fixture("s-d0-a.engine.log")
        lines = logs.drafter_lines("strata-q4", text)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("strata serve: DFlash2 drafter on (/home/user/.cache/firemine/qwen4-2026-12-04/strata-df2/radixark-q8_0.pack"))
        self.assertEqual(logs.drafter_lines("strata-inkling", "[strata] DFlash 2 drafter: 551.6 MB, block 16\n" + self.START), ["[strata] DFlash 2 drafter: 551.6 MB, block 16"])
        many = "".join("DFlash2 drafter on (%d)\n" % number for number in range(9))
        self.assertEqual(len(logs.drafter_lines("strata", many)), 4)
        self.assertEqual(logs.drafter_lines("strata", "x" * 400 + " no drafter")[0], "x" * 300)
        self.assertEqual(logs.drafter_lines("llama-vulkan", many), [])


class EngineFamilyTest(unittest.TestCase):
    def test_an_engine_with_no_parser_is_refused(self):
        with self.assertRaisesRegex(ValueError, "comfyui"):
            logs.parse("comfyui", "x\n")
        with self.assertRaisesRegex(ValueError, "sdcpp"):
            logs.family("sdcpp")

    def test_families(self):
        self.assertEqual([logs.family(name) for name in (*trees.LLAMA_ENGINES, "strata", "strata-q4", "strata-inkling")], [*["llama"] * 6, "strata", "strata", "strata"])

    def test_only_a_parser_that_counts_the_kfd_pauses_says_so(self):
        names = ("llama-vulkan", "llama-hip", "strata", "strata-q4", "strata-inkling")
        self.assertEqual({name: logs.counts_kfd_pauses(name) for name in names},
                         {"llama-vulkan": False, "llama-hip": False, "strata": True, "strata-q4": True, "strata-inkling": False})
        with self.assertRaisesRegex(ValueError, "comfyui"):
            logs.counts_kfd_pauses("comfyui")

    def test_the_answer_is_the_parsers_own_and_not_a_list_of_engine_names(self):
        with mock.patch.object(logs, "_parse_llama", return_value={"requests": 0, "kfd_pauses": {"count": 0, "total_ms": 0}}):
            self.assertTrue(logs.counts_kfd_pauses("llama-vulkan"))
        with mock.patch.object(logs, "_parse_strata", return_value={"requests": 0}):
            self.assertFalse(logs.counts_kfd_pauses("strata"))


class NcStepTimesTest(unittest.TestCase):
    """`logs.nc_step_times`: the timers of strata-nemochonk's `--step-times N`, read from lines that the engine printed on 2026-12-19 (fixtures nc-times.engine.log, the words of the
    first build of the timers, and nc-el.engine.log, the later words that also count the experts of each side)."""

    def test_a_line_of_the_first_words_has_no_experts_counts(self):
        window = logs.nc_step_times(fixture("nc-times.engine.log"))[0]
        self.assertEqual(window, {"line": 6, "steps": 64, "lookups": 0, "ms": 23.81, "tokens": 1.28, "draft_ms": 2.03, "drafts": 1.28, "draft_router_wait": 0.13, "draft_cpu_wait": 0.28,
                                  "draft_routing": 0.0, "trunk_ms": 19.93, "router_wait": 48.05, "cpu_wait": 33.33, "routing": 0.43, "experts_card": None, "experts_cpu": None,
                                  "head_ms": 1.75, "end_ms": 0.09})

    def test_a_line_of_the_later_words_has_them(self):
        window = logs.nc_step_times(fixture("nc-el.engine.log"))[0]
        self.assertEqual((window["steps"], window["ms"], window["tokens"], window["trunk_ms"], window["experts_card"], window["experts_cpu"]), (64, 21.53, 1.27, 18.77, 401.0, 65.0))
        self.assertEqual((window["draft_ms"], window["drafts"], window["router_wait"], window["cpu_wait"], window["head_ms"], window["end_ms"]), (0.83, 1.25, 10.04, 7.54, 1.85, 0.09))

    def test_every_line_is_read_in_order_with_the_number_of_its_line(self):
        windows = logs.nc_step_times(fixture("nc-times.engine.log"))
        self.assertEqual(len(windows), 37)
        self.assertEqual([window["line"] for window in windows], list(range(6, 43)))
        self.assertEqual(len(logs.nc_step_times(fixture("nc-el.engine.log"))), 24)

    def test_a_text_without_the_line_has_no_window_and_a_line_cut_short_is_left_out(self):
        self.assertEqual(logs.nc_step_times(fixture("nc-pin.engine.log")), [])
        line = fixture("nc-el.engine.log").splitlines()[6]
        self.assertEqual(logs.nc_step_times(line[:200] + "\n"), [])
        self.assertEqual(len(logs.nc_step_times(line + "\n" + line[:200])), 1)


class NcLoadTest(unittest.TestCase):
    """`logs.nc_load`: what the engine says when it has loaded, from the pinned build's log (the instruction set of the CPU's experts is `avx2-fma`), the build with patch 0002 (`avx512-bf16`)
    and one with the draft vocabulary, `--expert-heat` and `--elastic`."""

    def test_the_pinned_builds_lines(self):
        load = logs.nc_load(fixture("nc-pin.engine.log"))
        self.assertEqual(load["isa"], {"mxfp4": "avx2-fma", "sk": "avx2"})
        self.assertEqual((load["seconds"], load["threads"], load["promote"], load["mtp"], load["kv"], load["chunk"], load["heat"]), (112.11, 12, 8, True, "q4_0", 1024, None))
        self.assertEqual(load["blocks"], {"total": 40, "gdp": 32, "dsa": 8, "moe": 28, "dense": 4, "hidden": 3072})
        self.assertEqual((load["dense_gib"], load["kv_scratch_gib"], load["experts_gib"], load["slots"], load["slots_total"]), (9.65, 0.57, 13.0, 144, 512))
        self.assertEqual((load["vram_experts"], load["total_experts"], load["host_experts_gib"]), (4176, 14848, 46.22))
        self.assertIsNone(load["draft_rows"])

    def test_the_command_of_the_start_is_split_in_its_flags(self):
        load = logs.nc_load(fixture("nc-pin.engine.log"))
        self.assertTrue(load["command"][0].endswith("/nc-8014537-pin/variant/build/strata-nemochonk"))
        self.assertEqual(load["flags"], {"--serve": True, "--ctx": "1048576", "--kv": "q4_0", "--cpu-threads": "12", "--expert-profile": "off", "--chunk": "1024", "--vram-reserve-gb": "0.3750",
                                         "--mtp": "1", "--mtp-depth": "3", "--promote": "8", "--model": load["flags"]["--model"]})

    def test_the_words_of_the_later_builds(self):
        load = logs.nc_load(fixture("nc-times.engine.log"))
        self.assertEqual((load["isa"]["mxfp4"], load["heat"], load["flags"]["--step-times"]), ("avx512-bf16", 0, "64"))
        load = logs.nc_load(fixture("nc-el.engine.log"))
        self.assertEqual(load["draft_rows"], {"rows": 32768, "vocab": 262144, "mib": 102.0})
        self.assertEqual((load["heat"], load["flags"]["--elastic"], load["flags"]["--kv-init"], load["flags"]["--draft-vocab"].rsplit("/", 1)[-1]), (128, "1", "32768", "tekken-32768.txt"))
        self.assertEqual((load["dense_gib"], load["experts_gib"], load["slots"]), (5.15, 17.51, 194))

    def test_the_last_start_of_a_log_is_the_one_that_is_read(self):
        text = fixture("nc-pin.engine.log") + fixture("nc-el.engine.log")
        self.assertEqual(logs.nc_load(text)["isa"]["mxfp4"], "avx512-bf16")
        self.assertEqual(logs.nc_load(text)["slots"], 194)

    def test_a_log_without_the_load_line_has_no_load(self):
        self.assertIsNone(logs.nc_load("[strata] engine started: /x/strata-nemochonk --serve\nloading the model ...\n"))
        self.assertIsNone(logs.nc_load(""))


if __name__ == "__main__":
    unittest.main()
