"""Tests of `overgear.claims`: the speeds that a text of a stranger gives for one model on one card, and those that it gives for something else."""

import time
import unittest

from overgear import claims, prscout

NANO = claims.Called(["nemochonk", "mistral 5 nano"], ["95", "7"], ["NemoChonk Nano"])


class ClaimsBase(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self.card = prscout.card("gfx1100")

    def speeds(self, text: str, called: claims.Called = NANO, **more) -> list:
        return [(each["tok_s"], each["scope"]) for each in claims.claims(text, self.card, called, **more)]

    def speed(self, line: str) -> list:
        """The speeds that one line gives in a text about this model on this card."""
        return [value for value, _ in self.speeds("NemoChonk on an RX 7900 XTX\n\n" + line)]


class CalledTest(unittest.TestCase):
    def test_a_name_however_it_is_spelled_and_the_names_of_others(self):
        for text, which in (("NemoChonk-Nano 95B", "this"), ("mistral_5_nano", "this"), ("the 95B-A7B file", None), ("Qwen4-35B-A3B", "other"), ("a 27B model", "other"),
                            ("NemoChonk beside Qwen4", "both"), ("nothing of it", None), ("NemoChonk Flash", "other"), ("NemoChonk 3.5", "other"), ("NemoChonk writes", "this"), ("RX 7900 XTX, 64 GB", None),
                            ("Mistral 5 Nano 224.75 tok/s", "this"), ("Mistral 5 Nano 3.5", "other")):
            with self.subTest(text=text):
                self.assertEqual(NANO.of(text), which)

    def test_the_words_of_the_full_name_may_follow_the_shorter_one(self):
        muse = claims.Called(["muse glimmer"], ["30"], ["Muse Glimmer 1.5"])
        self.assertEqual([muse.of(text) for text in ("Muse-Glimmer-1.5-30B-Heretic", "Muse Glimmer 30B", "Muse Glimmer 2.5", "Muse Glimmer 1.5 12B")], ["this", "this", "other", "both"])

    def test_a_full_name_as_people_say_it(self):
        for name, said, sizes in (("NemoChonk-Nano-95B-A7B-Preview", "NemoChonk Nano", ["95", "7"]), ("Muse-Glimmer-1.5-30B", "Muse Glimmer 1.5", ["30"]), ("Qwen3.5-4B", "Qwen3.5 4B", ["4"]),
                                  ("DeepSeek-V4.1-Flash", "DeepSeek V4.1 Flash", [])):
            with self.subTest(name=name):
                self.assertEqual((claims.spoken(name), claims.sizes(name)), (said, sizes))


class SpeedTest(ClaimsBase):
    def test_what_a_figure_is_of_is_said_by_the_nearest_word(self):
        for line, found in (("Writes: 224.7 tok/s. Reads: 5,268 tok/s.", [224.7]), ("decode 90-102 tok/s", [90.0]), ("prefill 1,407.1 tok/s", []), ("TG 128: 88 t/s, PP 512: 900 t/s", [88.0]),
                            ("200+ tok/s decode", [200.0]), ("decoding at 50 tokens per second", [50.0]), ("decode 120.1 t/s, 147.0 t/s with drafts", [120.1, 147.0]), ("decode of the long prompt " + "x" * 80 + " 77 tok/s", [])):
            with self.subTest(line=line):
                self.assertEqual(self.speed(line), found)

    def test_a_long_row_of_figures_and_a_page_of_many_speeds_are_read_at_once(self):
        """A log or a page is up to 80,000 characters of anybody: both of these took more than half a minute."""
        began = time.monotonic()
        self.assertEqual(self.speed("1-" * (prscout.PAGE_MAX // 2)), [])
        self.assertEqual(len(self.speed("decode 90 tok/s\n" * 4000)), 4000)
        self.assertLess(time.monotonic() - began, 10)

    def test_many_requests_together_and_a_peak_are_no_speed_of_one_chat(self):
        for line in ("decode 712 tok/s aggregate", "4 users: decode 300 tok/s", "decode (peak): 407.5 tok/s", "1024 requests: output throughput 538.4 tok/s", "decode, B=16: 220 tok/s", "decode 5,000 tok/s"):
            with self.subTest(line=line):
                self.assertEqual(self.speed(line), [])
        self.assertEqual(self.speed("decode, B=1: 110 tok/s"), [110.0])

    def test_a_figure_that_nothing_explains_counts_when_it_is_alone_in_a_text_that_speaks_of_no_reading(self):
        self.assertEqual(self.speed("I get 101.5 tok/s"), [101.5])
        self.assertEqual(self.speed("I get 101.5 tok/s\n\nThe prompt is long."), [])
        self.assertEqual(self.speed("I get 101.5 tok/s, then 99 tok/s"), [])

    def test_a_table_is_read_by_its_columns_and_its_rows(self):
        self.assertEqual(self.speed("| context | read | write tok/s |\n|---|---|---|\n| 8k | 5,000 tok/s | 181.2 |\n| 64k | 4,000 tok/s | 150 ms |"), [181.2])
        self.assertEqual(self.speed("| load | write tok/s |\n|---|---|\n| 1 chat | 110 |\n| 4 users | 300 |"), [110.0])
        self.assertEqual(self.speed("| what | NemoChonk | Qwen4 |\n|---|---|---|\n| decode tok/s | 140.5 | 300.1 |\n| prefill tok/s | 4000 | 5000 |"), [140.5])

    def test_the_model_is_that_of_the_line_else_of_what_stands_above_it(self):
        text = "Speeds on an RX 7900 XTX\n\n## Qwen4-35B-A3B\n\ndecode 300 tok/s\n\n## NemoChonk-Nano\n\ndecode 140 tok/s\n\nQwen4 decode 310 tok/s\n"
        self.assertEqual(self.speeds(text), [(140.0, "this-card")])  # a text that names one card is about it throughout
        self.assertEqual(self.speeds(text.replace("## NemoChonk", "## Last, on an RTX 5090\n\nNemoChonk")), [])
        self.assertEqual(self.speeds("An engine\n\nRX 7900 XTX: decode 140 tok/s"), [])
        self.assertEqual(self.speeds("An engine\n\nRX 7900 XTX: decode 140 tok/s", its_own=True), [(140.0, "this-card")])

    def test_the_card_is_one_and_of_this_kind(self):
        for line, found in (("RX 7900 XTX: decode 140 tok/s", [(140.0, "this-card")]), ("RX 7900 XTX 24 GB: decode 140 tok/s", [(140.0, "this-card")]), ("RX 7900 XTX x2: decode 200 tok/s", []), ("gfx1151: decode 50 tok/s", [(50.0, "same-family")]), ("RTX 5090: decode 300 tok/s", []), ("decode 90 tok/s", []),
                            ("2x RX 7900 XTX: decode 200 tok/s", []), ("RX 7900 XTX + RTX 3090: decode 200 tok/s", []), ("RX 7900 XTX and 3090: decode 200 tok/s", []),
                            ("RX 7900 XTX 24 GB (PCIe 4.0 x4) + Radeon 8060S helper: decode 43 tok/s", []), ("Strix Halo + RX 7900 XTX: decode 99 tok/s", [])):
            with self.subTest(line=line):
                self.assertEqual(self.speeds("NemoChonk\n\n" + line), found)


class SaidTest(ClaimsBase):
    def said(self, text: str) -> tuple:
        found = claims.claim(text, self.card, NANO)
        return tuple(found[key] for key in ("file", "ram_gb", "context", "drafts"))

    def test_how_a_speed_was_measured_is_taken_from_what_the_text_says(self):
        text = "NemoChonk on an RX 7900 XTX\n\n64 GB of RAM, UD-Q4_K_XL, context 131,072, with MTP.\n\ndecode 96 tok/s\n"
        self.assertEqual(self.said(text), ("UD-Q4_K_XL", 64, 131072, "MTP"))
        self.assertEqual(self.said(text.replace("with MTP", "drafts on")), ("UD-Q4_K_XL", 64, 131072, "yes"))

    def test_what_is_not_said_or_said_in_two_ways_is_not_guessed(self):
        self.assertEqual(self.said("NemoChonk on gfx1100\n\ndecode 96 tok/s"), (None, None, None, None))
        self.assertEqual(self.said("NemoChonk on gfx1100\n\nQ8_0 and Q4_K_M, context 8k and context 64k\n\ndecode 96 tok/s"), (None, None, None, None))
        self.assertEqual(self.said("NemoChonk on gfx1100\n\nQ8_0 and Q4_K_M, context 8k and context 64k\n\nQ4_K_M, context 8k: decode 96 tok/s"), ("Q4_K_M", None, 8192, None))

    def test_the_format_of_the_cache_and_of_the_small_parts_is_not_the_files(self):
        self.assertEqual(self.said("NemoChonk on gfx1100\n\nUD-IQ4_XS, K/V q8_0, norms in F32\n\ndecode 96 tok/s")[0], "UD-IQ4_XS")

    def test_the_speed_of_a_text_is_the_middle_one_of_this_card(self):
        text = "NemoChonk on gfx1100\n\nRX 7900 XTX: decode 100 tok/s\nRX 7900 XTX: decode 283 tok/s\nRX 7900 XTX: decode 110 tok/s\ngfx1151: decode 400 tok/s\n"
        found = claims.claim(text, self.card, NANO)
        self.assertEqual((found["tok_s"], found["figures"], found["card"], found["line"]), (110.0, 3, "RX 7900 XTX", "RX 7900 XTX: decode 110 tok/s"))
        self.assertIsNone(claims.claim("NemoChonk on gfx1100", self.card, NANO))


if __name__ == "__main__":
    unittest.main()
