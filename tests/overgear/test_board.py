"""Tests of `board`: where our models stand on the leaderboard that the user took as the reference. The site is the fake of `fake_hf.py` on loopback, the lab a temporary directory."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from unittest import mock

from overgear import board, cli

from .fake_hf import FakeHf

PATH = "/spaces/%s/resolve/main/index.json" % board.SPACE


def row(label: str, base: str, index: float | None, **more) -> dict:
    return {"model": label, "base_model": base, "index": index, "index_ci_low": None if index is None else index - 5, "index_ci_high": None if index is None else index + 5, "deepswe": 70.0, "tb21": 80.0, **more}


INDEX = {"rows": [row("Muse-Glimmer-1.5-30B Q8_0 (llama.cpp, xhigh)", "Muse-Glimmer-1.5-30B", 75.3),
                  row("NemoChonk-Nano-95B-A7B MXFP4 (vLLM, max)", "NemoChonk-Nano-95B-A7B", 76.35),
                  row("DeepSeek-V4.1-Flash UD-IQ1_S (llama.cpp, high)", "DeepSeek-V4.1-Flash", 78.0),
                  row("Muse-Glimmer-1.5-30B Uncensored Q4_K_M (llama.cpp, xhigh)", "Muse-Glimmer-1.5-30B", 71.3),
                  row("Muse-Glimmer-1.5-30B GSQ-RCO IQ3_S (llama.cpp, xhigh)", "Muse-Glimmer-1.5-30B", 73.3),
                  row("Sabi-Noema-1.5 Q8_0 (llama.cpp, xhigh)", "Qwen3.8-27B", 51.1),
                  row("Muse-Glimmer-1.5-30B Q2_K (llama.cpp, xhigh)", "Muse-Glimmer-1.5-30B", None)]}
ROWS = board.parse(INDEX)
HIDDEN = {"rows": INDEX["rows"][:1] + INDEX["rows"][2:], "hidden_rows": [
    row("NemoChonk-Nano-95B-A7B MXFP4 (vLLM, high)", "NemoChonk-Nano-95B-A7B", 79.0, hidden_label="lower effort (ranked at max)", superseded_by="nemo-mxfp4-max"),
    row("NemoChonk-Nano-95B-A7B Q8_0 (llama.cpp, max)", "NemoChonk-Nano-95B-A7B", 70.0, hidden_label="dropped by us"),
    row("NemoChonk-Nano-95B-A7B MXFP4 (vLLM, max)", "NemoChonk-Nano-95B-A7B", 76.35, hidden_label="tied with a smaller quant"),
    row("NemoChonk-Nano-95B-A7B Q2_K (llama.cpp, max)", "NemoChonk-Nano-95B-A7B", None, hidden_label="pruned")]}


class RowsTest(unittest.TestCase):
    def test_a_row_is_read_from_its_label_and_the_best_is_first(self):
        self.assertEqual([(each["place"], each["base"], each["weights"], each["quant"], each["run"]) for each in ROWS],
                         [(1, "DeepSeek-V4.1-Flash", "", "UD-IQ1_S", "llama.cpp, high"), (2, "NemoChonk-Nano-95B-A7B", "", "MXFP4", "vLLM, max"),
                          (3, "Muse-Glimmer-1.5-30B", "", "Q8_0", "llama.cpp, xhigh"), (4, "Muse-Glimmer-1.5-30B", "GSQ-RCO", "IQ3_S", "llama.cpp, xhigh"),
                          (5, "Muse-Glimmer-1.5-30B", "Uncensored", "Q4_K_M", "llama.cpp, xhigh"), (6, "Qwen3.8-27B", "Sabi-Noema-1.5", "Q8_0", "llama.cpp, xhigh")])

    def test_a_file_that_is_not_as_it_was_is_an_error_that_names_the_module(self):
        for index in ({}, [], {"rows": [{"index": 3}]}, {"rows": []}):
            with self.subTest(index=index), self.assertRaisesRegex(board.BoardError, "index.json"):
                board.parse(index)

    def test_a_hidden_row_is_after_the_ranked_ones_with_the_place_it_would_have(self):
        found = board.parse(HIDDEN)
        self.assertEqual([each["hidden"] for each in found[:5]], [None] * 5)
        self.assertEqual([(each["label"], each["place"], each["hidden"]) for each in found[5:]], [("NemoChonk-Nano-95B-A7B MXFP4 (vLLM, max)", 2, "tied with a smaller quant"),
                                                                                                    ("NemoChonk-Nano-95B-A7B Q8_0 (llama.cpp, max)", 5, "dropped by us")])
        with self.assertRaisesRegex(board.BoardError, "no row with an index"):  # hidden rows alone are no ranking
            board.parse({"rows": [], "hidden_rows": HIDDEN["hidden_rows"]})

    def test_a_date_and_a_publishers_word_are_the_same_model_and_another_size_is_not(self):
        for name, places in (("DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf", [1]), ("NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf", [2]), ("Muse Glimmer 1.5", [3, 4, 5]),
                             ("Muse-Glimmer-1.5-7B-Q8_0.gguf", []), ("Muse-Glimmer-1.5-30B-Coder-Q8_0.gguf", []), ("Qwen3.5-2B-heretic-bf16.gguf", []), ("", [])):
            with self.subTest(name=name):
                self.assertEqual([each["place"] for each in board.rows(ROWS, name)], places)

    def test_the_row_of_a_quantization_is_of_the_same_kind_of_weights_first(self):
        muse = board.rows(ROWS, "Muse-Glimmer-1.5-30B")
        self.assertEqual(board.of_quant(muse, "Q4_K_M", True)["place"], 5)
        self.assertEqual(board.of_quant(muse, "Q8_0", True)["place"], 3)
        self.assertIsNone(board.of_quant(muse, "IQ3_S"))  # another way to quantize is not the file's
        self.assertIsNone(board.of_quant(muse, None))
        self.assertEqual(board.of_quant(board.rows(ROWS, "NemoChonk-Nano-95B-A7B"), "MXFP4_MOE")["place"], 2)


class BoardTest(unittest.TestCase):
    def setUp(self):
        lab = tempfile.TemporaryDirectory()
        self.addCleanup(lab.cleanup)
        self.enterContext(mock.patch.dict(os.environ, {"XDG_CACHE_HOME": lab.name}))
        self.site = FakeHf()
        self.addCleanup(self.site.close)
        self.site.api[PATH] = INDEX

    def run_board(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["board", *args, "--base-url", self.site.url])
        return code, out.getvalue(), err.getvalue()

    def asked(self) -> int:
        return sum(path == PATH for path, _ in self.site.requests)

    def test_the_site_is_asked_once_a_day_and_when_told(self):
        for args, times in ((["Muse"], 1), (["Muse"], 1), (["Muse", "--refresh"], 2)):
            self.assertEqual(self.run_board(*args)[0], 0)
            self.assertEqual(self.asked(), times)
        old = time.time() - board.AGE_S - 1
        os.utime(board.copy_path(), (old, old))
        self.run_board("Muse")
        self.assertEqual(self.asked(), 3)

    def test_the_copy_of_before_does_when_the_site_is_silent_and_it_is_said(self):
        self.run_board("Muse")
        del self.site.api[PATH]
        code, out, _ = self.run_board("Muse", "--refresh")
        self.assertEqual(code, 0)
        self.assertIn("the site did not answer", out)
        self.assertIn("75.3 (70.3-80.3)", out)

    def test_with_no_copy_and_no_site_it_is_an_error_and_a_find_goes_on(self):
        del self.site.api[PATH]
        code, _, err = self.run_board("Muse")
        self.assertEqual((code, err.count("\n")), (1, 1))
        self.assertIn("no leaderboard", err)
        self.assertEqual(board.told(["Muse"], self.site.url), [])

    def test_our_files_have_their_row_and_what_it_is_of(self):
        ours = [("NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE.gguf", "MXFP4", True), ("Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "Q4_K_M", False), ("Muse-Glimmer-1.5-30B-Q6_K.gguf", "Q6_K", False), ("other-Q8_0.gguf", "Q8_0", False)]
        with mock.patch.object(board, "_ours", return_value=ours):
            _, out, _ = self.run_board()
        lines = [line for line in out.splitlines() if ".gguf" in line]
        self.assertEqual([line.split(" | ")[-1].rstrip(" |") for line in lines],
                         ["the same quantization of the original weights", "the same quantization, uncensored weights", "another quantization: the model's best", "not on the leaderboard"])
        self.assertIn(board._figure(ROWS[1]), lines[0])

    def test_a_file_whose_row_is_hidden_is_told_so_and_is_not_among_the_first(self):
        self.site.api[PATH] = HIDDEN
        file = "NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE.gguf"
        with mock.patch.object(board, "_ours", return_value=[(file, "MXFP4", True)]):
            _, out, _ = self.run_board()
        self.assertIn("5 rows and 2 hidden ones", out)
        self.assertIn("| would be 2 (hidden: tied with a smaller quant) | 76.35 (71.3-81.3) | NemoChonk-Nano-95B-A7B MXFP4 (vLLM, max) | the same quantization of the original weights |", out)
        self.assertNotIn("NemoChonk", out.split("the first")[1])
        self.assertEqual(board.italian("/models/" + file),
                         "Classifica OpenEvals: 76,35 su 100, varrebbe il 2° posto ma è fuori dalla lista dei 5 (alla pari con una quantizzazione più piccola), con i pesi originali.")

    def test_a_name_that_no_row_has_is_looked_for_in_the_cards(self):
        with mock.patch.object(board.find, "by_card", return_value=[{"id": "x/Other-3B"}, {"id": "mistralai/NemoChonk-Nano-95B-A7B-Preview"}]) as by_card:
            code, out, _ = self.run_board("Mistral 5 Nano")
        by_card.assert_called_once_with("Mistral 5 Nano", self.site.url)
        self.assertEqual(code, 0)
        self.assertIn("NemoChonk-Nano-95B-A7B MXFP4", out)
        with mock.patch.object(board.find, "by_card", return_value=[]):
            code, _, err = self.run_board("Nobody 9")
        self.assertEqual(code, 1)
        self.assertIn("the models of the leaderboard: DeepSeek-V4.1-Flash, ", err)

    def test_a_find_is_told_the_three_best_rows_of_the_first_name_that_has_any(self):
        self.assertEqual(board.told(["Mistral 5 Nano", "mistralai/NemoChonk-Nano-95B-A7B-Preview"], self.site.url),
                         ["leaderboard (scripts/overgear board): NemoChonk-Nano-95B-A7B MXFP4 (vLLM, max) %s, place 2" % board._figure(ROWS[1])])
        self.assertEqual(board.told(["Muse Glimmer"], self.site.url)[0].count("place"), 3)
        self.assertEqual(board.told(["nothing here"], self.site.url), [])

    def test_the_owners_line_is_from_the_copy_alone(self):
        file = "/models/NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"
        self.assertIsNone(board.italian(file))
        self.assertEqual(self.asked(), 0)
        self.run_board("Muse")
        self.assertEqual(board.italian(file), "Classifica OpenEvals: 76,35 su 100, 2° posto su 6, con i pesi originali.")
        self.assertEqual(board.italian("/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"), "Classifica OpenEvals: 78,0 su 100, 1° posto su 6.")
        self.assertEqual(board.italian("/models/Muse-Glimmer-1.5-30B-Q6_K.gguf"), "Classifica OpenEvals: 75,3 su 100, 3° posto su 6, con un'altra quantizzazione (Muse-Glimmer-1.5-30B Q8_0 (llama.cpp, xhigh)).")
        self.assertIsNone(board.italian("/models/other-Q8_0.gguf"))
        with open(board.copy_path(), "w", encoding="utf-8") as handle:
            json.dump({"rows": "?"}, handle)
        self.assertIsNone(board.italian(file))


if __name__ == "__main__":
    unittest.main()
