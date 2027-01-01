"""Tests of `quantword`: the quantization word of a GGUF file's name, which `find` lists a repository's files by and the campaign's quantization invariant compares."""

from __future__ import annotations

import inspect
import unittest

from firemine import modelname
from overgear import quantword


class QuantNamesTest(unittest.TestCase):
    def test_quant_of_reads_the_names_of_published_files(self):
        table = {
            "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf": "UD-Q8_K_XL",
            "model-Q4_K_M.gguf": "Q4_K_M",
            "x-IQ3_XXS.gguf": "IQ3_XXS",
            "x-BF16-00001-of-00003.gguf": "BF16",
            "mmproj-x-F16.gguf": None,
            "README.md": None,
            "model-Q8_0.gguf": "Q8_0",
            "model-q4_k_m.gguf": "Q4_K_M",
            "model-ud-q3_k_xl.gguf": "UD-Q3_K_XL",
            "m.IQ4_XS.gguf": "IQ4_XS",
            "m-IQ4_NL.gguf": "IQ4_NL",
            "m-IQ1_S.gguf": "IQ1_S",
            "m-Q2_K.gguf": "Q2_K",
            "m-Q3_K_S.gguf": "Q3_K_S",
            "m-Q5_1.gguf": "Q5_1",
            "m-TQ2_0.gguf": "TQ2_0",
            "m-MXFP4.gguf": "MXFP4",
            "m-F16.gguf": "F16",
            "m-F32.gguf": "F32",
            "Qwen-mmproj-BF16.gguf": None,  # an mmproj is never a quantization, whatever its name's order
            "Model-35B-A3B-instruct.gguf": None,  # no quantization word
            "m-Q9_K_M.gguf": None,
            "mQ4_K_M.gguf": None,  # a word, not a suffix of another
            "m-Q8_0-Q8_0.gguf": "Q8_0",  # the same word twice is one word
            "m-q8_0.Q8_0.gguf": "Q8_0",
        }
        for name, word in table.items():
            with self.subTest(name):
                self.assertEqual(quantword.quant_of(name), word)

    def test_a_quantization_word_is_not_taken_from_inside_a_longer_word(self):
        self.assertEqual(quantword.quant_of("m-BF16.gguf"), "BF16")  # not F16
        self.assertEqual(quantword.quant_of("m-IQ4_XS-00001-of-00002.gguf"), "IQ4_XS")
        self.assertEqual(quantword.quant_of("m-Q4_K_M_imat.gguf"), "Q4_K_M")

    def test_a_name_with_two_different_quantization_words_has_none(self):
        """The two real files of the `nano` find: one offered as `BF16` (59.9 GB: a BF16 of the 95B model would be about 190 GB, and it is 160 bytes from ggml-org's MXFP4) and the
        other as `Q8_0` (55.1 GB, about 4.6 bits a weight: Q8_0 is 8.5), each the `reference` of its repository, so that a driver following `next:` scored every candidate against them."""
        for name in ("NemoChonk-Nano-95B-A7B-3MPER0RR-Abliterated-BF16-MXFP4-00001-of-00002.gguf", "NemoChonk-Nano-95B-A7B-3MPER0RR-Abliterated-BF16-MXFP4-00002-of-00002.gguf",
                     "NemoChonk-Nano-95B-A7B-Uncensored-Q8_0_ROCMFPX-MXFP4.gguf", "m-Q4_K_M-F16.gguf", "m-UD-Q8_K_XL-Q8_0.gguf", "m-IQ4_XS_Q5_0.gguf"):
            with self.subTest(name):
                self.assertIsNone(quantword.quant_of(name))

    def test_the_directories_of_a_path_are_not_read_so_a_second_word_there_does_not_make_a_name_ambiguous(self):
        self.assertEqual(quantword.quant_of("BF16/m-Q8_0.gguf"), "Q8_0")


class OneDefinitionTest(unittest.TestCase):
    def test_the_word_is_the_one_that_firemine_names_a_model_with(self):
        """The classifier makes a model's name with `firemine.modelname`, which takes the quantization word out of a file's name: the word is defined there, once, and overgear's module
        is that object (two copies could drift, and the name of a model would then keep a word that `find` and the campaign's invariant read)."""
        self.assertIs(quantword.QUANT_WORD, modelname.QUANT_WORD)
        self.assertNotIn("re.compile", inspect.getsource(quantword))  # `re.compile` of one pattern gives the same object from its cache: the module defines nothing of its own
