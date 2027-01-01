"""scripts/make-mtp-vocab.py: the list of token ids an MTP head drafts among (firemine/mtp_vocab).

The `list` step is run for real against fake tokenizers (a program that stands in for llama-tokenize, and a module that stands in for the engine's `strata_tokenizer`) and a header that is
written here: no model and no engine is read. Its control tokens come from the header's token types."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import stat
import sys
import tempfile
import unittest
from unittest import mock

from . import fixtures

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(REPO, "scripts", "make-mtp-vocab.py")

# A vocabulary of 40 tokens: 0 and 1 are control tokens, 5 is user-defined (a tag the model writes), 38 and 39 are control tokens at the end, the others are text.
TYPES = [3, 3, 1, 1, 1, 4] + [1] * 32 + [3, 3]
PROGRAM = '''#!/usr/bin/env python3
"""Stands in for llama-tokenize: one id for each whitespace-separated number of the file, that number (so "5" is token 5); other words are token 9."""
import sys
argv = sys.argv[1:]
if "-p" in argv:  # the probe of the step: `-p a`
    text = argv[argv.index("-p") + 1]
else:
    assert "--no-parse-special" in argv, "the answers and the text are tokenized with no special token parsed"
    text = open(argv[argv.index("-f") + 1]).read()
if "-m" not in argv or not __import__("os").path.exists(argv[argv.index("-m") + 1]):
    sys.exit("no model")
if __import__("os").environ.get("FAKE_UNKNOWN_ARCH"):
    print("llama_model_load: error loading model: unknown model architecture: 'nemochonk'", file=sys.stderr)
    sys.exit(1)
print("some log line")
print([int(word) if word.isdigit() else 9 for word in text.split()])
'''
ENGINE = '''"""Stands in for the engine's strata_tokenizer: the same ids as the program of the tests (a number is that token), no regex module."""
class Tokenizer:
    @classmethod
    def from_gguf(cls, path):
        tokenizer = cls()
        tokenizer.path = path
        return tokenizer

    def encode(self, text, parse_special=False):
        assert not parse_special
        assert len(text) <= 200000, "the engine's tokenizer is slow: the step cuts the text in pieces"
        return [int(word) if word.isdigit() else 9 for word in text.split()]
'''


def load_script():
    spec = importlib.util.spec_from_file_location("make_mtp_vocab", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Base(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = directory.name
        self.script = load_script()
        self.gguf = fixtures.write_gguf(os.path.join(self.dir, "m.gguf"), {"general.architecture": "llama", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "tekken-num3",
                                                                           "tokenizer.ggml.tokens": ["t%d" % i for i in range(len(TYPES))], "tokenizer.ggml.token_type": TYPES,
                                                                           "tokenizer.ggml.ids": [7, 8, 9], "general.flag": True}, [])
        self.program = os.path.join(self.dir, "llama-tokenize")
        with open(self.program, "w", encoding="utf-8") as stream:
            stream.write(PROGRAM)
        os.chmod(self.program, os.stat(self.program).st_mode | stat.S_IEXEC)
        self.work = os.path.join(self.dir, "work")
        os.makedirs(self.work)

    def write(self, name: str, text: str) -> None:
        with open(os.path.join(self.work, name), "w", encoding="utf-8") as stream:
            stream.write(text)

    def texts(self, answers: str | None = "6 6 6 7 7 9 6") -> None:
        if answers is not None:
            self.write("answers.txt", answers)
        self.write("text-italian.txt", "11 12 11 13")  # shares of 4 tokens: 11 is 0.5, 12 and 13 0.25
        self.write("text-english.txt", "12 12 14 14")  # 12 is 0.5, 14 0.5
        self.write("text-code.txt", "11 15 15 15")  # 11 0.25, 15 0.75

    def make(self, *extra: str, size: int = 30, env: dict | None = None) -> tuple:
        """The `list` step: (the ids it wrote, its output). `env` is set for the fake program."""
        out = os.path.join(self.dir, "list.txt")
        argv = ["make-mtp-vocab.py", "list", "--gguf", self.gguf, "--dir", self.work, "--out", out, "--size", str(size), "--tokenize", self.program, *extra]
        text = io.StringIO()
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(os.environ, env or {}), contextlib.redirect_stdout(text):
            self.script.main()
        with open(out, encoding="utf-8") as stream:
            return [int(line) for line in stream.read().split()], text.getvalue()


class TokenTypesTest(Base):
    def test_it_reads_the_types_of_every_token_past_the_arrays_it_skips(self):
        self.assertEqual(self.script.read_token_types(self.gguf), TYPES)

    def test_the_control_tokens_are_the_control_and_user_defined_ones_in_id_order(self):
        self.assertEqual(self.script.control_ids(TYPES), [0, 1, 5, 38, 39])

    def test_a_header_with_no_token_types_is_refused_and_a_file_that_is_not_gguf(self):
        bare = fixtures.write_gguf(os.path.join(self.dir, "bare.gguf"), {"general.architecture": "llama", "tokenizer.ggml.tokens": ["a", "b"]}, [])
        with self.assertRaisesRegex(SystemExit, "has no tokenizer.ggml.token_type"):
            self.script.read_token_types(bare)
        other = os.path.join(self.dir, "other.gguf")
        with open(other, "wb") as stream:
            stream.write(b"not a model")
        with self.assertRaisesRegex(SystemExit, "is not a GGUF file"):
            self.script.read_token_types(other)


class ListTest(Base):
    def test_the_list_is_the_control_tokens_then_the_answers_then_the_text_then_the_lowest_ids(self):
        self.texts()
        ids, text = self.make()
        # control: the tokens of types 3 and 4, 0 1 5 38 39; the answers by count: 6 (4 times), 7 (2), 9 (1); the text by the sum of the shares of its three kinds, each in its own
        # tokens: 11 is 0.5 + 0.25, 12 is 0.25 + 0.5, 15 is 0.75, 14 0.5, 13 0.25: by score, the ties by id; then the lowest ids that are not in yet, up to the size
        self.assertEqual(ids[:5], [0, 1, 5, 38, 39])
        self.assertEqual(ids[5:8], [6, 7, 9])
        self.assertEqual(ids[8:13], [11, 12, 15, 14, 13])
        self.assertEqual(ids[13:], [2, 3, 4, 8, 10] + list(range(16, 28)))
        self.assertEqual(len(ids), 30)
        self.assertEqual(len(set(ids)), 30)
        self.assertIn("5 control tokens", text)
        self.assertNotIn("without the model's own answers", text)

    def test_the_control_tokens_are_the_types_not_a_string(self):
        self.texts()
        ids, _ = self.make()
        self.assertEqual(sorted(ids[:5]), [0, 1, 5, 38, 39])
        types = [1] * 40
        types[7] = 3
        other = fixtures.write_gguf(os.path.join(self.dir, "o.gguf"), {"general.architecture": "llama", "tokenizer.ggml.token_type": types}, [])
        self.gguf = other
        ids, _ = self.make()
        self.assertEqual(ids[0], 7)

    def test_a_list_made_without_answers_says_so(self):
        self.texts(answers=None)
        ids, text = self.make()
        self.assertIn("without the model's own answers", text)
        self.assertIn("no answers.txt", text)
        self.assertEqual(ids[:5], [0, 1, 5, 38, 39])
        self.assertEqual(ids[5:10], [11, 12, 15, 14, 13])  # the text follows the control tokens at once
        self.assertEqual(len(ids), 30)

    def test_the_list_is_cut_to_the_size_and_a_size_over_the_vocabulary_is_the_vocabulary(self):
        self.texts()
        ids, _ = self.make(size=6)
        self.assertEqual(ids, [0, 1, 5, 38, 39, 6])
        ids, text = self.make(size=500)
        self.assertEqual(sorted(ids), list(range(40)))
        self.assertIn("the vocabulary has 40 tokens", text)

    def test_the_text_that_is_missing_is_an_error_and_so_is_a_file_that_is_not_there(self):
        self.write("answers.txt", "6")
        with self.assertRaisesRegex(SystemExit, "text-italian.txt is missing"):
            self.make()


class TokenizerTest(Base):
    def setUp(self):
        super().setUp()
        self.texts()
        self.tools = os.path.join(self.dir, "tools")
        os.makedirs(self.tools)
        with open(os.path.join(self.tools, "strata_tokenizer.py"), "w", encoding="utf-8") as stream:
            stream.write(ENGINE)
        patch = mock.patch.dict(sys.modules)  # the fake module is imported by name: leave sys.modules as it was
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(sys, "path", list(sys.path))
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_tokenizer_that_llama_tokenize_reads_goes_through_it(self):
        ids, text = self.make("--engine-tools", self.tools)
        self.assertIn("llama-tokenize", text)
        self.assertNotIn("the engine's own tokenizer", text)
        self.assertEqual(ids[5:8], [6, 7, 9])

    def test_a_tokenizer_that_llama_tokenize_does_not_read_goes_through_the_engines_own_and_the_list_is_the_same(self):
        by_llama, _ = self.make("--engine-tools", self.tools)
        by_engine, text = self.make("--engine-tools", self.tools, env={"FAKE_UNKNOWN_ARCH": "1"})
        self.assertEqual(by_engine, by_llama)
        self.assertIn("llama-tokenize cannot read", text)
        self.assertIn("unknown model architecture: 'nemochonk'", text)
        self.assertIn("the engine's own tokenizer", text)

    def test_the_engines_tokenizer_gets_the_text_in_pieces(self):
        self.write("text-code.txt", ("11 15 15 15 " * 40000))  # 480,000 characters: three pieces of at most 200,000
        ids, _ = self.make("--engine-tools", self.tools, env={"FAKE_UNKNOWN_ARCH": "1"})
        self.assertIn(15, ids)

    def test_no_tokenizer_that_can_read_the_file_is_one_line_naming_both_reasons(self):
        with mock.patch.object(self.script, "DEFAULT_ENGINE_TOOLS", os.path.join(self.dir, "nowhere")):
            with self.assertRaises(SystemExit) as raised:
                self.make(env={"FAKE_UNKNOWN_ARCH": "1"})
        message = str(raised.exception)
        self.assertIn("unknown model architecture: 'nemochonk'", message)
        self.assertIn("--engine-tools", message)
        self.assertEqual(message.count("\n"), 0)


if __name__ == "__main__":
    unittest.main()
