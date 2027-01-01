"""What a chat template says about thinking (`overgear.thinking`): the finding of 2026-12-18 that Mistral 5 Nano's template has no switch for thinking, so every one of the 24
reference continuations of the nano2 duel started with `[THINK]` and the duel scored reasoning under the names `italiano` and `code`.

The templates are the real ones, read from the GGUF headers of the models of this machine through `firemine.gguf` (tests/overgear/fixtures/templates): Mistral 5 Nano
(`nemochonk`), Qwen4, Qwen3.5, DeepSeek V4.1, Muse Glimmer 1.5 and Qwen3-VL-Instruct, which does not think. No server, no model, no GPU."""

from __future__ import annotations

import os
import tempfile
import unittest

from overgear import thinking
from tests.launcher import fixtures

HERE = os.path.dirname(os.path.abspath(__file__))


def template(name: str) -> str:
    with open(os.path.join(HERE, "fixtures", "templates", name + ".jinja"), encoding="utf-8") as stream:
        return stream.read()


class AnalyzeTest(unittest.TestCase):
    def test_nanos_template_has_no_switch_for_thinking_and_three_efforts_and_the_markers_of_its_reasoning(self):
        found = thinking.analyze(template("nemochonk"))
        self.assertEqual(found, {"switch": None, "efforts": ["low", "high", "max"], "off": None, "open": "[THINK]", "close": "[/THINK]"})
        self.assertEqual(thinking.decide(found), thinking.FORCED)

    def test_qwens_and_deepseeks_templates_have_enable_thinking_and_their_markers(self):
        for name in ("qwen4", "qwen35", "deepseek41"):
            with self.subTest(name):
                found = thinking.analyze(template(name))
                self.assertEqual((found["switch"], found["off"], found["open"], found["close"]), ("enable_thinking", {"enable_thinking": False}, "<think>", "</think>"))
                self.assertEqual(thinking.decide(found), thinking.OFF)

    def test_qwen4_also_lists_its_efforts_and_the_one_that_is_off(self):
        self.assertEqual(thinking.analyze(template("qwen4"))["efforts"], ["xhigh", "high", "low", "off"])

    def test_the_words_in_a_map_are_read_too(self):
        """Muse's and DeepSeek's templates write their efforts as the keys of a map: they were read as templates with no effort at all."""
        self.assertEqual(thinking.analyze(template("muse-glimmer"))["efforts"], ["low", "medium", "high", "xhigh"])
        self.assertEqual(thinking.analyze(template("deepseek41"))["efforts"], ["none", "minimal", "low", "medium", "high", "xhigh", "max"])

    def test_the_mode_of_every_template_stays(self):
        """The mode and its switch are what a saved reference was made with: reading more words must not make one again."""
        for name, mode, off in (("nemochonk", thinking.FORCED, None), ("qwen4", thinking.OFF, {"enable_thinking": False}), ("qwen35", thinking.OFF, {"enable_thinking": False}),
                                ("deepseek41", thinking.OFF, {"enable_thinking": False}), ("muse-glimmer", thinking.NONE, None), ("qwen3vl-instruct", thinking.NONE, None)):
            with self.subTest(name):
                found = thinking.analyze(template(name))
                self.assertEqual((thinking.decide(found), found["off"]), (mode, off))

    def test_a_template_that_says_nothing_about_thinking_has_nothing(self):
        found = thinking.analyze(template("qwen3vl-instruct"))
        self.assertEqual(found, {"switch": None, "efforts": [], "off": None, "open": None, "close": None})
        self.assertEqual(thinking.decide(found), thinking.NONE)

    def test_no_template_at_all_says_nothing_either(self):
        self.assertEqual(thinking.decide(thinking.analyze(None)), thinking.NONE)
        self.assertEqual(thinking.decide(thinking.analyze("")), thinking.NONE)

    def test_an_effort_that_is_off_is_a_switch_when_the_template_has_no_other(self):
        found = thinking.analyze("{%- if reasoning_effort not in ['none', 'low', 'high'] -%}{{ raise_exception('x') }}{%- endif -%}[THINK]{{ x }}[/THINK]")
        self.assertEqual((found["switch"], found["off"], found["efforts"]), (None, {"reasoning_effort": "none"}, ["none", "low", "high"]))
        self.assertEqual(thinking.decide(found), thinking.OFF)
        self.assertEqual(thinking.analyze("{% if reasoning_effort in ('off', 'high') %}{% endif %}")["off"], {"reasoning_effort": "off"})

    def test_the_word_thinking_alone_is_not_a_switch_and_a_list_of_other_words_is_not_a_list_of_efforts(self):
        found = thinking.analyze("{% if part.type == 'thinking' %}{{ part.thinking }}{% endif %}{% set x = reasoning_effort %}{% set kinds = ['a', 'b'] %}")
        self.assertEqual((found["switch"], found["off"], found["efforts"]), (None, None, []))

    def test_llama_cpps_own_list_of_efforts_wins_over_the_templates_literal(self):
        found = thinking.analyze(template("nemochonk"), {"reasoning_effort_levels": ["low", "high"], "supports_reasoning_effort": True})
        self.assertEqual(found["efforts"], ["low", "high"])
        self.assertEqual(thinking.analyze(template("nemochonk"), {"reasoning_effort_levels": ["none", "low", "high"]})["off"], {"reasoning_effort": "none"})

    def test_markers_of_other_spellings_are_found_and_an_opening_without_a_closing_one_is_not_a_pair(self):
        self.assertEqual(thinking.analyze("<|think|>{{ x }}<|/think|>")["open"], "<|think|>")
        self.assertEqual(thinking.analyze("[REASONING]{{ x }}[/REASONING]")["close"], "[/REASONING]")
        found = thinking.analyze("{{ '<think>' }} and the end of nothing")
        self.assertEqual((found["open"], found["close"]), (None, None))
        self.assertEqual(thinking.decide(found), thinking.NONE)


def record(mode: str = thinking.FORCED, **more) -> dict:
    return {"template_sha256": "x", "source": "s", "mode": mode, "switch": None, "efforts": ["low", "high", "max"], "off": None, "open": "[THINK]", "open_id": 34,
            "close": "[/THINK]", "close_id": 35, "thought_tokens_max": 1024, **more}


class ContinuationTest(unittest.TestCase):
    def test_a_forced_continuation_is_the_thought_up_to_and_with_the_closing_marker_and_then_the_answer(self):
        cont = [34, 7, 8, 9, 35, 70, 71]
        self.assertTrue(thinking.starts_with_thought(cont, record()))
        self.assertEqual(thinking.thought_length(cont, record()), 5)
        self.assertEqual(thinking.closes([{"name": "a", "cont": cont}], record()), {"a": 4})

    def test_a_thought_that_never_closed_is_all_thought_and_is_named_unfinished(self):
        rows = [{"name": "a", "cont": [34, 7, 8]}, {"name": "b", "cont": [34, 7, 35, 9]}]
        self.assertEqual(thinking.thought_length(rows[0]["cont"], record()), 3)
        self.assertEqual(thinking.unfinished(rows, record()), ["a"])
        self.assertEqual(thinking.closes(rows, record()), {"a": 2, "b": 2})

    def test_the_thoughts_that_the_tool_closed_are_named(self):
        """`ref_tool --thought T` writes the closing marker after T tokens of a thought, so the marker is the token of index T of the continuation; one of the model's own comes before it."""
        rows = [{"name": "at the limit", "cont": [34, 7, 8, 9, 35, 70, 71]}, {"name": "in time", "cont": [34, 7, 8, 35, 70, 71]}, {"name": "one more in the answer", "cont": [34, 7, 35, 70, 35, 71]},
                {"name": "ended", "cont": [34, 7, 8]}, {"name": "no thought", "cont": [70, 71, 72, 73, 35]}]
        limited = record(thought_tokens_max=4)
        self.assertEqual(thinking.closed_here(rows, limited), ["at the limit"])
        self.assertEqual(thinking.unfinished(rows, limited), ["ended"])
        self.assertEqual(thinking.closes(rows, limited), {"at the limit": 4, "in time": 3, "one more in the answer": 2, "ended": 2})  # the answer starts after the marker, whoever wrote it
        for mode in (thinking.OFF, thinking.NONE):
            self.assertEqual(thinking.closed_here(rows, record(mode, off={"enable_thinking": False}, thought_tokens_max=4)), [])

    def test_a_prompt_whose_model_ended_at_the_marker_has_no_answer(self):
        """The model's token after the marker, the tool's or its own, was an end-of-generation token, which a continuation does not hold: the marker is the last one."""
        rows = [{"name": "the tool's", "cont": [34, 7, 8, 9, 35]}, {"name": "its own", "cont": [34, 7, 35]}, {"name": "one token", "cont": [34, 7, 8, 9, 35, 70]},
                {"name": "a marker ends the answer", "cont": [34, 7, 35, 70, 35]}, {"name": "ended", "cont": [34, 7, 8]}, {"name": "no thought", "cont": [70, 35]}]
        limited = record(thought_tokens_max=4)
        self.assertEqual(thinking.unanswered(rows, limited), ["the tool's", "its own"])
        self.assertEqual((thinking.closed_here(rows, limited), thinking.unfinished(rows, limited)), (["the tool's", "one token"], ["ended"]))
        self.assertEqual(thinking.answered_here({"closed_here": ["the tool's", "one token"], "unanswered": ["the tool's", "its own"]}), ["one token"])  # what the sentence below counts
        self.assertEqual(thinking.unanswered_text(["the tool's", "its own"]), "2 prompts have no answer, because the model ended right after the closing marker of their thought: the tool's, its own")
        for mode in (thinking.OFF, thinking.NONE):
            self.assertEqual(thinking.unanswered(rows, record(mode, off={"enable_thinking": False}, thought_tokens_max=4)), [])

    def test_the_report_says_in_one_sentence_who_closed_the_thoughts(self):
        self.assertEqual(thinking.closed_text(22, 24, 1024), "the thought of 22 of 24 prompts was closed by the tool after 1024 tokens, and the answer after it is scored")

    def test_a_continuation_that_does_not_start_with_the_opening_marker_has_no_thought(self):
        self.assertEqual(thinking.thought_length([70, 71, 35], record()), 0)
        self.assertEqual(thinking.closes([{"name": "a", "cont": [70, 71, 35]}], record()), {})
        self.assertEqual(thinking.unfinished([{"name": "a", "cont": [70, 71]}], record()), [])

    def test_only_a_model_that_thinks_whatever_the_request_says_has_a_thought(self):
        for mode in (thinking.OFF, thinking.NONE):
            self.assertEqual(thinking.thought_length([34, 7, 35, 9], record(mode, off={"enable_thinking": False})), 0)

    def test_a_template_with_a_switch_that_still_thinks_is_refused_naming_the_prompt_and_the_request(self):
        off = record(thinking.OFF, off={"enable_thinking": False}, open="<think>", open_id=5)
        with self.assertRaisesRegex(thinking.ThinkingError, r"italiano\.txt: the reference's continuation starts with <think> \(id 5\) although the request turned thinking off "
                                                           r"with enable_thinking=false: the template's switch does not turn it off"):
            thinking.check_continuation([5, 1, 2], off, "italiano.txt")
        thinking.check_continuation([1, 5, 2], off, "italiano.txt")  # a marker later on is the text's
        thinking.check_continuation([34, 7], record(), "x.txt")  # a model that cannot be asked is not refused: it is scored as it thinks

    def test_the_requests_carry_the_switch_and_nothing_else(self):
        self.assertEqual(thinking.request_kwargs(record(thinking.OFF, off={"enable_thinking": False})), {"enable_thinking": False})
        self.assertEqual(thinking.request_kwargs(record(thinking.OFF, off={"reasoning_effort": "none"})), {"reasoning_effort": "none"})
        self.assertEqual(thinking.request_kwargs(record()), {})
        self.assertEqual(thinking.request_text(record(thinking.OFF, off={"enable_thinking": False})), "enable_thinking=false")


class DescribeTest(unittest.TestCase):
    def test_a_forced_model_is_said_to_think_and_the_parts_are_named(self):
        text = thinking.describe(record(), 64)
        self.assertIn("Thinking cannot be turned off: the chat template has no switch for it (`reasoning_effort` takes low, high, max; the prompt carries the template's default)", text)
        self.assertIn("between `[THINK]` and `[/THINK]` before the answer", text)
        self.assertIn("at most 1024 tokens of thought, then 64 tokens of answer", text)
        self.assertIn("never mixed under one name", text)

    def test_a_model_with_a_switch_is_said_to_be_off_and_one_without_any_says_nothing(self):
        self.assertEqual(thinking.describe(record(thinking.OFF, off={"enable_thinking": False}), 64),
                         "Thinking is off: the chat template turns it off (`enable_thinking=false`), and the reference's continuations are answers.")
        self.assertEqual(thinking.describe(record(thinking.NONE), 64), "The chat template says nothing about thinking: the reference's continuations are answers.")
        self.assertEqual(thinking.headline(record()), "the chat template cannot turn thinking off: the reference thinks between [THINK] and [/THINK]")
        self.assertEqual(thinking.headline(record(thinking.NONE)), "the chat template says nothing about thinking")


class HeaderTest(unittest.TestCase):
    """The chat template in the header of a GGUF file, read through `firemine.gguf` without a tensor."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="thinking-")
        self.addCleanup(__import__("shutil").rmtree, self.dir, True)

    def gguf(self, **metadata) -> str:
        return fixtures.write_gguf(os.path.join(self.dir, "m.gguf"), {"general.architecture": "nemochonk", **metadata}, [("token_embd.weight", (32, 4), "F32")])

    def test_the_template_of_the_header_is_read(self):
        text = template("nemochonk")
        self.assertEqual(thinking.header_template(self.gguf(**{"tokenizer.chat_template": text})), text)
        self.assertEqual(thinking.analyze(thinking.header_template(self.gguf(**{"tokenizer.chat_template": text})))["efforts"], ["low", "high", "max"])

    def test_a_file_with_no_template_or_an_empty_one_or_no_gguf_has_none(self):
        self.assertIsNone(thinking.header_template(self.gguf()))
        self.assertIsNone(thinking.header_template(self.gguf(**{"tokenizer.chat_template": "  "})))
        junk = os.path.join(self.dir, "junk.gguf")
        with open(junk, "w", encoding="utf-8") as stream:
            stream.write("not a gguf")
        self.assertIsNone(thinking.header_template(junk))
        self.assertIsNone(thinking.header_template(os.path.join(self.dir, "missing.gguf")))

    def test_the_digest_is_the_sha256_of_the_text(self):
        self.assertEqual(thinking.template_sha256("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


if __name__ == "__main__":
    unittest.main()
