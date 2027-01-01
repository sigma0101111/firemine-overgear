"""The words of an effort (`firemine.efforts`): what a chat template accepts as `reasoning_effort`, read in its text, and the word that a client's becomes.

Five templates are the real ones, from the GGUF headers of the models of this machine (tests/overgear/fixtures/templates); the sixth is the check of the Qwen3.8
template, whose files were deleted, and the seventh what Solar Open's does with an effort (`models/templates` of llama.cpp)."""

import itertools
import unittest

from firemine import efforts

from .fixtures import chat_template

QWEN38 = """{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
{%- if resolved_reasoning_effort == 'high' %}
    {%- set resolved_reasoning_effort = 'xhigh' %}
{%- endif %}
{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}
{%- endif %}"""
SOLAR = """{%- set reasoning_effort = reasoning_effort if reasoning_effort is defined else "high" %}
{%- if reasoning_effort in ["low", "minimal"] -%}
    {{- "<|begin|>assistant<|think|><|end|>" }}
{%- endif -%}"""
ASKED = ("low", "medium", "high", "xhigh", "max")  # what Claude Code's /effort sends


class WordsTest(unittest.TestCase):
    def test_each_template_gives_its_words(self):
        """Three write them as a list, two as the keys of a map, each in an order of its own; Qwen3.5's knows on and off only, and Solar Open's takes any word."""
        for text, words in ((chat_template("nemochonk"), ["low", "high", "max"]),
                            (QWEN38, ["xhigh", "medium", "low"]),
                            (chat_template("qwen4"), ["xhigh", "high", "low", "off"]),
                            (chat_template("muse-glimmer"), ["low", "medium", "high", "xhigh"]),
                            (chat_template("deepseek41"), ["none", "minimal", "low", "medium", "high", "xhigh", "max"]),
                            (chat_template("qwen35"), []),
                            (SOLAR, [])):
            with self.subTest(words=words):
                self.assertEqual(efforts.words(text), words)

    def test_a_map_of_other_things_is_no_list_of_efforts(self):
        for other in ("{% set order = {'role': 1, 'content': 2} %}", "{% set only = {'high': 1} %}", "{% set kinds = ['text', 'image'] %}", "{% set one = ['none'] %}",
                      "{% set twice = ('high', 'high') %}", "{% set mixed = ['high', 'low', 'no_think'] %}", "{% set details = ['low', 'high', 'auto'] %}", SOLAR,
                      "{% if reasoning_effort in ['high', 'max'] %}Think hard.{% endif %}", "{% set effort = reasoning_effort | replace('minimal', 'low') %}"):
            with self.subTest(other):
                self.assertEqual(efforts.words(other + "{% set budget = {\"low\": 0.2, \"high\" : 0.9, } %}{{ budget[reasoning_effort] }}"), ["low", "high"])
                self.assertEqual(efforts.words(other + "{{ reasoning_effort }}"), [])

    def test_a_vocabulary_has_a_word_for_little_and_one_for_much(self):
        """A list of one side alone is a test of a part of the words. Solar Open's writes an empty thought for two of them: with those as its vocabulary the model got `low` for every effort and never thought."""
        for pair in itertools.combinations(efforts.EFFORTS, 2):
            whole = pair[0] in ("none", "off", "minimal", "low") and pair[1] in ("high", "xhigh", "max")
            with self.subTest(pair):
                self.assertEqual(efforts.words("{%% if reasoning_effort in ['%s', '%s'] %%}{%% endif %%}" % pair), list(pair) if whole else [])

    def test_only_the_keys_of_a_map_are_words(self):
        self.assertEqual(efforts.words("{% set m = {'low': 'medium', 'high': \"max, 'xhigh': 1\"} %}{{ m[reasoning_effort] }}"), ["low", "high"])

    def test_a_template_that_lists_nothing_has_no_words(self):
        for text in (None, "", "{{ messages }}", "{% set levels = ['low', 'high'] %}{{ messages }}", "{% if reasoning_effort == 'high' %}{% elif reasoning_effort == 'low' %}{% endif %}"):
            with self.subTest(text):
                self.assertEqual(efforts.words(text), [])


class NearestTest(unittest.TestCase):
    def test_every_effort_of_a_session_gets_the_word_of_the_table(self):
        for text, table in ((chat_template("nemochonk"), ("low", "high", "high", "max", "max")),
                            (QWEN38, ("low", "medium", "xhigh", "xhigh", "xhigh")),
                            (chat_template("qwen4"), ("low", "high", "high", "xhigh", "xhigh")),
                            (chat_template("muse-glimmer"), ("low", "medium", "high", "xhigh", "xhigh")),
                            (chat_template("deepseek41"), ASKED),
                            (chat_template("qwen35"), (None,) * 5),
                            (SOLAR, (None,) * 5)):
            known = efforts.words(text)
            for asked, word in zip(ASKED, table, strict=True):
                with self.subTest(known=known, asked=asked):
                    self.assertEqual(efforts.nearest(asked, known), word)

    def test_the_nearest_word_and_a_tie_goes_up(self):
        self.assertEqual(efforts.nearest("minimal", ["high", "low"]), "low")
        self.assertEqual(efforts.nearest("max", ["low", "medium"]), "medium")
        for known in (["low", "high"], ["high", "low"]):  # medium is as near to one as to the other, whatever the order of the template
            self.assertEqual(efforts.nearest("medium", known), "high")
        self.assertEqual(efforts.nearest("HIGH", ["low", "high"]), "high")
        self.assertEqual(efforts.nearest("Medium", ["low", "high"]), "high")

    def test_none_and_off_are_never_the_nearest(self):
        """A client that asks for little thinking does not get none: only the word itself turns it off."""
        self.assertEqual(efforts.nearest("minimal", ["off", "none", "high"]), "high")
        self.assertIsNone(efforts.nearest("low", ["none", "off"]))
        self.assertEqual(efforts.nearest("none", ["none", "high"]), "none")
        self.assertEqual(efforts.nearest("off", ["none", "high"]), "high")

    def test_what_is_no_effort_has_no_word(self):
        for asked in (None, "", "bogus", 3, True, ["high"]):
            with self.subTest(asked=asked):
                self.assertIsNone(efforts.nearest(asked, ["low", "high"]))
        self.assertIsNone(efforts.nearest("high", []))


if __name__ == "__main__":
    unittest.main()
