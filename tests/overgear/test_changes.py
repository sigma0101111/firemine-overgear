"""Tests of `changes`: what a cure changes of an arm, whatever it is made of (a start option of the launcher, words of the engine's command line, a variable), and the ladder along one of them."""

from __future__ import annotations

import copy
import unittest

from firemine import config as config_module
from firemine.engines import from_config
from overgear import arms, changes, findings

NEMOCHONK = "strata-nemochonk"


def arm(engine: str = "llama-vulkan", **fields) -> arms.ArmSpec:
    return arms.ArmSpec(**{"name": "start", "model_id": "m", "engine": engine, "options": {"max_context": 4096}, "extra_argv": [], "env": {}, "workloads": ["u2"], **fields})


def depth_that_runs(spec: arms.ArmSpec) -> str | None:
    """The `--mtp-depth` that the launcher's adapter of strata-nemochonk gives the engine for the arm, None for a start with no drafts."""
    adapter = from_config(arms.patch_config(config_module.defaults(), spec.config_patch or {}))[NEMOCHONK]
    return changes.start_flags(["strata", *adapter.engine_args({"id": "m", "descriptor": {"path": "/m/a.gguf"}}, spec.options)]).get("--mtp-depth")


WHOLE = {"options": {"ubatch": 1024}, "extra_args": ["--poll", "0", "-k"], "env": {"GGML_X": "1"}}


class NormalTest(unittest.TestCase):
    def test_a_knobs_change_is_options_words_and_variables_of_the_engines_own_section(self):
        found = {"options": {"spec": 3}, "extra_argv": ["--spec-draft-p-min", "0.6"], "env": {"A": "1"}, "config_patch": {"llama": {"<engine>": {"extra_args": ["--x"], "env": {"B": "2"}}}}}
        self.assertEqual(changes.normal(found, "llama-next-vulkan"), {"options": {"spec": 3}, "extra_args": ["--spec-draft-p-min", "0.6", "--x"], "env": {"A": "1", "B": "2"}})
        self.assertEqual(changes.normal({"config_patch": {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}, "what": "w"}, "strata-nemochonk"), {"extra_args": ["--promote", "8"]})

    def test_a_patch_of_anything_else_is_no_change_of_a_cure(self):
        for patch, words in (({"llama": {"<engine>": {"kv_type": "q4_0"}}}, "kv_type"), ({"strata_q4": {"extra_args": ["--x"]}}, "strata_q4"), ({"llama": {"llama-hip": {"env": {"A": "1"}}}}, "llama-hip")):
            with self.subTest(patch), self.assertRaisesRegex(changes.ChangeError, words):
                changes.normal({"config_patch": patch}, "llama-vulkan")


class SettingsTest(unittest.TestCase):
    def test_the_settings_and_the_words_of_a_change(self):
        self.assertEqual(changes.settings(WHOLE), {"--poll": ("0",), "-k": (), "ubatch": 1024, "GGML_X": "1"})
        self.assertEqual(changes.words(WHOLE), ["--poll", "0", "-k", "ubatch=1024", "GGML_X=1"])
        self.assertEqual(changes.words(WHOLE, {"ubatch": "N", "--poll": "N"}), ["--poll", "N", "-k", "ubatch=N", "GGML_X=1"])
        self.assertEqual(changes.words({"options": None, "extra_args": None, "env": None}), [])

    def test_a_ladder_steps_along_a_flag_an_option_or_a_variable(self):
        before = copy.deepcopy(WHOLE)
        self.assertEqual(changes.at(WHOLE, {"option": "ubatch", "values": []}, 2048)["options"], {"ubatch": 2048})
        self.assertEqual(changes.at(WHOLE, {"env": "GGML_X", "values": []}, "2")["env"], {"GGML_X": "2"})
        self.assertEqual(changes.at(WHOLE, {"flag": "--poll", "values": []}, "50")["extra_args"], ["--poll", "50", "-k"])
        self.assertEqual(changes.at({}, {"flag": "--new", "values": []}, "1"), {"extra_args": ["--new", "1"]})
        self.assertEqual(WHOLE, before)
        with self.assertRaises(changes.ChangeError):
            changes.axis({"values": [1]})

    def test_what_a_start_has_already(self):
        start = {"flags": {"--poll": "0", "-k": True}, "options": {"ubatch": 1024}, "env": {"GGML_X": "1"}}
        self.assertTrue(changes.held(WHOLE, start))
        for key, other in (("flags", {"--poll": "0"}), ("options", {"ubatch": 512}), ("options", {}), ("env", {})):
            self.assertFalse(changes.held(WHOLE, {**start, key: other}), (key, other))
        self.assertFalse(changes.held({}, start))  # nothing is held by nobody
        self.assertTrue(changes.held({"extra_args": ["--list", "{file}"]}, {"flags": {"--list": "/any"}}))
        self.assertEqual((changes.value_in(start, {"option": "ubatch"}), changes.value_in(start, {"env": "NO"}), changes.value_in({"flags": {}}, {"option": "ubatch"})), (1024, None, None))

    def test_the_flags_of_a_command_line_are_those_the_engine_reads(self):
        self.assertEqual(changes.start_flags(["/bin/server", "-ub", "512", "--jinja", "-ub", "1024", "-n", "-1"]), {"-ub": "1024", "--jinja": True, "-n": "-1"})


class ArmTest(unittest.TestCase):
    def test_two_variables_that_are_one_setting_are_alternatives_and_an_arm_has_one_of_them(self):
        """With both set llama.cpp reads the first and forgets the other (ggml-vulkan.cpp, `mmvq_mode`): an arm with the two would be said to run what it does not."""
        off, force = {"env": {"GGML_VK_DISABLE_MMVQ": "1"}}, {"env": {"GGML_VK_FORCE_MMVQ": "1"}}
        (name, first), (same, second) = [next(iter(changes.choices(each).items())) for each in (off, force)]
        self.assertEqual(name, same)
        self.assertNotEqual(first, second)
        self.assertEqual(changes.choices(WHOLE), changes.settings(WHOLE))  # any other change is its settings
        for before, after, left in ((off, force, "GGML_VK_FORCE_MMVQ"), (force, off, "GGML_VK_DISABLE_MMVQ")):
            made = changes.with_change(changes.with_change(arm(), {"env": {**before["env"], "OTHER": "1"}}), after)
            self.assertEqual(changes.engine_env(made), {"OTHER": "1", left: "1"})

    def test_the_depth_of_the_drafts_is_one_setting_of_strata_nemochonk_whether_a_word_or_a_start_option_says_it(self):
        """The launcher starts the engine at the `spec` of a start, whatever `--mtp-depth` the configuration holds (`strata_nemochonk.configured_drafts`): the cure of `few-accepted`, laid over a base
        with `spec` 1, was an arm that said `--mtp-depth 5` and drafted one token a step."""
        table = {cure["extra_args"][0]: cure for entry in findings.load_table(NEMOCHONK)["findings"] for cure in entry["cures"] if entry["id"] == "few-accepted" and cure["kind"] == "arm"}
        cure = changes.normal(table["--mtp-depth"], NEMOCHONK)
        base = arm(NEMOCHONK, options={"max_context": 4096, "chunk": 2048, "spec": 1}, config_patch={"strata_nemochonk": {"extra_args": ["--elastic", "1"]}})
        self.assertEqual(depth_that_runs(base), "1")
        cured = changes.with_change(base, cure)
        self.assertEqual((depth_that_runs(cured), changes.engine_args(cured)), ("5", ["--elastic", "1", "--mtp-depth", "5", "--mtp-min-p", "0.3"]))
        self.assertEqual(cured.options, {"max_context": 4096, "chunk": 2048})  # one depth is said, the one that runs
        for spec, words in ((3, "3"), (0, None)):  # and an option takes the place of the word
            shallower = changes.with_change(cured, {"options": {"spec": spec}})
            self.assertEqual((depth_that_runs(shallower), changes.engine_args(shallower), shallower.options["spec"]), (words, ["--elastic", "1", "--mtp-min-p", "0.3"], spec))
        self.assertEqual(changes.engine_args(cured), ["--elastic", "1", "--mtp-depth", "5", "--mtp-min-p", "0.3"])  # the arm that was given is as it was
        kept = changes.with_change(base, {"extra_args": ["--promote", "8"], "options": {"chunk": 1024}})
        self.assertEqual((kept.options["spec"], depth_that_runs(kept)), (1, "1"))  # a change that says nothing of the depth leaves it

    def test_two_changes_of_the_depth_of_the_drafts_are_alternatives_when_their_numbers_differ(self):
        word, option = {"extra_args": ["--mtp-depth", "5", "--mtp-min-p", "0.3"]}, {"options": {"spec": 5}}
        self.assertEqual(changes.choices(word), {"spec": 5, "--mtp-min-p": ("0.3",)})
        self.assertEqual(changes.choices(word)["spec"], changes.choices(option)["spec"])
        self.assertNotEqual(changes.choices(word)["spec"], changes.choices({"options": {"spec": 1}})["spec"])
        self.assertEqual(changes.choices({"extra_args": ["--mtp-depth", "{depth}"]}), {"spec": "{depth}"})  # a word that is not made yet
        self.assertEqual(changes.settings(word), {"--mtp-depth": ("5",), "--mtp-min-p": ("0.3",)})  # what a loop knows that it tried is said as it was

    def test_a_change_is_laid_where_the_launchers_configuration_could_hold_it(self):
        base = arm(options={"max_context": 4096, "ubatch": 256}, config_patch={"llama": {"llama-vulkan": {"extra_args": ["--poll", "50", "--keep"], "env": {"OLD": "1"}}}})
        before = copy.deepcopy(base)
        made = changes.with_change(base, WHOLE)
        self.assertEqual(made.options, {"max_context": 4096, "ubatch": 1024})
        self.assertEqual(made.config_patch, {"llama": {"llama-vulkan": {"extra_args": ["--keep", "--poll", "0", "-k"], "env": {"OLD": "1", "GGML_X": "1"}}}})
        self.assertEqual((made.extra_argv, made.env, base), ([], {}, before))
        self.assertEqual(changes.of_arm(made), {"options": {"ubatch": 1024}, "extra_args": ["--keep", "--poll", "0", "-k"], "env": {"OLD": "1", "GGML_X": "1"}})

    def test_an_option_alone_makes_no_patch(self):
        self.assertIsNone(changes.with_change(arm(), {"options": {"ubatch": 1024}}).config_patch)
        self.assertEqual(changes.with_change(arm("strata-nemochonk"), {"options": {"chunk": 2048}}).options, {"max_context": 4096, "chunk": 2048})


if __name__ == "__main__":
    unittest.main()
