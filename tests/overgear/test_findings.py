"""Tests of `findings`: the floors of a decode step's parts and the findings of a profile of strata-nemochonk, and of a prompt chunk's.

The profiles are made from the fixtures of 2026-12-19 that test_nemoprofile.py describes: `times` (the first words of the timers: the CPU's experts hold the card up, the drafts read the whole
LM head, the card reserves the whole context), `el` (nc-profile-el.json: the profile that `profile_section` made of the run `kp` (the build with the draft vocabulary, `--expert-heat` and
`--elastic`) and the kernel recorder's real file of 2.3 million records) and the pin's start (the CPU's experts run on `avx2-fma`, prompts are read at 564 tok/s). The model's bytes are those of
its header: nc-groups.json is what `tensor_groups` made of the real file, and the reader is tested on a sparse file with the real tensor list (nc-tensors.json). The machine's figures are the
real ones where there are real ones (the RAM's 74.4 GB/s at 12 threads, the card's 771 GB/s of the mapped-memory study) and made up beside them. The reading is the two chunks of 1,024 tokens of
the lab's profile of 2026-12-19 (nc-read.records, `test_nemoprofile.py` says how it was cut) in a file with a decode, beside the pin's start and the pin's requests: its kernels are real, the
card's matrix rate and the CPU's waits that a test sets are made up (or are the hand's figures of that night, and the test says so). nc-read-card-r1.json is the `read_card` of the campaign's
improve-r1-profile of 2026-12-21 (the engine with patch 0005, chunks of 2,048 tokens), made again by `read_profile` from that profile's recorder file, read only; nc-read-card-r3.json is that of the
improve-r3-profile of the same day (chunks of 1,024 tokens), made the same way.

The card's part of `el` (its kernels, its gaps and `card`) was made again on 2026-12-22 by `kernel_profile` from the same recorder file, when the steps of the records became the passes of the trunk: they were 2,032.7 and are
2,137.5, and a step of them is 22.0 ms where the timers say 21.9. nc-decode-rounds.json is the decode (`step`, `kernels`, `gaps`, `card`) of the improve-r2-profile and the improve-r3-profile of 2026-12-21, made again
the same way: the start of the third round drafts in every step and its two steps agree within 1 %, that of the second drafts nothing in many of them (18.5 ms a pass, 24.0 a step that drafted).
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import types
import unittest
from unittest import mock

from overgear import changes, cli, clues, findings, knobs, logs, machine, nemoprofile
from tests.launcher import fixtures

from . import test_nemoprofile
from .test_phases import PhasesBase

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def fixture(name: str) -> str:
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as stream:
        return stream.read()


def fixture_json(name: str):
    return json.loads(fixture(name))


GROUPS = fixture_json("nc-groups.json")
PARAMS = fixture_json("nc-params.json")
REQUESTS = fixture_json("nc-pin-requests.json")
KEY = {"kernel": "7.2.9-2-cachyos", "bios_version": "0703", "bios_date": "03/10/2026", "cpu_model": "AMD Ryzen 9 9950X 16-Core Processor", "mem_total_kib": 62833360, "spd_part": ["CP32G64C40U5W.M8B1"]}
MACHINE = {"key": KEY, "cpu_isa": ["avx2", "avx512_bf16", "avx512_vnni", "avx512f"], "ram_read_gbps": {"8": 70.1, "12": 74.4, "16": 73.0}, "vram_read_gbps": 771.3, "pcie_h2d_gbps": 24.1,
           "gpu_note": None, "matrix_tflops": 52.3, "matrix_note": None, "launch_gap_us": 2.41, "at": "2026-12-19T20:00:00+01:00", "replaced": None}  # the matrix rate and the gap are made up
INTAKE = {"context": 1048576, "model": {"id": "nemochonk-nano", "path": "/models/nano.gguf", "arch": "nemochonk", "quant": {"expert_gate_up": ["MXFP4"], "expert_down": ["MXFP4"]}}}


def profile_of(name: str, windows: dict | None, requests: list | None = None, kprof=None) -> dict:
    """PROFILE.json of an arm whose engine log is the fixture `name` and whose windows, by workload, are `windows` (the log's, in one workload `all`, when None)."""
    text = fixture(name)
    arm = {"windows": {"all": logs.nc_step_times(text)} if windows is None else windows, "requests": REQUESTS if requests is None else requests, "load": logs.nc_load(text)}
    section = nemoprofile.profile_section(timing=arm, kprof=kprof, params=PARAMS, warnings=[])
    return {"arm": "base", "engine": "strata-nemochonk", "nemochonk": section, "speed_note": ""}


def times_profile() -> dict:
    return profile_of("nc-times.engine.log", None)


def pin_profile() -> dict:
    return profile_of("nc-pin.engine.log", {})


def reading_profile(requests: list | None = None) -> dict:
    """PROFILE.json of the pin's start (chunk 1024, 144 of 512 expert slots, `avx2-fma`) with the reading of two chunks of the recorder's file beside a decode (`test_nemoprofile.decode_and_reading`)
    and the five cold reads of the pin's requests."""
    text = fixture("nc-pin.engine.log")
    asked = REQUESTS if requests is None else requests
    section = nemoprofile.profile_section(timing={"windows": {}, "requests": asked, "load": logs.nc_load(text)}, kprof={"windows": {}, "requests": asked}, params=PARAMS, warnings=[],
                                          kprof_records=test_nemoprofile.decode_and_reading())
    return {"arm": "base", "engine": "strata-nemochonk", "nemochonk": section, "speed_note": ""}


def el_profile() -> dict:
    return {"arm": "base", "engine": "strata-nemochonk", "nemochonk": fixture_json("nc-profile-el.json"), "speed_note": ""}


def round_profile(sid: str) -> dict:
    """The profile `el` with the decode of a round of the campaign's loop of 2026-12-21."""
    return {**el_profile(), "nemochonk": {**fixture_json("nc-profile-el.json"), **fixture_json("nc-decode-rounds.json")[sid]}}


def ids(found: list) -> list:
    return [each["id"] for each in found]


def one(found: list, id_: str) -> dict:
    (entry,) = [each for each in found if each["id"] == id_]
    return entry


def ask(profile: dict, **kwargs) -> list:
    return findings.ask(profile, kwargs.pop("machine_facts", MACHINE), kwargs.pop("intake", INTAKE), GROUPS, **kwargs)


class TableTest(unittest.TestCase):
    def setUp(self):
        self.table = findings.load_table("strata-nemochonk")

    def test_the_findings_of_the_plan_are_the_tables(self):
        self.assertEqual([each["id"] for each in self.table["findings"]],
                         ["cpu-isa", "cpu-experts", "draft-head", "idle-vram", "card-kernels", "card-other-kernels", "card-launches", "few-accepted", "read-card-arithmetic", "read-rows", "read-cpu", "read-chunk", "read-other-kernels",
                          "unused-switch"])

    def test_every_finding_has_a_rule_a_part_words_and_cures_of_a_known_kind(self):
        for entry in self.table["findings"]:
            with self.subTest(entry["id"]):
                self.assertIn(entry["rule"], findings.RULES)
                self.assertIn(entry["direction"], ("over", "under"))
                self.assertTrue(entry["says"] and entry["part"])
                self.assertTrue(entry["cures"])
                for cure in entry["cures"]:
                    self.assertIn(cure["kind"], ("arm", "make", "simulate", "port", "patch", "words"))

    def test_an_arm_cure_is_flags_and_values_and_a_cure_of_the_card_that_is_a_patch_names_its_figures(self):
        for entry in self.table["findings"]:
            for cure in entry["cures"]:
                if cure["kind"] == "arm" and "extra_args" in cure:
                    self.assertTrue(all(word.startswith("--") or not word.startswith("-") for word in cure["extra_args"]), entry["id"])
                    self.assertTrue(cure["extra_args"][0].startswith("--") or cure["extra_args"][0].startswith("{"), entry["id"])
        kernels = next(each for each in self.table["findings"] if each["id"] == "card-kernels")["cures"][0]
        self.assertEqual((kernels["kind"], kernels["figures"]), ("patch", ["gbps", "vram", "ms", "bytes_mb", "room"]))

    def test_the_cpu_isa_cure_is_the_patch_of_this_repository_and_then_a_code_job(self):
        cures = next(each for each in self.table["findings"] if each["id"] == "cpu-isa")["cures"]
        self.assertEqual([(cure["kind"], cure.get("match")) for cure in cures], [("port", "avx512"), ("patch", None)])
        self.assertTrue(any("avx512" in name for name in os.listdir(os.path.join(REPO, "scripts", "strata-nemochonk-patches"))))

    def test_an_engine_with_no_table_of_its_own_gets_the_plain_one(self):
        for engine in ("llama-hip", "strata-q4", "strata"):
            with self.subTest(engine):
                table = findings.load_table(engine)
                self.assertEqual((table["engine"], table["reader"], table["section"], [each["id"] for each in table["findings"]]), (engine, "plain", "plain", ["steps-trial", "ladder-trial", "unused-switch"]))
                self.assertEqual({each["direction"] for each in table["findings"]}, {findings.TRIAL})
                self.assertEqual(findings.digest(engine), findings.digest("llama-next-hip"))
        self.assertNotEqual(findings.digest("llama-hip"), findings.digest("llama-vulkan"))
        for name in ("llama-of-tomorrow", "plain"):
            with self.subTest(name), self.assertRaisesRegex(findings.FindingsError, "no table of findings for %s: " % name):
                findings.load_table(name)
        with self.assertRaisesRegex(findings.FindingsError, r"\(the engines that have one: llama-fm-vulkan, llama-next-vulkan, llama-vulkan, strata-nemochonk\)"):
            findings.load_table("llama-of-tomorrow")

    def test_the_words_that_are_no_speed_switch_are_those_of_both_other_tables(self):
        held = set(findings.load_table("strata")["not_a_speed_switch"])
        self.assertLessEqual(set(self.table["not_a_speed_switch"]) | set(findings.load_table("llama-vulkan")["not_a_speed_switch"]), held)

    def test_a_rule_that_the_module_does_not_have_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            table = copy.deepcopy(self.table)
            table["findings"][0]["rule"] = "no_such_rule"
            with open(os.path.join(directory, "strata-nemochonk.json"), "w", encoding="utf-8") as stream:
                json.dump(table, stream)
            with mock.patch.object(findings, "FINDINGS_DIR", directory), self.assertRaisesRegex(findings.FindingsError, "the finding cpu-isa names the rule no_such_rule"):
                findings.load_table("strata-nemochonk")


class PlainTableTest(unittest.TestCase):
    """What the plain table asks of a start: the ladders of the engine's own catalog and the switches that its help recommends."""

    def ask(self, engine: str, options: dict, moe: bool = False, flags_doc: dict | None = None, steps: str | None = None, **start) -> dict:
        intake = {"model": {"path": "/none.gguf", "moe": moe, "mtp": True}}
        doc = {"arm": "base1", "engine": engine, "plain": {"start": {"options": options, "flags": {}, "env": {}, **start}, "from": "s/base1", "warnings": []}}
        self.notes: list = []
        self.assertEqual(findings.parts(doc, {}, intake, {"g": 1}), [])
        return {each["cures"][0].get("options") and next(iter(each["cures"][0]["options"])) or each["id"]: each for each in findings.ask(doc, {}, intake, {"g": 1}, flags_doc, notes=self.notes, steps=steps)}

    def test_the_plain_table_offers_the_ladders_of_the_engines_catalog(self):
        found = self.ask("llama-hip", {"max_context": 4096, "spec": 3, "ubatch": 512})
        self.assertEqual(sorted(found), ["spec", "ubatch"])
        self.assertEqual([(cure["options"], cure["ladder"], cure["exact"]) for cure in found["spec"]["cures"]], [({"spec": 4}, {"option": "spec", "values": [4, 5]}, "rounding")])
        self.assertEqual([(cure["options"], cure["ladder"]) for cure in found["ubatch"]["cures"]], [({"ubatch": 1024}, {"option": "ubatch", "values": [1024, 2048]})])
        self.assertEqual({(each["id"], each["direction"], each["min"]) for each in found.values()}, {("ladder-trial", "trial", None)})
        self.assertIn("`spec` at 3", found["spec"]["says"])
        self.assertEqual(self.notes, [])  # a knob of another build is no news
        self.assertEqual(self.ask("llama-hip", {"max_context": 4096, "spec": 5, "ubatch": 2048}), {})
        self.assertEqual(self.ask("strata", {"max_context": 4096}), {})  # it has no catalog

    def test_the_steps_that_were_measured_of_the_start_are_a_try(self):
        start, steps = {"max_context": 4096, "spec": 5, "ubatch": 512}, "1024:2048"
        found = self.ask("llama-hip", start, steps=steps)
        self.assertEqual(list(found), ["short_ubatch", "ubatch"])
        self.assertEqual([(cure["options"], cure["exact"], cure["numerics"]) for cure in found["short_ubatch"]["cures"]], [({"short_ubatch": steps}, "rounding", "kl")])
        self.assertIn("(`1024:2048`: the tokens of a step, up to so many cells)", found["short_ubatch"]["says"])
        for none in (None, ""):
            self.assertEqual(list(self.ask("llama-hip", start, steps=none)), ["ubatch"])
        self.assertEqual(list(self.ask("llama-hip", {**start, "short_ubatch": "1024:1024"}, steps=steps)), ["ubatch"])

    def test_no_knob_that_changes_the_answers_is_offered(self):
        changing = [{**knob, "exact": "changes"} for knob in knobs.load("llama-hip")]
        with mock.patch.object(knobs, "load", lambda engine=None: changing):
            self.assertEqual(self.ask("llama-hip", {"max_context": 4096, "spec": 3, "ubatch": 512}), {})

    def test_a_ladder_with_lower_numbers_is_tried_downwards_too(self):
        found = self.ask("llama-hip", {"max_context": 4096, "ubatch": 2048, "cpu_moe_layers": 8, "threads": 14}, moe=True)["threads"]
        self.assertEqual([cure["ladder"]["values"] for cure in found["cures"]], [[15], [12, 10, 8]])
        self.assertEqual([cure["options"] for cure in found["cures"]], [{"threads": 15}, {"threads": 12}])

    def test_a_switch_that_the_help_recommends_is_tried_when_the_start_does_not_have_it(self):
        flags_doc = {"unused": [{"flags": ["--fast-pages"], "argument": "<0|1>", "help": "use large pages (1 = recommended)"}, {"flags": ["--seed"], "argument": "N", "help": "7 = recommended"}]}
        found = self.ask("strata-q4", {"max_context": 4096}, flags_doc=flags_doc)
        self.assertEqual([(each["id"], each["cures"][0]["config_patch" if "config_patch" in each["cures"][0] else "extra_args"]) for each in found.values()], [("unused-switch", ["--fast-pages", "1"])])
        self.assertEqual(self.ask("strata-q4", {"max_context": 4096}, flags_doc=flags_doc, flags={"--fast-pages": "1"}), {})


class CureTableTest(unittest.TestCase):
    """What a table may say of an `arm`: the words of a knob's change, or a knob by its name, and nothing that the campaign fixes."""

    def load(self, cure: dict) -> dict:
        table = copy.deepcopy(findings.load_table("strata-nemochonk"))
        table["findings"] = [{**table["findings"][0], "id": "tried", "cures": [{"kind": "arm", "what": "a try", **cure}]}]
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(findings, "FINDINGS_DIR", directory):
            with open(os.path.join(directory, "strata-nemochonk.json"), "w", encoding="utf-8") as stream:
                json.dump(table, stream)
            return findings.load_table("strata-nemochonk")

    def test_an_option_an_argument_a_variable_and_a_knob_are_cures(self):
        for cure in ({"options": {"chunk": 2048}}, {"options": {"chunk": 2048}, "ladder": {"option": "chunk", "values": [2048, 4096]}}, {"env": {"X": "1"}, "ladder": {"env": "X", "values": ["1", "2"]}},
                     {"config_patch": {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}}, {"knob": "promote"}, {"knob": "promote", "towards": "below"}, {"knob": "elastic", "value": "elastic1"}):
            with self.subTest(cure):
                self.load(cure)

    def test_what_no_cure_may_be_is_refused_with_the_finding_that_says_it(self):
        for cure, words in (({"options": {"max_context": 4096}}, "sets max_context, which the campaign fixes"), ({"options": {"kv": "gpu"}}, "sets kv, which the campaign fixes"),
                            ({"config_patch": {"strata_nemochonk": {"kv_type": "q4_0"}}}, "kv_type"),
                            ({"options": {"chunk": 2048}, "ladder": {"option": "chunk", "values": [4096]}}, "ladder"), ({"options": {"chunk": 2048}, "ladder": {"option": "spec", "values": [1]}}, "ladder"),
                            ({"knob": "no_such"}, "the knob no_such, which the catalog does not have"), ({"knob": "promote", "value": "promote7"}, "names neither a value of it nor a way along its ladder"),
                            ({"knob": "elastic", "towards": "up"}, "names neither"), ({"options": {"chunk": 2048}, "exact": "changes"}, "of the class changes: a cure changes no answer on purpose")):
            with self.subTest(cure), self.assertRaisesRegex(findings.FindingsError, "the finding tried.*" + words):
                self.load(cure)

    def test_a_table_can_be_anothers_and_names_a_reader_that_there_is(self):
        table = findings.load_table("strata-nemochonk")
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(findings, "FINDINGS_DIR", directory):
            for name, found in (("one", {**table, "engine": "one"}), ("two", {"engine": "two", "same_as": "one"}), ("three", {**table, "reader": "none"}), ("four", {"engine": "four", "same_as": "five"})):
                with open(os.path.join(directory, name + ".json"), "w", encoding="utf-8") as stream:
                    json.dump({**found, "findings": []} if "findings" in found else found, stream)
            self.assertEqual((findings.load_table("two")["engine"], findings.load_table("two")["reader"]), ("two", "nemochonk"))
            with self.assertRaisesRegex(findings.FindingsError, "names the reader none, which overgear does not have"):
                findings.load_table("three")
            with self.assertRaisesRegex(findings.FindingsError, "no table of findings for five"):
                findings.load_table("four")

    def test_a_value_that_is_a_step_from_the_starts_is_made_from_it(self):
        ctx = types.SimpleNamespace(start={"flags": {}, "options": {"cache": 1024, "layers": 1}, "env": {}}, engine="strata-nemochonk", notes=[])
        def cures(options: dict) -> list:
            return [cure["options"] for cure in findings._cures([{"kind": "arm", "what": "w", "options": options}], {}, ctx, findings.REPO)]
        self.assertEqual(cures({"cache": {"row_delta": 512}}), [{"cache": 1536}])
        self.assertEqual(cures({"layers": {"row_delta": -2}}), [])  # there is no such number of layers
        self.assertEqual(cures({"other": {"row_delta": 1}}), [])  # and nothing says what the start has


class TensorGroupsTest(unittest.TestCase):
    """The bytes of the model, read from a file with the real tensor list of Mistral 5 Nano (nc-tensors.json: its 1075 tensors; the payload of a sparse file is zeros)."""

    def setUp(self):
        self.table = findings.load_table("strata-nemochonk")
        directory = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, ignore_errors=True))
        found = fixture_json("nc-tensors.json")
        self.path = fixtures.write_gguf(os.path.join(directory, "nano.gguf"), found["metadata"], [(name, tuple(dims), kind) for name, dims, kind in found["tensors"]])

    def test_the_header_gives_what_the_real_file_gave(self):
        self.assertEqual(findings.tensor_groups(self.path, self.table), GROUPS)

    def test_the_bytes_of_the_parts_of_a_pass(self):
        groups = findings.tensor_groups(self.path, self.table)
        self.assertEqual((groups["layers"], groups["trunk_layers"], groups["moe_layers"], groups["mtp_moe_layers"], groups["experts"], groups["experts_used"]), (41, 40, 28, 1, 512, 10))
        self.assertEqual(groups["expert_bytes"], (4096 * 768 + 768 * 4096) // 32 * 17)  # an up matrix and a down matrix of MXFP4 for one expert
        self.assertEqual((groups["head_bytes"], groups["head_row_bytes"], groups["vocab"]), (262144 * 3072 // 32 * 34, 3072 // 32 * 34, 262144))
        self.assertEqual(groups["fixed_bytes"], sum(size for group, size in groups["groups"]["trunk"].items() if group != "experts"))
        self.assertEqual(groups["mtp_dense_bytes"], sum(size for group, size in groups["groups"]["mtp"].items() if group != "experts"))

    def test_the_flops_of_a_token_are_twice_the_weights_of_the_matrices_that_it_meets(self):
        groups = findings.tensor_groups(self.path, self.table)
        found = fixture_json("nc-tensors.json")
        matrices = [(name, dims) for name, dims, _ in found["tensors"] if len(dims) >= 2 and dims[0] >= 16 and dims[1] >= 16]
        trunk = sum(2 * dims[0] * dims[1] for name, dims in matrices if name.startswith("blk.") and int(name.split(".")[1]) < 40 and "_exps." not in name)
        self.assertEqual(groups["trunk_flops"], trunk)
        # a routed expert of one MoE layer: an up matrix of 768 x 4096 and a down matrix of 4096 x 768, each a product of a row of one token
        self.assertEqual(groups["expert_pair_flops"], 2 * 768 * 4096 + 2 * 4096 * 768)
        # the trunk's weights are Q8_0 (34 bytes for 32 of them) but for the routers' 176 MB of F32, which hold a quarter of the weights in the same bytes: twice the weights is within 4 %
        self.assertAlmostEqual(groups["trunk_flops"] / (2 * groups["fixed_bytes"] / 1.0625), 1.0, delta=0.05)
        # and a chunk of 1,024 tokens through it is the 7 TFLOP that the trunk's 94 ms of the hand-made reading profile were at 76 TFLOP/s
        self.assertAlmostEqual(1024 * groups["trunk_flops"] / 0.094 / 1e12, 76, delta=4)

    def test_the_attention_is_what_the_header_says_of_the_layers_that_have_an_indexer(self):
        groups = findings.tensor_groups(self.path, self.table)
        self.assertEqual(groups["attention"], {"layers": 8, "heads": 16, "key_length": 256, "value_length": 256, "top_k": 2048})

    def test_a_header_without_the_attention_numbers_has_no_attention_and_the_rest_is_there(self):
        found = fixture_json("nc-tensors.json")
        metadata = {key: value for key, value in found["metadata"].items() if not key.endswith("indexer.top_k")}
        with tempfile.TemporaryDirectory() as directory:
            path = fixtures.write_gguf(os.path.join(directory, "nano.gguf"), metadata, [(name, tuple(dims), kind) for name, dims, kind in found["tensors"]])
            groups = findings.tensor_groups(path, self.table)
        self.assertIsNone(groups["attention"])
        self.assertEqual(groups["trunk_flops"], findings.tensor_groups(self.path, self.table)["trunk_flops"])

    def test_a_file_that_is_not_a_gguf_is_refused_and_a_model_without_experts_is_read(self):
        with tempfile.TemporaryDirectory() as directory:
            plain = os.path.join(directory, "plain.gguf")
            with open(plain, "wb") as stream:
                stream.write(b"not a model")
            with self.assertRaisesRegex(findings.FindingsError, "cannot read the header of .*plain.gguf"):
                findings.tensor_groups(plain, self.table)
            dense = fixtures.write_gguf(os.path.join(directory, "dense.gguf"), {"general.architecture": "llama", "llama.block_count": 2, "llama.vocab_size": 640},
                                        [("token_embd.weight", (64, 640), "Q8_0"), ("blk.0.attn_q.weight", (64, 64), "Q8_0"), ("blk.1.ffn_up.weight", (64, 128), "Q8_0")])
            groups = findings.tensor_groups(dense, self.table)
        self.assertEqual((groups["experts"], groups["expert_bytes"], groups["moe_layers"], groups["expert_layers"]), (0, 0, 0, []))
        self.assertEqual((groups["fixed_bytes"], groups["trunk_flops"]), ((64 * 64 + 64 * 128) // 32 * 34, 2 * (64 * 64 + 64 * 128)))
        self.assertEqual((groups["head_tied"], groups["head_bytes"], groups["head_row_bytes"]), (True, 64 * 640 // 32 * 34, 68))  # no head of its own: the embedding is multiplied

    def test_the_table_of_an_engine_with_experts_refuses_a_model_without(self):
        with self.assertRaisesRegex(findings.FindingsError, "nano.gguf has no expert tensors: the table of strata-nemochonk is for a model with experts"):
            findings.parts(el_profile(), MACHINE, INTAKE, {**GROUPS, "moe_layers": 0, "mtp_moe_layers": 0})


class PartsTest(unittest.TestCase):
    def parts(self, profile: dict, **kwargs) -> dict:
        return {each["part"]: each for each in findings.parts(profile, kwargs.pop("machine_facts", MACHINE), INTAKE, GROUPS, **kwargs)}

    HEAD = 855638016 + 292012584  # the LM head, and the two blocks after the last one with experts, whose work the engine waits for with the head's

    def test_the_head_is_the_whole_lm_head_and_the_blocks_after_the_last_experts_over_the_cards_bandwidth(self):
        head = self.parts(times_profile())["head"]
        self.assertEqual((head["bytes"], GROUPS["tail_bytes"]), (self.HEAD, self.HEAD - GROUPS["head_bytes"]))
        self.assertAlmostEqual(head["floor_ms"], self.HEAD / 771.3e9 * 1000, places=3)
        self.assertEqual((head["by"], head["view"]), ("vram", "timers"))
        self.assertAlmostEqual(head["room_ms"], head["ms"] - head["floor_ms"], places=3)
        self.assertFalse(head["bound"])
        self.assertIsNone(head["error"])

    def test_the_drafts_read_the_mtp_block_its_experts_and_the_rows_of_the_head_they_choose_among(self):
        drafts = self.parts(times_profile())["drafts"]  # the first words' log: the whole head
        per_draft = 88713984 + 10 * 3342336 + 262144 * 3264
        self.assertAlmostEqual(drafts["bytes"], 2.612 * per_draft, delta=2.0)
        el = self.parts(el_profile())["drafts"]  # 32768 rows of it
        self.assertAlmostEqual(el["bytes"], 2.519 * (88713984 + 10 * 3342336 + 32768 * 3264), delta=2.0)
        self.assertLess(el["floor_ms"], drafts["floor_ms"] / 3)

    SHARED = GROUPS["groups"]["trunk"]["shared_expert"]
    FIRST = GROUPS["fixed_bytes"] - GROUPS["tail_bytes"] - SHARED  # what no other product of a layer runs beside

    def test_the_trunk_is_the_products_one_after_the_other_and_the_longer_of_the_two_sides_that_compute_experts(self):
        trunk = self.parts(el_profile())["trunk"]
        card, cpu = (self.SHARED + 596.615 * GROUPS["expert_bytes"]) / 771.3e9 * 1000, 109.654 * GROUPS["expert_bytes"] / 74.4e9 * 1000
        self.assertGreater(cpu, card)  # 4.9 ms against 3.6: the card waits, and all that it reads in a step (4.8 ms and 2.6) is more than the CPU's side alone
        self.assertAlmostEqual(trunk["floor_ms"], self.FIRST / 771.3e9 * 1000 + cpu, places=2)
        self.assertEqual((trunk["by"], trunk["bytes"]), ("ram", int(109.654 * GROUPS["expert_bytes"])))
        self.assertAlmostEqual(trunk["ms"], 10.306 + 5.862 + 0.164 + 1.674, places=3)
        self.assertFalse(trunk["bound"])
        self.assertGreater(trunk["room_ms"], 9)

    def test_the_cards_side_is_the_floor_when_the_card_has_the_most_to_read(self):
        profile = el_profile()
        profile["nemochonk"]["step"]["experts_cpu"] = 50.0
        trunk = self.parts(profile)["trunk"]
        self.assertEqual(trunk["by"], "vram")
        self.assertAlmostEqual(trunk["floor_ms"], (GROUPS["fixed_bytes"] - GROUPS["tail_bytes"] + 596.615 * GROUPS["expert_bytes"]) / 771.3e9 * 1000, places=2)

    def test_the_milliseconds_of_the_trunk_are_in_the_cards_parts_too_when_both_count_the_same_step(self):
        card = ["card experts", "card dense products", "card other kernels", "card launches", "card gaps", "card waits"]
        self.assertEqual(self.parts(el_profile())["trunk"]["cut_by"], card)
        self.assertEqual(self.parts(round_profile("improve-r3-profile"))["trunk"]["cut_by"], card)
        self.assertEqual(self.parts(round_profile("improve-r2-profile"))["trunk"]["cut_by"], [])  # 18.5 ms of a pass, 24.0 of a step that drafted
        self.assertEqual(self.parts(times_profile())["trunk"]["cut_by"], [])  # no recorder

    def test_the_first_words_of_the_timers_have_no_trunk_floor_because_they_do_not_say_which_experts_ran_where(self):
        trunk = self.parts(times_profile())["trunk"]
        self.assertEqual((trunk["floor_ms"], trunk["bytes"], trunk["by"], trunk["room_ms"]), (None, None, None, None))

    def test_a_part_within_15_percent_of_its_floor_is_bound_by_the_memory(self):
        profile = times_profile()
        floor = self.HEAD / 771.3e9 * 1000
        profile["nemochonk"]["step"]["parts"]["head"] = floor * 1.14
        head = self.parts(profile)["head"]
        self.assertTrue(head["bound"])
        profile["nemochonk"]["step"]["parts"]["head"] = floor * 1.16
        self.assertFalse(self.parts(profile)["head"]["bound"])

    def test_a_part_faster_than_its_floor_is_an_error_of_the_figures_and_has_no_room(self):
        profile = times_profile()
        profile["nemochonk"]["step"]["parts"]["head"] = 0.9  # the floor is 1.49 ms
        head = self.parts(profile)["head"]
        self.assertIsNone(head["room_ms"])
        self.assertFalse(head["bound"])
        self.assertRegex(head["error"], r"the floor \(1\.49 ms: 1148 MB at 771\.3 GB/s\) is above the time that was measured \(0\.90 ms\): the figures cannot be right")
        profile["nemochonk"]["step"]["parts"]["head"] = 1.48  # a hundredth of a millisecond under the floor is the engine's two decimals
        self.assertIsNone(self.parts(profile)["head"]["error"])

    def test_the_parts_are_ordered_by_the_share_of_their_views_time_that_is_room_and_those_with_none_come_last(self):
        found = findings.parts(el_profile(), MACHINE, INTAKE, GROUPS)
        shares = [each["room_share"] for each in found if each["room_ms"] is not None]
        self.assertEqual(shares, sorted(shares, reverse=True))
        views = {"timers": 21.851, "card": 22.027}  # the step of the timers and the records' step: what a view's parts add up to
        for each in found:
            if each["room_ms"] is not None:
                self.assertAlmostEqual(each["room_share"], each["room_ms"] / views[each["view"]], places=3, msg=each["part"])
        self.assertIsNone(found[-1]["room_ms"])
        self.assertEqual(found[-1]["part"], "end")  # the parts that have no room, in the order of their names

    def test_the_cards_time_is_split_in_kernels_launches_and_waits_with_the_recorders_records(self):
        found = self.parts(el_profile())
        self.assertEqual({name for name, each in found.items() if each["view"] == "card"}, {"card experts", "card dense products", "card other kernels", "card launches", "card gaps", "card waits"})
        self.assertEqual((found["card experts"]["ms"], found["card dense products"]["ms"]), (4.321, 7.471))
        self.assertAlmostEqual(found["card other kernels"]["ms"], 15.975 - 4.321 - 7.471, places=3)  # with the kernels past the profile's rows
        self.assertEqual((found["card launches"]["ms"], found["card waits"]["ms"]), (3.967, 1.81))
        self.assertAlmostEqual(found["card experts"]["floor_ms"], (596.615 + 2.519 * 10) * GROUPS["expert_bytes"] / 771.3e9 * 1000, places=2)
        trunk, block = GROUPS["groups"]["trunk"], GROUPS["groups"]["mtp"]
        dense = sum(trunk[name] for name in ("attention", "shared_expert", "dense_ffn")) + GROUPS["head_bytes"] + 2.519 * (block["attention"] + block["shared_expert"] + 32768 * 3264)
        self.assertAlmostEqual(found["card dense products"]["floor_ms"], dense / 771.3e9 * 1000, places=2)
        self.assertEqual((found["card other kernels"]["floor_ms"], found["card waits"]["floor_ms"]), (None, None))

    def test_a_gap_between_two_kernels_is_at_least_the_cards_own(self):
        profile = el_profile()
        count = profile["nemochonk"]["gaps"]["under_10us"]["count"]
        launches = self.parts(profile)["card launches"]
        self.assertAlmostEqual(launches["floor_ms"], count * 2.41 / 1000, places=3)
        self.assertEqual((launches["by"], launches["bytes"], launches["bound"]), ("launches", None, False))
        profile["nemochonk"]["gaps"]["under_10us"]["ms"] = count * 2.5 / 1000
        self.assertFalse(self.parts(profile)["card launches"]["bound"])  # fewer launches cost less: no memory holds them
        self.assertIsNone(self.parts(profile, machine_facts={**MACHINE, "launch_gap_us": None})["card launches"]["floor_ms"])

    def test_without_the_recorder_there_are_only_the_timers_parts(self):
        self.assertEqual({each["view"] for each in findings.parts(times_profile(), MACHINE, INTAKE, GROUPS)}, {"timers"})

    def test_a_machine_that_did_not_measure_a_bandwidth_gives_no_floor_for_what_it_reads(self):
        notes: list = []
        no_card = {**MACHINE, "vram_read_gbps": None, "gpu_note": "no hipcc at /opt/rocm/bin/hipcc"}
        found = self.parts(el_profile(), machine_facts=no_card)
        self.assertEqual((found["head"]["floor_ms"], found["drafts"]["floor_ms"]), (None, None))
        self.assertEqual((found["trunk"]["floor_ms"], found["trunk"]["by"]), (4.926, "ram"))  # what the CPU must read is still a floor of the trunk (a lower one than the card's, not known)
        ctx = findings.reader(el_profile(), no_card, INTAKE, GROUPS, findings.load_table("strata-nemochonk"), None)
        notes += ctx.notes
        self.assertRegex(notes[0], r"no figure for the card's memory \(no hipcc at /opt/rocm/bin/hipcc\)")

    def test_a_step_with_no_trusted_window_has_no_timer_parts(self):
        profile = times_profile()
        profile["nemochonk"]["step"] = None
        self.assertEqual(findings.parts(profile, MACHINE, INTAKE, GROUPS), [])


def attended(span: list, top_k: int) -> int:
    """The keys that the queries of one read attend to, summed: a query at position `t` attends to the `t + 1` before it and itself, at most `top_k` of them (the indexer's choice)."""
    first, tokens = span
    return sum(min(position + 1, top_k) for position in range(first, first + tokens))


class ReadPartsTest(unittest.TestCase):
    """The parts of a prompt chunk and their floors, from the two chunks of the fixture and the pin's start."""

    def setUp(self):
        self.profile = reading_profile()
        self.section = self.profile["nemochonk"]
        self.card = self.section["read_card"]

    def parts(self, profile: dict | None = None, **kwargs) -> dict:
        found = findings.parts(self.profile if profile is None else profile, kwargs.pop("machine_facts", MACHINE), INTAKE, GROUPS, **kwargs)
        return {each["part"]: each for each in found if each["view"] == "read"}

    def mean_chunk(self, chunk: int = 1024) -> float:
        """The tokens of a chunk on average, from the reads' spans: the last chunk of a read holds what is left of it."""
        reads = self.section["read"]["spans"]
        return sum(tokens for _, tokens in reads) / sum(-(-tokens // chunk) for _, tokens in reads)

    def ms(self, *names: str) -> float:
        return sum(each["ms"] for each in self.card["kernels"] if each["name"] in names)

    def test_a_chunk_is_split_in_what_the_table_groups_and_what_is_left(self):
        found = self.parts()
        self.assertEqual(set(found), {"read experts", "read trunk matrices", "read attention", "read dequantization", "read other kernels", "read host copies", "read launches", "read gaps",
                                      "read waits"})
        self.assertAlmostEqual(found["read experts"]["ms"], self.ms("k_mxfp4_w1_act_grouped", "k_mxfp4_w2_accum_grouped"), places=2)
        self.assertAlmostEqual(found["read attention"]["ms"], self.ms("k_mqa_attn_mqa16"), places=2)
        self.assertAlmostEqual(found["read trunk matrices"]["ms"], sum(each["ms"] for each in self.card["kernels"] if each["name"].startswith("Cijk_Alik_Bljk_BBS_BH_")), places=2)  # the Tensile kernels of the bf16 products
        self.assertGreater(found["read trunk matrices"]["ms"], self.ms("Cijk_Alik_Bljk_BBS_BH_MT128x128x16"))  # of which the largest tile is most
        self.assertAlmostEqual(found["read dequantization"]["ms"], self.ms("k_dequant_q8_0"), places=2)
        self.assertAlmostEqual(found["read host copies"]["ms"], self.ms("[CopyHostToDevice]", "[CopyDeviceToHost]"), places=2)  # 4.035 and 3.448 ms: both among the 30 rows
        self.assertAlmostEqual(sum(each["ms"] for each in found.values()), self.card["chunk_ms"], delta=0.5)
        gaps = self.card["gaps"]
        self.assertAlmostEqual(found["read launches"]["ms"], gaps["under_10us"]["ms"], places=2)
        self.assertAlmostEqual(found["read gaps"]["ms"], gaps["10_to_50us"]["ms"] + gaps["50us_to_1ms"]["ms"], places=2)
        self.assertAlmostEqual(found["read waits"]["ms"], gaps["over_1ms"]["ms"], places=2)

    def test_the_trunks_flops_are_the_headers_and_its_rate_is_the_best_the_chunk_shows(self):
        trunk = self.parts()["read trunk matrices"]
        self.assertAlmostEqual(trunk["flops"], self.mean_chunk() * GROUPS["trunk_flops"], delta=1)  # the mean chunk's tokens, not the setting's
        self.assertEqual(trunk["flops_max"], trunk["flops"])
        self.assertAlmostEqual(trunk["tflops_max"], trunk["flops"] / trunk["ms"] / 1e9, places=1)
        self.assertTrue(60 < trunk["tflops_max"] < 80, trunk["tflops_max"])  # the hand's 76 TFLOP/s of the trunk's products
        # the card's own rate is under it here (52.3, made up): the chunk's best group is the reference, and the trunk is at it
        self.assertEqual((trunk["by"], trunk["bound"], trunk["room_ms"]), ("matrix", True, 0.0))

    def test_a_last_short_chunk_is_not_counted_as_a_full_one(self):
        """Review 8, finding 14: the flops of the trunk and of the experts were the setting's chunk times the header's per-token figure, while the profile's time of a chunk is the mean of the chunks',
        the last short one of each read included; the attention already took the spans."""
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"]["read"]["spans"] = [[0, 1500]]  # two chunks of 1024 and 476: 750 tokens on average
        found = self.parts(profile)
        self.assertAlmostEqual(found["read trunk matrices"]["flops"], 750 * GROUPS["trunk_flops"], delta=1)
        self.assertAlmostEqual(found["read experts"]["flops_max"], 750 * 10 * 28 * GROUPS["expert_pair_flops"], delta=1)
        profile["nemochonk"]["read"]["spans"] = [[0, 2048], [2048, 1024]]  # whole chunks only: the setting
        found = self.parts(profile)
        self.assertAlmostEqual(found["read trunk matrices"]["flops"], 1024 * GROUPS["trunk_flops"], delta=1)

    def test_the_machines_measured_rate_is_the_reference_when_it_is_the_higher(self):
        trunk = self.parts(machine_facts={**MACHINE, "matrix_tflops": 100.0})["read trunk matrices"]
        self.assertAlmostEqual(trunk["floor_ms"], trunk["flops"] / 100e12 * 1000, places=2)
        self.assertGreater(trunk["room_ms"], 20)
        self.assertFalse(trunk["bound"])

    def test_the_experts_flops_are_a_range_the_card_may_have_run_all_of_or_the_share_of_its_slots(self):
        experts = self.parts()["read experts"]
        every = self.mean_chunk() * 10 * 28 * GROUPS["expert_pair_flops"]
        self.assertAlmostEqual(experts["flops_max"], every, delta=1)
        self.assertAlmostEqual(experts["flops"], every * 144 / 512, delta=1)
        self.assertAlmostEqual(experts["tflops_max"], every / experts["ms"] / 1e9, places=1)
        self.assertTrue(8 < experts["tflops_max"] < 14, experts["tflops_max"])  # 5.8 TFLOP/s of the second matrix alone at 70 % of the pairs, in the hand's figures

    def test_the_experts_floor_is_the_larger_of_the_slots_bytes_and_the_arithmetic_of_the_least_they_ran(self):
        experts = self.parts()["read experts"]
        by_bytes = 144 * 28 * GROUPS["expert_bytes"] / 771.3e9 * 1000
        trunk = self.parts()["read trunk matrices"]
        by_flops = experts["flops"] / (trunk["flops"] / (trunk["ms"] / 1000)) * 1000  # at the rate that the trunk's products reach in the chunk
        self.assertGreater(by_bytes, by_flops)
        self.assertAlmostEqual(experts["floor_ms"], by_bytes, delta=0.3)
        self.assertEqual((experts["by"], experts["bytes"]), ("vram", 144 * 28 * GROUPS["expert_bytes"]))
        self.assertGreater(experts["room_ms"], 250)

    def test_the_attention_flops_are_the_keys_each_query_attends_to_from_the_header_and_the_reads_positions(self):
        attention = self.parts()["read attention"]
        top_k, per_key = 2048, 2 * 16 * (256 + 256)
        reads = self.section["read"]["spans"]
        chunks = sum(-(-tokens // 1024) for _, tokens in reads)
        expected = 8 * per_key * sum(attended(span, top_k) for span in reads) / chunks
        self.assertAlmostEqual(attention["flops"] / expected, 1.0, places=6)
        self.assertEqual(attention["flops"], attention["flops_max"])
        self.assertTrue(1 < attention["tflops_max"] < 3, attention["tflops_max"])  # the hand's 14.4 ms a layer: 2 TFLOP/s of a card that does 76
        self.assertIsNone(attention["bytes"])

    def test_an_attention_without_the_header_numbers_or_the_reads_has_no_flops(self):
        groups = {**GROUPS, "attention": None}
        found = {each["part"]: each for each in findings.parts(self.profile, MACHINE, INTAKE, groups) if each["view"] == "read"}
        self.assertEqual((found["read attention"]["flops"], found["read attention"]["floor_ms"]), (None, None))
        profile = reading_profile(requests=[request for request in REQUESTS if not request.get("read")])
        self.assertIsNone(profile["nemochonk"]["read"])
        self.assertEqual((self.parts(profile)["read attention"]["flops"], self.parts(profile)["read attention"]["tflops_max"]), (None, None))

    def test_without_a_rate_to_judge_by_nothing_of_the_arithmetic_is_a_floor(self):
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"]["read_card"]["kernels"] = [each for each in profile["nemochonk"]["read_card"]["kernels"] if not each["name"].startswith("Cijk_Alik_Bljk_BBS_BH_")]
        found = self.parts(profile, machine_facts={**MACHINE, "matrix_tflops": None})
        self.assertEqual((found["read experts"]["flops"] is None, found["read attention"]["floor_ms"]), (False, None))
        self.assertEqual(found["read experts"]["by"], "vram")  # the bytes are still a floor
        self.assertIsNone(found["read attention"]["room_ms"])

    def test_a_part_faster_than_its_floor_is_an_error_here_too(self):
        profile = copy.deepcopy(self.profile)
        for each in profile["nemochonk"]["read_card"]["kernels"]:
            if each["name"] == "k_mxfp4_w2_accum_grouped":
                each["ms"] = 1.0
            if each["name"] == "k_mxfp4_w1_act_grouped":
                each["ms"] = 1.0
        experts = self.parts(profile)["read experts"]
        self.assertIsNone(experts["room_ms"])
        self.assertRegex(experts["error"], r"the floor \(\d+\.\d\d ms: .*\) is above the time that was measured \(2\.00 ms\)")

    def test_a_profile_with_no_reading_has_no_read_parts(self):
        self.assertEqual(self.parts(pin_profile()), {})

    def test_every_part_has_its_share_of_the_chunk_as_room(self):
        for each in self.parts().values():
            if each["room_ms"] is not None:
                self.assertAlmostEqual(each["room_share"], each["room_ms"] / self.card["chunk_ms"], places=3)


class ReadFindingsTest(unittest.TestCase):
    """The three findings of the reading."""

    def setUp(self):
        self.profile = reading_profile()
        self.card = self.profile["nemochonk"]["read_card"]

    def ask(self, profile: dict | None = None, **kwargs) -> list:
        return ask(self.profile if profile is None else profile, **kwargs)

    def test_the_experts_and_the_attention_of_a_chunk_are_far_under_the_rate_of_the_trunks_products(self):
        found = [each for each in self.ask() if each["id"] == "read-card-arithmetic"]
        self.assertEqual(sorted(each["part"] for each in found), ["read attention", "read experts"])
        experts = next(each for each in found if each["part"] == "read experts")
        trunk = 1024 * GROUPS["trunk_flops"] / (next(each["ms"] for each in self.card["kernels"] if each["name"] == "Cijk_Alik_Bljk_BBS_BH_MT128x128x16") / 1000) / 1e12
        self.assertTrue(0.1 < experts["value"] < 0.25, experts["value"])
        self.assertAlmostEqual(experts["value"], 3.607e12 / (335.76e-3) / 1e12 / trunk, delta=0.01)
        self.assertEqual((experts["min"], experts["direction"]), (0.25, "under"))
        self.assertIn("k_mxfp4_w1_act_grouped and k_mxfp4_w2_accum_grouped", experts["says"])
        self.assertRegex(experts["says"], r"at most \d+\.\d TFLOP/s, \d+ % of the \d+\.\d TFLOP/s that the trunk's own products reach in this chunk")
        self.assertNotIn("read trunk matrices", [each["part"] for each in found])

    def test_the_card_that_the_machine_measured_is_the_reference_when_the_chunk_has_nothing_higher(self):
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"]["read_card"]["kernels"] = [each for each in profile["nemochonk"]["read_card"]["kernels"] if not each["name"].startswith("Cijk_Alik_Bljk_BBS_BH_")]
        found = [each for each in self.ask(profile) if each["id"] == "read-card-arithmetic"]
        experts = next(each for each in found if each["part"] == "read experts")
        mean = sum(tokens for _, tokens in self.profile["nemochonk"]["read"]["spans"]) / sum(-(-tokens // 1024) for _, tokens in self.profile["nemochonk"]["read"]["spans"])
        self.assertAlmostEqual(experts["value"], 3.607e12 * mean / 1024 / 335.76e-3 / 52.3e12, delta=0.001)
        self.assertRegex(experts["says"], r"of the 52\.3 TFLOP/s that the card's matrix units reach \(`scripts/overgear machine`\)")

    def test_no_rate_at_all_is_no_finding_and_a_note(self):
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"]["read_card"]["kernels"] = [each for each in profile["nemochonk"]["read_card"]["kernels"] if not each["name"].startswith("Cijk_Alik_Bljk_BBS_BH_")]
        notes: list = []
        found = self.ask(profile, machine_facts={**MACHINE, "matrix_tflops": None, "matrix_note": "the machine names no gfx11 card (gfx1201)"}, notes=notes)
        self.assertNotIn("read-card-arithmetic", ids(found))
        self.assertTrue(any("matrix units" in note and "gfx1201" in note for note in notes), notes)

    def test_a_group_that_is_under_a_tenth_of_a_chunk_is_no_finding_whatever_its_rate(self):
        profile = copy.deepcopy(self.profile)
        for each in profile["nemochonk"]["read_card"]["kernels"]:
            if each["name"] == "k_mqa_attn_mqa16":
                each["ms"] = 0.09 * self.card["chunk_ms"]
        self.assertNotIn("read attention", [each["part"] for each in self.ask(profile) if each["id"] == "read-card-arithmetic"])
        for each in profile["nemochonk"]["read_card"]["kernels"]:
            if each["name"] == "k_mqa_attn_mqa16":
                each["ms"] = 0.11 * self.card["chunk_ms"]
        self.assertIn("read attention", [each["part"] for each in self.ask(profile) if each["id"] == "read-card-arithmetic"])

    def test_a_group_at_a_quarter_of_the_rate_is_no_finding(self):
        profile = copy.deepcopy(self.profile)
        trunk_ms = next(each["ms"] for each in self.card["kernels"] if each["name"] == "Cijk_Alik_Bljk_BBS_BH_MT128x128x16")
        every = 1024 * 10 * 28 * GROUPS["expert_pair_flops"]
        rate = 1024 * GROUPS["trunk_flops"] / (trunk_ms / 1000)
        for each in profile["nemochonk"]["read_card"]["kernels"]:
            if each["name"] == "k_mxfp4_w1_act_grouped":
                each["ms"] = every / (0.26 * rate) * 1000 / 2
            if each["name"] == "k_mxfp4_w2_accum_grouped":
                each["ms"] = every / (0.26 * rate) * 1000 / 2
        self.assertNotIn("read experts", [each["part"] for each in self.ask(profile) if each["id"] == "read-card-arithmetic"])

    def test_the_cure_is_the_patch_of_the_repository_that_does_it_and_then_a_code_job_with_the_figures(self):
        with tempfile.TemporaryDirectory() as repo:
            os.makedirs(os.path.join(repo, "scripts", "strata-nemochonk-patches"))
            patch = "0005-prompts-on-the-matrix-units.patch"
            with open(os.path.join(repo, "scripts", "strata-nemochonk-patches", patch), "w", encoding="utf-8") as stream:
                stream.write("")
            experts = next(each for each in self.ask(repo=repo) if each["id"] == "read-card-arithmetic" and each["part"] == "read experts")
        self.assertEqual([cure["kind"] for cure in experts["cures"]], ["port", "patch"])
        self.assertEqual(experts["cures"][0]["patch"], os.path.join("scripts", "strata-nemochonk-patches", patch))
        self.assertIn("k_mxfp4_w1_act_grouped and k_mxfp4_w2_accum_grouped", experts["cures"][1]["what"])
        self.assertEqual(experts["cures"][1]["figures"], ["tflops", "ref", "ms", "flops_g", "room"])
        with tempfile.TemporaryDirectory() as repo:  # a repository without the patch (this one has it since 2026-12-21)
            os.makedirs(os.path.join(repo, "scripts", "strata-nemochonk-patches"))
            without = next(each for each in self.ask(repo=repo) if each["id"] == "read-card-arithmetic" and each["part"] == "read experts")
        self.assertEqual([cure["kind"] for cure in without["cures"]], ["patch"], "a repository with no such patch")

    def test_the_card_waiting_for_the_cpus_experts_over_a_fifth_of_a_chunk_is_a_finding(self):
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"]["read_card"]["gaps"]["over_1ms"]["ms"] = 585.0  # the hand's run at a chunk of 4,096 tokens: 1,350 ms of kernels and 585 of waits
        profile["nemochonk"]["read_card"]["kernel_ms"] = 1350.0
        profile["nemochonk"]["read_card"]["chunk_ms"] = 1350.0 + 585.0 + 22.0
        found = one(self.ask(profile), "read-cpu")
        self.assertAlmostEqual(found["value"], 585.0 / (1350.0 + 585.0 + 22.0), places=3)
        self.assertEqual((found["part"], found["min"], found["direction"]), ("read waits", 0.20, "over"))
        self.assertIn("30 % of a chunk of 1024 tokens (585 of 1957 ms) is the card waiting for the CPU's experts", found["says"])
        self.assertEqual([cure["kind"] for cure in found["cures"]], ["arm", "port", "words"])
        self.assertEqual((found["cures"][0]["options"], found["cures"][0]["ladder"]), ({"chunk": 2048}, {"option": "chunk", "values": [2048, 4096]}))  # an option: the matrix plans the memory of the chunk
        self.assertEqual(found["cures"][0]["ladder"], {"option": "chunk", "values": [2048, 4096]})
        self.assertIn("avx512", found["cures"][1]["patch"])  # the pin's CPU kernels are `avx2-fma`: the patch of the repository that widens them is the second cure

    def test_the_cpu_kernels_are_not_ported_when_they_are_the_widest_already(self):
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"]["isa"]["mxfp4"] = "avx512-bf16"
        profile["nemochonk"]["read_card"]["gaps"]["over_1ms"]["ms"] = 585.0
        profile["nemochonk"]["read_card"]["chunk_ms"] = 1350.0 + 585.0
        self.assertEqual([cure["kind"] for cure in one(self.ask(profile), "read-cpu")["cures"]], ["arm", "words"])

    def test_a_wait_under_a_fifth_of_a_chunk_is_not_a_finding(self):
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"]["read_card"]["gaps"]["over_1ms"]["ms"] = 0.19 * self.card["chunk_ms"]
        self.assertNotIn("read-cpu", ids(self.ask(profile)))
        profile["nemochonk"]["read_card"]["gaps"]["over_1ms"]["ms"] = 0.21 * self.card["chunk_ms"]
        self.assertIn("read-cpu", ids(self.ask(profile)))

    def test_the_fixed_costs_of_a_chunk_over_a_tenth_of_it_are_a_finding_with_the_chunk_as_the_cure(self):
        self.assertNotIn("read-chunk", ids(self.ask()))  # the fixture's launches, waits and dequantization are 5 % of a chunk
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"]["read_card"]["gaps"]["under_10us"]["ms"] = 80.0  # the hand's patched engine at 1,024: 405 ms of kernels and 77 of gaps
        profile["nemochonk"]["read_card"]["chunk_ms"] = self.card["chunk_ms"] + 80.0 - self.card["gaps"]["under_10us"]["ms"]
        found = one(self.ask(profile), "read-chunk")
        dequant = next(each["ms"] for each in self.card["kernels"] if each["name"] == "k_dequant_q8_0")
        fixed = dequant + 80.0 + self.card["gaps"]["10_to_50us"]["ms"] + self.card["gaps"]["50us_to_1ms"]["ms"] + self.card["gaps"]["over_1ms"]["ms"]
        self.assertAlmostEqual(found["value"], fixed / profile["nemochonk"]["read_card"]["chunk_ms"], places=3)
        self.assertEqual((found["part"], found["min"], found["direction"]), ("read launches", 0.10, "over"))
        self.assertEqual([cure["kind"] for cure in found["cures"]], ["arm"])
        self.assertEqual((found["cures"][0]["options"], found["cures"][0]["ladder"]), ({"chunk": 2048}, {"option": "chunk", "values": [2048, 4096]}))  # an option: the matrix plans the memory of the chunk

    def test_the_chunk_of_the_engine_with_the_matrix_units_has_the_fixed_costs_that_the_hand_went_on_to_by_a_larger_chunk(self):
        # what `nemoprofile.read_profile` made of lab/work/kprof/k1024.bin (the engine with patch 0005 at a chunk of 1,024, read on 2026-12-20, with no card): 49.5 chunks of 475 ms, 392 of them
        # kernels (the hand's 405), the dequantization 17.6 ms and 83 ms of gaps (the hand's 77): 18 of launches, 1 and 5 of gaps and 59 of waits for the CPU's experts
        profile = copy.deepcopy(self.profile)
        card = profile["nemochonk"]["read_card"]
        card["chunk_ms"] = 475.0
        card["gaps"] = {"under_10us": {"ms": 18.0, "count": 5021.8}, "10_to_50us": {"ms": 1.0, "count": 34.9}, "50us_to_1ms": {"ms": 5.0, "count": 15.1}, "over_1ms": {"ms": 59.0, "count": 8.1}}
        for each in card["kernels"]:
            if each["name"] == "k_dequant_q8_0":
                each["ms"] = 17.6
        found = self.ask(profile)
        self.assertIn("read-chunk", ids(found))
        chunk = one(found, "read-chunk")
        self.assertAlmostEqual(chunk["value"], (17.6 + 83.0) / 475.0, places=3)
        self.assertNotIn("read-cpu", ids(found))  # the waits are 12 % of the chunk
        self.assertEqual(chunk["cures"][0]["options"], {"chunk": 2048})

    def test_the_chunk_cure_of_the_two_findings_is_one_and_an_engine_that_has_a_chunk_of_the_ladder_goes_on_from_it(self):
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"]["read_card"]["gaps"]["over_1ms"]["ms"] = 585.0
        profile["nemochonk"]["read_card"]["chunk_ms"] = 1957.0
        profile["nemochonk"]["read_card"]["gaps"]["under_10us"]["ms"] = 300.0
        found = self.ask(profile)
        self.assertEqual([each["cures"][0]["options"] for each in found if each["id"] in ("read-cpu", "read-chunk")], [{"chunk": 2048}] * 2)
        profile["nemochonk"]["chunk"] = 2048
        again = [each for each in self.ask(profile) if each["id"] in ("read-cpu", "read-chunk")]
        self.assertEqual([each["cures"][0]["options"] for each in again], [{"chunk": 4096}] * 2)
        profile["nemochonk"]["chunk"] = 4096
        self.assertTrue(all(cure["kind"] != "arm" for each in self.ask(profile) if each["id"] in ("read-cpu", "read-chunk") for cure in each["cures"]))

    def r1_profile(self) -> dict:
        """The fixture's profile with the reading of improve-r1-profile (2026-12-21: the engine with patch 0005 at a chunk of 2,048): nc-read-card-r1.json is its `read_card`, made again in
        memory from the campaign's recorder file by `read_profile` (the same keys and figures as the PROFILE.json of that day, and `rest`, which it did not have yet)."""
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"]["read_card"] = fixture_json("nc-read-card-r1.json")
        profile["nemochonk"]["chunk"] = 2048
        return profile

    def test_the_kernels_that_no_group_names_on_the_reading_of_2026_12_21_are_a_finding(self):
        # the review of 37307203: the goal of its code job gave 211 ms (the finding) and 227.316 ms (the part) for the same kernels
        profile = self.r1_profile()
        found = one(self.ask(profile), "read-other-kernels")
        # 210.692 ms of the 30 rows in no group, the two copies of the host (6.719 and 5.556 ms) left out, and the 4.349 ms of the 30 kernels past them
        self.assertEqual(found["value"], round(215.041 / 786.202, 3))
        self.assertIn("27 % of a chunk of 2048 tokens (215 ms)", found["says"])
        self.assertIn(": k_gdp_wy_factor 28.3 ms, Cijk_Alik_Bljk_SB_MT32x16x8 23.7 ms, k_gdp_conv1d_silu_qkv 21.2 ms, Cijk_Ailk_Bljk_SB_MT32x16x8 19.4 ms, k_dsa_radix_topk 17.6 ms, "
                      "Cijk_Alik_Bljk_BSS_BH_MT64x32x8 17.2 ms.", found["says"])
        self.assertIn(" 72 ms of them are the library's products of 32-bit floats", found["says"])  # 23.660 + 19.394 + 16.533 + 12.207: BSS_BH has inputs of bf16
        self.assertEqual([cure["kind"] for cure in found["cures"]], ["patch"])
        self.assertIn("(215 ms, 27 % of a chunk of 2048 tokens)", found["cures"][0]["what"])
        parts = {each["part"]: each for each in findings.parts(profile, MACHINE, INTAKE, GROUPS) if each["view"] == "read"}
        self.assertEqual(parts["read other kernels"]["ms"], 215.041)  # the part is the finding's figure
        self.assertEqual(parts["read host copies"]["ms"], 12.275)

    def test_the_experts_of_a_short_chunk_get_fewer_tokens_than_their_kernel_takes_at_once(self):
        """The clue unexplained-room-e761b3: the experts of round 3 of 2026-12-21, 76.4 ms of a chunk of 1,024 tokens, 10.7 % of it over their floor and no finding that named them."""
        profile = copy.deepcopy(self.profile)
        profile["nemochonk"].update(read_card=fixture_json("nc-read-card-r3.json"), chunk=1024)
        found = one(self.ask(profile), "read-rows")
        self.assertEqual((found["part"], found["value"], found["min"], found["direction"]), ("read experts", 20.0, 64, "under"))  # 1,024 tokens x 10 experts of 512
        self.assertIn("A routed expert gets 20 of the tokens of a chunk of 1024 on average, and k_mxfp4_wmma_grouped reads and decodes its weights once for up to 64 of them: the experts take 76.4 ms of the chunk, 15 % of it.",
                      found["says"])
        self.assertEqual([(cure["options"], cure["ladder"]) for cure in found["cures"]], [({"chunk": 2048}, {"option": "chunk", "values": [2048, 4096]})])
        profile["nemochonk"]["chunk"] = 4096
        self.assertNotIn("read-rows", ids(self.ask(profile)))  # 80 of them: a group is full
        profile["nemochonk"]["chunk"] = 1024
        profile["nemochonk"]["read_card"]["chunk_ms"] = 76.425 / 0.09
        self.assertNotIn("read-rows", ids(self.ask(profile)))  # a tenth of a chunk is the least
        self.assertNotIn("read-rows", ids(self.ask()))  # the engine of before patch 0005 has other kernels

    def test_the_kernels_that_no_group_names_are_a_finding_from_a_fifth_of_a_chunk(self):
        self.assertNotIn("read-other-kernels", ids(self.ask()))  # the fixture's own reading: 18 % of a chunk
        profile = self.r1_profile()
        profile["nemochonk"]["read_card"]["chunk_ms"] = 215.041 / 0.199
        self.assertNotIn("read-other-kernels", ids(self.ask(profile)))
        profile["nemochonk"]["read_card"]["chunk_ms"] = 215.041 / 0.201
        found = one(self.ask(profile), "read-other-kernels")
        self.assertEqual((found["value"], found["min"], found["direction"], found["part"]), (0.201, 0.2, "over", "read other kernels"))

    def test_only_the_copies_between_the_host_and_the_card_are_left_out(self):
        # the review of 37307203: every record in brackets was left out, the card's own copies and fills too (kprof.cpp names every record that is not a kernel so)
        def read_parts(profile: dict) -> dict:
            return {each["part"]: each["ms"] for each in findings.parts(profile, MACHINE, INTAKE, GROUPS) if each["view"] == "read"}

        before = read_parts(self.profile)
        profile = copy.deepcopy(self.profile)
        card = profile["nemochonk"]["read_card"]
        next(each for each in card["kernels"] if each["name"] == "[CopyHostToDevice]")["ms"] += 100.0
        card["kernels"] += [{"name": "[FillBuffer]", "ms": 5.0, "launches": 44.0}, {"name": "[CopyDeviceToDevice]", "ms": 3.0, "launches": 58.0}]  # names that the fixture's 30 rows lack
        card["rest"]["ms"] += 20.0
        card["rest"]["host_ms"] += 6.0
        after = read_parts(profile)
        self.assertAlmostEqual(after["read other kernels"], before["read other kernels"] + 5.0 + 3.0 + 14.0, places=3)
        self.assertAlmostEqual(after["read host copies"], before["read host copies"] + 100.0 + 6.0, places=3)
        card["chunk_ms"] = 400.0
        found = one(self.ask(profile), "read-other-kernels")
        self.assertAlmostEqual(found["value"], after["read other kernels"] / 400.0, places=3)

    def test_a_profile_without_the_reading_has_none_of_the_three(self):
        self.assertFalse({"read-card-arithmetic", "read-cpu", "read-chunk"} & set(ids(ask(pin_profile()))))

    def test_a_profile_of_before_the_reading_was_profiled_is_refused_with_the_way_to_make_it_again(self):
        profile = copy.deepcopy(self.profile)
        del profile["nemochonk"]["read_card"]
        with self.assertRaisesRegex(findings.FindingsError, r"no `read_card`.*profile-report"):
            self.ask(profile)
        profile = copy.deepcopy(self.profile)
        del profile["nemochonk"]["read_card"]["rest"]  # made before it summed the kernels past the 30 it lists: the loop of improve reuses such a profile, so it is read, with a note
        notes: list = []
        self.ask(profile, notes=notes)
        self.assertTrue(any("has no `rest`" in note for note in notes), notes)


class FindingsOfTodaysDataTest(unittest.TestCase):
    """What the hand did on 2026-12-19 and overgear must find by itself."""

    def test_the_first_words_of_the_timers_hold_the_cpu_the_whole_lm_head_and_the_whole_context(self):
        found = ask(times_profile())
        self.assertEqual(ids(found), ["cpu-experts", "draft-head", "idle-vram"])
        experts = one(found, "cpu-experts")
        self.assertAlmostEqual(experts["value"], 9.938 / 25.076, places=3)
        self.assertEqual((experts["part"], experts["min"], experts["direction"]), ("trunk", 0.10, "over"))
        self.assertEqual(experts["says"], "40 % of a decode step (9.9 ms of 25.1 ms) is the card waiting for the CPU's experts.")  # the first words of the timers did not count them
        head = one(found, "draft-head")
        self.assertAlmostEqual(head["value"], 855638016 / (88713984 + 10 * 3342336 + 855638016), places=3)
        self.assertIn("816 MiB of the LM head (262144 of 262144 rows) of 932 MiB: 88 % of its bytes", head["says"])
        idle = one(found, "idle-vram")
        self.assertEqual(idle["part"], "memory")
        self.assertAlmostEqual(idle["value"], 1 - 32939 / 1048576, places=3)
        self.assertIn("reserves 4.91 GiB for 1048576 tokens of context and the longest prompt of the workloads (32939 tokens) fills 3 % of it: 97 % of it is idle", idle["says"])

    def test_the_pinned_build_runs_the_cpu_experts_on_the_narrower_kernels_and_reads_a_prompt_slowly(self):
        found = ask(pin_profile())
        self.assertEqual(ids(found), ["cpu-isa", "draft-head", "idle-vram"])  # the pin has the whole context reserved and the whole LM head read too
        isa = one(found, "cpu-isa")
        self.assertEqual((isa["part"], isa["min"], isa["direction"]), ("trunk", 0.20, "over"))
        outside = (512 - 144) * 28 * GROUPS["expert_bytes"]
        chunk_ms = nemoprofile.read_summary(REQUESTS, 1024)["chunk_ms"]
        self.assertAlmostEqual(isa["value"], outside / 74.4e9 * 1000 / chunk_ms, places=3)
        self.assertIn("run on avx2-fma, and this CPU also has avx512-bf16", isa["says"])
        self.assertIn("a prompt chunk (1806 ms at 567 tok/s)", isa["says"])

    def test_a_decode_step_that_the_cpu_holds_up_a_tenth_of_is_enough_for_the_narrower_kernels(self):
        profile = times_profile()
        profile["nemochonk"]["isa"]["mxfp4"] = "avx2-fma"
        isa = one(ask(profile), "cpu-isa")
        self.assertAlmostEqual(isa["value"], 9.938 / 25.076, places=3)
        self.assertEqual(isa["min"], 0.10)
        self.assertIn("The CPU holds up 40 % of a decode step", isa["says"])
        profile["nemochonk"]["step"]["parts"]["cpu_wait"] = 0.09 * profile["nemochonk"]["step"]["ms"]
        self.assertEqual(one(ask(profile), "cpu-isa")["min"], 0.20)  # a prompt chunk's share is then what is read
        profile["nemochonk"]["read"] = None
        self.assertNotIn("cpu-isa", ids(ask(profile)))  # 9 % of a step and no reading to judge: not enough

    def test_a_prompt_chunk_the_cpu_holds_up_under_a_fifth_of_is_not_enough(self):
        profile = pin_profile()
        profile["nemochonk"]["read"]["chunk_ms"] = 463.0 / 0.19  # the RAM's floor of the chunk is 463 ms
        self.assertNotIn("cpu-isa", ids(ask(profile)))
        profile["nemochonk"]["read"]["chunk_ms"] = 463.0 / 0.21
        self.assertIn("cpu-isa", ids(ask(profile)))

    def test_the_context_has_to_be_three_quarters_idle(self):
        profile = times_profile()
        tokens = profile["nemochonk"]["vram"]["context_tokens"]
        for fill, expected in ((0.20, True), (0.30, False)):
            profile["nemochonk"]["prompts"] = {"ccn": {"max": int(fill * tokens), "requests": 3}}
            self.assertEqual("idle-vram" in ids(ask(profile)), expected, fill)
        profile["nemochonk"]["prompts"] = {"ccn": {"max": 100, "requests": 3}}
        profile["nemochonk"]["vram"]["context"] = 0.9
        self.assertNotIn("idle-vram", ids(ask(profile)))  # a gibibyte is the least that is worth lending

    def test_kernels_that_read_four_fifths_of_the_cards_bandwidth_are_not_a_finding(self):
        profile = el_profile()
        step = profile["nemochonk"]["step"]
        seconds = (step["experts_card"] + step["drafts"] * 10) * GROUPS["expert_bytes"] / (0.80 * 771.3e9)
        shares = {"k_mxfp4_w1_act_grouped": 0.36, "k_mxfp4_w2_accum_grouped": 0.54, "k_mxfp4_w1_act_batched": 0.04, "k_mxfp4_w2_accum_batched": 0.06}
        for each in profile["nemochonk"]["kernels"]:
            each["ms"] = seconds * 1000 * shares[each["name"]] if each["name"] in shares else each["ms"]
        self.assertNotIn("card-kernels", ids(ask(profile)))
        for each in profile["nemochonk"]["kernels"]:
            each["ms"] *= 1.1 if "mxfp4" in each["name"] else 1
        self.assertIn("card-kernels", ids(ask(profile)))  # at 73 %

    def test_a_draft_whose_head_is_a_small_part_of_its_bytes_is_not_a_finding_whatever_the_list(self):
        small = {**GROUPS, "head_row_bytes": 100}
        self.assertNotIn("draft-head", ids(findings.ask(times_profile(), MACHINE, INTAKE, small)))

    def test_the_cpu_experts_that_hold_the_card_up_under_a_tenth_of_a_step_are_not_a_finding(self):
        profile = times_profile()
        profile["nemochonk"]["step"]["parts"]["cpu_wait"] = 0.09 * profile["nemochonk"]["step"]["ms"]
        self.assertNotIn("cpu-experts", ids(ask(profile)))
        profile["nemochonk"]["step"]["parts"]["cpu_wait"] = 0.11 * profile["nemochonk"]["step"]["ms"]
        self.assertIn("cpu-experts", ids(ask(profile)))

    def test_the_start_with_none_of_the_options_is_asked_for_the_rule_of_the_experts_and_the_one_with_them_is_not(self):
        """The rule that decides which experts the card holds is a cure of this finding alone. On the start of round 2 of 2026-12-21, whose card waited 13.5 % of a step, it gave +5.5, +13.5 and +10.6 %, and its series was
        faster; with it and the elastic context in the start (round 3) the card waits 7.5 %."""
        profile = round_profile("improve-r2-profile")
        flags = profile["nemochonk"]["start"]["flags"]
        for flag in ("--elastic", "--kv-init", "--expert-heat"):
            del flags[flag]
        found = one(ask(profile), "cpu-experts")
        self.assertEqual((found["value"], [cure["kind"] for cure in found["cures"]]), (0.135, ["arm", "simulate", "words"]))
        self.assertNotIn("cpu-experts", ids(ask(round_profile("improve-r3-profile"))))

    def test_the_build_with_the_wider_kernels_has_no_cpu_isa_finding(self):
        self.assertNotIn("cpu-isa", ids(ask(times_profile())))
        self.assertNotIn("cpu-isa", ids(ask(el_profile())))

    def test_the_cpu_isa_cure_is_the_patch_of_the_repository_and_then_the_code_job(self):
        cures = one(ask(pin_profile(), repo=REPO), "cpu-isa")["cures"]
        self.assertEqual([cure["kind"] for cure in cures], ["port", "patch"])
        self.assertEqual(cures[0]["patch"], os.path.join("scripts", "strata-nemochonk-patches", "0002-avx512-bf16-cpu-experts.patch"))
        self.assertIn("avx512-bf16", cures[1]["what"])
        with tempfile.TemporaryDirectory() as empty:  # a repository that has no such patch: the code job is what is left
            self.assertEqual([cure["kind"] for cure in one(ask(pin_profile(), repo=empty), "cpu-isa")["cures"]], ["patch"])

    def test_the_run_with_the_recorder_has_no_cpu_wait_the_card_does_not_hide_and_no_draft_head_but_the_kernels_and_the_launches(self):
        found = ask(el_profile())
        self.assertEqual(ids(found), ["card-kernels", "card-other-kernels", "card-launches"])
        kernels = one(found, "card-kernels")
        self.assertEqual(kernels["part"], "card experts")
        self.assertIn("read 481 GB/s (2078 MB in 4.32 ms a step), 62 % of the 771 GB/s", kernels["says"])  # the hand's 474 GB/s against 771
        self.assertIn("(k_mxfp4_w1_act_grouped, k_mxfp4_w2_accum_grouped, k_mxfp4_w1_act_batched and k_mxfp4_w2_accum_batched)", kernels["says"])
        self.assertIn("of the 771 GB/s that the card's memory gives", kernels["says"])
        self.assertLess(kernels["value"], 0.75)
        self.assertEqual((kernels["min"], kernels["direction"]), (0.75, "under"))
        launches = one(found, "card-launches")
        self.assertAlmostEqual(launches["value"], 3.967 / 22.027, places=3)
        self.assertIn("1005 launches a step leave a gap of under 10 us after each kernel: 4.0 ms, 18 % of a step", launches["says"])

    def test_the_experts_of_each_side_are_in_the_words_when_the_timers_counted_them(self):
        profile = el_profile()
        profile["nemochonk"]["gaps"] = None  # no recorder: the host's own wait is what is judged
        found = one(ask(profile), "cpu-experts")
        self.assertAlmostEqual(found["value"], 5.862 / 21.851, places=3)
        self.assertEqual(found["says"], "27 % of a decode step (5.9 ms of 21.9 ms) is the card waiting for the CPU's experts (110 experts a step ran on the CPU, 597 on the card).")

    def test_what_could_not_be_judged_is_said_in_the_notes(self):
        notes: list = []
        ask(times_profile(), notes=notes)
        self.assertEqual(notes, [])  # asking judges no part: `parts` says that the trunk has no floor
        profile = times_profile()
        ctx = findings.reader(profile, MACHINE, INTAKE, GROUPS, findings.load_table("strata-nemochonk"), None)
        ctx.parts()
        self.assertEqual(ctx.notes, ["the step timers of this profile do not count the experts that ran on each side (the first words of `--step-times`): the trunk has no floor"])
        profile["nemochonk"]["step"] = None
        none = findings.reader(profile, MACHINE, INTAKE, GROUPS, findings.load_table("strata-nemochonk"), None)
        self.assertRegex(none.notes[0], "the profile has no decode step that can be trusted")

    def test_the_timers_cpu_wait_is_not_a_finding_when_the_card_hides_it(self):
        profile = el_profile()
        self.assertGreater(profile["nemochonk"]["step"]["parts"]["cpu_wait"] / profile["nemochonk"]["step"]["ms"], 0.15)  # the host waits for the CPU...
        self.assertNotIn("cpu-experts", ids(ask(profile)))  # ... while the card runs its own experts: it waited 1.8 ms of 22.0 (the card is the limit now)
        profile["nemochonk"]["gaps"]["over_50us"]["ms"] = 4.0
        self.assertIn("cpu-experts", ids(ask(profile)))

    def test_the_card_kernels_cure_is_a_patch_with_the_kernels_name_and_the_figures(self):
        (cure,) = one(ask(el_profile()), "card-kernels")["cures"]
        self.assertEqual(cure["kind"], "patch")
        self.assertIn("make k_mxfp4_w1_act_grouped, k_mxfp4_w2_accum_grouped, k_mxfp4_w1_act_batched and k_mxfp4_w2_accum_batched read at least 75 % of the card's memory bandwidth", cure["what"])
        self.assertEqual(cure["figures"], ["gbps", "vram", "ms", "bytes_mb", "room"])

    def test_the_launches_cures_in_order(self):
        cures = one(ask(el_profile(), repo=REPO), "card-launches")["cures"]
        self.assertEqual([cure["kind"] for cure in cures], ["arm", "port", "patch"])
        self.assertEqual(cures[0]["extra_args"], ["--cuda-graph", "1"])
        self.assertEqual(cures[1]["patch"], os.path.join("scripts", "strata-patches", "0003-inkling-hip-fewer-launches-pipelined-splitkv.patch"))
        self.assertIn("1005 launches a step, the largest k_kquant_gemv 224 a step", cures[2]["what"])

    def test_the_cures_of_the_cpu_and_of_the_context(self):
        found = ask(times_profile())
        self.assertEqual([(cure["kind"], cure.get("extra_args") or cure.get("says")) for cure in one(found, "cpu-experts")["cures"]],
                         [("arm", ["--elastic", "1", "--kv-init", "65536"]), ("simulate", None), ("words", "fewer bytes: more VRAM or faster RAM")])
        self.assertEqual([(cure["kind"], cure.get("extra_args")) for cure in one(found, "idle-vram")["cures"]], [("arm", ["--elastic", "1", "--kv-init", "65536"])])  # the longest prompt is 32939 tokens
        small = ask(profile_of("nc-times.engine.log", None, [request for request in REQUESTS if request["workload"] == "u2"]))
        self.assertEqual(one(small, "idle-vram")["cures"][0]["extra_args"], ["--elastic", "1", "--kv-init", "32768"])

    def test_the_draft_head_cures_are_the_vocabulary_and_the_option_that_names_it(self):
        cures = one(ask(times_profile()), "draft-head")["cures"]
        self.assertEqual([cure["kind"] for cure in cures], ["make", "arm"])
        self.assertEqual(cures[0]["file"], "{draft_vocab}")  # the file that the make writes: improve says where
        self.assertEqual(cures[1]["extra_args"], ["--draft-vocab", "{draft_vocab}"])

    def test_a_cure_that_the_engine_already_runs_is_not_offered_again(self):
        profile = times_profile()
        profile["nemochonk"]["start"]["flags"].update({"--elastic": "1", "--kv-init": "65536", "--draft-vocab": "/lab/tekken.txt"})
        found = ask(profile)
        self.assertEqual([cure["kind"] for cure in one(found, "cpu-experts")["cures"]], ["simulate", "words"])
        self.assertEqual(one(found, "idle-vram")["cures"], [])
        self.assertEqual(one(found, "draft-head")["cures"], [])

    def test_a_draft_vocabulary_that_leaves_most_of_the_head_is_still_a_finding_and_a_small_one_is_not(self):
        profile = times_profile()
        profile["nemochonk"]["start"]["draft_rows"] = {"rows": 200000, "vocab": 262144, "mib": 622.0}
        self.assertIn("draft-head", ids(ask(profile)))
        profile["nemochonk"]["start"]["draft_rows"] = {"rows": 32768, "vocab": 262144, "mib": 102.0}
        self.assertNotIn("draft-head", ids(ask(profile)))  # 47 % of a draft's bytes: the cure is made, the list is the choice

    def test_a_workload_that_gives_few_tokens_a_step_is_a_finding_on_that_workload(self):
        profile = el_profile()
        prose = copy.deepcopy(profile["nemochonk"]["step"])
        prose["tokens"], prose["drafts"] = 1.31, 2.4
        profile["nemochonk"]["workloads"]["u2"] = prose
        found = ask(profile)
        few = one(found, "few-accepted")
        self.assertEqual((few["workload"], few["value"], few["min"], few["direction"], few["part"]), ("u2", 1.31, 1.6, "under", "drafts"))
        self.assertIn("1.31 tokens a step on u2: 2.4 drafts a step, 13 % of them taken", few["says"])
        self.assertEqual([cure.get("extra_args") or cure["says"] for cure in few["cures"]], [["--lookup", "3"], ["--mtp-depth", "5", "--mtp-min-p", "0.3"], "another drafter"])

    def test_few_tokens_a_step_do_not_mean_that_the_drafts_are_refused(self):
        """`u2` of the profile improve-r4-profile (`--mtp-min-p 0.7`): 1.19 tokens a step, because the engine writes 0.34 drafts a step; 55 % of those it writes are taken. The finding said
        `most are not taken` whatever the share was."""
        profile = el_profile()
        prose = copy.deepcopy(profile["nemochonk"]["step"])
        prose["tokens"], prose["drafts"], prose["parts"]["draft"] = 1.19, 0.344, 0.814
        profile["nemochonk"]["workloads"]["u2"] = prose
        self.assertEqual(one(ask(profile), "few-accepted")["says"],
                         "The drafts give 1.19 tokens a step on u2: 0.3 drafts a step, 55 % of them taken, and writing them costs 0.8 ms of each step.")
        prose["tokens"], prose["drafts"] = 1.0, 0.0  # a cutoff that lets no draft through
        self.assertIn("0.0 drafts a step, 0 % of them taken", one(ask(profile), "few-accepted")["says"])

    def test_every_part_has_its_own_finding_and_a_run_with_nothing_slow_has_none(self):
        profile = el_profile()
        profile["nemochonk"]["gaps"]["under_10us"]["ms"] = 0.5
        profile["nemochonk"]["kernels"] = [each for each in profile["nemochonk"]["kernels"] if each["name"] == "k_kquant_gemv"]
        profile["nemochonk"]["card"]["kernel_ms"] = 7.471
        self.assertEqual(ask(profile), [])


class TwoStepsTest(unittest.TestCase):
    """The engine's timers and the recorder's records have a step each: a share is of the step that its milliseconds are of, and the bytes that the timers counted are put over the time of the records only when both count
    the same step. Until 2026-12-22 the rules divided the records' milliseconds by the timers' step, and a step of the records was 1.39 to 1.75 passes."""

    CARD = {**MACHINE, "vram_read_gbps": 811.0}  # what `overgear machine` measured on the card of that day

    @staticmethod
    def stretched(profile: dict, factor: float) -> dict:
        """The profile with every figure `a step` of the records `factor` times larger: what a profile written before the passes were counted holds."""
        section = copy.deepcopy(profile["nemochonk"])
        for each in section["kernels"]:
            each.update(ms=each["ms"] * factor, launches=each["launches"] * factor)
        for each in section["gaps"].values():
            each.update(ms=each["ms"] * factor, count=each["count"] * factor)
        for key in ("kernel_ms", "launches", "step_ms"):
            section["card"][key] *= factor
        return {**profile, "nemochonk": section}

    def test_the_price_of_the_launches_is_a_share_of_the_records_own_step(self):
        """Round 3 of 2026-12-21: 12.6 % of a step was said to be 18 %, and the loop explored `--cuda-graph 1` and made a code job with that goal."""
        profile = round_profile("improve-r3-profile")
        gaps, card = profile["nemochonk"]["gaps"], profile["nemochonk"]["card"]
        self.assertAlmostEqual(gaps["under_10us"]["ms"] / card["step_ms"], 0.1255, places=4)
        self.assertNotIn("card-launches", ids(ask(profile, machine_facts=self.CARD)))
        self.assertNotIn("card-launches", ids(ask(self.stretched(profile, 1.392), machine_facts=self.CARD)))  # as it was written that day: 3.426 ms, beside the timers' 19.2
        gaps["under_10us"]["ms"] = 0.16 * card["step_ms"]
        found = one(ask(profile, machine_facts=self.CARD), "card-launches")
        self.assertEqual(found["value"], 0.16)
        self.assertIn("574 launches a step leave a gap of under 10 us after each kernel: 3.1 ms, 16 % of a step", found["says"])

    def test_the_wait_for_the_cpus_experts_is_a_share_of_the_records_own_step(self):
        """Round 2 of 2026-12-21: 13.5 % of a step was said to be 19 %."""
        profile = round_profile("improve-r2-profile")
        gaps, card = profile["nemochonk"]["gaps"], profile["nemochonk"]["card"]
        self.assertAlmostEqual(gaps["over_50us"]["ms"] / card["step_ms"], 0.1346, places=4)
        gaps["over_50us"]["ms"] = 0.2 * card["step_ms"]
        for found in (one(ask(profile), "cpu-experts"), one(ask(self.stretched(profile, 1.75)), "cpu-experts")):
            self.assertEqual(found["value"], 0.2)
        self.assertEqual(one(ask(profile), "cpu-experts")["says"], "20 % of a decode step (3.7 ms of 18.5 ms) is the card waiting for the CPU's experts.")  # the experts that the timers counted are of another step

    def test_the_experts_kernels_are_those_of_every_pass_and_their_bytes_have_the_drafts(self):
        profile = round_profile("improve-r3-profile")
        section = profile["nemochonk"]
        names = ("k_mxfp4_w1_act_grouped", "k_mxfp4_w2_accum_grouped", "k_mxfp4_w1_act_batched", "k_mxfp4_w2_accum_batched")
        ms = sum(each["ms"] for each in section["kernels"] if each["name"] in names)
        read = (section["step"]["experts_card"] + section["step"]["drafts"] * 10) * GROUPS["expert_bytes"]
        found = one(ask(profile, machine_facts=self.CARD), "card-kernels")
        self.assertAlmostEqual(found["value"], read / (ms / 1000) / 811e9, places=3)
        self.assertIn("read 602 GB/s (1857 MB in 3.09 ms a step), 74 % of the 811 GB/s that the card's memory gives: 0.8 ms a step are over their floor", found["says"])  # 505 GB/s and 62 % in that day's file

    def test_bytes_and_time_of_two_steps_are_not_put_together_and_a_note_says_so(self):
        for profile, ours, timers in ((round_profile("improve-r2-profile"), 18.5, 24.0), (self.stretched(round_profile("improve-r3-profile"), 1.392), 27.3, 19.5)):
            notes: list = []
            self.assertNotIn("card-kernels", ids(ask(profile, machine_facts=self.CARD, notes=notes)))
            self.assertTrue(any("a step of the card's records takes %.1f ms and one of the engine's timers %.1f: they are not the same step" % (ours, timers) in note for note in notes), notes)
            found = {each["part"]: each for each in findings.parts(profile, self.CARD, INTAKE, GROUPS)}
            self.assertEqual([found[name]["floor_ms"] for name in ("card experts", "card dense products")], [None, None])
            self.assertIsNotNone(found["trunk"]["floor_ms"])  # what the timers alone say stands
        notes = []
        ask(round_profile("improve-r3-profile"), machine_facts=self.CARD, notes=notes)
        self.assertEqual(notes, [])

    def parts(self, sid: str) -> dict:
        return {each["part"]: each for each in findings.parts(round_profile(sid), {**self.CARD, "ram_read_gbps": {"12": 72.7}, "launch_gap_us": 2.21}, INTAKE, GROUPS)}  # the machine's file of that day

    def test_the_head_of_round_3_has_the_room_that_is_left_after_the_blocks_that_end_with_it(self):
        """The clue unexplained-room-001947: 1.913 ms for a floor of 1.055, 4.5 % of a step. The engine waits for its last two blocks with the head."""
        head = self.parts("improve-r3-profile")["head"]
        self.assertEqual((head["ms"], head["floor_ms"], head["error"]), (1.913, 1.415, None))
        self.assertLess(head["room_share"], clues.ROOM_SHARE)

    def test_the_trunk_of_round_3_is_told_by_the_cards_parts_and_a_quarter_of_the_step_is_in_kernels_that_no_group_names(self):
        """The clue unexplained-room-c8d841: 15.323 ms for a floor of 6.8, 44 % of a step, that no finding named."""
        found = self.parts("improve-r3-profile")
        self.assertEqual((found["trunk"]["ms"], found["trunk"]["floor_ms"], found["trunk"]["by"]), (15.323, 8.007, "ram"))
        card = [found[name] for name in found["trunk"]["cut_by"]]
        self.assertAlmostEqual(sum(each["ms"] for each in card), 19.608, places=2)  # the records' own step, each millisecond once
        other = one(ask(round_profile("improve-r3-profile"), machine_facts=self.CARD), "card-other-kernels")
        self.assertEqual((other["part"], other["value"], other["min"], other["direction"]), ("card other kernels", 0.254, 0.1, "over"))
        self.assertIn("25 % of a decode step (4.99 ms of 19.6 ms) is in kernels of the card that no group of this table names", other["says"])
        self.assertIn(": k_router_step 1.47 ms (31 launches of 48 us), k_wide_step_v4 1.06 ms (73 launches of 14 us), k_mqa_attn_mqa16 0.59 ms (11 launches of 54 us)", other["says"])
        self.assertEqual([(cure["kind"], cure["figures"]) for cure in other["cures"]], [("patch", ["ms", "share", "kernels"])])
        named = {each["part"] for each in ask(round_profile("improve-r3-profile"), machine_facts=self.CARD)}
        left = [each["part"] for each in card if each["part"] not in named and (each["room_share"] or 0) >= clues.LET_PASS_SHARE]
        self.assertEqual((sorted(named & set(found["trunk"]["cut_by"])), left), (["card experts", "card other kernels"], []))  # what no finding names is under what a rule may let pass

    def test_the_products_of_a_draft_window_are_dense_products_whatever_their_kernel_is_called(self):
        """Patch 0009 of 2026-12-30 gave the products of a window kernels of their own (`k_q8_window`, `k_q8_window_then`): the table knew the names of before, and 60 % of a step was said to be in kernels that no group names."""
        profile = round_profile("improve-r3-profile")
        was = {name: part["ms"] for name, part in self.parts("improve-r3-profile").items() if name.startswith("card ")}
        for each in profile["nemochonk"]["kernels"]:
            each["name"] = {"k_kquant_gemv": "k_q8_window", "k_kquant_gemv_then": "k_q8_window_then"}.get(each["name"], each["name"])
        facts = {**self.CARD, "ram_read_gbps": {"12": 72.7}, "launch_gap_us": 2.21}
        self.assertEqual({each["part"]: each["ms"] for each in findings.parts(profile, facts, INTAKE, GROUPS) if each["part"].startswith("card ")}, was)

    def test_the_other_companions_timers_are_the_measure_when_those_of_the_run_cannot_be_trusted(self):
        profile = round_profile("improve-r3-profile")
        profile["nemochonk"]["card"]["timers_ms"] = None
        self.assertIn("card-kernels", ids(ask(profile, machine_facts=self.CARD)))  # 19.6 ms against 19.2
        self.assertNotIn("card-kernels", ids(ask(self.stretched(profile, 1.392), machine_facts=self.CARD)))


class UnusedSwitchTest(unittest.TestCase):
    """The options of strata-nemochonk's `--help` (the build of 2026-12-19) that `overgear.flags` lists as written by nothing, as it lists them."""

    FLAGS = {"unused": [
        {"flags": ["--lookup"], "argument": "N", "help": "N-gram / suffix lookup min match (0 = off, 3 = recommended)", "words": []},
        {"flags": ["--temp"], "argument": "F", "help": "Sampling temperature (default: 0.0 greedy; recommended: 1.0)", "words": []},
        {"flags": ["--elastic"], "argument": "0|1", "help": "Enable CUDA VMM elastic KV <-> experts VRAM borrowing (default: 0)", "words": ["expert", "kv"]},
        {"flags": ["--cuda-graph"], "argument": "0|1", "help": "Decode / verify (T <= 6): replay each GDP block's segment as one CUDA graph (default 0)", "words": []},
        {"flags": ["--mtp-min-p"], "argument": "P", "help": "Draft while the product of the drafts' own probabilities is at least P (recommended 0.3)", "words": ["draft"]}]}

    def test_a_switch_whose_help_recommends_a_value_is_a_finding_with_the_arm_that_gives_it(self):
        found = [each for each in ask(el_profile(), flags=self.FLAGS) if each["id"] == "unused-switch"]
        self.assertEqual([(each["value"], each["part"]) for each in found], [("3", "drafts"), ("0.3", "drafts")])
        self.assertEqual(found[0]["cures"], [{"kind": "arm", "extra_args": ["--lookup", "3"], "what": "try the value that the engine's help recommends"}])
        self.assertIn('--lookup is a switch of the engine that nothing in firemine passes, and its own help recommends 3: "N-gram / suffix lookup min match (0 = off, 3 = recommended)"', found[0]["says"])

    def test_a_switch_that_changes_what_the_model_says_is_never_tried(self):
        self.assertNotIn("--temp", " ".join(each["says"] for each in ask(el_profile(), flags=self.FLAGS)))

    def test_a_switch_the_engine_already_has_at_that_value_is_not_a_finding(self):
        profile = el_profile()
        profile["nemochonk"]["start"]["flags"]["--lookup"] = "3"
        self.assertEqual([each["value"] for each in ask(profile, flags=self.FLAGS) if each["id"] == "unused-switch"], ["0.3"])

    def test_without_the_list_of_switches_the_finding_is_not_judged(self):
        self.assertNotIn("unused-switch", ids(ask(el_profile())))


class FindingsCampaignBase(PhasesBase):
    """A campaign whose intake names a model file that has the real tensor list of Mistral 5 Nano: the profile is written by the test."""

    def setUp(self):
        super().setUp()
        directory = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, ignore_errors=True))
        found = fixture_json("nc-tensors.json")
        self.model = fixtures.write_gguf(os.path.join(directory, "nano.gguf"), found["metadata"], [(name, tuple(dims), kind) for name, dims, kind in found["tensors"]])
        self.write("intake.json", {**INTAKE, "model": {**INTAKE["model"], "path": self.model}})

    def write(self, name: str, data) -> str:
        path = os.path.join(self.c.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        return path



class FindingsFilesTest(FindingsCampaignBase):
    """`findings.make` and the command, on a campaign that has a profile: the files, the journal, the refusals."""

    def test_the_files_are_written_whole_in_the_findings_directory_and_the_journal_says_what_was_found(self):
        self.write(os.path.join("profile", "PROFILE.json"), times_profile())
        doc = findings.make(self.c, MACHINE)
        self.assertEqual(sorted(doc), ["engine", "findings", "machine", "notes", "parts", "slug"])
        self.assertEqual((doc["slug"], doc["engine"], ids(doc["findings"])), ("t1", "strata-nemochonk", ["cpu-experts", "draft-head", "idle-vram"]))
        with open(os.path.join(self.c.dir, "findings", "FINDINGS.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), json.loads(json.dumps(doc)))
        with open(os.path.join(self.c.dir, "findings", "FINDINGS.md"), encoding="utf-8") as stream:
            text = stream.read()
        for words in ("# Findings for t1 (strata-nemochonk)", "## Parts of a decode step and of a prompt chunk, and their floors", "### 1. cpu-experts (trunk)", "Cures, in order:",
                      "arm: `--elastic 1 --kv-init 65536`", "simulate: ", "by hand: fewer bytes: more VRAM or faster RAM", "make: the draft vocabulary"):
            self.assertIn(words, text)
        self.assertIn("3 findings: cpu-experts, draft-head, idle-vram", self.diario())

    def test_the_reading_is_in_the_files_with_its_parts_its_findings_and_the_matrix_rate_of_the_machine(self):
        self.write(os.path.join("profile", "PROFILE.json"), reading_profile())
        doc = findings.make(self.c, MACHINE)
        self.assertIn("read-card-arithmetic", ids(doc["findings"]))
        self.assertEqual(doc["machine"]["matrix_tflops"], 52.3)
        self.assertIn("read experts", [each["part"] for each in doc["parts"]])
        with open(os.path.join(self.c.dir, "findings", "FINDINGS.md"), encoding="utf-8") as stream:
            text = stream.read()
        for words in ("matrix units 52.3 TFLOP/s", "| read experts | read |", "GFLOP | TFLOP/s", ". read-card-arithmetic (read experts)", ". read-card-arithmetic (read attention)"):
            self.assertIn(words, text)

    def test_a_machine_file_that_lacks_a_figure_is_named_in_the_notes_and_floors_are_left_out(self):
        lacking = {**MACHINE, "ram_read_gbps": None, "vram_read_gbps": None, "pcie_h2d_gbps": None, "matrix_tflops": None, "matrix_note": None, "launch_gap_us": None, "at": None,
                   "replaced": {"file": "/lab/machine/x.json", "at": MACHINE["at"], "why": "the file has no matrix_tflops, matrix_note, launch_gap_us (it was measured before they were): measured again, all of it"}}
        self.write(os.path.join("profile", "PROFILE.json"), reading_profile())
        doc = findings.make(self.c, lacking)
        self.assertTrue(any("the machine file is not used (the file has no matrix_tflops, matrix_note, launch_gap_us" in note and "scripts/overgear machine" in note for note in doc["notes"]), doc["notes"])
        self.assertFalse([each["part"] for each in doc["parts"] if each["by"] in ("vram", "ram")])  # no bandwidth: no floor of bytes; the trunk's own rate is still the chunk's reference

    def test_a_profile_with_no_step_says_so_in_the_markdown_and_the_notes(self):
        self.write(os.path.join("profile", "PROFILE.json"), pin_profile())
        doc = findings.make(self.c, MACHINE)
        self.assertEqual(doc["parts"], [])
        self.assertRegex(" ".join(doc["notes"]), "the profile has no decode step that can be trusted")
        with open(os.path.join(self.c.dir, "findings", "FINDINGS.md"), encoding="utf-8") as stream:
            self.assertIn("No part has a time: the profile has no decode step that can be trusted.", stream.read())

    def test_the_machine_in_the_document_is_the_one_the_floors_are_of(self):
        self.write(os.path.join("profile", "PROFILE.json"), el_profile())
        machine_doc = findings.make(self.c, MACHINE)["machine"]
        self.assertEqual((machine_doc["ram_gbps"], machine_doc["vram_gbps"], machine_doc["pcie_gbps"], machine_doc["at"]), (74.4, 771.3, 24.1, "2026-12-19T20:00:00+01:00"))
        self.assertEqual(machine_doc["key"], machine.key_sha(KEY))

    def test_a_campaign_with_a_list_of_switches_has_the_finding_of_them_and_one_without_says_so_in_the_notes(self):
        self.write(os.path.join("profile", "PROFILE.json"), el_profile())
        without = findings.make(self.c, MACHINE)
        self.assertRegex(" ".join(without["notes"]), r"no list of the engine's switches .*FLAGS\.json\): the `unused-switch` finding was not judged \(`scripts/overgear flags strata-nemochonk --campaign t1` makes it\)")
        self.write(os.path.join("engines", "flags", "strata-nemochonk", "FLAGS.json"), UnusedSwitchTest.FLAGS)
        with_list = findings.make(self.c, MACHINE)
        self.assertIn("unused-switch", ids(with_list["findings"]))
        self.assertNotRegex(" ".join(with_list["notes"]), "no list of the engine's switches")

    def test_a_campaign_without_a_profile_is_told_which_command_makes_it(self):
        with self.assertRaisesRegex(findings.FindingsError, r"PROFILE\.json does not exist: `scripts/overgear profile-report t1` \(and `intake`\) make what the findings are read from"):
            findings.make(self.c, MACHINE)
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "findings")))

    def test_a_profile_of_another_kind_is_refused(self):
        self.write(os.path.join("profile", "PROFILE.json"), {"arm": "base", "engine": "strata-nemochonk", "strata": {}})
        with self.assertRaisesRegex(findings.FindingsError, "has no `nemochonk` section"):
            findings.make(self.c, MACHINE)
        self.write(os.path.join("profile", "PROFILE.json"), {"arm": "base", "engine": "strata-q4", "strata": {}})
        with self.assertRaisesRegex(findings.FindingsError, "has no `plain` section: the profile is not of the kind that the findings of strata-q4 read"):
            findings.make(self.c, MACHINE)

    def test_the_command_prints_the_findings_and_the_files(self):
        self.write(os.path.join("profile", "PROFILE.json"), times_profile())
        with mock.patch.object(machine, "facts", return_value=MACHINE) as facts:
            code, out, err = self.cli("findings", "t1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("### 1. cpu-experts (trunk)", out)
        self.assertIn("file: %s" % os.path.join(self.c.dir, "findings", "FINDINGS.json"), out)
        self.assertEqual(facts.call_args.kwargs, {"measure": False})

    def test_the_command_says_one_line_for_a_campaign_without_a_profile(self):
        code, out, err = self.cli("findings", "t1")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*PROFILE\.json does not exist")

    def test_the_command_is_registered(self):
        self.assertIn("findings", cli.MODULES)
        cli.build_parser()
        self.assertIn("findings", cli.COMMANDS)



class LadderTest(unittest.TestCase):
    """The short ladder of an arm's cure: the values of one flag that `improve` explores from the first on."""

    CURE = {"kind": "arm", "extra_args": ["--mtp-depth", "5", "--mtp-min-p", "0.3"], "ladder": {"flag": "--mtp-min-p", "values": ["0.3", "0.5", "0.7"]}, "what": "w"}

    def cures(self, flags: dict) -> list:
        return findings._cures([self.CURE], {}, types.SimpleNamespace(start={"flags": flags}), findings.REPO)

    def test_a_start_without_the_flag_has_the_whole_ladder(self):
        self.assertEqual(self.cures({}), [self.CURE])

    def test_a_start_that_has_a_value_of_it_gets_the_values_after(self):
        found = self.cures({"--mtp-depth": "5", "--mtp-min-p": "0.3"})
        self.assertEqual((found[0]["extra_args"], found[0]["ladder"]["values"]), (["--mtp-depth", "5", "--mtp-min-p", "0.5"], ["0.5", "0.7"]))

    def test_a_start_at_the_last_value_has_the_cure_already(self):
        self.assertEqual(self.cures({"--mtp-depth": "5", "--mtp-min-p": "0.7"}), [])
        found = self.cures({"--mtp-depth": "3", "--mtp-min-p": "0.7"})  # the other flag is not at its value: the cure is that flag, at the ladder's last value
        self.assertEqual((found[0]["extra_args"], found[0]["ladder"]), (["--mtp-depth", "5", "--mtp-min-p", "0.7"], None))

    def test_a_start_at_a_value_that_the_ladder_does_not_have_is_offered_it_whole(self):
        self.assertEqual(self.cures({"--mtp-min-p": "0.4"}), [self.CURE])

    def test_the_table_of_the_engine_has_ladders_that_begin_at_the_value_of_their_arm(self):
        table = findings.load_table("strata-nemochonk")
        ladders = [(changes.axis(cure["ladder"])[1], cure["ladder"]["values"]) for entry in table["findings"] for cure in entry["cures"] if cure.get("ladder")]
        self.assertEqual(ladders, [("--mtp-min-p", ["0.3", "0.5", "0.7"]), ("chunk", [2048, 4096]), ("chunk", [2048, 4096]), ("chunk", [2048, 4096])])  # the chunk of the reading is offered by three findings

    def test_a_ladder_that_does_not_begin_at_the_value_of_its_arm_is_refused(self):
        table = json.loads(json.dumps(findings.load_table("strata-nemochonk")))
        for ladder in ({"flag": "--mtp-min-p", "values": ["0.5", "0.7"]}, {"flag": "--other", "values": ["0.3"]}, {"flag": "--mtp-min-p", "values": []}, {"flag": "--mtp-min-p"}):
            for entry in table["findings"]:
                for cure in entry["cures"]:
                    if cure.get("ladder"):
                        cure["ladder"] = ladder
            with tempfile.TemporaryDirectory() as directory, mock.patch.object(findings, "FINDINGS_DIR", directory):
                with open(os.path.join(directory, "strata-nemochonk.json"), "w", encoding="utf-8") as stream:
                    json.dump(table, stream)
                with self.subTest(ladder=ladder), self.assertRaisesRegex(findings.FindingsError, "few-accepted.*ladder"):
                    findings.load_table("strata-nemochonk")


if __name__ == "__main__":
    unittest.main()
