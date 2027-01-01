"""The judge of overgear with the real programs: a maker's own one (torch and transformers, as `scripts/build-arch-env.sh` installs them) against the engine of the family `llama-fm`, on the processors. What `overgear.archjudge` does
around them is in test_archjudge.py, with programs of a few lines.

The class is skipped, with the script that builds what is missing, where there is no such environment or no such engine; OG_FM_CHECKOUT and OG_FM_BUILD name another checkout of the engine and another build of it. No video card, no
network and no model file: the two tiny models of each architecture are made from its config.json (`fixtures/judge`, `fixtures/own_program`).

Every step that has the maker's program begins with the import of torch: two seconds on a quiet machine, a minute on a full one. So what the tests have in common is made once and kept in `<cache>/firemine-tests/judge` (about
110 MB, made again when it is gone): the parts that are compiled for the engine, and the maker's side of each model, until the judge, the release of transformers or the model is another. A test that spoils something has a copy."""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from firemine import gguf
from overgear import archexam, archfile, archjudge, archs, archtable, jobs, series, trees

from .test_archjudge import fake, needs_walls
from .test_trees import read, write

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
KEPT = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "firemine-tests", "judge")
CHECKOUT, BUILD = os.environ.get("OG_FM_CHECKOUT"), os.environ.get("OG_FM_BUILD")

# The engine's tool with a mistake in what it keeps from one batch to the next: where the text comes in pieces, a token still sees the one that has just left its window.
FORGETS_LATE = """#!/bin/bash
words=() whole=() pieces=()
while [[ $# -gt 0 ]]; do
    case "$1 ${2:-}" in
    "--pass split:"* | "--pass step:"*) pieces+=("$1" "$2"); shift 2 ;;
    "--pass "*) whole+=("$1" "$2"); shift 2 ;;
    *) words+=("$1"); shift ;;
    esac
done
%(tool)s "${words[@]}" "${whole[@]}" && %(tool)s "${words[@]}" "${pieces[@]}" --override fm-composed.attention.sliding_window=u32:10
"""
# The engine's tool that ends well and leaves the last pass out.
LEAVES_OUT = """#!/bin/bash
exec %(tool)s "${@:1:$#-2}"
"""

# The search on a model that is played: the first step that goes forward leads where nothing does, and the table that is right is two options away from the beginning. It prints the steps and the tables that it asked.
LED_NOWHERE = """
import json, sys, time
sys.path.insert(0, sys.argv[1])
import compare, search

class Played:
    name, config, count = "asis", {}, 0
    def measure(self, table):
        self.count += 1
        gate = table["options"]["attention_gate_input"], table["options"]["attention_gate_place"]
        depth, point = {("stream", "after_output"): (2, None), ("normed", "after_output"): (1, "Qcur_scaled")}.get(gate, (0, "attn_gated"))
        return {"passed": depth == 2, "error": 0.5, "layer": 0, "depth": depth, "strange": [point] if point else [], "found": depth, "inside": depth, "at": compare.POINTS.index(point) if point else 99, "table": table}

with open(sys.argv[2]) as file:
    engine = search.Engine(sys.argv[3], "", "", json.load(file))
found = search.Search(engine, [Played()], {"norm places": []}, 100, time.monotonic() + 30)
table, _, now = found.everywhere({"options": {"attention_gate_input": "normed", "attention_gate_place": "before_output", "attention_scale_position": "none"}, "tensors": []})
print(json.dumps([now["passed"], found.steps, table["options"]["attention_scale_position"]]))
"""


# What the search takes from the maker's program, where it leaves the numbers to a part that somebody writes, and what its table says of a key that one of the two models has.
RULES = """
import json, sys
sys.path[:0] = [sys.argv[1]]
import search

class Played:
    def __init__(self, unread, experts=True):
        self.unread, self.experts = unread, experts
    def settled(self, table):
        return dict(table, not_read={key: "unread" for key in self.unread}), type("Table", (), {"options": {"expert_layers": self.experts}}), []

with open(sys.argv[2]) as file:
    engine = search.Engine(sys.argv[3], "", "", json.load(file))
scales = [one["options"] for one in search.values(engine, "attention_scale_position", {}, {"written": [[0.1, 2048, 1]]}) if one["options"].get("attention_scale_length")]
def leaves(block, points, depth, first, experts=True):
    return search.Search(engine, [], {}, 1, 0, {"block": block, "points": points}).is_the_parts({"strange": [first], "depth": depth, "table": {}}, Played([], experts))
gate, later = ("attention_gate", ["attn_gated"]), [False, False, True, True]
print(json.dumps([scales, [leaves(*gate, 0, "attn_gated"), leaves(*gate, 5, "attn_gated"), leaves(*gate, 0, "Qcur_rope"), leaves("experts", ["ffn_moe_out"], 2, "ffn_moe_out", later), leaves("experts", ["ffn_moe_out"], 3, "ffn_moe_out", later),
                            leaves("head", ["result_output"], 4, "result_output")], sorted(search.excused([Played(["a", "b"]), Played(["b", "c"])], {"options": {}})["not_read"])]))
"""


def rows_of(path: str, name: str) -> tuple[int, list[bytes]]:
    """Where a tensor of a .safetensors file begins, and its rows: the file is eight bytes with the length of the header, the header, and the numbers."""
    with open(path, "rb") as handle:
        header = json.loads(handle.read(int.from_bytes(handle.read(8), "little")))[name]
        begin, end = (handle.tell() + offset for offset in header["data_offsets"])
        handle.seek(begin)
        return begin, [handle.read((end - begin) // header["shape"][0]) for _ in range(header["shape"][0])]


def exchange_rows(path: str, name: str, one: int, other: int) -> None:
    begin, rows = rows_of(path, name)
    rows[one], rows[other] = rows[other], rows[one]
    with open(path, "r+b") as handle:
        handle.seek(begin)
        handle.write(b"".join(rows))


@needs_walls
class Bench(unittest.TestCase):
    """The makers' environment, the engine of the family and what the tests have in common."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.env = archjudge.environment()
        except archjudge.ArchJudgeError as error:
            raise unittest.SkipTest(str(error)) from None
        if not (CHECKOUT and BUILD) and not os.path.exists(os.path.join(trees.REPO_ROOT, "build-llama-fm", "vulkan", "bin", "libllama.so")):
            raise unittest.SkipTest("the engine llama-fm is not built; run scripts/build-llama-fm.sh, or name a checkout and a build of it (OG_FM_CHECKOUT, OG_FM_BUILD)")
        patcher = mock.patch.object(jobs, "user_runtime_dir", lambda: None)
        patcher.start()
        cls.addClassCleanup(patcher.stop)
        with mock.patch.dict(os.environ, XDG_CACHE_HOME=KEPT):
            cls.engine = archjudge.engine("llama-fm", CHECKOUT, BUILD, note=lambda said: None)

    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="og-judge-")
        self.addCleanup(scratch.cleanup)
        self.scratch = os.path.realpath(scratch.name)

    def path(self, *names) -> str:
        return os.path.join(self.scratch, *names)

    def alone(self) -> None:
        """The cut of a model runs as on a machine where nothing else does: no card and no launcher that holds it, and 40 GiB free, whatever holds the memory now (the refusal of a cut that has too
        little is in test_archfile.py)."""
        for name, value in (("hold_gpu", lambda *args, **kwargs: contextlib.nullcontext()), ("_mem_available", lambda root: 40 << 30)):
            patcher = mock.patch.object(series, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def maker(self, name: str, source: str | None = None, own_code: bool = False) -> str:
        """The folder with the maker's side of the model in `source` (`fixtures/judge/<name>`), made when the one that is kept is another's. Until the test is over no other run of these tests makes it again."""
        source, folder = source or os.path.join(FIXTURES, "judge", name), os.path.join(KEPT, name)
        digest = hashlib.sha256(repr((archjudge.seal(), self.env, own_code)).encode())
        for path in [archjudge.__file__, *(os.path.join(source, file) for file in sorted(os.listdir(source)) if file != "table.json")]:
            with open(path, "rb") as handle:
                digest.update(handle.read())
        os.makedirs(folder, exist_ok=True)
        kept = open(os.path.join(folder, "MADE-OF"), "a+", encoding="utf-8")
        self.addCleanup(kept.close)

        def is_right(lock: int) -> bool:
            fcntl.flock(kept, lock)
            kept.seek(0)
            return kept.read() == digest.hexdigest()

        while not is_right(fcntl.LOCK_SH):  # others may read it while this test does
            if not is_right(fcntl.LOCK_EX):  # and nobody while it is made
                kept.truncate(0)
                archjudge.prepare(self.env, source, os.path.join(folder, "maker"), own_code)
                kept.write(digest.hexdigest())
                kept.flush()
        return os.path.join(folder, "maker")

    def spoilt(self, name: str) -> str:
        """A copy of the maker's side of a model, for a test that changes it."""
        return shutil.copytree(self.maker(name), self.path("maker"))

    def made(self, name: str) -> dict:
        """The record of the maker's side `name`."""
        return json.loads(read(KEPT, name + "/maker/MAKER.json"))

    def table(self, name: str, *exchanged: str, **options) -> str:
        """The table of a model of `fixtures/judge` with these options changed; `exchanged`: a text of it, and the one that stands in its place."""
        table = json.loads(read(FIXTURES, "judge/%s/table.json" % name))
        table["options"].update(options)
        text = json.dumps(table)
        if exchanged:
            self.assertEqual(text.count(exchanged[0]), 1)
            text = text.replace(*exchanged)
        write(self.scratch, "table.json", text)
        return self.path("table.json")

    def verdict(self, maker: str, table: str, engine: archjudge.Engine | None = None) -> dict:
        return archjudge.verdict(self.env, engine or self.engine, maker, table, self.path("out"))

    def wrapped(self, script: str) -> archjudge.Engine:
        """The engine with a script around its tool, whose folder the box then shows too."""
        return dataclasses.replace(self.engine, tool=fake(self.path("tool"), script % {"tool": self.engine.tool}), library="%s:%s" % (self.engine.library, os.path.dirname(self.engine.tool)))


class Judge(Bench):
    def test_a_right_table_passes_on_both_models(self):
        said = self.verdict(self.maker("llama"), self.table("llama"))
        self.assertIs(said["passed"], True, said["message"])
        self.assertLessEqual(said["error"], said["limit"])
        self.assertEqual((said["unread"], said["ignored"]), ({}, {}))
        self.assertTrue(all(os.path.exists(self.path("out", name, "eng.json")) for name in ("asis", "moved")))

    def test_a_wrong_number_in_the_file_is_placed(self):
        said = self.verdict(self.maker("llama"), self.table("llama", rope_base={"expr": "rope_parameters['rope_theta'] * 0.999"}))
        self.assertEqual((said["passed"], said["step"], said["model"], said["layer"]), (False, "comparison", "asis", 0), said["message"])
        self.assertIn(said["point"], ("Qcur_rope", "Kcur_rope"))
        self.assertGreater(said["error"], said["limit"])

    def test_a_wrong_weight_is_placed(self):
        maker = self.spoilt("llama")
        exchange_rows(os.path.join(maker, "asis", "model.safetensors"), "model.layers.1.mlp.down_proj.weight", 3, 9)
        said = self.verdict(maker, self.table("llama"))
        self.assertEqual((said["passed"], said["model"], said["layer"], said["point"]), (False, "asis", 1, "ffn_out"), said["message"])

    def test_a_saved_bias_that_starts_at_zero_gets_numbers(self):
        """The bias of the experts' choice stands in a maker's file and is no parameter of his class, which leaves it at zero: there nobody sees whether an engine adds it, or to what."""
        maker = self.maker("glm4_moe")
        for name, experts in (("asis", 8), ("moved", 12)):  # the second model has other sizes too
            _, bias = rows_of(os.path.join(maker, name, "model.safetensors"), "model.layers.1.mlp.gate.e_score_correction_bias")
            self.assertEqual(len(set(bias)), experts, name)
        said = self.verdict(maker, self.table("glm4_moe"))
        self.assertIs(said["passed"], True, said["message"])

    def test_a_file_without_that_bias_is_found_wrong(self):
        said = self.verdict(self.maker("glm4_moe"), self.table("glm4_moe", '"to": "blk.{bid}.exp_probs_b.bias"', '"drop": "left out by the test"', router_bias="none"))
        self.assertEqual((said["passed"], said["model"], said["layer"], said["point"]), (False, "asis", 1, "ffn_moe_topk"), said["message"])

    def test_that_bias_added_to_other_numbers_is_found_wrong(self):
        said = self.verdict(self.maker("glm4_moe"), self.table("glm4_moe", router_bias="choice_logits"))
        self.assertEqual((said["passed"], said["model"], said["layer"], said["point"]), (False, "asis", 1, "ffn_moe_topk"), said["message"])

    def test_a_mistake_in_what_is_kept_between_two_calls_is_found(self):
        said = self.verdict(self.maker("starcoder2"), self.table("starcoder2"), self.wrapped(FORGETS_LATE))
        self.assertIs(said["passed"], False, said["message"])
        self.assertIn("The whole text in one batch is right; in pieces it is wrong", said["message"])
        self.assertRegex(said["message"], r"(?m)^pass whole +RIGHT.*\npass quiet +RIGHT.*\npass split +WRONG.*\npass step +WRONG")
        self.assertEqual((said["layer"], said["point"]), (0, "attn_out"))

    def test_a_pass_that_is_left_out_is_no_verdict(self):
        said = self.verdict(self.maker("llama"), self.table("llama"), self.wrapped(LEAVES_OUT))
        self.assertEqual((said["passed"], said["step"]), (None, "engine"))
        self.assertIn("without the numbers of step", said["message"])

    def test_a_maker_with_too_much_rounding_judges_nobody(self):
        maker = self.spoilt("llama")
        said = json.loads(read(maker, "asis/ref/ref.json"))
        said["rounding"]["nmse"] = 1e-9
        write(maker, "asis/ref/ref.json", json.dumps(said))
        said = self.verdict(maker, self.table("llama"))
        self.assertEqual((said["passed"], said["step"], said["model"], said["error"]), (None, "comparison", "asis", None))
        self.assertIn("judges nobody", said["message"])

    def test_the_angles_are_turned_by_what_32_bits_lose_and_put_back(self):
        """`reference.turned`: a real text is long enough for the angles that an engine makes one from another to show, and the maker's own 32 bits do not show it."""
        write(self.scratch, "turned.py", TURNED)
        done = subprocess.run([self.env.python, "-s", "-P", self.path("turned.py"), archfile.JUDGE], capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout.split()), (0, ["1", "[1,", "2,", "3]", "True", "True"]), done.stderr)

    def test_an_activation_from_a_table_is_not_blamed(self):
        """ggml reads GELU from a table of 16-bit numbers on the processors, and the card computes it: with that table every model that has it would be wrong."""
        maker, table = self.maker("starcoder2"), self.table("starcoder2")
        said = self.verdict(maker, table)
        self.assertIs(said["passed"], True, said["message"])
        said = self.verdict(maker, table, dataclasses.replace(self.engine, library=os.path.join(self.engine.build, "bin")))
        self.assertEqual((said["passed"], said["layer"]), (False, 0), "the build's own library")

    def test_the_makers_own_program_is_the_reference(self):
        source = os.path.join(FIXTURES, "own_program")
        maker = self.maker("own", source, own_code=True)
        made = self.made("own")
        self.assertEqual((made["class"], made["own_code"], made["agree"]), ("OwnForCausalLM", True, None))
        self.assertEqual([part for part in made["order"] if "." not in part], ["input_layernorm", "self_attn", "post_attention_layernorm", "mlp"])
        said = self.verdict(maker, self.table("llama", "LlamaForCausalLM", "OwnForCausalLM", rope_factors=False, rope_scaling={"expr": "{'default': 'none'}[rope_parameters['rope_type']]"}))
        self.assertIs(said["passed"], True, said["message"])

    def official(self, name: str, eps: str) -> dict:
        """The record of the maker's side when the same program says that it is a `llama`, and has the text `eps` where it takes the epsilon of its norms."""
        source = shutil.copytree(os.path.join(FIXTURES, "own_program"), self.path("source"))
        for file, times, old, new in (("config.json", 1, '"own-program"', '"llama"'), ("configuration_own.py", 1, '"own-program"', '"llama"'), ("modeling_own.py", 3, "eps=config.rms_norm_eps", "eps=" + eps)):
            text = read(source, file)
            self.assertEqual(text.count(old), times, file)
            write(source, file, text.replace(old, new))
        self.maker(name, source, own_code=True)
        return self.made(name)

    def test_an_official_class_that_differs_is_said(self):
        made = self.official("own-differs", "1e-3")
        self.assertEqual((made["class"], made["own_code"], made["agree"]), ("OwnForCausalLM", True, False))

    def test_an_official_class_that_gives_the_same_numbers_agrees(self):
        self.assertIs(self.official("own-agrees", "config.rms_norm_eps")["agree"], True)

    def test_a_class_that_refuses_a_head_size_is_made_again(self):
        """The output matrix of its attention fits no other heads than the hidden size over their number."""
        maker = self.maker("helium")
        for name in ("asis", "moved"):
            config = json.loads(read(maker, name + "/config.json"))
            self.assertEqual((config["head_dim"], config["hidden_size"] // config["num_attention_heads"]), (16, 16))
        self.assertEqual(self.made("helium")["class"], "HeliumForCausalLM")


class Tables(Bench):
    """The search for a table and the keys that it does not read, on official classes. A table is right when the judge says so, not the search."""

    def of(self, name: str, model: str | None = None) -> str:
        """The maker's side of a model of `fixtures/archs`, and a job's folder with its configuration."""
        source = os.path.join(FIXTURES, "archs", name)
        if not os.path.isdir(source):
            source = os.path.join(FIXTURES, "judge", name)
        os.makedirs(self.path("work"), exist_ok=True)
        shutil.copy(os.path.join(source, "config.json"), self.path("work", "config.json"))
        only = os.path.join(KEPT, name + "-config")  # the program reads the configuration alone
        os.makedirs(only, exist_ok=True)
        shutil.copy(os.path.join(source, "config.json"), only)
        return self.maker(name, only)

    def search(self, maker: str, start: dict | None = None, **more) -> dict:
        if start is not None:
            write(self.scratch, "start.json", json.dumps(start))
        return archtable.search(self.env, self.engine, maker, self.path("work"), start=self.path("start.json") if start is not None else None, **more)

    def found(self) -> dict:
        return json.loads(read(self.scratch, "work/table.json"))

    def assert_right(self, maker: str) -> None:
        self.assertIs(self.verdict(maker, self.path("work", "table.json"))["passed"], True)

    def test_a_recent_model_is_found_by_trial(self):
        maker = self.of("flint")
        found = self.search(maker)
        self.assertEqual((found["passed"], found["end"]["error"] < 1e-10, found["first"]["layer"], found["first"]["point"]), (True, True, 0, "Qcur_rope"))
        self.assertLessEqual(found["tries"], 60)
        self.assertEqual([option for option, _ in found["steps"]], ["rope_size"])
        self.assertEqual(json.loads(read(self.scratch, "work/TABLE.json")), found)
        self.assert_right(maker)
        self.assertEqual(sorted(os.listdir(self.path("work"))), ["TABLE.json", "config.json", "table.json"])

    def test_a_table_right_on_one_model_alone_goes_on(self):
        maker = self.of("hyperclovax-14b")
        self.assertTrue(self.search(maker)["passed"])
        table = self.found()
        del table["options"]["residual_scale"]  # it is 1 in the maker's configuration: the model with his numbers is right without it
        table["options"]["residual"] = "plain"
        found = self.search(maker, table)
        self.assertEqual((found["passed"], found["first"]["error"] < 1e-10, found["first"]["layer"]), (True, True, None))
        self.assertIn(["residual_scale", {"residual": "scaled", "residual_scale": {"expr": "residual_multiplier"}}], found["steps"])
        self.assert_right(maker)

    def test_two_wrong_options_at_once_are_found(self):
        maker = self.of("flint")
        table = json.loads(read(FIXTURES, "archs/flint/table.json"))
        table["options"].update(router="softmax", rope_kind="pairs")
        found = self.search(maker, table)
        self.assertEqual((found["passed"], sorted(option for option, _ in found["steps"])), (True, ["rope_kind", "router"]))

    def test_a_step_that_led_nowhere_is_taken_back(self):
        said = subprocess.run([self.env.python, "-c", LED_NOWHERE, archjudge.JUDGE, archtable.options_path(), self.engine.checkout], stdout=subprocess.PIPE, encoding="utf-8", check=True).stdout
        passed, steps, position = json.loads(said)
        self.assertEqual((passed, sorted(steps), position), (True, [["attention_gate_input", "stream"], ["attention_gate_place", "after_output"]], "none"))

    def test_the_rules_of_a_search_with_a_part_in_the_engine(self):
        said = subprocess.run([self.env.python, "-c", RULES, archjudge.JUDGE, archtable.options_path(), self.engine.checkout], stdout=subprocess.PIPE, encoding="utf-8", check=True).stdout
        scales, left, unread = json.loads(said)
        self.assertIn({"attention_scale_position": "power", "attention_scale_layers": "no_rope", "attention_scale_length": 2048, "attention_scale_strength": 0.1, "attention_scale_offset": 1.0}, scales)
        self.assertEqual(len(scales), 16)
        self.assertEqual(left, [True, False, False, True, False, True])  # a layer before that is right with the part takes the blame from it
        self.assertEqual(unread, ["a", "b", "c"])

    def test_the_place_is_said_when_nothing_is_found(self):
        maker = self.of("flint")
        found = self.search(maker, most=2)
        self.assertEqual((found["passed"], found["end"]["model"], found["end"]["layer"], found["end"]["point"]), (False, "asis", 0, "Qcur_rope"))
        self.assertGreater(found["end"]["error"], 1e-6)
        self.assertTrue(found["tried"]["rope_size"])
        said = self.verdict(maker, self.path("work", "table.json"))
        self.assertEqual((said["layer"], said["point"]), (found["end"]["layer"], found["end"]["point"]))  # one rule for the place

    def test_the_engine_of_a_try_sees_nothing_of_the_makers(self):
        maker, log = self.of("flint"), self.path("seen")
        os.makedirs(log)
        spy = self.wrapped("""#!/bin/bash
[[ -e %s ]] && { echo "error: the maker's numbers are here" >&2; exit 9; }
[[ -e %s ]] && { echo "error: the judge is here" >&2; exit 9; }
exec %%(tool)s "$@"
""" % (maker + "/asis/ref", archjudge.JUDGE))
        found = archtable.search(self.env, spy, maker, self.path("work"))
        self.assertTrue(found["passed"], found["end"])

    def test_a_key_that_nobody_reads_is_answered_with_the_numbers(self):
        maker = self.of("flint")
        self.search(maker)
        answers = {item["key"]: item for item in archtable.keys(self.env, self.engine, maker, self.path("work"))}
        self.assertEqual({key: answers[key]["by"] for key in ("router_score_function", "no_rope_layer_indices", "use_sliding_window")}, dict.fromkeys(("router_score_function", "no_rope_layer_indices", "use_sliding_window"), "agrees"))
        self.assertEqual(answers["softmax_type"]["by"], "doubt")
        self.assertEqual(answers["no_rope_layer_indices"]["value"], json.loads(read(FIXTURES, "archs/flint/config.json"))["no_rope_layer_indices"])  # the maker's, not the small model's
        self.assertEqual(json.loads(read(self.scratch, "work/KEYS.json")), list(answers.values()))
        self.assert_right(maker)

    def test_a_key_that_changes_the_makers_numbers_must_be_read(self):
        maker = self.of("granite_swa")
        self.assertTrue(self.search(maker)["passed"])
        self.assertNotIn("layer_rope_theta", json.dumps(self.found()["options"]))  # a plain number was right
        answers = {item["key"]: item for item in archtable.keys(self.env, self.engine, maker, self.path("work"))}
        self.assertNotIn("layer_rope_theta", answers)
        self.assertIn("layer_rope_theta", json.dumps(self.found()["options"]))
        self.assert_right(maker)


# The published files of a made-up model, written by the makers' own libraries: a Llama of three layers with random weights, and one of two tokenizers. `new`: a vocabulary learnt from the texts of the step `text`, whose rule for
# numbers no name of llama.cpp has. `known`: the vocabulary of Llama 3 out of the file that llama.cpp keeps for its tests, with the rule and the first token that its makers publish; `bare`: the same without that token.
PUBLISH = r"""
import glob, json, os, sys
which, checkout, texts, out, config = *sys.argv[1:5], json.loads(sys.argv[5])
import torch
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
rule = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,%d}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+" % (2 if which == "new" else 3)
if which != "new":
    sys.path.insert(0, os.path.join(checkout, "gguf-py"))
    from gguf import GGUFReader
    fields = GGUFReader(os.path.join(checkout, "models", "ggml-vocab-llama-bpe.gguf")).fields
    words, kinds, merges = (fields["tokenizer.ggml." + key].contents() for key in ("tokens", "token_type", "merges"))
    special = [word for word, kind in zip(words, kinds) if kind != 1]
    made = Tokenizer(models.BPE({word: at for at, word in enumerate(words) if kinds[at] == 1}, [tuple(merge.split(" ")) for merge in merges], ignore_merges=True))
    begin, end = "<|begin_of_text|>", "<|end_of_text|>"
else:
    special = [begin, end] = ["<|begin|>", "<|end|>"]
    made = Tokenizer(models.BPE())
made.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(rule), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
made.decoder = decoders.ByteLevel()
if which == "new":
    made.train(sorted(glob.glob(os.path.join(texts, "*.txt"))), trainers.BpeTrainer(vocab_size=700, special_tokens=special, initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()), show_progress=False))
talk = PreTrainedTokenizerFast(tokenizer_object=made, bos_token=begin, eos_token=end, additional_special_tokens=special[2:])
if which == "known":
    talk.backend_tokenizer.post_processor = processors.TemplateProcessing(single=begin + " $A", special_tokens=[(begin, talk.bos_token_id)])
talk.chat_template = "{{ bos_token }}{% for message in messages %}{{ message['role'] + ': ' + message['content'] + eos_token }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
talk.save_pretrained(out)
torch.manual_seed(7)
config.update(vocab_size=len(talk), bos_token_id=talk.bos_token_id, eos_token_id=talk.eos_token_id)
LlamaForCausalLM(LlamaConfig(**config)).to(torch.bfloat16).save_pretrained(out)
kept = json.load(open(os.path.join(out, "config.json")))
kept["architectures"] = ["LlamaForCausalLM"]
json.dump(kept, open(os.path.join(out, "config.json"), "w"), indent=1)
"""


TURNED = """
import sys
sys.path.insert(0, sys.argv[1])
import torch, reference
model = torch.nn.Module()
for name in ("full_inv_freq", "full_original_inv_freq", "scale"):
    model.register_buffer(name, torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64))
with torch.no_grad(), reference.turned(model) as some:
    print(some, [round(x) for x in ((model.full_inv_freq / model.scale - 1) * 2 ** 23).tolist()], bool((model.full_original_inv_freq == model.scale).all()))
print(bool((model.full_inv_freq == model.scale).all()))
"""


class Files(Bench):
    """From the maker's weights to a smaller file (`overgear.archfile`), with the real programs. The card alone is left out: `card` is in test_archfile.py."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        for name in ("llama-server", "llama-quantize"):
            if not os.path.exists(os.path.join(cls.engine.build, "bin", name)):
                raise unittest.SkipTest("the engine llama-fm has no %s; run scripts/build-llama-fm.sh" % name)

    def setUp(self):
        super().setUp()
        self.alone()

    def published(self, which: str) -> str:
        """The folder of the made-up model with the tokenizer `which`; its numbers are those of `fixtures/judge/llama`, smaller."""
        config = json.loads(read(FIXTURES, "judge/llama/config.json"))
        config.update(hidden_size=128, intermediate_size=192, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=32)
        for key in ("architectures", "torch_dtype", "transformers_version", "model_type"):
            del config[key]
        folder = self.path("published")
        os.makedirs(folder)
        write(self.scratch, "publish.py", PUBLISH)
        done = archjudge.box([self.env.python, self.path("publish.py"), which, self.engine.checkout, archfile.TEXTS, folder, json.dumps(config)], folder, [self.path("publish.py"), self.engine.checkout, archfile.TEXTS], self.env)
        self.assertEqual(done.code, 0, done.text)
        return folder

    def source(self, folder: str) -> dict:
        """What the look at the repository says of the weights."""
        with open(os.path.join(folder, "model.safetensors"), "rb") as handle:
            header = json.loads(handle.read(int.from_bytes(handle.read(8), "little")))
        shapes = {name: [entry["dtype"], entry["shape"]] for name, entry in header.items() if name != "__metadata__"}
        return {"repo": "maker/Tiny-Test", "tensors": shapes, "parameters": sum(math.prod(shape) for _, shape in shapes.values())}

    def words(self, which: str) -> tuple[str, str, dict]:
        """(the folder of the made-up model, the maker's side, the record of its words)."""
        folder, maker = self.published(which), self.maker("llama")
        os.makedirs(self.path("job"), exist_ok=True)
        return folder, maker, archfile.text(self.env, self.engine, maker, folder, self.table("llama"), self.path("job"))

    def test_the_tokens_of_a_known_tokenizer_are_the_makers(self):
        _, _, said = self.words("known")
        self.assertEqual((said["passed"], said["vocabulary"], said["first_difference"], said["prompt"]), (True, "gpt2", None, "same"), said["message"])
        self.assertTrue(all(200 < count < 1400 for count in said["texts"].values()), said["texts"])

    def test_a_tokenizer_that_the_converter_takes_for_another_is_no_pass(self):
        """The converter knows a tokenizer by the tokens of one text, takes this one for Smaug's, and lets the table say nothing else. Smaug's merges the words that stand whole in the vocabulary: " Viet" with its two accents is
        one token for the maker, and three there. The texts find it."""
        _, _, said = self.words("bare")
        self.assertEqual((said["passed"], said["vocabulary"], said["first_difference"]), (False, "gpt2", {"text": "signs", "at": 33, "maker": 101798, "engine": 11655}), said["message"])

    def test_a_tiny_model_goes_from_weights_to_a_smaller_file(self):
        folder, maker, said = self.words("new")
        self.assertIs(said["passed"], True, said["message"])
        self.assertIn(r"\p{N}{1,2}", said["vocabulary"]["rules"][0])
        table, before = self.path("job", "table-text.json"), {name: read(folder, name) for name in os.listdir(folder) if name.endswith(".json")}
        said = archfile.cut(self.env, self.engine, maker, self.source(folder), folder, table, self.path("job"), {}, note=lambda line: None)
        self.assertEqual((said["passed"], said["step"], said["layers"]), (True, "comparison", [0]), said["message"])
        self.assertLessEqual(said["error"], said["limit"])
        self.assertEqual(json.loads(read(self.path("job"), "CUT.json")), said)
        whole = archfile.whole(self.env, self.engine, folder, table, self.path("whole.gguf"), "bf16")
        small = archfile.smaller(self.engine, whole, "q8_0", self.path("small.gguf"), {"general.basename": "Tiny Test", "general.source.url": "https://example.org/maker/Tiny-Test", "overgear.arch": "a1"})
        self.assertLess(os.path.getsize(small), 0.7 * os.path.getsize(whole))
        header = gguf.open_model(small)
        self.assertEqual([header.metadata[key] for key in ("general.architecture", "general.basename", "general.source.url", "overgear.arch")], ["fm-composed", "Tiny Test", "https://example.org/maker/Tiny-Test", "a1"])
        self.assertEqual({header.tensors[name].type_name for name in header.tensors if name.endswith("ffn_down.weight")}, {"Q8_0"})
        self.assertEqual({name: read(folder, name) for name in before}, before)

    def test_a_wrong_number_shows_on_the_real_weights_too(self):
        """A table that turns the tokens of the real weights a little less than the maker's program does."""
        folder, maker, _ = self.words("new")
        table = json.loads(read(self.path("job"), "table-text.json"))
        table["options"]["rope_base"] = {"expr": "rope_parameters['rope_theta'] * 0.999"}  # the limit of a long text has room for the rounding of the angles, not for this
        write(self.path("job"), "table-text.json", json.dumps(table))
        said = archfile.cut(self.env, self.engine, maker, self.source(folder), folder, self.path("job", "table-text.json"), self.path("job"), {}, note=lambda line: None)
        self.assertEqual((said["passed"], said["layer"], said["point"]), (False, 0, "l_out"), said["message"])  # of the real layers the output alone is recorded


class Exams(Bench):
    """The exams of `arch exam` that ask no brain, with the real programs."""

    def tools(self) -> archs.Tools:
        """The real tools, with the environment and the engine of this class."""
        tools = archs.Tools()
        tools.environment, tools.engine = lambda: self.env, lambda note: self.engine
        return tools

    def test_the_makers_program_computes_every_exam_that_starts_it(self):
        """The official class has the published configuration, and no weights: a new release that breaks one of them breaks an exam of the brain for a reason that is not the brain's."""
        for name in archexam.names():
            if archexam.exam(name)["kind"] != "wait":
                with self.subTest(name):
                    made = self.tools().prepare(self.env, os.path.join(archexam.EXAMS, name), self.path(name))
                    self.assertEqual((made["class"], made["own_code"]), (archs.official_class(self.env, archs._read(os.path.join(archexam.EXAMS, name, "config.json"))), False))
                    self.assertTrue(all(0 < model["rounding"] < 1e-9 for model in made["models"].values()), made["models"])

    def test_the_table_exams_pass(self):
        names = [name for name in archexam.names() if archexam.exam(name)["kind"] == "table"]
        self.assertEqual(len(names), 5)
        with mock.patch.dict(os.environ, XDG_CACHE_HOME=self.scratch):
            done = archexam.run(names, {}, tools=self.tools(), note=lambda line: None)
        self.assertEqual([(each["name"], each["passed"], each["why"]) for each in done], [(name, True, "") for name in names])

    def test_a_text_model_inside_another_is_cut_and_written(self):
        """The small model of an exam as its maker would publish it: inside a model that also sees, under other names, beside a tower."""
        with mock.patch.dict(os.environ, XDG_CACHE_HOME=self.scratch):
            self.assertTrue(archexam.run(["north-micro-vision"], {}, tools=self.tools(), note=lambda line: None)[0]["passed"])
            work = os.path.join(archexam.root(), "north-micro-vision", "work")
        outer, folder, job = json.loads(read(work, "config.json")), self.path("published"), self.path("job")
        outer["text_config"] = {key: value for key, value in json.loads(read(work, "maker/asis/config.json")).items() if key != "architectures"}
        write(folder, "config.json", json.dumps(outer))
        with open(os.path.join(work, "maker", "asis", "model.safetensors"), "rb") as handle:
            header, data = json.loads(handle.read(int.from_bytes(handle.read(8), "little"))), handle.read()
        header = {name.replace("model.", "model.language_model.", 1): entry for name, entry in header.items() if name != "__metadata__"}
        header["model.visual.merger.bias"] = {"dtype": "F32", "shape": [4], "data_offsets": [len(data), len(data) + 16]}
        words = json.dumps(header).encode()
        with open(os.path.join(folder, "model.safetensors"), "wb") as handle:
            handle.write(len(words).to_bytes(8, "little") + words + data + bytes(16))
        tensors = {name: [entry["dtype"], entry["shape"]] for name, entry in header.items()}
        for name in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(os.path.join(work, "maker", "asis", name), os.path.join(folder, name))
        laid = archtable.on_the_real_names(json.loads(read(work, "table.json")), outer, tensors)
        write(job, "table-text.json", json.dumps({**laid, "vocabulary": {"kind": "gpt2", "pre": "mpt"}}))  # what the step `text` finds for the letters of a small model
        write(job, archfile.TOKENS, json.dumps({"front": [2], "texts": {"italiano": [(7 * n * n + 3 * n) % 320 for n in range(80)]}}))
        table = os.path.join(job, "table-text.json")
        self.alone()
        said = archfile.cut(self.env, self.engine, os.path.join(work, "maker"), {"repo": "maker/Tiny-Sees", "tensors": tensors}, folder, table, job, {}, note=lambda line: None)
        self.assertEqual((said["passed"], said["step"]), (True, "comparison"), said["message"])
        self.assertLessEqual(said["error"], said["limit"])
        whole = gguf.open_model(archfile.whole(self.env, self.engine, folder, table, self.path("whole.gguf"), "f32"))
        self.assertEqual((whole.metadata["general.architecture"], whole.tensors["token_embd.weight"].elements), ("fm-composed", 320 * 64))


if __name__ == "__main__":
    unittest.main()
