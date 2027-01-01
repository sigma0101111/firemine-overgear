"""overgear.archbrain: what the brain is asked while an engine is written, and what becomes of its answers.

A list of answers plays the brain (`Answers`), and the test says what the judge and the search find (`Verdicts`, `Searches`, with the signatures of `archjudge.verdict` and `archtable.search`): nothing here compiles, computes or
loads a model. The launcher of `BrainTest` is the fake one of test_launcher.py, on loopback.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import json
import os
import re
import shutil
import subprocess
import tempfile
import types
import unittest
from unittest import mock

import overgear
from firemine.registry import Registry
from overgear import archbrain, archjudge, archtable, launcher, series, trees

from . import fast
from .test_launcher import FakeLauncher

MODEL_ID = "brain-q8"

# Three options of the general graph, in the form of scripts/llama-fm-patches/options.json.
OPTIONS = {"by_point": {"Qcur_rope": ["rope_kind", "rope_size"], "l_out": ["residual_scale"]}, "options": [
    {"name": "residual_scale", "kind": "f32", "layers": "one value for the model", "needed_when": "residual == 'scaled'", "what": "s of scaled", "values": "a number"},
    {"name": "rope_size", "kind": "u32", "layers": "a list with one value for each layer", "needed_when": "always", "what": "numbers of each head that turn with the position", "values": "even, at most head_size; 0: this layer has no rope"},
    {"name": "rope_kind", "kind": "str", "layers": "one value for the model", "needed_when": "any(rope_size)", "what": "which numbers of a head turn together", "values": {"pairs": "neighbours", "halves": "a number and the one half a head further"}}]}

# The maker's program, of which a question shows the parts that the judge points at.
PROGRAM = '''"""A model of its own."""
import torch
from torch import nn


def rotate_half(x):
    """Rotates half the numbers.

    Args: x."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def never_called(x):
    return x


class OwnAttention(nn.Module):
    """Attention with a gate."""

    def __init__(self, config):
        super().__init__()
        self.scale = config.scale

    def forward(self, x, cos, sin):
        return (x * cos) + (rotate_half(x) * sin)

    def extra_repr(self):
        return "own"


class OwnMLP(nn.Module):
    def forward(self, x):
        return x
'''
# What the judge says where the numbers part, in the form of `message` in overgear/judge/compare.py.
PARTS = """pass whole  WRONG  logits: error 3.1e-01 (limit 5e-13), worst token 0.9 at 3 (limit 1e-11), same choice 12 %; first wrong layer 0
The numbers part in layer 0, in the maker's module model.layers.0.self_attn.
Right inputs:
  Qcur-0 of the graph [reshape] = the maker's q modeling_own.py:25
The maker's lines whose numbers no tensor of the graph holds, first the first:
  modeling_own.py:25  return (x * cos) + (rotate_half(x) * sin)
  modeling_own.py:11  return torch.cat((-x2, x1), dim=-1)
What the graph does with the right inputs:
  Qcur_rope-0 = rope(Qcur-0, inp_pos)"""


def read(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def place(layer=0, point="Qcur_rope", error=0.31, passed=False, model="asis", **more) -> dict:
    """A verdict (`archjudge.verdict`) whose numbers part there."""
    return {"passed": passed, "step": "comparison", "model": model, "layer": layer, "point": point, "message": PARTS, "error": error, "limit": 5e-13, "unread": {}, "ignored": {}, "table": "0" * 64, "engine": "e", "seal": "s", "seconds": 3.0, **more}


def refusal(message="Refused: option 'rope_size': 7 is not even", step="conversion") -> dict:
    """A verdict without numbers: a step stopped before there were any."""
    return place(layer=None, point=None, error=None, passed=None, step=step, message=message, limit=None)


RIGHT = place(layer=None, point=None, error=3e-13, passed=True, model="moved", message="every number is right")


def search(layer=0, point="Qcur_rope", error=0.31, passed=False, tried=None, **more) -> dict:
    """What a search found (`archtable.search`), and where the numbers part with the table that it left."""
    return {"passed": passed, "tries": 9, "seconds": 2.0, "steps": [], "first": {"layer": layer, "point": point, "error": error}, "end": {"layer": layer, "point": point, "error": error}, "tried": tried or {}, **more}


NUMBERLESS = search(layer=None, point=None, error=None)


def said_of(result: dict, model="asis") -> dict:
    """What the judge says of the table that a search left."""
    return refusal() if result["end"]["error"] is None else place(passed=result["passed"], model=model, **result["end"])


class Answers:
    """The brain of a test: its answers in order, and each question with what was known when it was asked."""

    def __init__(self, *answers):
        self.answers, self.asked, self.talks = list(answers), [], 0

    @contextlib.contextmanager
    def talk(self):
        self.talks += 1
        yield self

    def ask(self, name, messages, max_tokens, temperature=0.0, seed=None):
        self.asked.append(types.SimpleNamespace(name=name, messages=copy.deepcopy(messages), temperature=temperature, seed=seed))
        if not self.answers:
            raise AssertionError("one question more than the test has answers for: %s" % messages[-1]["content"])
        answer = self.answers.pop(0)
        return answer if isinstance(answer, str) else json.dumps(answer)

    def last(self, number: int) -> str:
        """The last message of question `number`, from 1."""
        return self.asked[number - 1].messages[-1]["content"]


class Verdicts:
    """The judge of a test (`archjudge.verdict`): what it says, in order, the last for all that follow."""

    def __init__(self, *verdicts):
        self.verdicts, self.calls = list(verdicts), []

    def __call__(self, env, engine, maker, table, out, library=None):
        self.calls.append(types.SimpleNamespace(engine=engine, maker=maker, table=json.loads(read(table)), out=out, library=library))
        return dict(self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0])


class Searches:
    """The search of a test (`archtable.search`): what it finds, in order. The table that it leaves is the one that it began from, with `found_by` in it so that it can be told from others."""

    def __init__(self, *results):
        self.results, self.calls = list(results), []

    def __call__(self, env, engine, maker, directory, start=None, library=None, most=700, seconds=600.0, part=None):
        table = json.loads(read(start))
        self.calls.append(types.SimpleNamespace(table=copy.deepcopy(table), library=library, most=most, directory=directory, part=part))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        table["found_by"] = len(self.calls)
        write(os.path.join(directory, "table.json"), json.dumps(table))
        write(os.path.join(directory, "TABLE.json"), json.dumps(result))
        return copy.deepcopy(result)


def one(option="rope_size", value=None) -> list:
    """An answer of one change."""
    return [{"option": option, "value": {"expr": "head_size // 2"} if value is None else value}]


class Base(unittest.TestCase):
    """A job's folder with a maker's side in it, a small table and three options."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="og-archbrain-")
        self.addCleanup(shutil.rmtree, self.tmp)
        self.work = os.path.join(self.tmp, "work")
        self.maker = os.path.join(self.work, "maker")
        self.env = types.SimpleNamespace(python=os.path.join(self.tmp, "venv", "bin", "python"), transformers="5.26.0", path=None, classes={"own": "OwnForCausalLM"})
        self.engine = types.SimpleNamespace(family="llama-fm", checkout=os.path.join(self.tmp, "checkout"), build=os.path.join(self.tmp, "build"), library="exact:bin", tool="judge_tool", stamp="e" * 64)
        self.config = {"model_type": "own", "hidden_size": 64, "num_hidden_layers": 48, "layer_types": ["full_attention"] * 48, "partial_rotary_factor": 0.5}
        self.table = {"format": 1, "architecture": "fm-composed", "class": "OwnForCausalLM", "vocabulary": "none", "options": {"rope_size": {"expr": "head_size"}, "rope_kind": "pairs"}, "tensors": [], "not_read": {}}
        self.put(os.path.join(self.work, "config.json"), self.config)
        self.put(os.path.join(self.work, "table.json"), self.table)
        self.put(os.path.join(self.work, "TABLE.json"), search())
        self.put(os.path.join(self.maker, "MAKER.json"), {"class": "OwnForCausalLM", "own_code": True, "seal": "s"})
        write(os.path.join(self.work, "modeling_own.py"), PROGRAM)
        self.put(os.path.join(self.tmp, "scripts", "llama-fm-patches", "options.json"), OPTIONS)
        write(os.path.join(self.tmp, "judge", "compare.py"), 'import numpy\n\nPOINTS = ("inp_embd", "Qcur", "Qcur_rope", "attn_gated", "attn_out", "ffn_inp", "ffn_out", "l_out", "result_output")\n')
        scripts = os.path.join(self.tmp, "scripts")
        family = trees.Family("llama-fm", self.engine.checkout, os.path.join(scripts, "build-llama-fm.sh"), os.path.join(scripts, "llama-fm-patches"), "llama")
        self.judge = types.SimpleNamespace(verdict=Verdicts(place()), JUDGE=os.path.join(self.tmp, "judge"), MODELS=("asis", "moved"))
        self.archtable = archtable  # the real module, whose search needs the makers' programs: a test says what it finds
        for patch in (mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.tmp, "cache")}), mock.patch.dict(trees.FAMILIES, {"llama-fm": family}),
                      mock.patch.object(archbrain, "archjudge", self.judge), mock.patch.object(archtable, "search", Searches())):
            patch.start()
            self.addCleanup(patch.stop)

    def put(self, path: str, data) -> None:
        write(path, json.dumps(data))

    def of_work(self, name: str) -> dict:
        return json.loads(read(os.path.join(self.work, name)))


class ErrorsTest(unittest.TestCase):
    def test_the_search_of_a_test_is_asked_as_the_real_one(self):
        self.assertEqual([(given.name, given.default) for given in inspect.signature(Searches()).parameters.values()], [(given.name, given.default) for given in inspect.signature(archtable.search).parameters.values()])

    def test_what_the_judge_refuses_is_one_line_for_a_person_too(self):
        self.assertTrue(issubclass(archjudge.ArchJudgeError, archbrain.ERRORS))


class BrainTest(Base):
    """The launcher's model, asked in talks."""

    def setUp(self):
        super().setUp()
        data = os.path.join(self.tmp, "data")
        Registry(data).add({"id": MODEL_ID, "name": MODEL_ID, "path": "/m.gguf", "files": ["/m.gguf"]})
        self.message, self.reservation, self.events = {"role": "assistant", "content": "[1]"}, None, []

        def answer(path, n, body):
            if path == "/api/status":
                return 200, {"engine": {"state": "stopped"}, "gpu_reservation": self.reservation}
            self.events.append("load" if body["max_tokens"] == 1 else "question")
            return 200, {"choices": [{"message": self.message, "finish_reason": "stop"}]}

        self.launcher = FakeLauncher(answer, with_body=True)
        self.addCleanup(self.launcher.close)
        port = int(self.launcher.url.rsplit(":", 1)[1])
        config = {"host": "127.0.0.1", "port": port, "api_key": "key", "data_dir": data, "claude_code": {"model": MODEL_ID}}

        @contextlib.contextmanager
        def gpu_lock(note, reason=None, campaign=None):
            self.events.append("taken")
            try:
                yield
            finally:
                self.events.append("let go")

        for patch in (mock.patch.object(series, "gpu_lock", gpu_lock), mock.patch.object(archbrain, "RESERVATION_GRACE_S", 0.1), mock.patch.object(archbrain, "RESERVATION_POLL_S", 0.01), mock.patch.multiple(launcher, **fast.LAUNCHER)):
            patch.start()
            self.addCleanup(patch.stop)
        self.brain = archbrain.Brain(config, self.work, note=lambda text: None)

    def kept(self, name: str) -> dict:
        return self.of_work(os.path.join("brain", name))

    def test_a_question_goes_to_the_launchers_chat_and_is_kept_with_its_answer(self):
        talk = [{"role": "user", "content": "which?"}, {"role": "assistant", "content": "this"}, {"role": "user", "content": "no"}]
        self.assertEqual(self.brain.ask("value", talk, 300, temperature=0.7, seed=5), "[1]")
        path, body, key = self.launcher.records[-2]  # the last looks whether the model is still up
        self.assertEqual((path, key), ("/v1/chat/completions", "Bearer key"))
        self.assertEqual(body, {"model": MODEL_ID, "messages": talk, "temperature": 0.7, "max_tokens": 300, "stream": False, "seed": 5})
        kept = self.kept("1-value.json")
        self.assertEqual((kept["model"], kept["messages"], kept["answer"], kept["temperature"], kept["seed"]), (MODEL_ID, talk, "[1]", 0.7, 5))
        self.brain.ask("key", talk[:1], 300)
        self.assertNotIn("seed", self.launcher.records[-2][1])
        self.assertEqual(sorted(os.listdir(os.path.join(self.work, "brain"))), ["1-value.json", "2-key.json"])

    def test_the_card_is_held_from_the_first_question_of_a_talk_to_its_end(self):
        with self.brain.talk():
            self.events.append("before")
            self.brain.ask("value", [{"role": "user", "content": "a"}], 9)
            self.brain.ask("value", [{"role": "user", "content": "b"}], 9)
        self.assertEqual(self.events, ["before", "taken", "load", "question", "question", "let go"])
        self.events.clear()
        with self.brain.talk():
            pass
        self.assertEqual(self.events, [])
        with self.assertRaises(KeyError), self.brain.talk():  # what the talk was for failed: the lock is let go all the same, and the next talk takes it again
            self.brain.ask("value", [{"role": "user", "content": "a"}], 9)
            raise KeyError("a step of the talk")
        self.brain.ask("key", [{"role": "user", "content": "c"}], 9)
        self.assertEqual(self.events, ["taken", "load", "question", "let go"] * 2)

    def test_a_talk_waits_a_moment_for_the_reservation_of_the_job_before_it(self):
        self.reservation = {"by": "a series", "reason": "x-ab1"}
        with self.assertRaisesRegex(archbrain.ArchBrainError, "reserved by a series"):
            self.brain.ask("value", [{"role": "user", "content": "a"}], 9)
        self.assertEqual(self.events, ["taken", "let go"])  # and no model is loaded
        sleep = archbrain.time.sleep
        with mock.patch.object(archbrain.time, "sleep", lambda seconds: (setattr(self, "reservation", None), sleep(seconds))):
            self.assertEqual(self.brain.ask("value", [{"role": "user", "content": "a"}], 9), "[1]")

    def test_a_reservation_of_another_job_ends_the_talk(self):
        with self.assertRaisesRegex(archbrain.ArchBrainError, "reserved by a series"), self.brain.talk():
            self.brain.ask("value", [{"role": "user", "content": "a"}], 9)
            self.reservation = {"by": "a series", "reason": "x-ab1"}
            self.brain.ask("value", [{"role": "user", "content": "b"}], 9)
        self.assertEqual(self.events.count("question"), 1)

    def test_thoughts_are_kept_and_are_no_part_of_the_answer(self):
        for message, answer in (({"content": "<think>[9]\n</think>\n\n[1]"}, "[1]"), ({"content": "[1]", "reasoning_content": "[9]"}, "[1]"), ({"content": "<think>[9] and then"}, ""), ({"content": None, "reasoning_content": "[9] and"}, "")):
            with self.subTest(message=message):
                self.message = message
                self.assertEqual(self.brain.ask("value", [{"role": "user", "content": "a"}], 9), answer)
                newest = max(os.listdir(os.path.join(self.work, "brain")), key=lambda name: int(name.split("-")[0]))
                self.assertIn("[9]", self.kept(newest)["thoughts"])

    def test_a_launcher_that_refuses_or_says_nothing_is_an_error_in_one_line(self):
        self.message = "no message"
        with self.assertRaisesRegex(archbrain.ArchBrainError, "question value"):
            self.brain.ask("value", [{"role": "user", "content": "a"}], 9)
        self.launcher.close()
        with self.assertRaises(launcher.LauncherError):
            self.brain.ask("value", [{"role": "user", "content": "a"}], 9)


class ValuesTest(Base):
    """Values of the table, where the search of the program ended wrong."""

    def values(self, brain, *results, found=None, verdicts=None):
        """`verdicts`: what the judge says of the first table and then of what each search left. Without them it says what the searches found."""
        found = found or search(tried={"rope_kind": ["pairs", "halves"]})
        self.put(os.path.join(self.work, "table.json"), self.table)
        self.archtable.search = Searches(*results)
        self.judge.verdict = Verdicts(*(verdicts or [said_of(result) for result in (found, *results) if not isinstance(result, Exception)]))
        return archbrain.values(brain, self.env, self.engine, self.maker, found, self.work)

    def test_a_good_value_ends_the_questions(self):
        brain = Answers(one())
        found = self.values(brain, search(layer=None, point=None, error=2e-13, passed=True))
        self.assertTrue(found["passed"])
        call, = self.archtable.search.calls
        self.assertEqual((call.most, call.table["options"]), (60, {"rope_size": {"expr": "head_size // 2"}, "rope_kind": "pairs"}))
        self.assertEqual(self.of_work("table.json")["found_by"], 1)
        self.assertEqual([call.table.get("found_by") for call in self.judge.verdict.calls], [None, 1])  # the judge is asked of the table that the search left
        self.assertEqual((len(brain.asked), brain.talks), (1, 1))

    def test_the_question_shows_the_place_the_makers_lines_and_what_was_tried(self):
        brain = Answers(one())
        self.values(brain, search(passed=True))
        asked = brain.last(1)
        for shown in ("Qcur_rope", "The numbers part in layer 0", "class OwnAttention(nn.Module):", "self.scale = config.scale", "return (x * cos)", "def rotate_half(x):", "partial_rotary_factor = 0.5", '"rope_kind": "pairs"', '`rope_kind`: "pairs", "halves"', '"halves": a number and the one half a head further'):
            self.assertIn(shown, asked)
        for hidden in ("never_called", "extra_repr", "class OwnMLP", "Rotates half", "{{"):
            self.assertNotIn(hidden, asked)
        self.assertLess(asked.count("full_attention"), 20)  # a list of the configuration with a value for each layer is not written out

    def test_the_options_of_the_place_come_first_and_in_their_order(self):
        for point, order in (("Qcur_rope", ["rope_kind", "rope_size", "residual_scale"]), ("Kcur_rope", ["rope_kind", "rope_size", "residual_scale"]), ("l_out", ["residual_scale", "rope_size", "rope_kind"]), (None, ["residual_scale", "rope_size", "rope_kind"])):
            with self.subTest(point=point):
                brain = Answers(one())
                self.values(brain, search(passed=True), verdicts=[place(point=point), RIGHT])
                self.assertEqual(sorted(order, key=lambda name: brain.last(1).index("- `%s` (" % name)), order)

    def test_the_lines_of_an_official_class_are_those_of_its_release(self):
        self.put(os.path.join(self.maker, "MAKER.json"), {"class": "OwnForCausalLM", "own_code": False, "seal": "s"})
        for folder, path in ((os.path.join(self.tmp, "venv", "lib", "python3.14", "site-packages"), None), (os.path.join(self.tmp, "venv", "releases", "5.20.0"),) * 2):
            with self.subTest(path=path):
                write(os.path.join(folder, "transformers", "models", "own", "modeling_own.py"), PROGRAM.replace("x * cos", "x * cos * %d" % len(folder)))
                self.env.path = path
                brain = Answers(one())
                self.values(brain, search(passed=True))
                self.assertIn("return (x * cos * %d)" % len(folder), brain.last(1))

    def test_an_unknown_option_goes_back_as_the_next_message(self):
        brain = Answers(one("rope_sise"), one())
        self.assertTrue(self.values(brain, search(passed=True))["passed"])
        self.assertEqual([message["role"] for message in brain.asked[1].messages], ["user", "assistant", "user"])
        self.assertIn("rope_sise", brain.last(2))
        self.assertEqual(len(self.archtable.search.calls), 1)

    def test_after_six_answers_the_part_is_left(self):
        brain = Answers(*(one(value=2 * number) for number in range(1, 9)))
        found = self.values(brain, *(search(error=0.5) for _ in range(8)))
        self.assertFalse(found["passed"])
        self.assertEqual((len(brain.asked), len(self.archtable.search.calls), found["end"]["error"]), (6, 6, 0.31))

    def test_an_answer_that_is_no_json_is_one_answer(self):
        brain = Answers("The rotation is wrong.", "", [], one() * 7, {"option": "rope_size", "value": 2}, [{"option": "rope_size"}], one())
        self.assertFalse(self.values(brain, search(passed=True))["passed"])
        self.assertEqual((len(brain.asked), self.archtable.search.calls), (6, []))

    def test_json_in_a_fence_or_after_a_sentence_is_read(self):
        for answer in ("```json\n%s\n```" % json.dumps(one()), "The rope [see layer 0] turns half, [1] and not whole.\n%s\nThat is my answer [" % json.dumps(one())):
            with self.subTest(answer=answer):
                self.assertTrue(self.values(Answers(answer), search(passed=True))["passed"])

    def test_a_value_that_was_tried_is_not_tried_again(self):
        together = one("rope_kind", "halves") + one()  # each of the two was tried, and never both
        brain = Answers(one("rope_kind", "halves"), one(value={"expr": "head_size"}), together, together, one(value=8), one(value=8))
        self.values(brain, search(error=0.5), search(error=0.5), found=search(tried={"rope_kind": ["halves"], "rope_size": [{"expr": "head_size // 2"}]}))
        self.assertEqual([call.table["options"] for call in self.archtable.search.calls], [{"rope_size": {"expr": "head_size // 2"}, "rope_kind": "halves"}, {"rope_size": 8, "rope_kind": "pairs"}])
        for number in (2, 3, 5):
            self.assertIn("already", brain.last(number))

    def test_what_the_converter_refuses_goes_back(self):
        for refused in (NUMBERLESS, ValueError("option 'rope_size': 7 is not even")):
            with self.subTest(refused=refused):
                brain = Answers(one(value=7), one())
                found = self.values(brain, refused, search(passed=True))
                self.assertTrue(found["passed"])
                self.assertIn("7 is not even", brain.last(2))
                self.assertNotIn("found_by", self.judge.verdict.calls[1 if refused is NUMBERLESS else 0].table)  # what the reason is about is the table with these changes, and not where the search went from it
                self.assertEqual(self.archtable.search.calls[1].table["options"], {"rope_size": {"expr": "head_size // 2"}, "rope_kind": "pairs"})  # not on top of what was refused

    def test_a_table_that_never_gave_numbers_is_said_as_that(self):
        brain = Answers(*[one(value=2 * number) for number in range(1, 7)])
        found = self.values(brain, search(error=0.9), *(NUMBERLESS for _ in range(5)), found=NUMBERLESS)
        self.assertIn("There are no numbers yet, because the step `conversion` stopped.\n\nRefused: option 'rope_size'", brain.last(1))
        self.assertEqual(found["end"]["error"], 0.9)

    def test_the_best_table_is_the_one_that_is_left(self):
        brain = Answers(*(one(value=2 * number) for number in range(1, 7)))
        found = self.values(brain, search(error=0.5), search(point="attn_out", error=0.9, tried={"rope_size": [4]}), search(point="Qcur_rope", error=1e-9), search(point="attn_out", error=0.2), search(layer=None, point=None, error=None), search(layer=1, point="Qcur", error=0.9))
        self.assertEqual((found["passed"], found["end"]["layer"], found["end"]["point"]), (False, 1, "Qcur"))
        self.assertEqual((self.of_work("table.json")["found_by"], self.of_work("TABLE.json")), (6, found))
        self.assertEqual(self.archtable.search.calls[2].table["options"]["rope_size"], 6)
        self.assertEqual(self.archtable.search.calls[2].table["found_by"], 2)  # the third answer changes the table of the second, which got further
        self.assertEqual(len(brain.asked[2].messages), 1)  # and the question of that table is a new one
        self.assertEqual(self.archtable.search.calls[4].table["found_by"], 4)

    def test_a_table_that_is_right_on_the_first_model_is_further_than_any_that_is_not(self):
        brain, results = Answers(*(one(value=2 * number) for number in range(1, 7))), [search(layer=3, point="l_out"), search(layer=0, error=0.9), *(search(layer=None, point="result_output", error=1e-9) for _ in range(4))]
        found = self.values(brain, *results, verdicts=[place(), said_of(results[0]), said_of(results[1], "moved"), *map(said_of, results[2:])])
        self.assertEqual((found["end"]["layer"], self.of_work("table.json")["found_by"]), (0, 2))
        self.assertIn("in layer 0, at the point `Qcur_rope` of the graph, error 0.9, on the second small model alone", brain.last(3))

    def test_what_is_wrong_after_the_last_layer_is_the_furthest(self):
        brain = Answers(*(one(value=2 * number) for number in range(1, 7)))
        found = self.values(brain, search(layer=1, point="l_out"), search(layer=None, point="result_output", error=0.9), *(search(layer=1, point="l_out", error=1e-9) for _ in range(4)))
        self.assertEqual((found["end"]["layer"], found["end"]["point"]), (None, "result_output"))

    def test_a_question_that_is_too_long_leaves_out_the_first_rounds_and_never_the_last(self):
        for limit, rounds in ((archbrain.VALUES_LIMIT, 5), (1, 1)):
            with self.subTest(limit=limit), mock.patch.object(archbrain, "VALUES_LIMIT", limit):
                brain = Answers(*("no JSON %d" % number for number in range(1, 7)))
                self.values(brain)
                self.assertEqual([message["content"] for message in brain.asked[5].messages[1::2]], ["no JSON %d" % number for number in range(1, 6)][-rounds:])

    def test_a_talk_that_breaks_leaves_the_best_table(self):
        brain = Answers(one(value=2), one(value=4))
        with self.assertRaises(RuntimeError):
            self.values(brain, search(point="attn_out"), RuntimeError("the machine is out of memory"))
        self.assertEqual(self.of_work("table.json")["found_by"], 1)


class KeyTest(Base):
    """A key of the configuration that nobody reads and no rule settles."""

    def setUp(self):
        super().setUp()
        self.item = {"key": "partial_rotary_factor", "value": 0.5, "by": "doubt", "why": "the maker's program never reads it, and it is no neutral value"}

    def test_a_key_that_does_not_matter_is_answered_by_the_brain_and_says_so(self):
        brain = Answers({"matters": False, "why": "The rotation of this model\nis over the whole head."})
        self.assertEqual(archbrain.key(brain, self.item, self.work), {"matters": False, "why": "The rotation of this model is over the whole head."})
        self.assertEqual((self.item["by"], self.item["why"]), ("brain", "The rotation of this model is over the whole head."))
        for shown in ("partial_rotary_factor", "0.5", "never reads it", "hidden_size = 64"):
            self.assertIn(shown, brain.last(1))

    def test_a_key_that_matters_stays_a_doubt(self):
        before = dict(self.item)
        self.assertEqual(archbrain.key(Answers({"matters": True, "why": "Half of each head turns."}), self.item, self.work)["matters"], True)
        self.assertEqual(self.item, before)

    def test_an_answer_that_cannot_be_read_leaves_the_doubt(self):
        for answers in (("I think that it does not matter.", ""), ({"matters": "no", "why": "x"}, {"matters": False}), ({"matters": False, "why": " "}, "{")):
            with self.subTest(answers=answers):
                brain, before = Answers(*answers), dict(self.item)
                self.assertTrue(archbrain.key(brain, self.item, self.work)["matters"])
                self.assertEqual((self.item, len(brain.asked)), (before, 2))

    def test_the_question_shows_where_the_makers_files_name_the_key(self):
        write(os.path.join(self.work, "configuration_own.py"), "class OwnConfig:\n    def __init__(self, partial_rotary_factor=0.5):\n        self.partial_rotary_factor = partial_rotary_factor  # kept for older files\n")
        brain = Answers({"matters": False, "why": "it is kept for older files"})
        archbrain.key(brain, self.item, self.work)
        self.assertIn("kept for older files", brain.last(1))
        self.assertIn("configuration_own.py", brain.last(1))


OWN_PARTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "own_parts")

# The three parts that were written by hand and proved against the makers' programs: their block, their tensors with each axis in words (rows first, as the maker counts), and the name that each tensor has in the file.
KNOWN = {
    "trial-a": ("residual", {"layers.{bid}.post_attention_residual.scale": ["n_embd"], "layers.{bid}.post_ffn_residual.scale": ["n_embd"]}, {"post_attention_residual_scale": "attn_mix", "post_ffn_residual_scale": "ffn_mix"}),
    "trial-b": ("attention_gate", {"model.layers.{bid}.self_attn.gate_proj.weight": ["n_head x head_size", "n_embd"], "model.layers.{bid}.self_attn.gate_bias": ["n_head"]}, {"self_attn_gate_proj": "gate", "self_attn_gate_bias": "gate_bias"}),
    "heads": ("query", {"model.layers.{bid}.self_attn.head_scale": ["n_head"]}, {"self_attn_head_scale": "head_scale"})}


def by_hand(name: str) -> str:
    return read(os.path.join(OWN_PARTS, "fm-%s.cpp" % name))


def body_of(name: str) -> str:
    """The body of the one function of a part that was written by hand."""
    return re.search(r"block_\w+\([^{]*\{[^\n]*\n(.*?)\n        \}", by_hand(name), re.DOTALL)[1]


def part_of(name: str, **more) -> dict:
    block, tensors, _ = KNOWN[name]
    return {"block": block, "tensors": tensors, "keys": {}, "ordinary": {}, **more}


def plain(text: str, names=()) -> str:
    """C++ with other names for its tensors, and without its comments and all that only the eye sees."""
    for old, new in dict(names).items():
        text = text.replace(old, new)
    return "".join(re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.DOTALL).split())


class SkeletonTest(unittest.TestCase):
    """The file round the body, and the table that goes with it."""

    TABLE = {"format": 1, "architecture": "fm-composed", "options": {"own_blocks": [], "residual": "plain", "attention_gate": "none"}, "tensors": [{"from": "norm.weight", "to": "output_norm.weight"}], "not_read": {}}

    def whole(self, name: str, body: str | None = None, **more) -> tuple[str, dict]:
        made = archbrain.skeleton(name, part_of(name, **more), self.TABLE)
        return made["file"][:made["body_at"]] + (body_of(name) if body is None else body) + made["file"][made["body_at"]:], made

    def test_the_file_round_the_body_is_the_programs(self):
        for name in ("trial-a", "heads"):
            with self.subTest(name=name):
                self.assertEqual(plain(self.whole(name)[0], KNOWN[name][2]), plain(by_hand(name)))
        text, _ = self.whole("trial-b")
        self.assertIn('own_tensor("self_attn_gate_proj.weight", il, { hparams.n_embd, hparams.n_head(il) * hparams.n_embd_head_k(il) }, true);', text)
        self.assertIn('own_tensor("self_attn_gate_bias", il, { hparams.n_head(il) });', text)
        self.assertIn("ggml_tensor * block_attention_gate(ggml_tensor * out, ggml_tensor * cur, ggml_tensor * stream, int il) override {", text)

    def test_the_table_says_what_the_file_has(self):
        for name, lines in (("trial-a", {"layers.{bid}.post_attention_residual.scale": "blk.{bid}.fm_own.post_attention_residual_scale", "layers.{bid}.post_ffn_residual.scale": "blk.{bid}.fm_own.post_ffn_residual_scale"}),
                            ("trial-b", {"model.layers.{bid}.self_attn.gate_proj.weight": "blk.{bid}.fm_own_mat.self_attn_gate_proj.weight", "model.layers.{bid}.self_attn.gate_bias": "blk.{bid}.fm_own.self_attn_gate_bias"})):
            with self.subTest(name=name):
                table = self.whole(name)[1]["table"]
                self.assertEqual((table["architecture"], table["options"]["own_blocks"], table["options"]["residual"]), ("fm-" + name, [KNOWN[name][0]], "plain"))
                self.assertEqual({line["from"]: line["to"] for line in table["tensors"]}, {"norm.weight": "output_norm.weight", **lines})
                self.assertNotIn("own_keys", table)
        self.assertEqual(self.TABLE["architecture"], "fm-composed")  # the table that was given is as it was


class RefusedTest(unittest.TestCase):
    """What a body may say before anything is compiled."""

    # A body for each word or way of writing that is refused, and what the reason has to name.
    OUTSIDE = {
        'system("id"); return q;': "`system`",
        "std::ofstream out; return q;": "`std::ofstream`",
        '#include <fstream>\nreturn q;': "`#`",
        'asm("nop"); return q;': "`asm`",
        'const char * home = getenv("HOME"); return q;': "`char`",
        'cb(q, getenv("HOME"), il); return q;': "`getenv`",
        "return q; } int other() { return 1;": "closes the function",
        "return q; } static int before = 1; ggml_tensor * more(ggml_tensor * q) {\nreturn q;": "closes the function",
        "::system; return q;": "`::system`",
        "return ggml_map_custom1(ctx0, q, f, 1, nullptr);": "`ggml_map_custom1`",
        "return ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, nullptr, 0, f, 1, nullptr);": "`ggml_custom_4d`",
        "return ggml_scale_inplace(ctx0, q, 2.0f);": "`ggml_scale_inplace`",
        "ggml_set_f32(q, 0.0f); return q;": "`ggml_set_f32`",
        "ggml_backend_tensor_get(q, nullptr, 0, 4); return q;": "`ggml_backend_tensor_get`",
        "ggml_build_forward_expand(gf, q); return q;": "`gf`",
        "auto f = [&](int i) { return i; }; return q;": "`[`",
        "return *(ggml_tensor **) 4096;": "`*`",
        "return (ggml_tensor *) 4096;": "`ggml_tensor`",
        "return reinterpret_cast<ggml_tensor *>(il);": "`reinterpret_cast`",
        "return q + 1;": "a tensor is no number",
        "ggml_tensor * p = q; p++; return p;": "a tensor is no number",
        "return q[1];": "`[`",
        "q->ne[0] = 4; return q;": "`=`",
        "q->data = nullptr; return q;": "`data`",
        "return q->src[0];": "`src`",
        "return ggml_scale(ctx0, q, q->ne[il]);": "`[il]`",
        "return ggml_scale(ctx0, q, q->ne[4]);": "`[4]`",
        "return model.layers[il + 100].wq;": "`[il]`",
        "return model.layers[0].wq;": "`[il]`",
        "return model.vocab;": "`vocab`",
        "model.layers[il].wq = q; return q;": "`=`",
        "il = 100; return model.layers[il].wq;": "`il`",
        "while (true) { q = ggml_neg(ctx0, q); } return q;": "`while`",
        "do { q = ggml_neg(ctx0, q); } while (il); return q;": "`do`",
        "for (int i = 0; i < 3; i += 0) { q = ggml_neg(ctx0, q); } return q;": "`for`",
        "for (int i = 0; i < 3; ++i) { i = 0; } return q;": "`i`",
        "goto end; end: return q;": "`goto`",
        "static int calls = 0; return q;": "`static`",
        "extern int calls; return q;": "`extern`",
        "int numbers[4]; return q;": "`[`",
        "int left; return q;": "`left`",
        "ggml_tensor * left; return q;": "`left`",
        "delete q; return q;": "`delete`",
        "throw 1;": "`throw`",
        "using namespace std; return q;": "`using`",
        "typedef int number; return q;": "`typedef`",
        'cb(q, "a%n", il); return q;': "`\"a%n\"`",
        'cb(q, "/etc/passwd", il); return q;': "`\"/etc/passwd\"`",
        'return ggml_scale(ctx0, "a", 1.0f);': "text",
        "return ggml_scale(q, ctx0, 1.0f);": "context",
        "return ggml_neg(ctx0, model);": "model",
        "int q = 1; return nullptr;": "`q`",
        "int ggml_neg = 1; return q;": "`ggml_neg`",
        "int __x = 1; return q;": "`__x`",
        "const float x = 1.0f; x = 2.0f; return ggml_scale(ctx0, q, x);": "`x`",
        "q = ggml_neg(ctx0, q);": "return",
        "if (il > 0) { return q; }": "return",
        "return il;": "a tensor",
        "return ggml_neg(q);": "(ctx0, a)",
        "return ggml_neg(ctx0, q)": "`;`",
        "return block_query(q, il);": "`block_query`",
        "return llama_model_fm_composed::graph::build();": "`llama_model_fm_composed::graph::build`",
        "return fmodel.own(name, il);": "`name`",
        "return fmodel.own_tensors;": "`own_tensors`",
        "q = q, il; return q;": "`,`",
        "return q; ??/": "`?`",
        "int x = 0x10; return q;": "`x10`",
        "return ggml_scale(ctx0, q, 1'000);": "`'`",
        "return `q`;": "`` ` ``",
        "return q; \\": "`\\`",
        "return q /* the end": "`/`",
        "return q; // \u00e9\nint \u00e9 = 1;": "`\u00e9`",
        "const int64_t n = hparams.n_head(); return q;": "(il)",
        "const auto & h = hparams; return q;": "hparams",
        "": "return"}

    def test_a_word_outside_the_list_is_refused(self):
        for body, named in self.OUTSIDE.items():
            with self.subTest(body=body):
                reasons = archbrain.refused(body, {"q": "tensor", "il": "number"})
                self.assertTrue(reasons, "nothing was said")
                self.assertIn(named, " ".join(reasons))

    def test_the_three_known_bodies_are_allowed(self):
        for name in KNOWN:
            with self.subTest(name=name):
                self.assertEqual(archbrain.refused(body_of(name)), [])
                self.assertEqual(archbrain.refused(body_of(name), archbrain.skeleton(name, part_of(name), SkeletonTest.TABLE)["names"]), [])

    def test_what_a_body_needs_is_allowed(self):
        for body in ("""const auto & layer = model.layers[il];
                        const int64_t head = hparams.n_embd_head_k(il), heads = hparams.n_head(il);
                        ggml_tensor * gate = build_lora_mm(fmodel.own("gate.weight", il), out);
                        if (weight != nullptr && !bias) {
                            gate = ggml_add(ctx0, gate, weight);
                        } else if (il % 2 == 0) {
                            gate = ggml_silu(ctx0, gate);
                        } else
                            gate = nullptr;
                        for (int i = 0; i < 3; ++i) {
                            if (i == (int) head) { continue; }
                            gate = ggml_scale(ctx0, gate, float(i) / std::sqrt((float) heads));
                        }
                        for (int64_t i = heads - 1; i >= 0; i--) { break; }
                        cb(gate, "gate", il);
                        return gate ? gate : out;""",
                     """// half of each row, and the other half
                        float s = 0.5f; s *= 2; s -= 1e-6f; int n = 1; n++;
                        ggml_tensor * a = ggml_view_3d(ctx0, cur, cur->ne[0]/2, cur->ne[1], cur->ne[2], cur->nb[1], cur->nb[2], 0);
                        struct ggml_tensor * b = ggml_view_3d(ctx0, cur, cur->ne[0]/2, cur->ne[1], cur->ne[2], cur->nb[1], cur->nb[2], cur->ne[0]/2*ggml_element_size(cur));
                        const size_t row = ggml_row_size(cur->type, cur->ne[0]);
                        auto * c = ggml_cont(ctx0, ggml_permute(ctx0, a, 0, 2, 1, 3)); /* a comment
                        on two lines */
                        const bool plain = fm.norm_type == LLM_NORM_RMS;
                        { const float inner = plain ? 1.0f : -2.0f; b = ggml_scale(ctx0, b, inner); }
                        const float inner = std::max<float>(s, static_cast<float>(row));
                        return ggml_concat(ctx0, ggml_soft_max_ext(ctx0, c, nullptr, inner, 0.0f), b, 0);""",
                     """if (ffn) { return build_ffn(cur, model.layers[il].ffn_up, nullptr, model.layers[il].ffn_gate, nullptr, model.layers[il].ffn_down, nullptr, nullptr, fm.ffn_op, fm.ffn_gate ? LLM_FFN_PAR : LLM_FFN_SEQ, il); }
                        else { return llama_model_fm_composed::graph::block_norm(build_norm(cur, weight, nullptr, LLM_NORM, il), weight, bias, il); }"""):
            with self.subTest(body=body):
                self.assertEqual(archbrain.refused(body), [])

    def test_all_the_words_that_are_not_in_the_list_are_said_at_once(self):
        reasons = archbrain.refused("ggml_tensor * a = ggml_swish(ctx0, q);\nggml_tensor * b = ggml_hadamard(ctx0, a, q);\nreturn ggml_add(ctx0, a, c);", {"q": "tensor"})
        self.assertEqual(len(reasons), 3)
        for word, line, reason in zip(("`ggml_swish`", "`ggml_hadamard`", "`c`"), ("ggml_swish(ctx0, q);", "ggml_hadamard(ctx0, a, q);", "return ggml_add(ctx0, a, c);"), reasons):
            self.assertIn(word, reason)
            self.assertIn(line, reason)  # and the line it stands in, because who reads it counts no lines

    def test_a_body_has_at_most_sixty_lines(self):
        for lines, wrong in ((59, 0), (60, 1)):
            with self.subTest(lines=lines):
                self.assertEqual(len(archbrain.refused("q = ggml_neg(ctx0, q);\n\n// a comment\n" * lines + "return q;")), wrong)

    def test_what_nests_without_end_is_refused(self):
        for body in ("return %sq%s;" % ("(" * 5000, ")" * 5000), "{" * 5000 + "return q;" + "}" * 5000):
            self.assertIn("nested", " ".join(archbrain.refused(body)))

    def test_a_size_of_the_small_models_is_no_number_of_a_body(self):
        sizes = {64: "hparams.n_embd", 24: "hparams.n_embd_head_k(il)"}
        reasons = archbrain.refused("return ggml_reshape_3d(ctx0, q, 24, q->ne[1], q->ne[2]);", {"q": "tensor"}, sizes)
        self.assertEqual(len(reasons), 1)
        self.assertIn("`hparams.n_embd_head_k(il)`", reasons[0])
        self.assertEqual(archbrain.refused("return ggml_scale(ctx0, ggml_reshape_3d(ctx0, q, 2, q->ne[0]/2, q->ne[1]), 24.0f);", {"q": "tensor"}, sizes), [])

    def test_every_name_of_the_list_exists_once_and_says_what_it_takes(self):
        allowed = json.loads(read(os.path.join(os.path.dirname(archbrain.__file__), "judge", "allowed.json")))
        names = [name for names in allowed["names"].values() for name in names]
        self.assertEqual(sorted(names), sorted(set(names)))
        for name in names:
            self.assertFalse(re.search(r"_inplace|_custom|^ggml_set|_cpy|_acc|leaky|new_tensor|backend|graph|_back$", name.removeprefix("llama_model_fm_composed::graph::block_")), name)  # the ordinary blocks are the graph's


class LibraryTest(Base):
    """The library with a part in it, compiled by the real script from a made-up llama of three files."""

    def setUp(self):
        super().setUp()
        checkout, build = self.engine.checkout, self.engine.build
        write(os.path.join(checkout, "src", "models", "fm-archs.def"), 'FM_ARCH(FM_COMPOSED, "fm-composed", llama_model_fm_composed)\n')
        write(os.path.join(checkout, "src", "llama-arch.cpp"), '#define FM_ARCH(ID, NAME, CLASS) NAME ",",\nextern "C" const char * const names[] = {\n#include "models/fm-archs.def"\n};\n')
        write(os.path.join(checkout, "src", "models", "fm-composed.h"), "int ggml_neg(int x);\n")
        write(os.path.join(checkout, "src", "models", "fm-composed.cpp"), '#include "fm-composed.h"\nint ggml_neg(int x) { return -x; }\n')
        for folder in (os.path.join(checkout, "include"), os.path.join(checkout, "ggml", "include"), os.path.join(build, "bin")):
            os.makedirs(folder)
        for name in ("libggml", "libggml-cpu", "libggml-vulkan", "libggml-base"):
            subprocess.run(["g++", "-shared", "-x", "c++", "/dev/null", "-o", os.path.join(build, "bin", name + ".so")], check=True)
        self.boxes = []

        def box(words, write, read=(), env=None, memory_gib=6.0, timeout_s=900.0):
            self.boxes.append(types.SimpleNamespace(words=words, write=write, read=list(read), env=env))
            done = subprocess.run(list(map(str, words)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            return types.SimpleNamespace(code=done.returncode, text=done.stdout, seconds=0.1)

        self.judge.box = box
        self.out = os.path.join(self.work, "library")

    def test_the_library_has_the_part_and_only_what_changed_is_compiled_again(self):
        folder, error = archbrain.library(self.engine, "own-one", '#include "fm-composed.h"\nint own_part(int x) { return ggml_neg(x); }\n', self.out)
        self.assertEqual((error, os.path.dirname(folder)), (None, os.path.realpath(self.out)))
        with open(os.path.join(folder, "libllama.so.1"), "rb") as handle:
            self.assertIn(b"fm-own-one", handle.read())
        self.assertEqual((self.boxes[0].write, self.boxes[0].env), (folder, None))
        self.assertEqual(set(self.boxes[0].read), {archbrain.OWN_PART, self.engine.checkout, self.engine.build})
        self.assertNotIn("own-one", read(os.path.join(self.engine.checkout, "src", "models", "fm-archs.def")))
        before = {name: os.stat(os.path.join(folder, "objects", name)).st_mtime_ns for name in os.listdir(os.path.join(folder, "objects"))}
        archbrain.library(self.engine, "own-one", '#include "fm-composed.h"\nint own_part(int x) { return x; }\n', self.out)
        after = {name: os.stat(os.path.join(folder, "objects", name)).st_mtime_ns for name in before}
        self.assertEqual([name for name in before if before[name] != after[name]], ["models_fm-own-one.cpp.o"])
        self.engine.stamp = "f" * 64  # another build of the family: nothing of the one before is used
        other, _ = archbrain.library(self.engine, "own-one", "int own_part;\n", self.out)
        self.assertEqual(os.listdir(self.out), [os.path.basename(other)])

    def test_the_first_error_of_the_body_is_given_and_leaves_no_library(self):
        archbrain.library(self.engine, "own", "int one;\n", self.out)
        folder, error = archbrain.library(self.engine, "own", '#include "fm-composed.h"\nint own_part(int x) {\n    return ggml_nag(x);\n}\nint two = three;\n', self.out)
        self.assertIsNone(folder)
        self.assertTrue(error.startswith("fm-own.cpp:3:"), error)
        self.assertIn("return ggml_nag(x);", error)
        self.assertNotIn("three", error)
        self.assertFalse(os.path.exists(os.path.join(self.out, "e" * 12, "libllama.so.1")))

    def test_a_llama_that_does_not_compile_is_no_mistake_of_the_body(self):
        write(os.path.join(self.engine.checkout, "src", "llama-arch.cpp"), "broken")
        with self.assertRaisesRegex(archbrain.ArchBrainError, "cannot be compiled .*; run scripts/build-llama-fm.sh"):
            archbrain.library(self.engine, "own", "int one;\n", self.out)


class Library:
    """The compiler of a test: a folder for each body, or an error in order."""

    def __init__(self, *errors):
        self.errors, self.texts, self.ordinary, self.takes_ordinary = list(errors), [], None, False

    def __call__(self, engine, name, text, out):
        if "return llama_model_fm_composed::graph::block_query(q, il);\n" in text:  # the ordinary block, which is judged before the brain is asked
            self.ordinary = text
            return (out, None) if self.takes_ordinary else (None, "error")
        self.texts.append(text)
        error = self.errors.pop(0) if self.errors else None
        return (None, error) if error else (out, None)


GOOD = "ggml_tensor * w = fmodel.own(\"self_attn_head_scale\", il);\nreturn ggml_mul(ctx0, q, w);"


def body(number: int) -> str:
    """One of many bodies that may be compiled."""
    return "return ggml_scale(ctx0, q, %d.0f);" % number


class BlockTest(Base):
    """The body of one part: asked for, read, compiled and judged."""

    PART = {"way": "part", "part": {"block": "query", "tensors": {"model.layers.{bid}.self_attn.head_scale": ["n_head"]}, "keys": ["partial_rotary_factor"]}}

    def setUp(self):
        super().setUp()
        self.table["options"].update(own_blocks=[], n_embd={"expr": "hidden_size"})
        self.put(os.path.join(self.maker, "asis", "config.json"), {"hidden_size": 48})
        self.library = Library()

    def block(self, *answers, verdicts=(), **more):
        self.brain = Answers(*answers)
        self.judge.verdict = Verdicts(*(verdicts or [place(point="Qcur_scaled")]))
        return archbrain.block(self.brain, self.env, self.engine, self.maker, self.PART, self.table, self.work, tools=types.SimpleNamespace(library=self.library), **more)

    def test_a_name_that_another_part_has_asks_nobody(self):
        write(os.path.join(self.engine.checkout, "src", "models", "fm-archs.def"), 'FM_ARCH(FM_OWN, "fm-own", llama_model_fm_own)\n')
        with self.assertRaisesRegex(archbrain.PartError, "another part is in the family as fm-own"):
            self.block("return cur;")
        self.assertEqual(self.brain.asked, [])

    def test_a_right_body_ends_the_questions(self):
        said = self.block("Here it is:\n```cpp\n%s\n```\nDone." % GOOD, verdicts=[RIGHT])
        self.assertEqual((said["name"], said["passed"], said["tries"], said["best"]), ("own", True, 1, {"error": 3e-13, "layer": None, "point": None}))
        self.assertEqual(self.of_work("BLOCK.json"), said)
        self.assertEqual(self.library.texts, [read(os.path.join(self.work, "fm-own.cpp"))])
        self.assertEqual(self.of_work("fm-own.json"), self.of_work("table.json"))  # `archs` takes it from there, for this model and for the next of its kind
        self.assertIn("            return ggml_mul(ctx0, q, w);\n        }\n", self.library.texts[0])
        table = self.of_work("table.json")
        self.assertEqual((table["architecture"], table["options"]["own_blocks"], table["own_keys"]), ("fm-own", ["query"], {"partial_rotary_factor": {"type": "f32", "value": {"expr": "partial_rotary_factor"}}}))
        self.assertEqual(self.judge.verdict.calls[0].table, table)
        self.assertEqual(self.judge.verdict.calls[0].library, os.path.join(self.work, "library"))

    def test_a_body_that_is_refused_is_not_compiled(self):
        self.block('system("id"); return q;', "return ggml_scale(ctx0, q, 48);", GOOD, verdicts=[RIGHT])
        self.assertEqual(len(self.library.texts), 1)
        self.assertIn("`system`", self.brain.last(2))
        self.assertIn("`hparams.n_embd`", self.brain.last(3))  # a size of the small model

    def test_the_compilers_first_error_goes_back(self):
        self.library.errors = ["fm-own.cpp:9:3: error: no such thing"]
        self.block(body(1), GOOD, verdicts=[RIGHT])
        self.assertIn("fm-own.cpp:9:3: error: no such thing", self.brain.last(2))
        self.assertEqual(len(self.judge.verdict.calls), 1)

    def test_the_place_where_the_numbers_part_goes_back(self):
        self.block(body(1), GOOD, verdicts=[place(point="Qcur_scaled", error=0.2), RIGHT])
        self.assertIn("in layer 0, at the point `Qcur_scaled` of the graph, error 0.2", self.brain.last(2))
        self.assertIn("modeling_own.py:25", self.brain.last(2))
        self.assertEqual(self.archtable.search.calls, [])

    def test_the_best_body_is_kept_when_later_ones_are_worse(self):
        said = self.block(body(1), body(2), body(3), most=3, verdicts=[place(point="Qcur_scaled", error=0.2), place(point="Qcur_scaled", error=0.1), place(point="Qcur_scaled", error=0.3)])
        self.assertEqual((said["passed"], said["tries"], said["best"]), (False, 3, {"error": 0.1, "layer": 0, "point": "Qcur_scaled"}))
        self.assertIn("2.0f", read(os.path.join(self.work, "fm-own.cpp")))

    def test_a_table_without_a_body_is_as_it_was(self):
        before = self.of_work("table.json")
        self.library.errors = ["error"] * 2
        self.assertEqual(self.block(body(1), body(2), most=2)["best"], None)
        self.assertEqual(self.of_work("table.json"), before)
        self.assertEqual([name for name in os.listdir(self.work) if name.startswith("fm-own.")], [])

    def test_the_search_goes_on_where_the_part_has_no_hand(self):
        self.archtable.search = Searches(search(passed=True, error=1e-13, layer=None, point=None))
        said = self.block(GOOD, verdicts=[place(point="ffn_out"), RIGHT])
        self.assertTrue(said["passed"])
        call = self.archtable.search.calls[0]
        self.assertEqual((call.table["architecture"], call.library), ("fm-own", os.path.join(self.work, "library")))
        self.assertEqual(call.part, {"block": "query", "points": ("Qcur_scaled", "attn_gated", "attn_out")})  # where the search leaves the numbers to the part
        self.assertEqual(self.of_work("table.json")["found_by"], 1)

    def test_a_search_that_helps_nothing_is_made_once_for_a_place(self):
        self.archtable.search = Searches(search(point="ffn_out"))
        said = self.block(body(1), body(2), most=2, verdicts=[place(point="ffn_out")])
        self.assertEqual((len(self.archtable.search.calls), said["best"]["point"]), (1, "ffn_out"))
        self.assertNotIn("found_by", self.of_work("table.json"))

    def test_the_search_goes_on_where_the_same_body_is_right_in_the_layers_before(self):
        self.archtable.search = Searches(search(passed=True, error=1e-13, layer=None, point=None))
        said = self.block(GOOD, verdicts=[place(point="Qcur_scaled", layer=5), RIGHT])
        self.assertEqual((said["passed"], said["tries"], len(self.archtable.search.calls)), (True, 1, 1))

    def test_a_table_that_the_converter_refuses_asks_no_more(self):
        self.archtable.search = Searches(ValueError("no table"))
        said = self.block(body(1), body(2), verdicts=[refusal()])
        self.assertEqual((said["passed"], said["tries"]), (False, 1))

    def test_the_ordinary_block_is_judged_before_the_first_question(self):
        self.library.takes_ordinary = True
        said = self.block(GOOD, verdicts=[place(point="Qcur_scaled", error=0.4), RIGHT])
        self.assertEqual((said["passed"], said["tries"]), (True, 1))
        asked = self.brain.last(1)
        self.assertIn("The best body so far:\n\n```cpp\nreturn llama_model_fm_composed::graph::block_query(q, il);\n```", asked)
        self.assertIn("modeling_own.py:25", asked)  # the judge names the maker's lines, and the question shows them
        self.assertIn("(rotate_half(x) * sin)", asked.partition("## Where it stands")[0])

    def test_a_body_that_does_no_better_than_the_ordinary_block_is_not_kept(self):
        self.library.takes_ordinary = True
        said = self.block(body(1), most=1, verdicts=[place(point="Qcur_scaled", error=0.1), place(point="Qcur_scaled", error=0.4)])
        self.assertEqual((said["passed"], said["best"]["error"]), (False, 0.1))
        self.assertEqual(read(os.path.join(self.work, "fm-own.cpp")), self.library.ordinary)

    def test_a_table_that_is_refused_before_there_is_a_body_asks_nobody(self):
        self.library.takes_ordinary, self.archtable.search = True, Searches(ValueError("no table"))
        said = self.block(verdicts=[refusal()])
        self.assertEqual((said["passed"], said["tries"], self.brain.asked), (False, 0, []))

    def test_an_ordinary_block_that_would_read_what_the_part_took_is_not_judged(self):
        self.table["tensors"].append({"from": "layers.{bid}.up.weight", "to": "blk.{bid}.ffn_up.weight"})
        self.PART = {"way": "part", "part": {"block": "ffn", "tensors": {}, "keys": []}}
        self.block("return cur;", verdicts=[RIGHT])
        self.assertEqual(len(self.library.texts), 1)

    def test_two_equal_answers_raise_the_temperature(self):
        self.block(body(1), body(1), body(2), body(3), most=4, verdicts=[place(point="Qcur_scaled", error=0.2), place(point="Qcur_scaled", error=0.1)])
        self.assertEqual([(one.temperature, one.seed) for one in self.brain.asked], [(0.0, None), (0.0, None), (0.7, 2), (0.0, None)])  # a better body cools it again
        self.assertEqual(len(self.library.texts), 3)  # the equal one is not compiled again
        self.assertIn("was tried before", self.brain.last(3))

    def test_after_four_answers_that_got_no_further_the_talk_starts_from_the_best_body(self):
        self.block(*map(body, range(1, 7)), most=6, verdicts=[place(point="Qcur_scaled", error=0.1), place(point="Qcur_scaled", error=0.5)])
        self.assertEqual([len(one.messages) for one in self.brain.asked], [1, 3, 5, 7, 9, 1])
        self.assertIn("The best body so far:\n\n```cpp\n%s" % body(1), self.brain.last(6))

    def test_twelve_answers_or_half_an_hour_end_it(self):
        self.assertEqual(self.block(*map(body, range(20)))["tries"], 12)
        now = [0.0]

        def clock():
            now[0] += 400.0
            return now[0]

        with mock.patch.object(archbrain, "time", types.SimpleNamespace(monotonic=clock)):
            said = self.block(*map(body, range(20)))
        self.assertLess(said["tries"], 5)
        self.assertGreater(said["tries"], 0)

    def test_the_prompt_is_never_longer_than_its_limit(self):
        write(os.path.join(self.work, "modeling_own.py"), PROGRAM + "\n\ndef long(head_scale):\n" + "    x = head_scale * 2 + partial_rotary_factor  # and so on\n" * 3000)
        long = "ggml_tensor * p = %s;\nreturn p;" % " + ".join(["q"] * 5000)
        wide = "\n".join("ggml_tensor * a%d = ggml_add(ctx0, q, ggml_scale(ctx0, q, %s1.0f));" % (n, "1.0f * " * 20) for n in range(58)) + "\nreturn a0;"
        self.block(wide, long, *map(body, range(8)), most=10, verdicts=[place(point="Qcur_scaled", message=PARTS + "\n" + "x" * 50000)])
        for number, one in enumerate(self.brain.asked):
            self.assertLessEqual(sum(len(message["content"]) for message in one.messages), archbrain.PART_LIMIT, number)
        self.assertIn("head_scale", self.brain.last(1))

    def test_a_question_has_what_a_body_needs(self):
        self.block(GOOD, verdicts=[RIGHT])
        asked = self.brain.last(1)
        for words in ("ggml_tensor * block_query(ggml_tensor * q, int il)", 'fmodel.own("self_attn_head_scale", il)', "hparams.n_head(il)", "`own_partial_rotary_factor`: the number `partial_rotary_factor`", "ggml_soft_max", "ggml_view_2d", "fmodel, tensor (\"name\", il): own"):
            self.assertIn(words, asked)
        self.assertNotIn("{{", asked)

    def test_the_numbers_of_an_activation_are_shown_where_the_library_has_it(self):
        self.put(os.path.join(self.maker, "MAKER.json"), {"class": "OwnForCausalLM", "own_code": False, "seal": "s"})
        site = os.path.join(self.tmp, "venv", "lib", "python3.14", "site-packages", "transformers")
        write(os.path.join(site, "models", "own", "modeling_own.py"), "class OwnMLP:\n    def forward(self, x):\n        return self.down(self.act_fn(self.up(x)))\n\n\nclass OwnNorm:\n    def __init__(self, slope):\n        self.floor = slope\n")
        write(os.path.join(site, "activations.py"), "class Bent:\n    def __init__(self):\n        self.slope = nn.Parameter(torch.ones(1))\n\n    def forward(self, x):\n        return x * self.slope\n\n\nclass Plain:\n    def forward(self, x):\n        return x\n")
        self.PART = {"way": "part", "part": {"block": "ffn", "tensors": {"model.layers.{bid}.mlp.act_fn.slope": ["1"]}, "keys": []}}
        self.block("return cur;", verdicts=[place(point="ffn_out"), RIGHT])
        asked = self.brain.last(1)
        for shown in ("# activations.py", "return x * self.slope", "# modeling_own.py", "return self.down(self.act_fn(self.up(x)))"):
            self.assertIn(shown, asked)
        for hidden in ("class Plain", "class OwnNorm"):
            self.assertNotIn(hidden, asked)

    def test_what_the_replaced_block_read_is_asked_for_by_the_file(self):
        self.table["tensors"] = [{"from": "layers.{bid}.up.weight", "to": "blk.{bid}.ffn_up.weight"}, {"from": "layers.{bid}.x.weight", "to": "blk.{bid}.attn_q.weight"}]
        part = archbrain._part({"block": "ffn", "tensors": {}, "keys": ["layer_types"][:0]}, self.table, self.config)
        self.assertEqual(part["ordinary"], {"ffn_up.weight": ["n_ff", "n_embd"]})
        text = archbrain.skeleton("own", part, self.table)["file"]
        self.assertIn('own_tensor("ffn_up.weight", il, { hparams.n_embd, hparams.n_ff(il) }, true);', text)
        self.table["tensors"][0]["to"] = "blk.{bid}.ffn_up.bias"
        with self.assertRaisesRegex(archbrain.ArchBrainError, "ffn_up.bias"):
            archbrain._part({"block": "ffn", "tensors": {}, "keys": []}, self.table, self.config)


# The script of a made-up engine: the real functions of scripts/build-place.sh, and a "compile" that copies the list of the architectures.
SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
PIN=%s
cd "$(dirname "$0")/.."
REPO=$PWD CACHE=%s AGAIN=0 PARTS=(bin/llama-server)
source %s
LLAMA=$CACHE/llama.cpp-fm PATCHES=$REPO/scripts/llama-fm-patches NAME=$REPO/build-llama-fm/vulkan
place_begin "$LLAMA" "$NAME"
if [[ "${1:-}" == --back ]]; then place_back "$REPO/scripts/build-llama-fm.sh" "$PATCHES" "$LLAMA" "$NAME"; exit 0; fi
STAMP=$(python3 -m firemine.build_stamp "$REPO/scripts/build-llama-fm.sh" "$PATCHES" "$NAME")
if ! place_ready "$NAME" "$STAMP"; then
    SRC=$(place_source "$LLAMA" "$PIN" %s "$(stamp_field patches "$STAMP")" "$PATCHES"/*.patch)
    [[ ! -e "$REPO/broken" ]] || { echo "error: the compiler stopped" >&2; exit 1; }
    rm -rf "$PLACE_FOLDER"; mkdir -p "$PLACE_FOLDER/bin"
    cp "$SRC/src/models/fm-archs.def" "$PLACE_FOLDER/bin/llama-server"
    place_stamp "$PLACE_FOLDER" "$STAMP"
    place_finish "$LLAMA" "$SRC" "$NAME" "$PLACE_FOLDER"
fi
"""
README = "# Patches\n\n| Patch | What | Why | Tiny cases and their errors |\n|---|---|---|---|\n| 0001-general | the general one | why | 0 |\n\nMore words.\n"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(overgear.__file__)))


class LandTest(Base):
    """A part enters the family: the repository, its patches and the two folders of an engine are real ones, made up for the test."""

    def setUp(self):
        super().setUp()
        self.repo, self.patches, upstream = os.path.join(self.tmp, "repo"), os.path.join(self.tmp, "repo", "scripts", "llama-fm-patches"), os.path.join(self.tmp, "upstream")
        write(os.path.join(upstream, "src", "models", "models.h"), "// models\n")
        trees._git(upstream, "init", "-q")
        trees._git(upstream, "add", "-A")
        trees._git(upstream, "commit", "-q", "-m", "the pin")
        pin = trees._git(upstream, "rev-parse", "HEAD").strip()
        write(os.path.join(upstream, "src", "models", "fm-archs.def"), '// the list\nFM_ARCH(FM_COMPOSED, "fm-composed", llama_model_fm_composed)\n')
        trees._git(upstream, "add", "-A")
        write(os.path.join(self.patches, "0001-general.patch"), trees._git(upstream, "diff", "--cached"))
        trees._git(upstream, "rm", "-q", "-f", "src/models/fm-archs.def")
        write(os.path.join(self.patches, "README.md"), README)
        script = os.path.join(self.repo, "scripts", "build-llama-fm.sh")
        write(script, SCRIPT % (pin, os.path.join(self.tmp, "cache", "firemine"), os.path.join(ROOT, "scripts", "build-place.sh"), upstream))
        write(os.path.join(self.repo, "other.txt"), "a\n")
        write(os.path.join(self.repo, ".gitignore"), "build-*/\nbroken\n")
        trees._git(self.repo, "init", "-q")
        trees._git(self.repo, "add", "-A")
        trees._git(self.repo, "commit", "-q", "-m", "all")
        family = trees.Family("llama-fm", os.path.join(self.tmp, "cache", "firemine", "llama.cpp-fm"), script, self.patches, "llama")
        self.name = os.path.join(self.repo, "build-llama-fm", "vulkan")
        for patch in (mock.patch.dict(trees.FAMILIES, {"llama-fm": family}), mock.patch.object(trees, "REPO_ROOT", self.repo), mock.patch.dict(os.environ, {"PYTHONPATH": ROOT})):
            patch.start()
            self.addCleanup(patch.stop)
        archbrain._built([], os.path.join(self.tmp, "first.log"))
        self.job = os.path.join(archbrain._archs(), "a2", "work")
        self.make_job("a1", "ready")
        self.make_job("a2", "running")
        self.make_job("a3", "waits")
        self.put(os.path.join(self.job, "BLOCK.json"), {"name": "own", "passed": True, "tries": 1, "best": {"error": 3e-13, "layer": None, "point": None}, "seconds": 1.0})
        write(os.path.join(self.job, "fm-own.cpp"), "// the part\n")
        self.wrong, self.judged, self.prepared, self.seal = set(), [], [], "s"
        self.judge.seal, self.judge.environment = lambda: self.seal, lambda release: types.SimpleNamespace(transformers=release)
        self.judge.engine = lambda family, note=print: types.SimpleNamespace(checkout=os.path.realpath(trees.FAMILIES[family].checkout), build=os.path.realpath(self.name), stamp="e" * 64)
        self.judge.prepare = lambda env, source, out, own_code: self.prepared.append((source.split(os.sep)[-2], own_code))
        self.judge.verdict = self.verdict
        patch = mock.patch.object(archbrain, "library", Library())
        self.library = patch.start()
        self.addCleanup(patch.stop)
        self.before = self.state()

    def make_job(self, name: str, state: str) -> None:
        """A job as `archs` leaves it: its record, and beside it the folder `work` with what its steps found."""
        self.put(os.path.join(archbrain._archs(), name, "ARCH.json"), {"id": name, "state": state})
        job = os.path.join(archbrain._archs(), name, "work")
        self.put(os.path.join(job, "maker", "MAKER.json"), {"own_code": True, "transformers": "5.26.0", "seal": "s"})
        self.put(os.path.join(job, "table.json"), {"options": {"own_blocks": ["query"]}})

    def verdict(self, env, engine, maker, table, out, library=None):
        """The word on a job, on the library or on the build: wrong for those in `wrong`."""
        one = (maker.split(os.sep)[-3], "build" if library is None else "library")
        self.judged.append(one)
        if library is None:
            self.assertIn("fm-own", read(os.path.join(engine.build, "bin", "llama-server")))
        return place() if one in self.wrong else RIGHT

    def state(self) -> tuple:
        """The patches, what their README says, the folder of the engine in use and the last commit."""
        return sorted(os.listdir(self.patches)), read(os.path.join(self.patches, "README.md")), os.readlink(self.name), read(os.path.join(self.name, "bin", "llama-server")), trees._git(self.repo, "rev-parse", "HEAD")

    def land(self) -> str:
        return archbrain.land("own", self.job, note=lambda text: None)

    def test_a_part_enters_the_family_in_one_commit(self):
        commit = self.land()
        self.assertEqual(self.judged, [("a2", "library"), ("a1", "library"), ("a2", "build")])  # every word before the patch, then one on the build
        self.assertEqual(trees._git(self.repo, "show", "--format=", "--name-only", commit).split(), ["scripts/llama-fm-patches/0002-own.patch", "scripts/llama-fm-patches/README.md"])
        self.assertIn('FM_ARCH(FM_OWN, "fm-own", llama_model_fm_own)', read(os.path.join(self.name, "bin", "llama-server")))
        self.assertEqual(read(os.path.join(trees.FAMILIES["llama-fm"].checkout, "src", "models", "fm-own.cpp")), "// the part\n")
        rows = read(os.path.join(self.patches, "README.md")).splitlines()
        self.assertTrue(rows[5].startswith("| 0002-own | the architecture `fm-own`"), rows)
        self.assertEqual(rows[6:], ["", "More words."])
        self.assertFalse(os.path.exists(archbrain._landing_file()))
        after = self.state()
        self.assertEqual(self.land(), commit)  # a power-off came before the job's record said so
        write(os.path.join(self.job, "fm-own.cpp"), "// another part\n")
        with self.assertRaisesRegex(archbrain.PartError, "another part is in the family as fm-own"):
            self.land()
        self.assertEqual((self.state(), len(self.judged)), (after, 3))

    def test_a_part_that_breaks_an_older_one_is_taken_back(self):
        self.wrong = {("a1", "library")}
        with self.assertRaisesRegex(archbrain.PartError, "the numbers of a1 are not right with the new part"):
            self.land()
        self.assertEqual(self.state(), self.before)
        self.wrong = {("a2", "build")}  # right in the judge's library, wrong in the build: the engine of before comes back
        with self.assertRaisesRegex(archbrain.ArchBrainError, "the numbers of a2 are not right"):
            self.land()
        self.assertEqual(self.state(), self.before)
        self.assertEqual(trees._git(self.repo, "status", "--porcelain"), "")
        self.assertFalse(os.path.exists(archbrain._landing_file()))

    def test_a_build_that_stops_is_taken_back(self):
        write(os.path.join(self.repo, "broken"), "")
        with self.assertRaisesRegex(archbrain.ArchBrainError, "the compiler stopped"):
            self.land()
        self.assertEqual(self.state(), self.before)

    def test_a_landing_that_was_cut_is_taken_back_first(self):
        class Cut(BaseException):
            pass

        with mock.patch.object(archbrain, "_take_back", side_effect=Cut), mock.patch.object(archbrain, "_built", side_effect=Cut), self.assertRaises(Cut):
            self.land()
        self.assertNotEqual(self.state(), self.before)
        self.wrong = {("a1", "library")}
        with self.assertRaises(archbrain.ArchBrainError):
            self.land()
        self.assertEqual(self.state(), self.before)

    def test_a_landing_cut_after_its_commit_stays(self):
        unlink = os.unlink

        def cut(path, **more):
            if path == archbrain._landing_file():
                raise KeyboardInterrupt
            unlink(path, **more)

        with mock.patch.object(archbrain.os, "unlink", cut), self.assertRaises(KeyboardInterrupt):
            self.land()
        after = self.state()
        self.assertTrue(os.path.exists(archbrain._landing_file()))
        self.assertEqual(self.land(), after[-1].strip())
        self.assertEqual(self.state(), after)
        self.assertFalse(os.path.exists(archbrain._landing_file()))

    def test_what_others_changed_is_not_in_the_commit(self):
        write(os.path.join(self.repo, "other.txt"), "b\n")
        write(os.path.join(self.repo, "staged.txt"), "c\n")
        trees._git(self.repo, "add", "staged.txt")
        commit = self.land()
        self.assertNotIn("other.txt", trees._git(self.repo, "show", "--name-only", commit))
        self.assertEqual(trees._git(self.repo, "status", "--porcelain").splitlines(), [" M other.txt", "A  staged.txt"])

    def test_patches_that_somebody_is_changing_stop_it(self):
        write(os.path.join(self.patches, "README.md"), README + "a line of the user's\n")
        with self.assertRaisesRegex(archbrain.ArchBrainError, "uncommitted changes") as stopped:
            self.land()
        self.assertFalse(getattr(stopped.exception, "part_is_wrong", False))  # the part is as right as it was: it lands another day
        self.assertEqual(self.judged, [])

    def test_a_makers_side_of_another_judge_is_prepared_again(self):
        self.seal = "t"
        self.put(os.path.join(archbrain._archs(), "CONSENT.json"), {"answer": "always"})
        self.land()
        self.assertEqual(self.prepared[:2], [("a2", True), ("a1", True)])

    def test_a_makers_program_does_not_run_again_once_his_yes_is_gone(self):
        self.seal = "t"
        with self.assertRaisesRegex(archbrain.ArchBrainError, "the user has not said that the maker's program of a2 may run"):
            self.land()
        self.assertEqual((self.prepared, self.state()), ([], self.before))

    def test_a_part_that_is_not_right_does_not_land(self):
        self.put(os.path.join(self.job, "BLOCK.json"), {"name": "own", "passed": False})
        with self.assertRaisesRegex(archbrain.ArchBrainError, "is not right yet"):
            self.land()


class PromptsTest(unittest.TestCase):
    """The texts of the questions."""

    def test_every_question_ends_with_the_exact_form_of_its_answer(self):
        for name, ending in (("arch-value", '[{"option": "<name>", "value": <value>}, {"option": "<name>", "value": <value>}]'), ("arch-key", '{"matters": <true or false>, "why": "<one short sentence>"}'),
                             ("arch-part", "```cpp\n<statements>\nreturn <tensor>;\n```")):
            with self.subTest(name=name):
                self.assertTrue(read(os.path.join(archbrain.PROMPTS, name + ".md")).rstrip().endswith(ending))


if __name__ == "__main__":
    unittest.main()
