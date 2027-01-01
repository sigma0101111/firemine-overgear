"""Tests of `overgear.archfile` and of the rules of `overgear/judge/tokens.py`: the maker's weights become a file whose tokens, first layers and text are judged.

Nothing here needs the makers' environment, an engine or the card. The box of the judge is a stand-in (`Boxes`): it writes the comparison of the tokens with the real script and, for every other program, what that program
would leave. The site is fake_hf.py, the launcher's own matrix counts on the fake machine of test_gate.py (an RX 7900 XTX with 24.1 GB for an engine, 62.5 GiB of RAM with 40 free), and what scores the texts is
fake_ref_tool.py. The real programs: test_judge.py, class `Files`."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unicodedata
import unittest
from collections import namedtuple
from unittest import mock

from overgear import archfile, archjudge, fsio, hf, numerics, series
from overgear.judge import tokens
from tests.launcher import fixtures

from .fake_hf import SHA, FakeHf
from .test_arms import ArmsBase

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE_REF_TOOL = os.path.join(HERE, "fake_ref_tool.py")
REPO = "maker/Flint-Test"
GB = 10**9
DISK = namedtuple("DiskUsage", "total used free")
NAMES = ("italiano", "english", "code", "table", "signs")

# What Flint's maker publishes of its layers: two dense ones, then experts; every fourth one from the second attends to the whole context and has no rotation, the others to a window.
FULL = [0, 1, *range(5, 49, 4)]
FLINT = {"architectures": ["FlintForCausalLM"], "model_type": "flint", "decoder_sparse_step": 1, "eos_token_id": [150001, 150003, 150005, 150018], "head_dim": 128, "hidden_size": 2048, "intermediate_size": 6144,
         "layer_types": ["full_attention" if layer in FULL else "sliding_attention" for layer in range(49)], "max_position_embeddings": 262144, "mlp_only_layers": [0, 1], "moe_intermediate_size": 512,
         "no_rope_layer_indices": FULL, "num_attention_heads": 32, "num_experts": 256, "num_experts_per_tok": 6, "num_hidden_layers": 49, "num_key_value_heads": 4, "sliding_window": 513, "vocab_size": 150144}


def feed_forward(where: str, hidden: int, wide: int, kind: str) -> dict:
    return {"%s.%s_proj.weight" % (where, name): [kind, [hidden, wide] if name == "down" else [wide, hidden]] for name in ("gate", "up", "down")}


def tensors(layers: int, hidden: int, wide: int, experts: int = 0, dense: int = 0, keys: int = 512, vocab: int = 150144, kind: str = "BF16") -> dict:
    """{name: [dtype, shape]} of a model as a maker names its parts: with `experts` of `wide` in every layer after the first `dense`."""
    found = {"model.embed_tokens.weight": [kind, [vocab, hidden]], "lm_head.weight": [kind, [vocab, hidden]], "model.norm.weight": [kind, [hidden]]}
    for layer in range(layers):
        at = "model.layers.%d." % layer
        found.update({at + "self_attn.q_proj.weight": [kind, [hidden, hidden]], at + "self_attn.k_proj.weight": [kind, [keys, hidden]], at + "self_attn.v_proj.weight": [kind, [keys, hidden]],
                      at + "self_attn.o_proj.weight": [kind, [hidden, hidden]], at + "input_layernorm.weight": [kind, [hidden]]})
        if experts and layer >= dense:
            found[at + "mlp.gate.weight"] = [kind, [experts, hidden]]
            for expert in range(experts):
                found.update(feed_forward(at + "mlp.experts.%d" % expert, hidden, wide, kind))
        else:
            found.update(feed_forward(at + "mlp", hidden, 3 * hidden if experts else wide, kind))
    return found


def dense(billions: float, keys: int = 128) -> dict:
    """The tensors of a model of so many billion numbers with no experts, in 40 layers."""
    return tensors(40, 5120, round((billions * 1e9 - 2 * 150144 * 5120) / 40 / 5120 - 2 * 5120 - 2 * keys) // 3, keys=keys)


def source(shapes: dict, files=(), **more) -> dict:
    """The record that `archtable.read_source` keeps of a repository."""
    return {"repo": REPO, "sha": SHA, "model_type": "flint", "files": list(files), "tensors": shapes, "parameters": sum(math.prod(shape) for _, shape in shapes.values()), **more}


class Boxes:
    """The box of the judge: `play` maps the word that tells a program (`maker`, `engine`, `compare` of tokens.py; `cut.py`, `reference`, `convert`, `judge_tool`, `verdict` of the cut; `whole`) to what it does with the words
    of its command, which returns the exit code and the last thing that it says, or nothing for one that ends well. `calls` has every box: that word, its command, what it may write and what it is shown."""

    WORDS = {"judge.py compare": "verdict", "real.py convert": "whole"}

    def __init__(self):
        self.calls, self.play = [], {"compare": self.compare}

    def __call__(self, words, write, read=(), env=None, memory_gib=6.0, timeout_s=900.0):
        words = [str(word) for word in words]
        script = next((at for at, word in enumerate(words) if word.endswith((".py", "judge_tool"))))
        name, command = os.path.basename(words[script]), words[script + 1]
        which = self.WORDS.get("%s %s" % (name, command), command if name in ("tokens.py", "judge.py", "real.py") else name)
        self.calls.append(types.SimpleNamespace(which=which, words=words[script + 1:], write=write, read=list(read), env=env, memory_gib=memory_gib))
        if not os.path.exists(write):
            raise AssertionError("a box can show %s only when it is there" % write)
        code, text = self.play[which](words[script + 1:]) or (0, "")
        return archjudge.Boxed(code, text, 1.0)

    @staticmethod
    def compare(words):
        done = subprocess.run([sys.executable, "-I", "-B", tokens.__file__, *words], capture_output=True, text=True)
        return done.returncode, done.stderr

    def of(self, which: str) -> list:
        return [call for call in self.calls if call.which == which]


class ArchFileBase(ArmsBase):
    """A job of `overgear arch` on the fake machine, with the folder of the maker's side, an engine that is not there and every program that needs one played."""

    def setUp(self):
        super().setUp()
        self.job, self.models = os.path.join(self.work, "job"), os.path.join(self.work, "models")
        self.maker, self.folder = os.path.join(self.job, "maker"), os.path.join(self.models, "Flint-Test")
        for folder in (os.path.join(self.maker, "asis", "ref"), self.models):
            os.makedirs(folder)
        fsio.write_json(os.path.join(self.maker, "MAKER.json"), {"own_code": False})
        for name in ("asis/config.json", "asis/model.safetensors"):
            fsio.write_text(os.path.join(self.maker, name), "tiny")
        for name, text in (("config.json", json.dumps(FLINT)), ("tokenizer.json", "{}"), ("SOURCE.json", "{}"), ("table.json", '{"vocabulary": "none", "options": {}}')):
            fsio.write_text(os.path.join(self.job, name), text)
        self.table = os.path.join(self.job, "table.json")
        build = os.path.join(self.work, "build")
        self.env = archjudge.Environment("/env/bin/python", "5.26.0", None, {})
        self.engine = archjudge.Engine("llama-fm", "/checkout", build, "/exact:%s/bin" % build, "/kept/judge_tool", "stamp")
        self.launcher_config = {**self.config(self.fake_llama()), "models_dir": self.models}
        self.launcher_config["llama"]["llama-fm-vulkan"].update(server_bin=fixtures.engine_wrapper(self.work, "llama-fm-vulkan", "llama"), extra_args=[], env={}, kv_type="f16")  # the context in 16 bits: its bytes are counted by hand below
        self.boxes, self.free, self.held = Boxes(), 500 * GB, []

        @contextlib.contextmanager
        def hold(config, reason, note, *args, **kwargs):
            self.held.append(reason)
            yield None
        for patch in (mock.patch.dict(os.environ, {"FIREMINE_ROOT": self.root, "XDG_CACHE_HOME": os.path.join(self.work, "cache")}), mock.patch.object(archjudge, "box", self.boxes),
                      mock.patch.object(shutil, "disk_usage", side_effect=lambda path: DISK(2000 * GB, 0, self.free + hf.FREE_FLOOR_BYTES)), mock.patch.object(series, "hold_gpu", hold),
                      mock.patch.object(series, "_mem_available", return_value=40 << 30), mock.patch.object(series, "wait_for_card", return_value=False)):
            patch.start()
            self.addCleanup(patch.stop)


class RoomTest(ArchFileBase):
    """59 GB of weights in 32 bits: 14.75 billion numbers, 29.5 GB of them in bf16, 15.67 in q8_0 and 9.03 in Q4_K_M."""

    def setUp(self):
        super().setUp()
        self.site = FakeHf()
        self.addCleanup(self.site.close)
        self.source = source({"model.layers.0.mlp.up_proj.weight": ["F32", [14_750_000_000]]}, [{"path": "model-%05d-of-00002.safetensors" % part, "bytes": 29_500_000_000, "sha256": None} for part in (1, 2)])

    def test_the_room_is_counted_before_the_first_byte(self):
        self.free = 80 * GB
        with self.assertRaises(archfile.Room) as found:
            archfile.weights(self.source, self.folder, base_url=self.site.url, note=self.notes.append, quant="q4_k_m")
        self.assertEqual((found.exception.needed, found.exception.lacks), (83_706_250_000, 3_706_250_000))
        self.assertIn("free them", str(found.exception))
        self.assertEqual((self.site.requests, os.path.exists(self.folder)), ([], False))
        self.free = 59 * GB - 1  # and for the weights alone, when nobody says what is made of them
        with self.assertRaises(archfile.Room) as found:
            archfile.weights(self.source, self.folder, base_url=self.site.url, note=self.notes.append)
        self.assertEqual((found.exception.needed, found.exception.lacks, self.site.requests), (59 * GB, 1, []))

    def test_a_small_disk_takes_the_smaller_whole_file(self):
        self.free = 97_534_375_000
        roomy = {"weights": 59 * GB, "whole": 29_500_000_000, "whole_type": "bf16", "file": 9_034_375_000, "peak": 97_534_375_000}
        self.assertEqual(archfile.need(self.source, "Q4_K_M", self.folder), roomy)
        self.free -= 1
        self.assertEqual(archfile.need(self.source, "Q4_K_M", self.folder), {**roomy, "whole": 15_671_875_000, "whole_type": "q8_0", "peak": 83_706_250_000})
        with self.assertRaises(archfile.Room):  # 16 bits are not made of 8
            archfile.need(self.source, "BF16", self.folder)

    def test_what_is_there_already_takes_no_more_room(self):
        os.makedirs(self.folder)
        for name, size in (("model-00001-of-00002.safetensors", 29_500_000_000), ("model-00002-of-00002.safetensors.part", 9_500_000_000)):
            with open(os.path.join(self.folder, name), "wb") as stream:
                stream.truncate(size)
        self.free = 97_534_375_000 - 39 * GB
        self.assertEqual(archfile.need(self.source, "Q4_K_M", self.folder)["whole_type"], "bf16")
        self.free = 83_706_250_000 - 39 * GB - 7
        with self.assertRaises(archfile.Room) as found:
            archfile.need(self.source, "Q4_K_M", self.folder)
        self.assertEqual((found.exception.needed, found.exception.lacks), (83_706_250_000 - 39 * GB, 7))
        with mock.patch.object(archfile.firemine_config, "load", return_value=self.launcher_config), self.assertRaises(archfile.Room):  # the folder of a download, when none is named
            archfile.need(self.source, "Q4_K_M")


class QuantTest(ArchFileBase):
    def chosen(self, shapes: dict, context: int | None = 131072, quant: str | None = None, config: dict | None = None) -> str:
        return archfile.quant_for(archfile.firemine_cli.local_app(self.launcher_config), source(shapes), context, quant, config)

    def test_his_quantization_is_kept(self):
        self.assertEqual(self.chosen(tensors(2, 64, 128), quant="q4_k_m"), "Q4_K_M")
        self.assertEqual(self.chosen(tensors(2, 64, 128), quant="Q3_K_S"), "Q3_K_S")

    def test_without_one_the_largest_that_the_card_holds_is_taken(self):
        """Of the card's 24.1 GB, 131072 tokens of context take 2.7 and the engine for itself 2.2: 19.2 are left for the weights."""
        for billions, taken in ((16, "Q8_0"), (22, "Q6_K"), (26, "Q5_K_M"), (30, "Q4_K_M"), (36, "Q3_K_M")):
            with self.subTest(billions=billions):
                self.assertEqual(self.chosen(dense(billions)), taken)
        self.assertEqual(self.chosen(dense(22), 262144), "Q5_K_M")  # a longer context takes the room of the weights
        with self.assertRaisesRegex(archfile.ArchFileError, "at 131072 tokens of context; name a shorter context"):
            self.chosen(dense(45))

    def test_the_experts_may_stay_in_the_memory(self):
        shapes = tensors(49, 2048, 512, experts=256, dense=2)  # 39 billion numbers: Q8_0 is 41.5 GB, of which 23 stay beside the card
        self.assertEqual(self.chosen(shapes, config=FLINT), "Q8_0")
        self.write_meminfo(avail_kb=24 * 1024 * 1024)  # of which the engine keeps 8 for the prompts and the launcher some for the rest of the machine
        self.assertEqual(self.chosen(shapes, config=FLINT), "Q5_K_M")

    def test_the_windows_of_his_configuration_make_room(self):
        kinds = ["full_attention" if not layer % 4 else "sliding_attention" for layer in range(40)]
        about = {"max_position_embeddings": 131072, "layer_types": kinds, "sliding_window": 4096}
        self.assertEqual(self.chosen(dense(20, keys=512)), "Q3_K_M")  # every layer keeps 131072 tokens: 10.7 GB
        self.assertEqual(self.chosen(dense(20, keys=512), config=about), "Q6_K")  # one of four does: 3.1
        self.assertEqual(self.chosen(dense(20, keys=512), None, config=about), "Q6_K")  # with no context, the one that he trained for

    def test_no_type_that_needs_an_importance_table_is_chosen(self):
        with mock.patch.object(archfile, "_fits", return_value=False) as fits, self.assertRaisesRegex(archfile.ArchFileError, "from Q8_0 down to Q3_K_M"):
            self.chosen(tensors(2, 64, 128), None)
        self.assertEqual(len(fits.mock_calls), 5)
        for word in ("IQ2_XS", "UD-IQ1_S", "nothing"):
            with self.subTest(word=word), self.assertRaisesRegex(archfile.ArchFileError, "table of importance that nobody made"):
                self.chosen(tensors(2, 64, 128), quant=word)


class RulesTest(unittest.TestCase):
    def test_the_rules_are_rewritten(self):
        """The rules of ten recent tokenizers, as their makers publish them and as the engine takes them."""
        with open(os.path.join(HERE, "fixtures", "tokenizer-rules.json"), encoding="utf-8") as stream:
            recent = json.load(stream)
        self.assertEqual((len(recent), sum(entry["rules"] is not None for entry in recent.values())), (10, 8))
        for name, entry in recent.items():
            with self.subTest(name=name):
                if entry["rules"] is None:
                    with self.assertRaises(ValueError):
                        tokens.rules(entry["tokenizer"])
                    continue
                made = tokens.rules(entry["tokenizer"])
                self.assertEqual(made, entry["rules"])
                self.assertNotRegex("".join(made), r"\(\?i|[?*+]\+|\{\d[^}]*\}\+")

        def rules(rule: str) -> list:
            return tokens.rules({"pre_tokenizer": {"type": "Split", "pattern": {"Regex": rule}, "behavior": "Isolated", "invert": False}})
        self.assertEqual(rules(r"(?i:'s|'LL)|[^\r\n\p{L}]?+\p{L}++|\p{N}{1,3}|\s+?"), [r"(?:'[sS]|'[lL][lL])|[^\r\n\p{L}]?\p{L}+|\p{N}{1,3}|\s+?"])
        self.assertEqual(rules(r"\p{N}{1,3}+|(?:ab){2}?c{,3}|x{1}|(?:y{2,3}?z)?{2}"), [r"(?:\p{N}{1,3})+|(?:(?:ab){2})?c{0,3}|x|(?:(?:y{2,3}?z)?){2}"])   # a repeat of a repeat, as the makers' library reads it
        self.assertEqual(rules(r"[\u3041-\x{3093}]+|\x41\x2e|(?i:[a-f_\x67]).|[.]"), ["[\u3041-\u3093]+" + r"|A\.|(?:[a-fA-F_gG])[^\n]|[.]"])   # a sign for its number, and the point
        for rule in (r"\p{L}[\p{L}\u200C]*", r"\p{Han}+", r"\P{L}+", r"(?<=a)b", r"\d+", r"\w+\b", r"^a", r"a$", r"[\u3000 ]+", r"[a[bc]]", r"[a-z&&b-d]"):
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, "the engine has no"):
                rules(rule)
        with self.assertRaisesRegex(ValueError, "no rule that cuts"):
            tokens.rules({"pre_tokenizer": None})

    def test_an_engines_name_for_the_same_rules_is_used(self):
        """`known` reads the names in the source of llama.cpp: two types with the same rules, one of which takes a whole word before the merges, one whose rules stand in a comment too, and one without the byte alphabet."""
        names = tokens.known('''
            case LLAMA_VOCAB_PRE_TYPE_ONE:
            case LLAMA_VOCAB_PRE_TYPE_WHOLE:
                regex_exprs = {
                    // original regex: "\\\\s++"
                    //"never",
                    "[^\\\\r\\\\n]?\\\\p{L}+",
                    "\\\\p{N}"
                    "{1,3}",
                };
                break;
            case LLAMA_VOCAB_PRE_TYPE_RAW:
                regex_exprs = { "\\\\s" };
                byte_encode = false;
                break;
            if (tokenizer_pre == "default") { pre_type = LLAMA_VOCAB_PRE_TYPE_DEFAULT; }
            } else if (
                    tokenizer_pre == "whole") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_WHOLE; ignore_merges = true;
            } else if (
                    tokenizer_pre == "one" ||
                    tokenizer_pre == "uno") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_ONE;
            } else if (tokenizer_pre == "raw") { pre_type = LLAMA_VOCAB_PRE_TYPE_RAW; }''')
        cut = [r"[^\r\n]?\p{L}+", r"\p{N}{1,3}"]
        self.assertEqual(names, {"whole": {"rules": cut, "ignore_merges": True}, "one": {"rules": cut, "ignore_merges": False}, "uno": {"rules": cut, "ignore_merges": False}})
        self.assertEqual([tokens.name_of(cut, whole, names) for whole in (False, True)], ["one", "whole"])
        self.assertIsNone(tokens.name_of(cut[:1], False, names))

    def test_a_name_serves_a_rule_that_cannot_be_given(self):
        """For some rules the engine has a way of its own under a name: a new vocabulary with one of them is cut by that name, though the general way could not apply the rule."""
        rule = r"(?i:'s)|(?:\p{L}|\u200C)++|\s"
        names = {"plain": {"rules": [r"\p{L}+"], "ignore_merges": False}, "own-way": {"rules": [r"(?:'[sS])|(?:\p{L}|\u200C)+|\s"], "ignore_merges": False}}
        tokenizer = {"pre_tokenizer": {"type": "Split", "pattern": {"Regex": rule}, "behavior": "Isolated", "invert": False}}
        self.assertEqual(tokens.name_of(tokens.expressions(tokenizer), False, names), "own-way")
        with self.assertRaisesRegex(ValueError, "both a category and a sign outside ASCII"):
            tokens.rules(tokenizer)

    def test_a_name_with_the_same_alternatives_in_another_arrangement(self):
        """The engine's own way for a rule stands alone in its list, so the alternative of the digits, which the maker has inside his second rule, is a rule after it there. The texts decide whether that cuts the same."""
        digits, words = r"\d{1,3}(?=(?:\d{3})*\b)", r"[^\r\n|]?(?:\p{L}|')+(?:'[sS])?"
        cut = [digits, words + r"|\p{N}{1,3}|\s+"]
        names = {"other": {"rules": [digits, words + r"|\s+"], "ignore_merges": False}, "whole": {"rules": [digits, words + r"|\s+", r"\p{N}{1,3}"], "ignore_merges": True},
                 "grouped": {"rules": [digits, words + r"|\s+", r"\p{N}{1,3}"], "ignore_merges": False}}
        self.assertIsNone(tokens.name_of(cut, False, names))
        self.assertEqual([tokens.near_name(cut, whole, names) for whole in (False, True)], ["grouped", "whole"])
        self.assertIsNone(tokens.near_name([digits, words], False, names))
        self.assertIsNone(tokens.near_name([digits, words + r"|\p{N}{1,2}|\s+"], False, names))


class TextTest(ArchFileBase):
    """What the maker's tokenizer and the engine say, as their boxes leave it, and what the step makes of it."""

    def setUp(self):
        super().setUp()
        self.said = {"texts": {name: list(range(10 + place)) for place, name in enumerate(NAMES)}, "special": {"<end>": [7, 1, 8]}, "prompt": {"text": "<u>Ciao<a>", "tokens": [1, 2, 3, 4]}}
        self.answered = {**json.loads(json.dumps(self.said)), "front": []}
        self.vocabulary = {"kind": "gpt2", "pre": "llama-bpe"}
        self.boxes.play.update({"maker": lambda words: self.leave(words[3], self.said), "engine": self.engine_says})

    def leave(self, path: str, what: dict) -> None:
        fsio.write_json(path, what)

    def engine_says(self, words: list) -> None:
        if "cannot" not in self.answered:
            self.leave(os.path.join(words[7], "table-text.json"), {"vocabulary": self.vocabulary, "options": {}})
            os.makedirs(os.path.join(words[7], "model"))
            fsio.write_text(os.path.join(words[7], "model.gguf"), "small")
        self.leave(os.path.join(words[7], "engine.json"), self.answered)

    def text(self) -> dict:
        read = archfile.text(self.env, self.engine, self.maker, self.job, self.table, self.job)
        with open(os.path.join(self.job, "TEXT.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), read)
        return read

    def test_the_same_tokens_pass_and_settle_the_vocabulary(self):
        read = self.text()
        self.assertEqual({key: read[key] for key in ("passed", "vocabulary", "first_difference", "prompt")}, {"passed": True, "vocabulary": self.vocabulary, "first_difference": None, "prompt": "same"})
        self.assertEqual(read["texts"], {"italiano": 10, "english": 11, "code": 12, "table": 13, "signs": 14})
        with open(os.path.join(self.job, "table-text.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), {"vocabulary": self.vocabulary, "options": {}})
        self.assertEqual(sorted(os.listdir(os.path.join(self.job, "text", "engine"))), ["engine.json", "table-text.json"])  # the small model has done its work

    def test_the_first_token_that_differs_is_named(self):
        self.answered["texts"]["code"][3] = 99
        read = self.text()
        self.assertEqual((read["passed"], read["first_difference"], read["prompt"]), (False, {"text": "code", "at": 3, "maker": 3, "engine": 99}, "same"))
        self.assertEqual(read["message"], "code: token 3 is 3 for the maker and 99 for the engine")
        self.answered = {**self.answered, "texts": self.said["texts"], "special": {"<end>": [7, 1]}}  # one that ends too soon
        self.assertEqual(self.text()["first_difference"], {"text": "special <end>", "at": 2, "maker": 8, "engine": None})

    def test_a_prompt_that_differs_is_no_pass(self):
        self.answered["prompt"] = {"text": "<u> Ciao<a>", "tokens": [1, 5, 2, 3, 4]}
        read = self.text()
        self.assertEqual((read["passed"], read["prompt"], read["first_difference"]), (False, "differs", {"text": "prompt", "at": 1, "maker": 2, "engine": 5}))
        self.answered["prompt"] = {"error": "/apply-template answered 500: unknown filter"}
        read = self.text()
        self.assertEqual((read["passed"], read["prompt"], read["message"]), (False, "differs", "prompt: /apply-template answered 500: unknown filter"))
        self.answered.update(prompt={"text": "Ciao<a>", "tokens": [2, 3, 4]}, front=[1])  # a server leaves out what the engine puts in front of every text
        self.assertEqual((self.text()["passed"], self.text()["prompt"]), (True, "same"))
        self.answered.update(prompt=self.said["prompt"], front=[9])  # and puts there what the maker's program does not
        self.assertEqual(self.text()["first_difference"], {"text": "prompt", "at": 0, "maker": 1, "engine": 9})

    def test_a_model_without_a_chat_template_has_no_prompt_to_compare(self):
        self.said["prompt"] = self.answered["prompt"] = None
        read = self.text()
        self.assertEqual((read["passed"], read["prompt"]), (True, "none"))

    def test_a_tokenizer_that_composes_letters_is_compared_on_composed_text(self):
        for normalizer, composes in (({"type": "NFC"}, True), ({"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Lowercase"}]}, True), ({"type": "NFKC"}, False), (None, False)):
            self.assertEqual(tokens.composes({"normalizer": normalizer}), composes)
        asked, plain = (tokens.questions(archfile.TEXTS, ["<end>"], composed) for composed in (True, False))
        self.assertEqual(sorted(plain["texts"]), sorted(NAMES))
        self.assertEqual(asked["texts"], {name: unicodedata.normalize("NFC", text) for name, text in plain["texts"].items()})
        self.assertNotEqual(asked["texts"]["signs"], plain["texts"]["signs"])  # it has letters and accents that are split
        self.assertEqual(asked["special"], {"<end>": "Prima <end> dopo."})

    def test_the_engine_is_shown_no_answer(self):
        self.text()
        self.assertEqual([call.which for call in self.boxes.calls], ["maker", "engine", "compare"])
        box = self.boxes.of("engine")[0]
        answer = os.path.join(self.job, "text", "maker", "maker.json")
        self.assertTrue(os.path.exists(answer))
        for path in (box.write, *box.read):
            self.assertNotEqual(os.path.commonpath([path, answer]), path)
            self.assertNotEqual(os.path.basename(path), "ref")
        self.assertEqual({os.path.basename(path) for path in box.read}, {"tokens.py", "real.py", "texts", "checkout", "build", "table.json", "config.json", "model.safetensors", "tokenizer.json"})
        self.assertNotIn("--own-code", [*box.words, *self.boxes.of("maker")[0].words])

    def test_the_makers_own_tokenizer_runs_where_he_allowed_it(self):
        fsio.write_json(os.path.join(self.maker, "MAKER.json"), {"own_code": True})
        fsio.write_text(os.path.join(self.job, "tokenization_flint.py"), "")
        self.text()
        for which in ("maker", "engine"):
            box = self.boxes.of(which)[0]
            self.assertIn("--own-code", box.words)
            self.assertIn(os.path.join(self.job, "tokenization_flint.py"), box.read)

    def test_a_vocabulary_that_nothing_settles_is_no_pass(self):
        fsio.write_text(os.path.join(self.job, "table-text.json"), "of an earlier table")
        self.answered = {"cannot": "the rule \\p{Han}+: the engine has no \\p{Han}"}
        read = self.text()
        self.assertEqual((read["passed"], read["vocabulary"], read["message"]), (False, None, self.answered["cannot"]))
        self.assertFalse(os.path.exists(os.path.join(self.job, "table-text.json")))

    def test_a_program_that_stops_is_said(self):
        self.boxes.play["engine"] = lambda words: (1, "Traceback\nllama-server is not ready: out of memory\n")
        with self.assertRaisesRegex(archfile.ArchFileError, "the engine with the maker's vocabulary stopped: Traceback llama-server is not ready: out of memory; all that it said is in .*/text/engine.log") as found:
            self.text()
        with open(str(found.exception).rpartition(" ")[2], encoding="utf-8") as stream:
            self.assertIn("Traceback", stream.read())
        self.assertFalse(os.path.exists(os.path.join(self.job, "TEXT.json")))


class AskTest(unittest.TestCase):
    """The questions to llama-server, put to a stand-in that says what it was started with: one token for each letter, one in front of every text, and a chat template that knows no `thinking`."""

    SERVER = '''#!%s -IB
import http.server, json, os, socketserver, sys
print(os.getpid(), *sys.argv[1:], flush=True)
if "refused.gguf" in sys.argv:
    print(r"0.00 E llama_model_load: error loading model: error loading model vocabulary: key 'pre_rules': the rule '\\d+|a' cannot be applied: \\d sees ASCII only", flush=True)
    sys.exit("0.01 E the server ends with an error")
if "broken.gguf" in sys.argv:
    sys.exit("llama-server: error while loading shared libraries: libggml.so")
class Handler(http.server.BaseHTTPRequestHandler):
    def answer(self, code, what):
        self.send_response(code); self.end_headers(); self.wfile.write(json.dumps(what).encode())
    def do_GET(self):
        self.answer(200, {})
    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self.answer(200, {"tokens": [1] * asked["add_special"] + [ord(sign) for sign in asked["content"]]})
        if "thinking.gguf" in sys.argv:
            return self.answer(500, {"error": "unknown word: thinking"})
        self.answer(200, {"prompt": "".join(turn["role"][0] for turn in asked["messages"]) + str(asked["chat_template_kwargs"])})
    def log_message(self, *words):
        pass
socketserver.TCPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
'''

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.server, self.log = os.path.join(self.folder, "llama-server"), os.path.join(self.folder, "server.log")
        fsio.write_text(self.server, self.SERVER % sys.executable)
        os.chmod(self.server, 0o755)

    def ask(self, model: str) -> dict:
        try:
            return tokens.ask(self.server, model, {"texts": {"signs": "è!"}, "special": {"<e>": "a<e>"}}, True, self.log)
        finally:
            with open(self.log, encoding="utf-8") as stream:
                pid, *self.words = stream.readline().split()
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid), 0)

    def test_the_engine_answers_without_a_card(self):
        said = self.ask("right.gguf")
        prompt = "uau{'enable_thinking': True}"
        self.assertEqual(said, {"texts": {"signs": [232, 33]}, "special": {"<e>": [97, 60, 101, 62]}, "front": [1], "prompt": {"text": prompt, "tokens": [ord(sign) for sign in prompt]}})
        self.assertEqual(self.words[self.words.index("--device") + 1], "none")

    def test_a_template_that_the_engine_does_not_know_is_an_answer(self):
        said = self.ask("thinking.gguf")
        self.assertEqual(said["texts"], {"signs": [232, 33]})
        self.assertIn("/apply-template answered 500", said["prompt"]["error"])

    def test_a_file_that_the_engine_does_not_take_is_told_from_an_engine_that_does_not_start(self):
        """The engine has the last word on the rules of a file: one that it does not apply is an answer to the question. That it does not start is none."""
        with self.assertRaisesRegex(tokens.NotReady, "llama-server is not ready: .*cannot be applied.*ends with an error") as stopped:
            self.ask("refused.gguf")
        self.assertEqual(stopped.exception.refused, r"key 'pre_rules': the rule '\d+|a' cannot be applied: \d sees ASCII only")
        with self.assertRaisesRegex(tokens.NotReady, "llama-server is not ready: .*shared libraries") as stopped:
            self.ask("broken.gguf")
        self.assertIsNone(stopped.exception.refused)


class CutTest(ArchFileBase):
    def setUp(self):
        super().setUp()
        self.shapes = tensors(49, 2048, 512, experts=256, dense=2)
        os.makedirs(self.folder)
        fsio.write_json(os.path.join(self.folder, "config.json"), FLINT)
        fsio.write_text(os.path.join(self.folder, "modeling_flint.py"), "")
        os.makedirs(os.path.join(self.job, "text", "engine"))
        fsio.write_json(os.path.join(self.job, "text", "engine", "engine.json"), {"texts": {name: [11, 12, 13] for name in NAMES}, "front": [1]})
        self.verdict = {"passed": True, "step": "comparison", "layer": None, "point": None, "message": "every number is right", "error": 1e-14, "limit": 1e-12, "unread": {}, "ignored": {}, "closer": None}
        self.ids = None
        self.boxes.play.update({"cut.py": self.cut_leaves, "verdict": lambda words: fsio.write_json(words[4], self.verdict)})
        for which in ("reference", "convert", "judge_tool"):
            self.boxes.play[which] = lambda words: None

    def cut_leaves(self, words: list) -> None:
        with open(words[words.index("--ids") + 1], encoding="utf-8") as stream:
            self.ids = stream.read()

    def cut(self) -> dict:
        said = archfile.cut(self.env, self.engine, self.maker, source(self.shapes), self.folder, self.table, self.job, self.launcher_config, note=self.notes.append)
        with open(os.path.join(self.job, "CUT.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), said)
        return said

    def test_a_configuration_is_what_a_model_has(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        path = os.path.join(folder, "config.json")
        for text in ('{"model_type": "flint"}', '{"layer_types": null, "sliding_window": null}', '{"text_config": {"layer_types": ["full_attention"], "sliding_window": 4096}}'):
            fsio.write_text(path, text)
            self.assertEqual(archfile.configuration(folder, REPO), json.loads(text))
        for text, what in (("{", "it is not JSON"), ("[1]", "it is not keys with their values"), ('{"layer_types": {}}', "layer_types is not a list of words"),
                           ('{"sliding_window": true}', "sliding_window is not a number")):
            fsio.write_text(path, text)
            with self.subTest(text), self.assertRaises(archfile.ArchFileError) as caught:
                archfile.configuration(folder, REPO)
            self.assertEqual(str(caught.exception), "config.json of Flint-Test is not what a model has: %s; its maker has to correct it" % what)
        os.remove(path)
        with self.assertRaisesRegex(archfile.ArchFileError, "there is none"):
            archfile.configuration(folder, REPO)

    def test_a_cut_holds_every_kind_of_layer(self):
        """The first two layers are dense and attend to all, the third has experts and a window."""
        number, size = archfile.first_layers(FLINT, self.shapes)
        self.assertEqual(number, 3)
        # the first three layers, and of the two tables of the vocabulary the 4096 rows that the cut keeps
        dense = 2 * 2048 * 2048 + 2 * 512 * 2048 + 2048 + 3 * 2048 * 6144
        experts = 2 * 2048 * 2048 + 2 * 512 * 2048 + 2048 + 256 * 2048 + 256 * 3 * 512 * 2048
        self.assertEqual(size, 4 * (2 * dense + experts + 2 * 4096 * 2048 + 2048))

    def test_a_rule_by_number_takes_as_many_as_there_may_be(self):
        """Every sixth layer is of another kind, and nothing in the layers says so."""
        shapes = tensors(12, 256, 512)
        self.assertEqual(archfile.first_layers({"num_hidden_layers": 12, "vocab_size": 150144}, shapes)[0], 1)
        self.assertEqual(archfile.first_layers({"num_hidden_layers": 12, "vocab_size": 150144, "sliding_window_pattern": 6}, shapes)[0], 4)
        self.assertEqual(archfile.first_layers({"num_hidden_layers": 12, "layer_types": ["full"] * 9 + ["window"] * 3}, shapes)[0], 4)

    def test_a_cut_too_large_takes_fewer_layers(self):
        three = archfile.first_layers(FLINT, self.shapes)[1]
        self.assertEqual(archfile.first_layers(FLINT, self.shapes, three - 1)[0], 2)
        with self.assertRaisesRegex(archfile.ArchFileError, "one layer of the model takes 0.2 GiB in 32 bits and 0.1 are there"):
            archfile.first_layers(FLINT, self.shapes, 100 << 20)
        series._mem_available.return_value = int(8.4 * 2**30)  # his program needs twice the bytes, and the boxes 8 GiB beside them
        with self.assertRaisesRegex(archfile.ArchFileError, "close what holds the memory"):
            self.cut()
        self.assertFalse(os.path.exists(os.path.join(self.job, "cut")))

    def test_the_first_layers_go_through_the_makers_program_and_the_engine(self):
        said = self.cut()
        self.assertEqual({key: said[key] for key in ("passed", "step", "layers", "error", "limit")}, {"passed": True, "step": "comparison", "layers": [0, 1, 2], "error": 1e-14, "limit": 1e-12})
        self.assertEqual([call.which for call in self.boxes.calls], ["cut.py", "reference", "convert", "judge_tool", "verdict"])
        self.assertEqual(self.ids, "1 11 12 13")
        self.assertEqual(self.held, ["the first layers of maker/Flint-Test"])
        self.assertEqual(self.boxes.of("cut.py")[0].words[2:4], ["--layers", "0,1,2"])
        engine = self.boxes.of("judge_tool")[0]
        self.assertEqual(engine.read, ["/kept/judge_tool", "/exact", os.path.join(self.work, "build", "bin"), os.path.join(self.job, "cut", "file", "model.gguf"), os.path.join(self.job, "cut", "model", "ids.txt")])
        self.assertIsNone(engine.env)
        self.assertAlmostEqual(self.boxes.of("cut.py")[0].memory_gib, 3.463 + 4, places=3)
        self.assertAlmostEqual(self.boxes.of("reference")[0].memory_gib, 2 * 3.463 + 4, places=3)  # his program computes in 64 bits
        self.assertFalse(os.path.exists(os.path.join(self.job, "cut")))  # gigabytes that nobody reads again
        self.assertTrue(os.path.exists(os.path.join(self.folder, "config.json")))

    def test_a_long_text_is_cut_too(self):
        """The error of a right engine grows with the number of the token: a tokenizer that makes many of the text would be judged harder than the others."""
        fsio.write_json(os.path.join(self.job, "text", "engine", "engine.json"), {"texts": {"italiano": list(range(2, 1200))}, "front": [1]})
        self.cut()
        self.assertEqual(self.ids, " ".join(map(str, range(1, 513))))

    def test_what_stops_leaves_no_numbers(self):
        self.verdict.update(passed=False, layer=2, point="ffn_moe_out", message="layer 2 is wrong")
        self.assertEqual({key: self.cut()[key] for key in ("passed", "layer", "point", "message")}, {"passed": False, "layer": 2, "point": "ffn_moe_out", "message": "layer 2 is wrong"})
        for which, step, code, says, message in (
                ("judge_tool", "engine", -6, "loading\nggml.c:12: GGML_ASSERT(a->ne[0] == b->ne[0]) failed\nAborted", "signal 6 ended it ggml.c:12: GGML_ASSERT(a->ne[0] == b->ne[0]) failed"),
                ("convert", "conversion", 3, "Traceback\nstopped: Refused: the table is refused:\n- option 'n_expert' is missing", "Refused: the table is refused: - option 'n_expert' is missing"),
                ("convert", "conversion", -9, "Loading", "signal 9 ended it: it may use 7.5 GiB of memory")):
            self.boxes.play[which] = lambda words: (code, says)
            with self.subTest(which=which, code=code):
                self.assertEqual({key: self.cut()[key] for key in ("passed", "step", "message")}, {"passed": None, "step": step, "message": message})
                with open(os.path.join(self.job, "cut.log"), encoding="utf-8") as stream:
                    self.assertEqual(stream.read(), says + "\n")
        self.boxes.play["reference"] = lambda words: (1, "Traceback\nMemoryError")  # the engine is not wrong for that
        with self.assertRaisesRegex(archfile.ArchFileError, "the maker's program on the first layers stopped: .*MemoryError; all that it said is in .*/cut.log$") as found:
            self.cut()
        self.assertTrue(os.path.exists(str(found.exception).rpartition(" ")[2]))
        self.assertFalse(os.path.exists(os.path.join(self.job, "CUT.json")))

    def test_the_makers_own_program_is_copied_beside_its_layers(self):
        fsio.write_json(os.path.join(self.maker, "MAKER.json"), {"own_code": True})
        seen = []
        self.boxes.play["reference"] = lambda words: seen.append((words[3:], sorted(name for name in os.listdir(words[2]) if name.endswith(".py"))))
        self.cut()
        self.assertEqual(seen, [(["--own-code"], ["modeling_flint.py"])])


class FileTest(ArchFileBase):
    def test_the_converter_may_write_its_file_alone(self):
        os.makedirs(self.folder)
        out = os.path.join(self.folder, "Flint-Test-Q4_K_M.gguf.whole")
        self.boxes.play["whole"] = lambda words: fsio.write_text(words[4], "all of it")
        self.assertEqual(archfile.whole(self.env, self.engine, self.folder, self.table, out, "bf16"), out)
        box = self.boxes.calls[-1]
        self.assertEqual((box.write, box.read, box.words), (out, [os.path.join(archfile.JUDGE, "real.py"), "/checkout", self.folder, self.table], ["convert", "/checkout", self.folder, self.table, out, "bf16"]))
        self.boxes.play["whole"] = lambda words: (3, "Traceback\nstopped: OSError: No space left on device")
        with self.assertRaisesRegex(archfile.ArchFileError, "the converter made no file of .*: OSError: No space left on device; run the step again"):
            archfile.whole(self.env, self.engine, self.folder, self.table, out, "bf16")
        self.assertFalse(os.path.exists(out))

    def test_the_configuration_is_read_as_the_judge_read_it(self):
        """The library's class of a configuration writes the maker's class in its own way and leaves one of his keys out: his file has the last word, for the whole file as in the judge's convert.py."""
        checkout, model, out = (os.path.join(self.work, name) for name in ("checkout", "model", "whole.gguf"))
        base = "class ModelBase:\n    @staticmethod\n    def load_hparams(folder, mistral):\n        return {'architectures': ['FlintMoeForCausalLM'], 'size': 8}\n"
        converter = "import json, sys\nfrom conversion.base import ModelBase\ndef main():\n    open(sys.argv[5], 'w').write(json.dumps([sys.argv[1:], ModelBase.load_hparams(sys.argv[1], False)]))\n"
        for path, text in (("checkout/conversion/__init__.py", ""), ("checkout/conversion/base.py", base), ("checkout/convert_hf_to_gguf.py", converter),
                           ("model/config.json", '{"architectures": ["FlintMoEForCausalLM"], "size": 9, "num_experts": 4}')):
            os.makedirs(os.path.dirname(os.path.join(self.work, path)), exist_ok=True)
            fsio.write_text(os.path.join(self.work, path), text)
        subprocess.run([sys.executable, "-I", "-B", os.path.join(archfile.JUDGE, "real.py"), "convert", checkout, model, self.table, out, "bf16"], check=True)
        with open(out, encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), [[model, "--fm-table", self.table, "--outfile", out, "--outtype", "bf16"], {"architectures": ["FlintMoEForCausalLM"], "size": 8, "num_experts": 4}])

    def test_the_smaller_file_has_its_keys(self):
        tools = os.path.join(self.engine.build, "bin")
        os.makedirs(tools)
        with open(os.path.join(tools, "llama-quantize"), "w", encoding="utf-8") as stream:
            stream.write("#!/bin/sh\nfor word; do echo \"$word\"; done > '%s/said'\n" % tools)
            stream.write("[ -e '%s/broken' ] && { echo half > \"$FAKE_OUT\"; echo 'failed to quantize: no room'; exit 1; }\necho file > \"$FAKE_OUT\"\n" % tools)
        os.chmod(stream.name, 0o755)
        out = os.path.join(self.models, "small.gguf")
        with mock.patch.dict(os.environ, {"FAKE_OUT": out}), mock.patch.object(os, "cpu_count", return_value=16):
            self.assertEqual(archfile.smaller(self.engine, "/whole.gguf", "q4_k_m", out, {"general.basename": "Flint Test", "overgear.arch": "a3", "fm-composed.compose.f16_guard_matrices": True, "n": 7}), out)
            with open(os.path.join(tools, "said"), encoding="utf-8") as stream:
                self.assertEqual(stream.read().splitlines(), ["--allow-requantize", "--override-kv", "general.basename=str:Flint Test", "--override-kv", "overgear.arch=str:a3",
                                                              "--override-kv", "fm-composed.compose.f16_guard_matrices=bool:true", "--override-kv", "n=int:7", "/whole.gguf", out, "Q4_K_M", "8"])
            open(os.path.join(tools, "broken"), "w").close()
            with self.assertRaisesRegex(archfile.ArchFileError, "llama-quantize made no Q4_K_M of /whole.gguf: failed to quantize: no room; run the step again"):
                archfile.smaller(self.engine, "/whole.gguf", "Q4_K_M", out, {})
        self.assertFalse(os.path.exists(out))
        shutil.rmtree(tools)
        with self.assertRaisesRegex(archfile.ArchFileError, "llama-quantize does not start: .*; run scripts/build-llama-fm.sh"):
            archfile.smaller(self.engine, "/whole.gguf", "Q4_K_M", out, {})

    def test_the_weights_are_checked_and_have_their_entry(self):
        site = FakeHf()
        self.addCleanup(site.close)
        files = {"config.json": b"{}", "model-00001-of-00002.safetensors": b"a" * 50, "model-00002-of-00002.safetensors": b"b" * 70}
        site.add_repo(REPO, SHA, files)
        his = source({"a": ["BF16", [50]], "b": ["F32", [10]]}, [{"path": path, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()} for path, content in files.items()])
        entry = archfile.weights(his, self.folder, base_url=site.url, note=self.notes.append)
        self.assertEqual((entry["repo"], entry["quant"], entry["bytes"]), (REPO, "BF16", 122))
        self.assertEqual(entry["files"], [{"path": os.path.join(self.folder, path), "bytes": len(content), "mtime_ns": os.stat(os.path.join(self.folder, path)).st_mtime_ns} for path, content in files.items()])
        asked = len(site.requests)
        self.assertEqual(archfile.weights(his, self.folder, base_url=site.url, note=self.notes.append), entry)  # they are there: nothing is asked for
        self.assertEqual(len(site.requests), asked)
        his["files"][1]["path"] = "../model.safetensors"
        with self.assertRaisesRegex(archfile.ArchFileError, "would be written outside"):
            archfile.weights(his, self.folder, base_url=site.url)


class CardTest(ArchFileBase):
    """The five texts on the card, where fake_ref_tool.py is as surprised as the tests say. What a right engine gives is what it gives with no factor."""

    def setUp(self):
        super().setUp()
        os.makedirs(os.path.join(self.job, "text", "engine"))
        fsio.write_json(os.path.join(self.job, "text", "engine", "engine.json"), {"texts": {name: list(range(100 + place, 160 + place)) for place, name in enumerate(NAMES)}, "front": [1]})
        self.path, self.runs = os.path.join(self.models, "Flint-Test-Q4_K_M.gguf"), os.path.join(self.work, "runs")
        self.make(guards=False)
        self.texts = os.path.join(self.work, "texts")
        shutil.copytree(archfile.TEXTS, self.texts)
        tool = self.script("ref_tool", FAKE_REF_TOOL)
        for patch in (mock.patch.object(numerics, "check_tool", return_value=tool), mock.patch.object(numerics, "memory_guard", return_value=None), mock.patch.object(archfile, "TEXTS", self.texts),
                      mock.patch.dict(os.environ, {"FAKE_REF_CALLS": self.runs, "FAKE_SURPRISE": "{}"})):
            patch.start()
            self.addCleanup(patch.stop)
        self.expect(dict.fromkeys(NAMES))
        with self.assertRaises(archfile.ArchFileError):  # with no numbers it only measures
            self.card()
        self.right = self.record()["surprise"]
        self.expect({name: bits for name, bits in self.right.items()})
        shutil.rmtree(os.path.join(self.job, "card"))
        os.unlink(self.runs)

    def make(self, guards: bool | None, experts: int = 0) -> None:
        about = {} if guards is None else {"fm-composed.compose.f16_guard_matrices": guards, "fm-composed.compose.f16_guard_experts": guards}
        fixtures.write_gguf(self.path, {"general.architecture": "fm-composed", "fm-composed.block_count": 4, "fm-composed.embedding_length": 64, "fm-composed.attention.head_count": 1,
                                        "fm-composed.attention.head_count_kv": 1, "fm-composed.attention.key_length": 64, "fm-composed.context_length": 8192, **about},
                            [("token_embd.weight", (64, 1000), "Q8_0"), *(("blk.%d.ffn_up_exps.weight" % layer, (64, experts // 256), "Q4_0") for layer in range(4 if experts else 0))])

    def expect(self, numbers: dict) -> None:
        with open(os.path.join(self.texts, "EXPECTED.json"), encoding="utf-8") as stream:
            expected = json.load(stream)
        for name, bits in numbers.items():
            expected["texts"][name]["bits_per_byte"] = bits
        fsio.write_json(os.path.join(self.texts, "EXPECTED.json"), expected)

    def card(self, **more) -> dict:
        return archfile.card(self.path, self.job, self.launcher_config, note=self.notes.append, **more)

    def record(self) -> dict:
        with open(os.path.join(self.job, "CARD.json"), encoding="utf-8") as stream:
            return json.load(stream)

    def surprised(self, times: float) -> None:
        os.environ["FAKE_SURPRISE"] = json.dumps({self.path: times})

    def asked(self) -> list:
        with open(self.runs, encoding="utf-8") as stream:
            return [json.loads(line)["args"] for line in stream]

    def test_a_right_file_passes(self):
        said = self.card()
        self.assertEqual(said, self.record())
        self.assertEqual((said["passed"], said["guards"], sorted(said["surprise"])), (True, False, sorted(NAMES)))
        self.assertEqual(said["limit"], {name: round(1.5 * bits, 4) for name, bits in self.right.items()})
        self.assertEqual(self.held[-1], "five texts to Flint-Test-Q4_K_M.gguf")
        args = self.asked()[0]
        self.assertEqual([args[args.index(word) + 1] for word in ("--model", "--dev", "--mode")], [self.path, "gpu", "score"])
        with open(args[args.index("--in") + 1], encoding="utf-8") as stream:
            name, _, given, scored, _ = stream.readline().rstrip("\n").split("\t")
        self.assertEqual((name, given, scored), ("italiano", "1", ",".join(map(str, range(100, 160)))))

    def test_the_surprise_is_in_bits_for_each_byte(self):
        self.card()
        args = self.asked()[0]
        with open(args[args.index("--out") + 1].removesuffix(".part"), encoding="utf-8") as stream:
            bits = -sum(float(line.split("\t")[3]) for line in stream if line.startswith("code\t")) / math.log(2)
        self.assertAlmostEqual(self.record()["surprise"]["code"], bits / os.path.getsize(os.path.join(self.texts, "code.txt")), places=4)

    def test_a_surprising_text_is_no_pass(self):
        self.surprised(3.2)
        said = self.card()
        self.assertFalse(said["passed"])
        for name, bits in self.right.items():
            self.assertAlmostEqual(said["surprise"][name], 3.2 * bits, delta=0.001)
        self.surprised(math.nan)  # what a number that is too large for the card leaves
        shutil.rmtree(os.path.join(self.job, "card"))
        said = self.card()
        self.assertEqual((said["passed"], set(said["surprise"].values())), (False, {None}))

    def test_the_guards_are_tried_once(self):
        tried = []

        def again(times: float):
            def make():
                tried.append(times)
                self.make(guards=True)
                self.surprised(times)
            return make
        self.surprised(3.2)
        said = self.card(again=again(1.1))
        self.assertEqual((said["passed"], said["guards"], tried, len(self.asked())), (True, True, [1.1], 2))  # the second file is asked itself, not what the first one left
        shutil.rmtree(os.path.join(self.job, "card"))
        self.make(guards=False)
        self.surprised(3.2)
        said = self.card(again=again(2.0))
        self.assertEqual((said["passed"], said["guards"], tried), (False, True, [1.1, 2.0]))  # and no third time
        shutil.rmtree(os.path.join(self.job, "card"))
        said = self.card(again=again(1.0))  # they are on already
        self.assertEqual((said["passed"], said["guards"], tried), (False, True, [1.1, 2.0]))
        self.make(guards=None)  # and an ordinary file has none
        self.surprised(3.2)
        self.assertEqual((self.card(again=again(1.0))["guards"], tried), (False, [1.1, 2.0]))

    def test_the_words_of_the_start_are_the_launchers(self):
        """Experts of 40 GB beside a card of 24: those of the first layers stay in the memory, as they would for the user."""
        self.make(guards=False, experts=80 * GB)
        with mock.patch.object(hashlib, "file_digest", return_value=types.SimpleNamespace(hexdigest=lambda: "ab" * 32)):  # zeros, but 40 GB of them
            self.card()
        args = self.asked()[0]
        self.assertIn(args[args.index("--cpu-moe") + 1], ("1", "2", "3"))

    def test_missing_numbers_are_said(self):
        self.expect({"signs": None})
        with self.assertRaisesRegex(archfile.ArchFileError, "EXPECTED.json are missing: nothing says how much its texts may surprise a file"):
            self.card()
        said = self.record()
        self.assertEqual((said["passed"], said["surprise"], said["limit"]["signs"]), (None, self.right, None))

    def test_a_file_that_was_made_elsewhere_has_its_way(self):
        shutil.rmtree(os.path.join(self.job, "text"))
        with self.assertRaisesRegex(archfile.ArchFileError, r"tokens.py ask LLAMA_SERVER FILE.gguf .*/texts .*/text/engine/engine.json"):
            self.card()

    def test_the_numbers_belong_to_the_texts(self):
        with open(os.path.join(archfile.JUDGE, "texts", "EXPECTED.json"), encoding="utf-8") as stream:
            expected = json.load(stream)
        self.assertEqual(sorted(expected["texts"]), sorted(NAMES))
        for name, entry in expected["texts"].items():
            with open(os.path.join(archfile.JUDGE, "texts", name + ".txt"), "rb") as stream:
                content = stream.read()
            self.assertEqual((entry["bytes"], entry["sha256"]), (len(content), hashlib.sha256(content).hexdigest()), name)
            self.assertTrue(1200 < len(content) < 1800, name)
        missing = [name for name, entry in expected["texts"].items() if entry["bits_per_byte"] is None]
        self.assertEqual(bool(missing), expected["card"].startswith("missing"))
        self.assertTrue(archfile.measured())  # those of this test have them all
        with mock.patch.object(archfile, "TEXTS", os.path.join(archfile.JUDGE, "texts")):
            self.assertEqual(archfile.measured(), not missing)


class KeptTest(ArchFileBase):
    def test_nothing_downloaded_is_deleted(self):
        """The maker's files after every step that can end badly: they are as they came."""
        os.makedirs(self.folder)
        for name, text in (("config.json", json.dumps(FLINT)), ("model.safetensors", "weights"), ("tokenizer.json", "{}")):
            fsio.write_text(os.path.join(self.folder, name), text)
        os.makedirs(os.path.join(self.job, "text", "engine"))
        fsio.write_json(os.path.join(self.job, "text", "engine", "engine.json"), {"texts": {name: [1, 2, 3] for name in NAMES}, "front": []})

        def files() -> dict:
            return {name: (os.stat(os.path.join(self.folder, name)).st_mtime_ns, os.stat(os.path.join(self.folder, name)).st_size) for name in sorted(os.listdir(self.folder))}
        before, his = files(), source(tensors(49, 2048, 512, experts=256, dense=2), [{"path": "model.safetensors", "bytes": 7, "sha256": hashlib.sha256(b"weights").hexdigest()}])
        out = os.path.join(self.folder, "Flint-Test-Q4_K_M.gguf")
        archfile.weights(his, self.folder, base_url="http://127.0.0.1:9", note=self.notes.append)
        for which in ("cut.py", "reference", "convert", "judge_tool", "verdict", "whole"):
            self.boxes.play.update({name: lambda words: None for name in ("cut.py", "reference", "convert", "judge_tool")}, **{which: lambda words: (1, "it stops here")})
            with self.subTest(which=which), contextlib.suppress(archfile.ArchFileError):
                archfile.whole(self.env, self.engine, self.folder, self.table, out, "bf16") if which == "whole" else \
                    archfile.cut(self.env, self.engine, self.maker, his, self.folder, self.table, self.job, self.launcher_config, note=self.notes.append)
            self.assertEqual(self.boxes.calls[-1].which, which)
            self.assertEqual(files(), before)
        with contextlib.suppress(archfile.ArchFileError):
            archfile.smaller(self.engine, os.path.join(self.folder, "model.safetensors"), "Q4_K_M", out, {})
        self.assertEqual(files(), before)


if __name__ == "__main__":
    unittest.main()
