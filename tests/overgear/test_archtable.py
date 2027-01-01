"""What a program says of an architecture that no engine reads (`overgear.archtable`), on the published configurations and the names and the shapes of the weights of nine models (`fixtures/archs`: `shapes.json` has a line for each
pattern of names, with the numbers of the layers and of the experts that it stands for). No model runs here: the search on real numbers is in test_judge.py."""

from __future__ import annotations

import itertools
import json
import os
import re
import struct
import tempfile
import time
import unittest

from overgear import archexam, archtable, hf
from overgear.judge import fill, keys

from .fake_hf import SHA, FakeHf
from .test_trees import read

ARCHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "archs")
NAMES = ("beam", "ergo", "flint", "hyperclovax-14b", "kolibri-1", "lfm3", "matilda-quokka-1", "minicpm5-moe", "zaya1")
# What the class of minicpm5-moe adds to the published file: the converter reads the configuration through it.
DEFAULTS = {"n_group": 1, "topk_group": 1, "norm_topk_prob": True}
FILES = [os.path.join(os.path.dirname(archtable.__file__), *name) for name in (("archtable.py",), ("judge", "fill.py"), ("judge", "search.py"), ("judge", "keys.py"), ("judge", "moves.json"), ("judge", "harmless.json"))]


def of(name: str, file: str) -> dict:
    return json.loads(read(ARCHS, "%s/%s.json" % (name, file)))


def tensors(name: str) -> dict[str, list]:
    """`{tensor: [dtype, shape]}` of a model: each line of its shapes.json with the numbers that its braces stand for."""
    found = {}
    for pattern, entry in of(name, "shapes").items():
        pieces = re.split(r"\{([\d,-]+)\}", pattern)
        numbers = [[str(number) for part in piece.split(",") for number in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)] if at % 2 else [piece] for at, piece in enumerate(pieces)]
        found.update(("".join(words), entry) for words in itertools.product(*numbers))
    return found


def options() -> dict:
    with open(archtable.options_path(), encoding="utf-8") as handle:
        return json.load(handle)


class Base(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="og-archtable-")
        self.addCleanup(scratch.cleanup)
        self.work = scratch.name

    def leave(self, name: str, content) -> None:
        with open(os.path.join(self.work, name), "w", encoding="utf-8") as handle:
            json.dump(content, handle)

    def look(self, name: str, config: dict | None = None, more: dict | None = None) -> dict:
        self.leave("config.json", {**of(name, "config"), **(config or {})})
        found = archtable.look({"repo": "someone/" + name, "tensors": {**tensors(name), **(more or {})}}, self.work)
        self.assertEqual(found, json.loads(read(self.work, "LOOK.json")))
        return found


class LookTest(Base):
    def test_a_model_of_known_parts_needs_a_table(self):
        for name in ("flint", "kolibri-1", "minicpm5-moe", "hyperclovax-14b"):
            with self.subTest(name):
                found = self.look(name)
                self.assertEqual((found["way"], found["part"]), ("table", None), found["why"])

    def test_a_new_memory_is_said_at_once(self):
        layers = of("flint", "config")["layer_types"]
        for name, config, why in (("zaya1", None, "hybrid"), ("matilda-quokka-1", None, "linear_attention"), ("lfm3", None, "conv"), ("flint", {"layer_types": ["linear_attention", *layers[1:]]}, "linear_attention")):
            with self.subTest(name):
                found = self.look(name, config)
                self.assertEqual((found["way"], found["part"]), ("wait", None))
                self.assertIn(why, found["why"])
                self.assertEqual(found["says"], "%s ha una memoria di tipo nuovo, che non so scrivere: aspetto il motore ufficiale e riprovo ogni giorno." % name)

    def test_what_is_out_of_reach_waits_by_its_key_or_its_tensor(self):
        for config, more in (({"kv_lora_rank": 512}, None), ({"num_kv_shared_layers": 4}, None), ({"rope_parameters": {"rope_type": "longrope", "rope_theta": 1e4}}, None), (None, {"mtp.layers.0.proj.weight": ["BF16", [2048, 4096]]}),
                             (None, {"model.layers.3.self_attn.kv_a_proj_with_mqa.weight": ["BF16", [512, 2048]]})):
            with self.subTest(config or more):
                self.assertEqual(self.look("flint", config, more)["way"], "wait")

    def test_a_key_that_says_nothing_is_not_out_of_reach(self):
        self.assertEqual(self.look("flint", {"kv_lora_rank": None, "num_kv_shared_layers": 0, "is_encoder_decoder": False, "num_nextn_predict_layers": 1})["way"], "table")

    def test_one_unknown_part_is_a_part(self):
        gate, residual = self.look("beam"), self.look("ergo")
        self.assertEqual((gate["way"], gate["part"]["block"], residual["way"], residual["part"]["block"]), ("part", "attention_gate", "part", "residual"))
        self.assertEqual(gate["part"]["tensors"], {"model.layers.{bid}.self_attn.gate_bias": ["n_head"], "model.layers.{bid}.self_attn.gate_proj.weight": ["n_head x head_size", "n_embd"]})
        self.assertEqual(residual["part"]["tensors"], {"layers.{bid}.post_attention_residual.scale": ["n_embd"], "layers.{bid}.post_ffn_residual.scale": ["n_embd"]})
        self.assertEqual(gate["says"], "Ha un pezzo che non conosco: provo a scriverlo.")

    def test_the_keys_of_a_part_are_those_of_its_block_that_nobody_reads(self):
        found = self.look("beam", {"attention_gate_scale": 0.5, "attention_gate_kind": None, "mlp_bias": False})
        self.assertEqual(found["part"]["keys"], ["attention_gate_scale"])

    def test_two_unknown_parts_wait(self):
        found = self.look("beam", more={"model." + name: entry for name, entry in tensors("ergo").items() if "residual" in name})
        self.assertEqual((found["way"], found["part"], found["says"]), ("wait", None, "beam ha 2 pezzi che non conosco: aspetto il motore ufficiale e riprovo ogni giorno."))
        self.assertIn("gate_bias", found["why"])
        self.assertIn("post_attention_residual", found["why"])

    def test_a_model_that_also_sees_is_looked_at_as_its_text_model(self):
        config, text = of("flint", "config"), {}
        for key in list(config):
            if key not in ("architectures", "model_type"):
                text[key] = config.pop(key)
        self.leave("config.json", {**config, "text_config": text, "vision_config": {"hidden_size": 1152, "depth": 27}})
        found = archtable.look({"repo": "someone/flint-sees", "tensors": {**{name.replace("model.", "model.language_model.", 1): entry for name, entry in tensors("flint").items()},
                                                                       "model.visual.blocks.0.attn.qkv.weight": ["BF16", [3456, 1152]], "model.visual.patch_embed.proj.weight": ["BF16", [1152, 3, 2, 16, 16]]}}, self.work)
        self.assertEqual(found["way"], "table", found["why"])

    def test_what_a_program_makes_anew_is_no_part(self):
        """Older files hold the tables of the rotation and the mask of the tokens to come."""
        tables = {"model.layers.%d.self_attn.%s" % (layer, name): entry for layer in range(2) for name, entry in (("bias", ["U8", [1, 1, 2048, 2048]]), ("masked_bias", ["F16", []]), ("rotary_emb.inv_freq", ["F32", [64]]))}
        self.assertEqual(self.look("flint", more=tables)["way"], "table")
        for name, shape in (("bias", [2048]), ("scale", []), ("kernel", [1, 1, 3, 5])):  # each of them can be learned
            with self.subTest(name):
                self.assertNotEqual(self.look("flint", more={"model.layers.0.self_attn." + name: ["F32", shape]})["way"], "table")

    def test_a_step_between_the_heads_waits(self):
        """What the part of the attention gets is the stream: numbers that no axis of the stream has are read inside it."""
        size = of("flint", "config")["hidden_size"]
        for name, shape, way in (("lambda_q1", [64], "wait"), ("talking.weight", [64, 64], "wait"), ("mix.weight", [size, size], "part"), ("strength", [1], "part")):
            with self.subTest(name):
                found = self.look("flint", more={"model.layers.%d.self_attn.%s" % (layer, name): ["F32", shape] for layer in range(2)})
                self.assertEqual((found["way"], found["part"] and found["part"]["block"]), (way, "attention" if way == "part" else None))
                self.assertEqual("where no part reaches: model.layers.{bid}.self_attn.%s [" % name in found["why"], way == "wait")

    def test_a_loop_is_known_by_every_name_of_its_count(self):
        for key in ("num_loops", "n_loops", "num_recurrences", "n_recurrent_loops"):
            with self.subTest(key):
                self.assertIn("a loop over the same layers: " + key, self.look("flint", {key: 2})["why"])

    def test_a_configuration_without_sizes_waits(self):
        found = self.look("flint", {"num_hidden_layers": None})
        self.assertEqual(found["way"], "wait")
        self.assertIn("n_layer", found["why"])

    def test_a_count_of_a_stranger_has_a_bound(self):
        began = time.monotonic()
        self.assertEqual(self.look("flint", {"num_hidden_layers": 10**9})["way"], "wait")
        found = archtable.misfits(of("flint", "table"), {**of("flint", "config"), "num_hidden_layers": 10**9}, {})
        self.assertLess(time.monotonic() - began, 1)
        self.assertEqual(found, ["the configuration says num_hidden_layers 1000000000, and no loop is longer than 10000 rounds"])


class WrittenTest(unittest.TestCase):
    PROGRAM = """
def scale_of(position_ids):
    return torch.exp(0.1 * torch.log1p((position_ids.float() + 1) / 2048))[:, None]

class Rotary:
    def forward(self, x, position_ids):
        return x[..., ::2] * position_ids ** -1

def other(x):
    return x * 4096 + 0.5
"""

    def test_the_numbers_beside_a_position_are_read_from_the_program(self):
        with tempfile.TemporaryDirectory() as work:
            for name, text in (("MAKER.json", json.dumps({"own_code": True})), ("config.json", json.dumps({"model_type": "own"})), ("modeling_own.py", self.PROGRAM), ("broken.py", "def (:")):
                with open(os.path.join(work, name), "w", encoding="utf-8") as handle:
                    handle.write(text)
            self.assertEqual(archtable._written(None, work, work), [[0.1, 2048, 1]])


class FillTest(Base):
    def fill(self, name: str, order=None, config: dict | None = None):
        real = of(name, "config") if config is None else config
        return fill.fill(fill.text_of(real), {tensor: shape for tensor, (_, shape) in archtable._plain(tensors(name), real).items()}, options(), order)

    @staticmethod
    def targets(table: dict) -> dict:
        return {line["from"].partition("{bid}.")[2]: line["to"].partition("{bid}.")[2] for line in table["tensors"] if "{bid}" in line["from"] and "to" in line}

    def test_the_table_is_filled_from_names_and_shapes(self):
        table, notes, tries = self.fill("flint")
        self.assertEqual((notes, tries["left"]), ([], {}))
        taken = {re.sub(r"\{\wid\}", "#", line["from"]) for line in table["tensors"]}
        self.assertEqual({re.sub(r"\.\d+(?=\.)", ".#", tensor) for tensor in tensors("flint")}, taken)
        self.assertEqual((table["class"], table["options"]["n_expert"], table["options"]["attention_sinks"]), ("FlintForCausalLM", {"expr": "num_experts"}, True))
        text = table["options"]["expert_layers"]["expr"]
        config = of("flint", "config")
        self.assertEqual(archtable._converter().Table.__init__.__globals__["Expression"](text).value(config.__getitem__), [False, False, *[True] * 47])

    def test_a_usual_key_goes_in_at_once_also_when_it_is_neutral(self):
        options_ = self.fill("hyperclovax-14b")[0]["options"]
        self.assertEqual(of("hyperclovax-14b", "config")["residual_multiplier"], 1)
        self.assertEqual((options_["embedding_scale"], options_["residual"], options_["residual_scale"]), ({"expr": "embedding_multiplier"}, "scaled", {"expr": "residual_multiplier"}))

    ORDER = ["input_layernorm", "self_attn", "self_attn.q_proj", "self_attn.o_proj", "post_norm1", "post_attention_layernorm", "mlp", "mlp.gate_proj", "post_norm2"]

    def test_the_order_of_the_program_places_the_norms(self):
        table = self.fill("hyperclovax-14b", self.ORDER)[0]
        placed = self.targets(table)
        self.assertEqual([placed[name + ".weight"] for name in ("input_layernorm", "post_norm1", "post_attention_layernorm", "post_norm2")], ["attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"])
        self.assertEqual((table["options"]["attention_norm_place"], table["options"]["ffn_norm_place"]), ("both", "both"))

    def test_without_an_order_the_names_decide(self):
        placed = self.targets(self.fill("flint")[0])
        self.assertEqual((placed["input_layernorm.weight"], placed["post_attention_layernorm.weight"]), ("attn_norm.weight", "ffn_norm.weight"))
        self.assertNotEqual(self.targets(self.fill("hyperclovax-14b")[0]), self.targets(self.fill("hyperclovax-14b", self.ORDER)[0]))  # there the names mislead

    def test_query_key_and_value_in_one_matrix_are_cut_in_two_ways(self):
        """One behind the other, or head by head; which of them it is only the numbers say. Both give every part its shape, with and without groups."""
        config = {"num_hidden_layers": 1, "hidden_size": 48, "num_attention_heads": 6, "intermediate_size": 64, "vocab_size": 99, "max_position_embeddings": 64, "layer_norm_eps": 1e-5}
        for heads in (6, 2):
            rows = (6 + 2 * heads) * 8
            shapes = {"m.embed_in.weight": [99, 48], "embed_out.weight": [99, 48], "m.final_layer_norm.weight": [48], "m.layers.0.input_layernorm.weight": [48], "m.layers.0.post_attention_layernorm.weight": [48],
                      "m.layers.0.attention.query_key_value.weight": [rows, 48], "m.layers.0.attention.query_key_value.bias": [rows], "m.layers.0.attention.dense.weight": [48, 48],
                      "m.layers.0.mlp.dense_h_to_4h.weight": [64, 48], "m.layers.0.mlp.dense_4h_to_h.weight": [48, 64]}
            read_ = {**config, "num_key_value_heads": heads}
            table, notes, tries = fill.fill(read_, shapes, options())
            self.assertEqual((tries["left"], table["options"]["output"]), ({}, "separate"))
            self.assertEqual({line["to"] for line in table["tensors"] if line["from"] == "embed_out.weight"}, {"output.weight"})
            self.assertEqual([len(way["instead"]) for way in tries["packed query"]], [2, 2])
            table["options"]["o_bias"] = False
            for way in tries["packed query"]:
                with self.subTest(heads=heads, way=way["instead"][0].get("do")):
                    laid = {**table, "tensors": [line for line in table["tensors"] if "query_key_value" not in line["from"]] + way["instead"]}
                    found = archtable.misfits(laid, read_, {name: ["F32", shape] for name, shape in shapes.items()})
                    self.assertEqual([line for line in found if "has no effect here" not in line], [])  # the search takes those options out

    def test_matrices_of_the_shared_experts_that_are_stored_turned_are_turned_back(self):
        config = {**of("ergo", "config"), "shared_intermediate_size": 7168}  # as the small models have it: another width than the stream's
        shapes = {tensor: [7168 if at == (0 if "down" in tensor else 1) else size for at, size in enumerate(shape)] if re.search(r"shared_(?:up|down)_proj", tensor) else shape
                  for tensor, (_, shape) in archtable._plain(tensors("ergo"), config).items()}
        table, _, tries = fill.fill(fill.text_of(config), shapes, options())
        turned = {line["to"]: line.get("do") for line in table["tensors"] if "shexp.weight" in line.get("to", "") and "norm" not in line["to"]}
        self.assertEqual(turned, {"blk.{bid}.ffn_down_shexp.weight": ["transpose"], "blk.{bid}.ffn_up_shexp.weight": ["transpose"]})
        self.assertEqual((table["options"]["n_ff_shared"], tries["sizes"]["n_ff_shared"]), ({"expr": "shared_intermediate_size"}, 7168))

    def test_an_option_that_the_program_does_not_know_stops_it(self):
        known = options()
        known["options"].append({**known["options"][0], "name": "ffn_twist"})
        with self.assertRaisesRegex(fill.Unknown, "ffn_twist"):
            fill.fill(of("flint", "config"), {}, known)

    def test_every_move_of_the_search_is_an_option_or_one_of_three(self):
        names = {option["name"] for option in options()["options"]}
        self.assertEqual({move for moves in fill.MOVES["acts"].values() for move in moves} - names, {"norm places", "packed query", "norm weights + 1"})
        self.assertEqual({*fill.MOVES["neutral"], *fill.MOVES["worked_out"]}, names)

    def test_no_rule_names_a_model(self):
        """A rule that knew one of these models would pass here and fail on the next one that is published."""
        blind = json.loads(read(ARCHS, "blind.json"))
        exams = [*archexam.names(), *(archexam.source(name)["model_type"] for name in archexam.names())]
        names = {re.sub("[^a-z0-9]", "", name.lower()) for name in (*NAMES, *(of(name, "config")["model_type"] for name in NAMES), *blind, *exams)}
        prompts = [os.path.join(os.path.dirname(archtable.__file__), "prompts", name) for name in os.listdir(os.path.join(os.path.dirname(archtable.__file__), "prompts")) if name.startswith("arch-")]
        for path in [*FILES, *prompts]:
            with open(path, encoding="utf-8") as handle:
                words = {re.sub("[^a-z0-9]", "", word) for word in re.findall(r"[a-z0-9_.-]+", handle.read().lower())}
            self.assertEqual(words & names, set(), path)


class KeysTest(unittest.TestCase):
    RESOLVED = {"n_layer": 4, "router": "sigmoid", "rope_size": [0, 0, 24, 24], "window": 9, "rope_scaling_factor": None, "attention_gate": "none", "residual_scale": 1.0}

    def by(self, key: str, value) -> str:
        return keys.by_rule(key, value, self.RESOLVED)[0]

    def test_a_key_that_nobody_reads_is_answered_or_a_doubt(self):
        for key, value, by in (("router_score_function", of("flint", "config")["router_score_function"], "agrees"), ("no_rope_layer_indices", [0, 1, 7], "agrees"), ("no_rope_layer_indices", [0, 2, 7], "doubt"), ("use_sliding_window", True, "agrees"),
                               ("rope_parameters.full_attention.partial_rotary_factor", of("lfm3", "config")["rope_parameters"]["full_attention"]["partial_rotary_factor"], "doubt"), ("router_score_function", "softmax", "doubt"),
                               ("strange_multiplier", 1.0, "neutral"), ("strange_flag", False, "neutral"), ("strange_flag", True, "doubt"), ("strange", None, "neutral"), ("router_aux_loss_coef", 0.0005, "list")):
            with self.subTest(key, value=value):
                self.assertEqual(self.by(key, value), by)

    def test_every_harmless_key_has_a_reason(self):
        entries = json.loads(read(os.path.dirname(keys.__file__), "harmless.json"))
        self.assertTrue(all(set(entry) == {"pattern", "why"} and re.fullmatch(r"\w+", entry["pattern"]) and entry["why"].strip() for entry in entries))
        self.assertEqual(len({entry["pattern"] for entry in entries}), len(entries))

    def test_a_key_that_only_holds_a_harmless_word_is_not_harmless(self):
        for key in ("attn_output_gate", "output_gate_type", "mla_use_output_gate", "moe_router_dtype", "original_max_position_embeddings", "max_position_embeddings"):
            with self.subTest(key):
                self.assertNotEqual(self.by(key, 77), "list")

    def test_a_limit_is_tried_far_away_too(self):
        self.assertEqual(keys.others(8192, options()), [8193, 16384, 81, 819200, 16])
        self.assertEqual(keys.others("sigmoid", options()), ["softmax", "softmax_chosen", "sqrtsoftplus"])

    def test_a_key_is_changed_where_the_file_has_it(self):
        self.assertEqual(keys.put({"rope_theta": 1.0}, "rope_parameters.rope_theta", 2.0), {"rope_theta": 2.0})
        self.assertEqual(keys.put({"text_config": {"a": 1}}, "a", 2), {"text_config": {"a": 2}})
        self.assertEqual(keys.put({"rope_parameters": {"rope_theta": 1.0}}, "b", 2), {"rope_parameters": {"rope_theta": 1.0}, "b": 2})


class MisfitsTest(Base):
    def test_a_table_is_laid_on_the_real_sizes(self):
        for name in ("flint", "minicpm5-moe"):
            table, config, real = of(name, "table"), {**DEFAULTS, **of(name, "config")}, tensors(name)
            with self.subTest(name):
                self.assertEqual(archtable.misfits(table, config, real), [])
            with self.subTest(name + ": a size of the small model"):
                found = archtable.misfits({**table, "options": {**table["options"], "n_ff": 112}}, config, real)
                self.assertTrue(any("'blk.0.ffn_up.weight' must be 112 x 2048 = n_ff 112 x n_embd 2048, but 'model.layers.0.mlp.up_proj.weight' makes it %d x 2048" % config["intermediate_size"] in line for line in found), found)
            with self.subTest(name + ": one more"):
                found = archtable.misfits(table, config, {**real, "model.layers.3.self_attn.strange.weight": ["BF16", [7, 9]]})
                self.assertEqual(found, ["tensor 'model.layers.3.self_attn.strange.weight' [7, 9] of the checkpoint: no line of the table takes it"])
            with self.subTest(name + ": one less"):
                found = archtable.misfits(table, config, {tensor: entry for tensor, entry in real.items() if tensor != "model.layers.5.self_attn.o_proj.weight"})
                self.assertEqual(len(found), 1)
                self.assertIn("'blk.5.attn_output.weight' is missing", found[0])

    def test_a_table_of_the_small_models_is_laid_on_the_names_of_the_real_files(self):
        """The text model stands inside another there, beside a tower for pictures, and one file has the mask of an older release."""
        table, config = of("flint", "table"), of("flint", "config")
        outer = {"architectures": ["FlintForConditionalGeneration"], "model_type": "flint_sees", "text_config": config, "vision_config": {"hidden_size": 1152, "depth": 27}}
        real = {**{name.replace("model.", "model.language_model.", 1): entry for name, entry in tensors("flint").items()}, "model.visual.blocks.0.attn.qkv.weight": ["BF16", [3456, 1152]],
                "model.visual.merger.norm.bias": ["BF16", [1152]], "model.language_model.layers.0.self_attn.bias": ["U8", [1, 1, 64, 64]]}
        self.assertTrue(archtable.misfits(table, outer, real))
        laid = archtable.on_the_real_names(table, outer, real)
        self.assertEqual((archtable.misfits(laid, outer, real), laid["class"]), ([], "FlintForConditionalGeneration"))
        self.assertEqual([line["from"] for line in laid["tensors"] if "drop" in line], ["model.language_model.layers.{bid}.self_attn.bias", "model.visual.{any}"])
        self.assertIn("vision_config", laid["not_read"])
        self.assertEqual(archtable.on_the_real_names(laid, outer, real), laid)
        self.assertEqual(archtable.on_the_real_names(table, config, tensors("flint")), table)

    def test_names_that_differ_in_more_than_their_beginning_stay_a_misfit(self):
        table, config = of("flint", "table"), of("flint", "config")
        real = {name.replace("self_attn.q_proj", "self_attn.ask"): entry for name, entry in tensors("flint").items()}
        self.assertTrue(archtable.misfits(archtable.on_the_real_names(table, config, real), config, real))

    def test_no_expression_of_a_table_runs_long(self):
        table, config = of("flint", "table"), of("flint", "config")
        for expression in ("sum([1 for i in range(vocab_size) for j in range(vocab_size)])", "len('a' * vocab_size * vocab_size)", "vocab_size ** vocab_size"):
            with self.subTest(expression):
                began = time.monotonic()
                self.assertEqual(len(archtable.misfits({**table, "options": {**table["options"], "n_ff": {"expr": expression}}}, config, {})), 1)
                self.assertLess(time.monotonic() - began, 1)

    def test_the_numbers_beside_a_compression_are_no_tensors_of_the_model(self):
        config, real = of("kolibri-1", "config"), tensors("kolibri-1")
        self.assertFalse([name for name in archtable._plain(real, config) if name.endswith("_scale_inv")])
        self.assertEqual(archtable._plain({"a.weight_packed": ["I32", [16, 8]], "a.weight_scale": ["F32", [16, 1]], "a.weight_shape": ["I64", [2]], "b.scale": ["F32", [16]]}, {"quantization_config": {"quant_method": "compressed-tensors"}}),
                         {"a.weight": ["I32", [16, 64]], "b.scale": ["F32", [16]]})


def weights(entries: dict[str, list], size: int = 4096) -> bytes:
    """A safetensors file with these tensors, whose numbers are zeros."""
    header, at = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, shape) in entries.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + bytes(at)


class SourceTest(Base):
    REPO = "maker/Flint-1B"
    CONFIG = {"model_type": "flint", "architectures": ["FlintForCausalLM"], "transformers_version": "4.57.1", "hidden_size": 8}

    def setUp(self):
        super().setUp()
        self.site = FakeHf()
        self.addCleanup(self.site.close)

    def read(self, files: dict, config: dict | None = None, repo: str | None = None) -> dict:
        repo = repo or self.REPO
        self.site.add_repo(repo, SHA, {"config.json": json.dumps({**self.CONFIG, **(config or {})}).encode(), **files})
        return archtable.read_source(repo, self.work, base_url=self.site.url, note=lambda said: None)

    def test_only_the_headers_of_the_weights_are_read(self):
        one, two = weights({"model.embed_tokens.weight": ["BF16", [512, 8]]}, 2**22), weights({"lm_head.weight": ["BF16", [512, 8]]}, 2**22)
        source = self.read({"model-00001-of-00002.safetensors": one, "model-00002-of-00002.safetensors": two, "tokenizer.json": b"{}", "README.md": b"words"})
        self.assertEqual(source["tensors"], {"model.embed_tokens.weight": ["BF16", [512, 8]], "lm_head.weight": ["BF16", [512, 8]]})
        asked = [headers["range"] for path, headers in self.site.requests if path.startswith("/cdn/") and path.endswith(".safetensors")]
        read_ = sum(int(last) - int(first) + 1 for first, last in (re.fullmatch(r"bytes=(\d+)-(\d+)", each).groups() for each in asked))
        self.assertEqual(read_, sum(8 + int.from_bytes(file[:8], "little") for file in (one, two)))
        self.assertEqual((source["parameters"], source["bits"], source["library"], source["classes"], source["model_type"], source["sha"]), (8192, 16, "4.57.1", ["FlintForCausalLM"], "flint", SHA))
        self.assertEqual({file["path"]: file["bytes"] for file in source["files"]}["model-00001-of-00002.safetensors"], len(one))
        self.assertEqual(sorted(os.listdir(self.work)), ["SOURCE.json", "config.json", "tokenizer.json"])
        self.assertEqual(json.loads(read(self.work, "SOURCE.json")), source)

    def test_a_site_that_sends_the_whole_file_is_not_read_to_its_end(self):
        self.site.honour_range = False
        self.assertEqual(self.read({"model.safetensors": weights({"a.weight": ["F32", [4, 4]]}, 2**22)})["tensors"], {"a.weight": ["F32", [4, 4]]})

    def test_a_header_that_is_none_is_an_error(self):
        for content in (b"\xff" * 64, struct.pack("<Q", 20) + b"no header at all, no" + bytes(64)):
            with self.subTest(content[:8]), self.assertRaises(hf.HfError):
                self.read({"model.safetensors": content})

    def test_the_maker_of_the_program_is_named(self):
        files = {"model.safetensors": weights({"a.weight": ["F32", [4, 4]]}), "modeling_flint.py": b"class FlintForCausalLM: ..."}
        source = self.read(files, {"auto_map": {"AutoModelForCausalLM": "modeling_flint.FlintForCausalLM"}})
        self.assertEqual((source["own_program"], source["account"]), (True, "maker"))
        self.assertTrue(os.path.exists(os.path.join(self.work, "modeling_flint.py")))
        source = self.read(files, {"auto_map": {"AutoModelForCausalLM": "other/Flint--modeling_flint.FlintForCausalLM"}}, "someone/Flint-copy")
        self.assertEqual(source["account"], "other")
        del files["modeling_flint.py"]
        self.assertFalse(self.read(files, repo="maker/Flint-plain")["own_program"])
        self.assertFalse(os.path.exists(os.path.join(self.work, "modeling_flint.py")))  # of the repository that was read before

    def refused(self, files: dict, config: dict | None = None) -> str:
        with self.assertRaises(archtable.ArchTableError) as caught:
            self.read(files, config)
        self.assertEqual(str(caught.exception).count("\n"), 0)
        return caught.exception.says

    def test_a_model_that_asks_for_an_account_is_said(self):
        def closed(query):
            return 403, {}, {"error": "gated"}
        self.site.api["/api/models/" + self.REPO] = closed
        with self.assertRaises(archtable.ArchTableError) as caught:
            archtable.read_source(self.REPO, self.work, base_url=self.site.url)
        self.assertEqual(caught.exception.says, "Per leggere «Flint-1B» serve un accesso che il suo autore dà di persona: non posso prenderlo da solo.")

    def test_weights_in_another_form_are_said(self):
        self.assertIn("non ha pubblicato i pesi", self.refused({"pytorch_model.bin": b"x"}))

    def test_compressed_weights_are_said(self):
        file = {"model.safetensors": weights({"a.weight": ["U8", [4, 4]]})}
        self.assertIn("(bitsandbytes)", self.refused(file, {"quantization_config": {"quant_method": "bitsandbytes"}}))
        self.assertIn("(mxfp4)", self.refused(file, {"quantization_config": {"quant_method": "mxfp4"}}))
        self.assertEqual(self.read(file, {"quantization_config": {"quant_method": "fp8"}})["model_type"], "flint")  # the converter opens this one


if __name__ == "__main__":
    unittest.main()
