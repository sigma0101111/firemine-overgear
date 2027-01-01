"""What a program can say of an architecture that no engine reads: what its repository has, whether the general model file has a word for all of it, and the table that says it in those words.

- `read_source`: the configuration, the words and the Python files of the repository, and the names and the shapes of its weights, of which nothing else is read (`SOURCE.json`).
- `look`: a table, a table and one part of its own, or nothing that overgear can write (`LOOK.json`).
- `misfits`: a table laid on the real sizes, before anything large is downloaded.
- `search`: the table, tried on the two small models of the judge until the numbers are the maker's (`TABLE.json`, `table.json`).
- `keys`: the keys of the configuration that the table does not read, each with the reason or as a doubt (`KEYS.json`).

What `search` and `keys` try runs in the judge's box, with the files `search.py`, `keys.py`, `fill.py`, `moves.json` and `harmless.json` of `overgear/judge/`. None of them judges: the seal of `archjudge` does not cover them, and
`archjudge.verdict` says what is right. The options, their values and their usual keys are those of `scripts/llama-fm-patches/options.json`; no rule here names a model. The files and their keys are in overgear/docs/REFERENCE.md."""

from __future__ import annotations

import ast
import contextlib
import functools
import glob
import hashlib
import json
import math
import operator
import os
import re
import shutil
import types

from overgear import archjudge, fsio, hf, trees
from overgear.judge import fill as filler
from overgear.judge import keys as key_rules

FAMILY = "llama-fm"
PATCH = "0001-models-one-general-graph-steered-by-keys.patch"  # the one that has the converter
ACTIVATIONS = "activations.py"  # transformers' own, which the program of every maker calls by the name of the activation
SOURCE, LOOK, TABLE, KEYS = "SOURCE.json", "LOOK.json", "TABLE.json", "KEYS.json"
# What is copied of a repository beside its Python files, all from its top folder: what the maker's classes, the converter and the prompt read.
WORDS = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja", "chat_template.json", "generation_config.json", "hf_quant_config.json")
COPIED_MAX_BYTES = 64 * 2**20
MOST_LAYERS = filler.MOST_LAYERS
# The compressions that the base class of the converter turns back into numbers (`dequant_model` in conversion/base.py); it refuses every other `quant_method`.
UNPACKED = ("bitnet", "fp8", "bsgemm-moe", "mxfp8", "gptq", "compressed-tensors", "modelopt", "modelopt_mixed")
UNPACKED_FORMATS = ("float-quantized", "int-quantized", "naive-quantized", "pack-quantized", "nvfp4-pack-quantized", "mixed-precision")  # of compressed-tensors
# What a compression keeps beside the numbers of a tensor: `<tensor><one of these>`, or in the place of its last word.
BESIDE = re.compile(r"(_scale_inv|_scale|_zero_point|_shape|_global_scale|_g_idx)$|\.(qzeros|scales|g_idx|input_scale|activation_scale|\w+_activation_scale|k_scale|v_scale|input_zero_point|output_scale|output_zero_point)$")
BITS = {"F64": 64, "I64": 64, "U64": 64, "F32": 32, "I32": 32, "U32": 32, "BF16": 16, "F16": 16, "I16": 16, "U16": 16}
# How long the programs in the box may take to begin and to end, beside the time of the search itself.
AROUND_S = 180.0
KEYS_S = 900.0

# The parts of a model that sees or hears, by the names of its tensors: it is looked at as its text model.
SENSES = re.compile(r"(?:^|\.)(?:\w+_)?(?:vision|visual|image|audio|speech|video|multi_?modal|mm)(?:_\w+)?\.")
# What a file can hold beside the weights: tables that the maker's program makes anew. The mask of the tokens to come is one too (`_is_made_anew`).
MADE_ANEW = re.compile(r"(?:^|\.)(?:(?:original_)?inv_freq|masked_bias)$")
# What stands in the section "Out of reach" of the interface: what it is, whether it is a kind of memory, the keys that say it (a value that is nothing says nothing) and the tensors that have it. Layers that draft tokens are said by
# their tensors alone: a repository without them has the key, and no such layer.
OUT_OF_REACH = (
    ("a recurrent layer, a linear attention or a convolution", True, r"mamba_\w+|ssm_\w+|state_size|linear_(?:key|value|num|conv)_\w+|conv_L_cache|conv_kernel(?:_size)?|hybrid_override_pattern|layers_block_type|rwkv_\w+",
     r"mamba|\.(?:A_log|x_proj|dt_proj|dt_bias)\b|linear_attn|\.conv\d*d?\.|time_mix|state_space"),
    ("latent attention", True, r"[qk]v?_lora_rank|mla_\w+", r"\b(?:kv_[ab]_proj\w*|q_[ab]_proj)\b"),
    ("a sparse choice of keys", True, r"index_topk|index_head_dim|index_n_heads|\w*sparse_attention\w*|moba_\w+|nsa_\w+", r"\bindexer\b"),
    ("a memory of n-grams", True, r"\w*engram\w*|\w*n_?gram_\w+", r"engram|ngram"),
    ("a mix across the layers", True, r"\w*hyper_?connection\w*|mhc_\w+|attention_residuals?|value_residuals?|relay_after_layer", r"hyper_?connection|\bmhc\b|value_residual"),
    ("layers that take keys and values from another layer", True, r"num_kv_shared_layers|kv_shar\w+|cla_share\w*", None),
    ("a loop over the same layers", True, r"n(?:um)?_loops|loop_count|n(?:um)?_recurren\w+|recurrent_depth|total_ut_steps|num_loop_\w+", None),
    ("positions that are no rotation", False, r"alibi|use_alibi|learned_pos\w*", r"\b(?:wpe|embed_positions|position_embeddings|pos_emb)\b"),
    ("an encoder", False, r"is_encoder_decoder|encoder_layers", r"(?:^|\.)encoder\."),
    ("layers that draft tokens", False, None, r"\b(?:mtp|nextn)\w*\b"),
    ("an embedding for each layer", False, r"hidden_size_per_layer_input|vocab_size_per_layer_input", r"per_layer_(?:input|embed|model|projection)|embed_tokens_per_layer"),
    ("a router of more than one matrix", False, r"router_hidden_size|router_num_layers", r"router_mlp|router\.(?:layers|\d+)\.|(?:gate|router)\.(?:fc|w|linear)\d"),
    ("a window that sees to both sides", False, r"use_bidirectional_attention|bidirectional_\w+", None),
)
KNOWN_LAYERS = ("full_attention", "sliding_attention")
KNOWN_ROTATIONS = ("default", "linear", "yarn", "llama3")
# The blocks of the interface: whose tensor a name without a place is (the first that fits), and the keys that a part of its own would read.
BLOCKS = (
    ("residual", r"resid|skip_|highway|layer_?scale", r"resid|skip"), ("attention_gate", r"att\w*\.\w*gat", r"att\w*gat|gat\w*att"), ("shared_experts", r"shared", r"shared"),
    ("experts", r"expert|moe|router|mlp\.gate|feed_forward\.gate|balanc", r"expert|moe|router"), ("query", r"att\w*\..*(?:(?:q|query|head)\w*_(?:scale|temp)|temperature)", r"query|temperature"),
    ("norm", r"norm|\bln", r"norm"), ("attention", r"att\w*\.", r"att"), ("ffn", r"mlp|feed_forward|ffn|\bff\b", r"mlp|ffn|feed_forward"),
    ("embedding", r"embed|wte|^(?!.*\{bid\}).*tok", r"embed"), ("head", r"head|^(?!.*\{bid\}).*(?:output|logit)", r"head_bias|logit"),
)

SAYS = {
    "account": "Per leggere «%s» serve un accesso che il suo autore dà di persona: non posso prenderlo da solo.",
    "no weights": "Chi ha fatto «%s» non ha pubblicato i pesi in una forma che so leggere: aspetto e riprovo ogni giorno.",
    "compressed": "I pesi di «%s» sono pubblicati solo compressi in un modo (%s) che non so aprire: aspetto il motore ufficiale e riprovo ogni giorno.",
    "table": "È fatto di pezzi che conosco.",
    "part": "Ha un pezzo che non conosco: provo a scriverlo.",
    "memory": "%s ha una memoria di tipo nuovo, che non so scrivere: aspetto il motore ufficiale e riprovo ogni giorno.",
    "beyond": "%s ha un pezzo di un tipo che non so scrivere: aspetto il motore ufficiale e riprovo ogni giorno.",
    "parts": "%s ha %d pezzi che non conosco: aspetto il motore ufficiale e riprovo ogni giorno.",
    "sizes": "Non capisco le misure di %s: aspetto il motore ufficiale e riprovo ogni giorno.",
}


class ArchTableError(ValueError):
    """There is nothing to look at, or no table to try. `says`: the sentence for the user, when it is about his model."""

    def __init__(self, message: str, says: str | None = None):
        super().__init__(message)
        self.says = says


def _read(*names) -> dict:
    with open(os.path.join(*names), encoding="utf-8") as handle:
        return json.load(handle)


def options_path() -> str:
    return os.path.join(trees.FAMILIES[FAMILY].patch_dir, "options.json")


def _name(repo: str) -> str:
    return repo.rsplit("/", 1)[-1]


# ---------------------------------------------------------------- the repository

def read_source(repo: str, directory: str, revision: str | None = None, base_url: str = hf.BASE_URL, note=print) -> dict:
    """What there is to know of a repository without its weights: the configuration, the files of the words and the Python files of its top folder are copied into `directory`, and `SOURCE.json` beside them is what is returned:
    `{"repo", "sha", "model_type", "classes", "own_program", "account", "library", "files", "tensors", "parameters", "bits"}`. `files` has the weights too, which stay there: of them the headers alone are read. ArchTableError, with
    the sentence for the user, when an account is asked for, when there are no safetensors, and when the weights have a compression that the converter does not open."""
    try:
        return _read_source(repo, directory, revision, base_url, note)
    except hf.HfError as error:
        if error.status in (401, 403):
            raise ArchTableError("%s asks for an account; accept its terms on the site and bring the files yourself" % repo, SAYS["account"] % _name(repo)) from None
        raise


def _read_source(repo, directory, revision, base_url, note) -> dict:
    sha = revision or hf.revision(repo, base_url)["sha"]
    listed = [file for file in hf.files(repo, sha, base_url) if "/" not in file["path"]]
    weights = [file for file in listed if file["path"].endswith(".safetensors")]
    weights = [file for file in weights if file["path"].startswith("model")] or weights  # some repositories have them twice, in two forms
    copied = [file for file in listed if file["path"] == "config.json" or file["path"] in WORDS or re.fullmatch(r"\w[\w-]*\.py", file["path"])]
    if not weights or not any(file["path"] == "config.json" for file in copied):
        raise ArchTableError("%s has no %s; name another repository" % (repo, "weights in safetensors" if not weights else "config.json"), SAYS["no weights"] % _name(repo))
    os.makedirs(directory, exist_ok=True)
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):  # what an older revision had and this one has not
        for file in _read(directory, SOURCE)["files"]:
            if os.path.basename(file["path"]) == file["path"] and not file["path"].endswith(".safetensors"):
                os.unlink(os.path.join(directory, file["path"]))
    for file in copied:
        if file["size"] > COPIED_MAX_BYTES:
            raise ArchTableError("%s of %s has %d bytes, and at most %d are read of such a file; name another repository" % (file["path"], repo, file["size"], COPIED_MAX_BYTES))
        place = os.path.join(directory, file["path"])
        for old in (place, place + ".part"):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(old)
        hf.download(repo, sha, file["path"], file["size"], file["sha256"], place, base_url, note=lambda said: None)
        with open(place, "rb") as handle:
            file["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    try:
        config = _read(directory, "config.json")
        kind = config["model_type"]
    except (ValueError, KeyError, TypeError):
        raise ArchTableError("the config.json of %s does not say what model it is; name another repository" % repo, SAYS["no weights"] % _name(repo)) from None
    refused = _refused_compression(config, directory)
    if refused:
        raise ArchTableError("the weights of %s are compressed with %s, which the converter does not open; name a repository with plain weights" % (repo, refused), SAYS["compressed"] % (_name(repo), refused))
    note("overgear: reading the names and the sizes of the weights of %s (%d files)" % (repo, len(weights)))
    tensors = {}
    for file in weights:
        tensors.update(hf.tensors(repo, sha, file["path"], file["size"], base_url))
    parameters = sum(math.prod(shape) for _, shape in _plain(tensors, config).values())
    bits = 8 * sum(file["size"] for file in weights) / max(parameters, 1)
    published = [BITS.get(dtype, 8) for dtype, shape in tensors.values()]
    named = (config.get("auto_map") or {}).get("AutoModelForCausalLM") or next(iter((config.get("auto_map") or {}).values()), None)
    source = {"repo": repo, "sha": sha, "model_type": kind, "classes": config.get("architectures") or [], "own_program": bool(named) and any(file["path"].endswith(".py") for file in copied),
              "account": (str(named).partition("--")[0] if "--" in str(named) else repo).partition("/")[0],  # the class can stand in another repository
              "library": config.get("transformers_version"), "files": [{"path": file["path"], "bytes": file["size"], "sha256": file["sha256"]} for file in [*copied, *weights]],
              "tensors": tensors, "parameters": parameters, "bits": published[0] if len(set(published)) == 1 and "quantization_config" not in config else round(bits, 1)}
    fsio.write_json(os.path.join(directory, SOURCE), source)
    return source


def _refused_compression(config: dict, directory: str) -> str | None:
    """The name of the compression of the weights when the converter's base class refuses it."""
    said = config.get("quantization_config") or filler.text_of(config).get("quantization_config") or {}
    method, form = said.get("quant_method"), said.get("format")
    if not method and os.path.exists(os.path.join(directory, "hf_quant_config.json")):
        with contextlib.suppress(ValueError, AttributeError):
            method = ((_read(directory, "hf_quant_config.json").get("producer") or {}).get("name") or "").lower()
    if not method:
        return None
    if method not in UNPACKED:
        return str(method)
    return "%s, %s" % (method, form) if method == "compressed-tensors" and form not in UNPACKED_FORMATS else None


def _plain(tensors: dict[str, list], config: dict) -> dict[str, list]:
    """The tensors as they are once the converter has opened a compression: what it keeps beside the numbers is no tensor of the model, and numbers that lie several in a byte have the shape that they come from."""
    said, found = config.get("quantization_config") or filler.text_of(config).get("quantization_config") or {}, {}
    groups = said.get("config_groups")
    group = next((one["weights"] for one in groups.values() if isinstance(one, dict) and isinstance(one.get("weights"), dict)), {}) if isinstance(groups, dict) else {}
    bits = next((n for n in (group.get("num_bits"), said.get("bits")) if type(n) is int and 0 < n <= 32), 4)
    for name, (dtype, shape) in tensors.items():
        beside = BESIDE.search(name) if said else None
        if beside:
            base = name[:beside.start()]
            if any(other in tensors for other in (base, base + ".weight", base + "_packed", base + ".qweight", base.rpartition(".")[0] + ".weight")):
                continue
        if said and name.endswith("_packed"):
            name, shape = name.removesuffix("_packed"), [*shape[:-1], shape[-1] * BITS.get(dtype, 8) // bits]
        elif said and name.endswith(".qweight") and len(shape) == 2:
            name, shape = name.removesuffix("qweight") + "weight", [shape[1], shape[0] * 32 // bits]
        elif said.get("quant_method") == "bitnet" and dtype == "U8" and len(shape) == 2:
            shape = [4 * shape[0], shape[1]]
        found[name] = [dtype, list(shape)]
    return found


# ---------------------------------------------------------------- the look

def look(source: dict, directory: str) -> dict:
    """What it takes to read this model, `LOOK.json` in `directory`: `{"way", "says", "why", "part"}`. `table`: the general model file has a word for every tensor. `part`: what is left over belongs to one block of it, and `part` is what
    a part of its own is written from: the block, `tensors` (the maker's name with `{bid}` for the layer, and each axis in the words of the table) and `keys` of the configuration. `wait`: something that is out of reach, the
    left-overs of more than one block, or a step between the heads of the attention. Names, shapes and keys alone are read here; that the numbers are right is the judge's word. A model that also sees or hears is looked at as its text model."""
    config, name = filler.text_of(_read(directory, "config.json")), _name(source["repo"])
    shapes = {tensor: shape for tensor, (_, shape) in _plain(source["tensors"], config).items() if not SENSES.search(tensor) and not _is_made_anew(tensor, shape)}
    found = _looked(config, shapes, name)
    fsio.write_json(os.path.join(directory, LOOK), found)
    return found


def _looked(config: dict, shapes: dict, name: str) -> dict:
    beyond = _beyond(config, shapes)
    if beyond:
        return {"way": "wait", "says": SAYS["memory" if any(memory for _, memory in beyond) else "beyond"] % name, "why": "; ".join(what for what, _ in beyond), "part": None}
    try:
        table, _, tries = filler.fill(config, shapes, _read(options_path()))
    except filler.Unknown as error:
        return {"way": "wait", "says": SAYS["sizes"] % name, "why": str(error), "part": None}
    left = {tensor: _block_of(tensor) for tensor in tries["left"]}
    blocks = sorted({block or "none of the blocks" for block in left.values()})
    if not left:
        return {"way": "table", "says": SAYS["table"], "why": "every tensor has a place", "part": None}
    why = "; ".join("%s %s: %s" % (tensor, tries["left"][tensor], left[tensor] or "no block") for tensor in sorted(left))[:2000]
    if len(blocks) > 1 or None in left.values():
        return {"way": "wait", "says": SAYS["parts"] % (name, len(blocks)) if len(blocks) > 1 else SAYS["beyond"] % name, "why": why, "part": None}
    block, tensors = blocks[0], dict(tries["left"])
    between = [tensor for tensor, shape in tensors.items() if block == "attention" and math.prod(shape) > 1 and tries["sizes"]["n_embd"] not in shape]
    if between:  # that part gets the stream and gives it back: the scores, the memory of keys and values and what each head reads of it are inside the ordinary one
        return {"way": "wait", "says": SAYS["beyond"] % name, "why": "a step between the heads of the attention, where no part reaches: " + ", ".join("%s %s" % (tensor, tensors[tensor]) for tensor in sorted(between)), "part": None}
    if block == "attention_gate":  # the part replaces the whole gate: what the table had placed of it is the part's too
        tensors.update({line["from"]: _shape_of(line["from"], shapes) for line in table["tensors"] if line.get("to", "").startswith("blk.{bid}.attn_gate.")})
        table["tensors"] = [line for line in table["tensors"] if line["from"] not in tensors]
    pattern, read = next(keys for name, _, keys in BLOCKS if name == block), _names_in(table)
    keys = [key for key, value in key_rules.leaves(config) if re.search(pattern, key) and key not in read and not re.search(r"dropout|initializer|loss", key) and _is_readable(value)]
    return {"way": "part", "says": SAYS["part"], "why": why, "part": {"block": block, "tensors": {tensor: _axes(tensor, shape, tries["sizes"]) for tensor, shape in sorted(tensors.items())}, "keys": keys}}


def _is_made_anew(tensor: str, shape: list[int]) -> bool:
    """Whether a tensor is no weight: a table that the maker's program computes when it starts, which older releases of the library left in the file. A mask is as wide as it is long, for one text and one head."""
    return bool(MADE_ANEW.search(tensor)) or len(shape) == 4 and shape[:2] == [1, 1] and shape[2] == shape[3] > 1


def _is_something(value) -> bool:
    return value not in (None, False, 0, "", [], {})


def _beyond(config: dict, shapes: dict) -> list[tuple[str, bool]]:
    """What the model has of the section "Out of reach": `[(what, whether it is a kind of memory)]`."""
    found = []
    layers = config.get("layer_types")
    strange = sorted({str(kind) for kind in layers} - set(KNOWN_LAYERS)) if isinstance(layers, list) else []
    if strange:
        found.append(("layer_types has %s" % ", ".join(strange), True))
    rotation = config.get("rope_parameters") or config.get("rope_scaling") or {}
    for part in [rotation, *rotation.values()] if isinstance(rotation, dict) else []:
        kind = (part.get("rope_type") or part.get("type")) if isinstance(part, dict) else None
        if isinstance(kind, str) and kind not in (*KNOWN_ROTATIONS, "mrope"):  # three equal positions, as a text has them, turn like one
            found.append(("a rotation of the kind %s" % kind, False))
    names = {filler.numberless(tensor) for tensor in shapes}
    for what, memory, keys, tensors in OUT_OF_REACH:
        said = [key for key, value in config.items() if keys and re.fullmatch(keys, key) and _is_something(value)] + [name for name in sorted(names) if tensors and re.search(tensors, name)]
        if said:
            found.append(("%s: %s" % (what, ", ".join(said[:4])), memory))
    return found


def _block_of(tensor: str) -> str | None:
    return next((block for block, names, _ in BLOCKS if re.search(names, tensor)), None)


def _shape_of(pattern: str, shapes: dict) -> list[int]:
    return next(shape for tensor, shape in shapes.items() if filler.numberless(tensor) == pattern)


def _axes(tensor: str, shape: list[int], sizes: dict) -> list[str]:
    """Each axis of a tensor in the words of the table, a number when no size is that long. In the attention the heads side by side come before the width of the stream, which can be as wide."""
    heads = {"n_head x head_size": sizes["n_head"] * sizes["head_size"], "n_head_kv x head_size": sizes["n_head_kv"] * sizes["head_size"]}
    inside = re.search(r"att\w*\.", tensor)
    words = {**heads, **sizes} if inside and len(shape) > 1 else {**sizes, **heads}
    first = next((word for word, size in words.items() if shape and size == shape[0]), None)
    others = {"n_embd": sizes["n_embd"], **words}
    return [first or str(shape[0]), *(next((word for word, size in others.items() if size == axis), str(axis)) for axis in shape[1:])] if shape else ["1"]


def _is_readable(value) -> bool:
    """Whether a part can read it (`archbrain._part`): a number, a word, or a list of numbers or of flags."""
    each = {type(one) for one in value} if isinstance(value, list) and value else {type(value)}
    return each <= {int, float} or each == {bool} or each == {str} and not isinstance(value, list)


def _names_in(value) -> set[str]:
    """The names in the expressions of a table."""
    if isinstance(value, dict):
        if isinstance(value.get("expr"), str):
            return {node.id for node in ast.walk(ast.parse(value["expr"], mode="eval")) if isinstance(node, ast.Name)}
        return set().union(*map(_names_in, value.values()))
    return set().union(*map(_names_in, value)) if isinstance(value, list) else set()


# ---------------------------------------------------------------- a table on the real sizes

class _Shape:
    """A tensor of which nothing but the shape is there: what the lines of a table do to a shape, as torch does it."""

    def __init__(self, shape):
        self.shape = tuple(int(axis) for axis in shape)

    def transpose(self, one: int, other: int) -> "_Shape":
        shape = list(self.shape)
        shape[one], shape[other] = shape[other], shape[one]
        return _Shape(shape)

    def movedim(self, start: int, end: int) -> "_Shape":
        shape = list(self.shape)
        axis = shape.pop(start)
        shape.insert(end if end >= 0 else len(shape) + 1 + end, axis)
        return _Shape(shape)

    def __getitem__(self, part: slice) -> "_Shape":
        return _Shape([len(range(*part.indices(self.shape[0]))), *self.shape[1:]])

    def __mul__(self, other) -> "_Shape":
        return self

    __add__ = __mul__

    def reshape(self, shape) -> "_Shape":
        if any(type(axis) is not int or axis < 0 for axis in shape) or math.prod(shape) != math.prod(self.shape):
            raise ValueError("%s cannot be laid out as %s" % (list(self.shape), list(shape)))
        return _Shape(shape)

    @staticmethod
    def split(data: "_Shape", sizes, dim: int) -> list["_Shape"]:
        axis = dim % len(data.shape)
        return [_Shape([*data.shape[:axis], size, *data.shape[axis + 1:]]) for size in sizes]


def _short_range(*bounds) -> range:
    made = range(*bounds)
    if len(made) > MOST_LAYERS:
        raise ValueError("a loop of %d rounds, and at most %d are made" % (len(made), MOST_LAYERS))
    return made


def _short(work):
    """An operation on two numbers of a stranger's that would make a text, a list or a number too long."""
    def done(one, other):
        long = max((len(side) for side in (one, other) if isinstance(side, (str, list))), default=None)
        if long is not None and any(isinstance(side, int) and long * side > MOST_LAYERS for side in (one, other)) or work is operator.pow and max(abs(one), 1) ** min(abs(other), 64) > 1e60:
            raise ValueError("a result longer than %d" % MOST_LAYERS)
        return work(one, other)
    return done


@functools.lru_cache(maxsize=1)
def _converter() -> types.SimpleNamespace:
    """The converter of the general model file, out of the patch that adds it: its rules have no second copy. It never sees a number of a tensor here, so what it imports beside the standard library is played: torch by `_Shape`, the base
    class of llama.cpp by an empty one. The loops of its expressions have a bound."""
    patch = os.path.join(trees.FAMILIES[FAMILY].patch_dir, PATCH)
    with open(patch, encoding="utf-8") as handle:
        text = handle.read()
    added = re.search(r"^\+\+\+ b/conversion/fm_composed\.py\n@@[^\n]*\n((?:\+[^\n]*\n)+)", text, re.MULTILINE)
    lines = "".join(line[1:] + "\n" for line in added[1].splitlines())

    class Base:
        @staticmethod
        def register(*names):
            return lambda cls: cls

    played = {"torch": types.SimpleNamespace(split=_Shape.split),
              "base": types.SimpleNamespace(ModelBase=Base, TextModel=Base, gguf=types.SimpleNamespace(MODEL_ARCH=types.SimpleNamespace(FM_COMPOSED=None)), logger=None)}

    def imported(name, *more):
        return played[name] if name in played else __import__(name, *more)

    module = {"__name__": __name__, "__builtins__": {**(vars(__builtins__) if isinstance(__builtins__, types.ModuleType) else __builtins__), "__import__": imported}}
    exec(compile(lines, patch, "exec"), module)
    module["Expression"].FUNCTIONS = {**module["Expression"].FUNCTIONS, "range": _short_range}
    module["Expression"].BINARY = {kind: _short(work) if kind in (ast.Mult, ast.Pow) else work for kind, work in module["Expression"].BINARY.items()}
    module["Line"].permute = lambda self, data, bid: data  # it moves rows and changes no shape
    return types.SimpleNamespace(**{name: module[name] for name in ("Table", "Refused", "FmComposedModel")})


def on_the_real_names(table: dict, config: dict, tensors: dict[str, list]) -> dict:
    """A table that was found on the small models, for the maker's files, whose names can be others: a text model stands there inside another (`model.language_model.layers.` for `model.layers.`), beside towers for pictures or sound, and
    older files have tables that are no weights (`_is_made_anew`). The names may differ in their beginning alone. What is no weight of the text model is dropped, and so are the keys of the parts around it; with `when`, because a cut of the model has none of it. `config`: the maker's."""
    shapes, dropped = {tensor: shape for tensor, (_, shape) in _plain(tensors, config).items()}, {}
    for tensor, shape in shapes.items():
        if sense := SENSES.search(tensor):
            dropped[tensor[:sense.end()] + "{any}"] = "no part of the text model"
        elif _is_made_anew(tensor, shape):
            dropped[filler.numberless(tensor)] = "a table that the maker's program makes anew"
    real = {filler.numberless(tensor) for tensor, shape in shapes.items() if not SENSES.search(tensor) and not _is_made_anew(tensor, shape)}
    known = {line["from"] for line in table["tensors"]}
    old, new = filler.beginning(known - real, real - known) or ("", "")
    lines = [{**line, "from": line["from"] if line["from"] in real else new + line["from"][len(old):]} for line in table["tensors"]] + [{"from": name, "drop": why, "when": "True"} for name, why in sorted(dropped.items()) if name not in known]
    inside = filler.text_of(config) != config
    around = {key: "it belongs to a part around the text model" for key in config if inside and re.fullmatch(r"\w+_config", key) and key not in ("text_config", "llm_config", "language_config", "quantization_config")}
    return {**table, "class": next(iter(config.get("architectures") or []), table["class"]) if inside else table["class"], "tensors": lines, "not_read": {**table["not_read"], **around}}


def misfits(table: dict, config: dict, tensors: dict[str, list]) -> list[str]:
    """What of a table does not fit the real model, before anything large is downloaded: every expression computed from the real configuration, and every tensor of the repository against the shape that the options ask for. One line for a
    tensor that no line takes, one that is asked for and is not there, a shape that differs, an option that cannot be computed; none when everything fits. The table was found on small models: a number of them that was written into it
    is a size of theirs, and shows here. A count of the configuration that would make a loop longer than `MOST_LAYERS` is a misfit. `config`: as the converter reads it, with what the maker's class adds to his file (`defaults` in
    TABLE.json). A key that nobody reads is no misfit: `keys` answers those."""
    read = _converter()
    config = {**filler.text_of(config), "architectures": config.get("architectures") or []}
    counts = [key for key in _names_in(table["options"].get("n_layer")) if type(config.get(key)) is int and config[key] > MOST_LAYERS]
    if counts:
        return ["the configuration says %s %d, and no loop is longer than %d rounds" % (key, config[key], MOST_LAYERS) for key in counts]
    model, table = object.__new__(read.FmComposedModel), {**json.loads(json.dumps(table)), "vocabulary": "none"}  # the words are another check
    model.model_tensors = {name: functools.partial(_Shape, shape) for name, (_, shape) in _plain(tensors, config).items()}
    config = read.FmComposedModel.one_rope_form(config)
    try:
        try:
            read.Table(table, config)
        except read.Refused as error:
            unread = [re.match(r"nobody read the configuration's key '(.+?)' = ", reason) for reason in error.reasons]
            table["not_read"] = {**table["not_read"], **{found[1]: "unread" for found in unread if found}}
        model.table = read.Table(table, config)
        model.plan()
    except read.Refused as error:
        return error.reasons
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError) as error:
        return ["the table cannot be read with this configuration: %s: %s" % (type(error).__name__, error)]
    return []


# ---------------------------------------------------------------- what is tried on the small models

def _in_the_box(script: str, env, engine, maker: str, directory: str, words, library: str | None, timeout_s: float, start: str | None = None) -> str:
    """Run a script of the judge's folder that tries tables, and return the folder with what it left. The box shows the maker's side, the converter and the engine: an engine of a try has another one inside it, without the maker's
    numbers. ArchTableError with why it stopped."""
    maker, out = os.path.realpath(maker), os.path.join(os.path.realpath(directory), script + ".out")
    try:
        made = _read(maker, archjudge.MAKER)
    except (OSError, ValueError):
        raise ArchTableError("there is no maker's side in %s; prepare it first" % maker) from None
    archjudge._sealed(made, maker)
    first = None if start is None else _read(start)  # before the folder is emptied: it may be there
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    if first is not None:
        fsio.write_json(os.path.join(out, "start.json"), first)
    libraries = engine.library if library is None else "%s:%s" % (os.path.realpath(library), engine.library)
    shown = [os.path.join(archjudge.JUDGE, name) for name in (*archjudge.SEALED, "search.py", "keys.py", "fill.py", "moves.json", "harmless.json")]
    done = archjudge.box([env.python, os.path.join(archjudge.JUDGE, script + ".py"), maker, out, engine.checkout, engine.tool, libraries, options_path(), *(["--start", os.path.join(out, "start.json")] if start else []), *words], out,
                         [*shown, options_path(), maker, engine.checkout, engine.tool, *libraries.split(":")], env, timeout_s=timeout_s)
    if done.code:
        log = os.path.join(directory, script + ".log")
        fsio.write_text(log, done.text + "\n")
        shutil.rmtree(out, ignore_errors=True)
        raise ArchTableError("no table can be tried: %s; all that was said is in %s" % (archjudge._one_line(archjudge._why(done)), log))
    return out


def makers_file(env, maker: str, directory: str, name: str) -> str:
    """The text of a file of the maker's program, of which the judge knows the last part of the path: his own, beside the configuration, or the one of the release of transformers. The activations of that release belong to every
    program: some have learned numbers."""
    if name != ACTIVATIONS and _read(maker, archjudge.MAKER)["own_code"]:
        found = [os.path.join(directory, name)]
    else:
        site = glob.escape(env.path) if env.path else os.path.join(glob.escape(os.path.dirname(os.path.dirname(env.python))), "lib", "python3*", "site-packages")
        found = sorted(glob.glob(os.path.join(site, "transformers", *(() if name == ACTIVATIONS else ("models", "*")), name)))
    try:
        with open(found[0], encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except (OSError, IndexError):  # a file of torch's: its lines are no step of the model
        return ""

def _written(env, maker: str, directory: str) -> list[list[float]]:
    """The numbers that stand in the maker's program where it works with positions, one list for each function that names one: what a scale by the position is made of has often no key in the configuration. The program is read and
    never run. A list is left out when it cannot hold a length and a strength, or is too long to be tried."""
    config = _read(directory, "config.json")
    names = [name for name in sorted(os.listdir(directory)) if name.endswith(".py")] if _read(maker, archjudge.MAKER)["own_code"] else ["modeling_%s.py" % config.get("model_type")]
    found = []
    for name in names:
        try:
            nodes = list(ast.walk(ast.parse(makers_file(env, maker, directory, name))))
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        for node in nodes:
            inside = list(ast.walk(node)) if isinstance(node, ast.FunctionDef) else []
            if any("position" in (getattr(one, "id", None) or getattr(one, "arg", None) or "") for one in inside):
                numbers = list(dict.fromkeys(one.value for one in inside if isinstance(one, ast.Constant) and type(one.value) in (int, float) and one.value > 0))
                if len(numbers) in range(2, 7) and max(numbers) > 2 and numbers not in found:
                    found.append(numbers)
    return found


def search(env, engine, maker: str, directory: str, start: str | None = None, library: str | None = None, most: int = 700, seconds: float = 600.0, part: dict | None = None) -> dict:
    """The table of an architecture, by trial on the maker's two small models: `TABLE.json` in `directory`, which is returned, and the best table in `table.json`. `start`: a table to begin from, else `fill` makes the first one.
    `library`: a folder with another `libllama.so.1`, with a part of its own; `part` is then its block and the points of the graph that it makes, `{"block", "points"}`, where the search leaves the numbers to it. At most `most` tries and
    `seconds`.

    `{"passed", "tries", "seconds", "steps": [[option, value]], "first", "end", "tried": {option: [values]}, "notes"}`: `first` and `end` say where the numbers part with the first and with the last table, `{"model", "layer", "point",
    "error", "why"}`, without `error` when there were no numbers; `tried` has what was tried alone since the last step. `passed` is no verdict: it is one pass over the text."""
    out = _in_the_box("search", env, engine, maker, directory, ["--most", most, "--seconds", seconds, "--written", json.dumps(_written(env, maker, directory)), *(["--part", json.dumps(part)] if part else [])], library, seconds + AROUND_S, start)
    try:
        table, found = _read(out, "table.json"), _read(out, TABLE)
    except (OSError, ValueError):
        raise ArchTableError("the search for a table in %s left nothing; run it again" % directory) from None
    finally:
        shutil.rmtree(out, ignore_errors=True)
    fsio.write_json(os.path.join(directory, "table.json"), table)
    fsio.write_json(os.path.join(directory, TABLE), found)
    return found


def keys(env, engine, maker: str, directory: str) -> list[dict]:
    """The keys of the configuration that the table in `directory` does not read, or that the maker's program does not read though the table does: `[{"key", "value", "by", "why"}]`, which is `KEYS.json`. `by`: `same numbers` (the
    maker's program reads it, and other values change nothing), `neutral` (nobody reads it, and it says nothing), `list` (harmless.json), `agrees` (it says what an option or the weights say, and without that the numbers are wrong),
    or `doubt`. A key that changes the maker's numbers is read by the table from here on, when the search finds where: `table.json` is that table then, and has the reasons of the others."""
    out = _in_the_box("keys", env, engine, maker, directory, [], None, KEYS_S, os.path.join(directory, "table.json"))
    try:
        table, found = _read(out, "table.json"), _read(out, KEYS)
    except (OSError, ValueError):
        raise ArchTableError("the keys of %s were not answered; run it again" % directory) from None
    finally:
        shutil.rmtree(out, ignore_errors=True)
    real = dict(key_rules.leaves(filler.text_of(_read(directory, "config.json")))) if os.path.exists(os.path.join(directory, "config.json")) else {}
    for item in found:
        item["value"] = real.get(item["key"], item["value"])  # the small model has other sizes
    fsio.write_json(os.path.join(directory, "table.json"), table)
    fsio.write_json(os.path.join(directory, KEYS), found)
    return found
