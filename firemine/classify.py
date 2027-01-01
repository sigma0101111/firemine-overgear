"""File or directory -> engine-neutral model descriptor, or a Rejection with a stable code.

A descriptor states facts read from the GGUF header (architecture, geometry, bytes, quantization,
shards, Strata pack). Whether an engine can run the model is the matrix's decision (matrix.py).
A Rejection means the path is not a model file at all (or is an incomplete one).
"""
from __future__ import annotations

import hashlib
import json
import os
import re

from . import efforts, gguf, media
from .modelname import model_name

DESCRIPTOR_VERSION = 22  # raise when a descriptor gains, loses or redefines a field, or media.FAMILIES a family: the registry re-reads
QWEN4EXP = "qwen4exp"
# GGUF files that belong beside a model and are not one: Strata's control vector and tables, and a DFlash drafter, which llama.cpp loads
# with `-md` beside its target (firemine/dflash2.py finds it by its header; registered as a model it would start a server that refuses it)
AUXILIARY_ARCHES = {"controlvector": "control vector", "strata-ple": "PLE table",
                    "strata-embd": "embedding table", "dflash": "DFlash drafter"}
PROJECTOR_ARCH = "clip"  # llama.cpp's vision projector (mmproj)
EXPERT_TENSOR = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
BLOCK_TENSOR = re.compile(r"^blk\.(\d+)\.")
MTP_LAYERS_KEY = "nextn_predict_layers"  # <arch>.<key> > 0: the GGUF stores a multi-token-prediction head
PLE_TENSOR = "per_layer_token_embd.weight"  # the per-layer (n-gram) embedding table of qwen4exp
HOST_ONLY_TENSORS = (PLE_TENSOR,)  # Strata keeps the PLE table in host RAM
MAX_LISTED_PROBLEMS = 20
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINGERPRINTS = os.path.join(REPO_ROOT, "engines", "strata", "data", "gguf_fingerprints.json")


class Rejection(Exception):
    """The path is not a usable model. `code` is stable; `message` is English."""

    def __init__(self, code: str, message: str, **params):
        super().__init__(message)
        self.code = code
        self.message = message
        self.params = params

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "params": self.params}


def model_id(name: str, path: str) -> str:
    """A stable id: a slug of the name plus a short hash of the resolved path."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "model"
    return "%s-%s" % (slug, hashlib.sha1(path.encode("utf-8")).hexdigest()[:6])


def classify(path: str, pack_dir: str | None = None, data_dir: str | None = None,
             fingerprints: dict | None = None) -> dict:
    """Describe the model at `path` (a file, or a directory holding exactly one model)."""
    resolved = os.path.realpath(os.path.expanduser(path))
    if not os.path.exists(resolved):
        raise Rejection("path_not_found", "%s does not exist: %s" % (path, _what_is_there(os.path.dirname(resolved))), path=path)
    if os.path.isdir(resolved):
        resolved = _model_in_directory(resolved)
    try:
        with open(resolved, "rb") as stream:
            head = stream.read(8)
    except OSError as error:
        raise Rejection("unreadable", "%s cannot be read: %s" % (resolved, error.strerror), path=resolved) from error
    if head[:4] != gguf.MAGIC:
        raise Rejection("unknown_format", "%s is not a GGUF file" % resolved, path=resolved)
    return _classify_gguf(resolved, pack_dir, data_dir, fingerprints)


# ---------------------------------------------------------------- directories

def _what_is_there(directory: str) -> str:
    """For a path that does not exist: the GGUF files of its folder, the first five."""
    if not os.path.isdir(directory):
        return "there is no folder %s" % directory
    try:
        names = sorted(name for name in os.listdir(directory) if name.lower().endswith(".gguf"))
    except OSError as error:
        return "%s cannot be read: %s" % (directory, error.strerror)
    if not names:
        return "there is no GGUF file in %s" % directory
    return "the GGUF files in %s are %s%s" % (directory, ", ".join(names[:5]), " and %d more" % (len(names) - 5) if len(names) > 5 else "")


def _model_in_directory(directory: str) -> str:
    names = sorted(os.listdir(directory))
    if "native_experts.txt" in names or "index.txt" in names:
        raise Rejection("strata_pack_directory",
                        "%s is a Strata pack, not a model: select the model's GGUF (shard 1); the pack is "
                        "found next to it or given with --pack" % directory, path=directory)
    if "config.json" in names and any(n.endswith(".safetensors") for n in names):
        raise _hf_rejection(directory)
    candidates = [os.path.join(directory, n) for n in names if _is_model_candidate(n)]
    if len(candidates) > 1:  # a file alone is classified as it is, and refused by what it says it is
        candidates = [path for path in candidates if not _is_auxiliary(path)]
    if not candidates:
        raise Rejection("no_model_in_directory", "%s holds no GGUF model" % directory, path=directory)
    if len(candidates) > 1:
        raise Rejection("ambiguous_directory", "%s holds several models; select one file: %s"
                        % (directory, ", ".join(os.path.basename(c) for c in candidates)),
                        path=directory, candidates=candidates)
    return candidates[0]


def _is_model_candidate(name: str) -> bool:
    if not name.endswith(".gguf") or name.startswith("mmproj"):
        return False
    match = re.search(r"-(\d{5})-of-\d{5}\.gguf$", name)
    return match is None or int(match.group(1)) == 1


def _is_auxiliary(path: str) -> bool:
    """Whether the GGUF at `path` says that it goes beside a model and is not one, whatever its name: what `_classify_gguf` refuses. A drafter is looked for in its target's folder
    (dflash2.py). A file that cannot be read, or that names no architecture (stable-diffusion.cpp's do not), says nothing of the kind."""
    arch = gguf.read_architecture(path)
    return arch in AUXILIARY_ARCHES or arch == PROJECTOR_ARCH


def _hf_rejection(directory: str) -> Rejection:
    try:
        with open(os.path.join(directory, "config.json"), encoding="utf-8") as stream:
            arch = (json.load(stream).get("architectures") or ["?"])[0]
    except (OSError, ValueError, AttributeError):
        arch = "?"
    return Rejection("hf_checkpoint", "%s is a Hugging Face checkpoint (%s): the engines load GGUF files, not "
                     "safetensors checkpoints" % (directory, arch), path=directory, arch=arch)


# ---------------------------------------------------------------- GGUF

def _classify_gguf(path: str, pack_dir, data_dir, fingerprints) -> dict:
    if os.path.basename(path).startswith("mmproj"):
        raise Rejection("vision_projector", "%s is a vision projector, not a language model; select the "
                        "model's shard 1" % path, path=path)
    try:
        model = gguf.open_model(path)
    except gguf.GgufError as error:
        raise Rejection(error.code, str(error), **error.params) from error
    return describe(model, pack_dir, data_dir, fingerprints)


def describe(model: gguf.GgufModel, pack_dir: str | None = None, data_dir: str | None = None, fingerprints: dict | None = None) -> dict:
    """The descriptor of a model whose headers have been read (`gguf.model_of`), or a Rejection. Its files need not be on this disk: overgear reads their headers
    from the site before it downloads them (`overgear.find.descriptor`). What is looked for beside a file, a Strata pack or an image model's companions, is then missing."""
    arch = model.metadata.get("general.architecture")
    family = media.detect(model)
    if not isinstance(arch, str) and family:
        arch = family  # a stable-diffusion.cpp GGUF names no architecture: the family is read from its tensors
    if not isinstance(arch, str):
        raise Rejection("missing_architecture", "%s has no general.architecture (the first shard of a split "
                        "model carries the metadata)" % model.path, path=model.path)
    if arch in AUXILIARY_ARCHES:
        raise Rejection("auxiliary_gguf", "%s is an auxiliary file (%s), not a model"
                        % (model.path, AUXILIARY_ARCHES[arch]), path=model.path, arch=arch)
    if arch == PROJECTOR_ARCH:
        raise Rejection("vision_projector", "%s is a vision projector, not a language model" % model.path,
                        path=model.path)
    return _describe_gguf(model, arch, family, pack_dir, data_dir, fingerprints)


def _describe_gguf(model: gguf.GgufModel, arch: str, family, pack_dir, data_dir, fingerprints) -> dict:
    params = _gguf_params(model.metadata, arch)
    down = model.tensors.get("blk.0.ffn_down_exps.weight")
    if params["moe_intermediate_size"] is None and down is not None:
        params["moe_intermediate_size"] = down.dims[0]
    experts = [t for t in model.tensors.values() if "_exps." in t.name]
    host_only = [model.tensors[n] for n in HOST_ONLY_TENSORS if n in model.tensors]
    token_embd = model.tensors.get("token_embd.weight")
    ple = model.tensors.get(PLE_TENSOR)
    expert_types = _expert_types_by_layer(model, params["layers"] or 0)
    header_name = model.metadata.get("general.name")
    template = model.metadata.get("tokenizer.chat_template")
    variant = variant_name(model.path)
    if model.path.endswith(".gguf"):
        name = model_name(header_name, model.path)  # the header's name only when it relates to the file (`firemine.modelname`); the id is made from the file's
    else:  # a blob without an extension (Ollama's store) is named by its metadata: nothing of the file's name is a name
        variant = name = header_name if isinstance(header_name, str) and header_name else variant
    descriptor = {
        "id": model_id(variant, model.path),
        "name": name,
        "path": model.path, "arch": arch, "moe": bool(params["num_experts"]) or bool(experts),
        "params": params,
        "bytes": {"files": model.file_bytes,
                  "weights": sum(t.stored_bytes for t in model.tensors.values()),
                  "experts": sum(t.stored_bytes for t in experts),
                  "experts_by_layer": _expert_bytes_by_block(experts),
                  # the largest expert tensor of each block: llama.cpp's expert cache keeps one bank for each, and a Vulkan buffer holds a limited size
                  "expert_largest_by_layer": _expert_bytes_by_block(experts, largest=True),
                  "host_only": sum(t.stored_bytes for t in host_only),
                  # the multi-token-prediction block (blk.<trunk_layers>.*): llama.cpp loads it only for MTP drafts
                  "mtp": _mtp_block_bytes(model, params),
                  "token_embd": token_embd.stored_bytes if token_embd else 0,
                  "weights_elements": sum(t.elements for t in model.tensors.values()),
                  "expert_elements": sum(t.elements for t in experts)},
        # `dense_formats` is `formats` of the tensors that are not experts: what a model holds that an engine loads as it loads the dense part
        "quant": {"label": variant, "formats": _gguf_bytes_by_type(model.tensors.values()),
                  "dense_formats": _gguf_bytes_by_type(t for t in model.tensors.values() if "_exps." not in t.name),
                  "expert_gate_up": sorted({gu for gu, _ in expert_types if gu}),
                  "expert_down": sorted({d for _, d in expert_types if d})},
        "experts_by_layer": [list(pair) for pair in expert_types],
        "mtp": _positive(model.metadata.get("%s.%s" % (arch, MTP_LAYERS_KEY))),
        "vocab": _vocab(model.metadata),
        # the words that the model's chat template accepts as `reasoning_effort`, in its order ([] for none): what the proxy asks it for (proxy.py)
        "efforts": efforts.words(template if isinstance(template, str) else None),
        "mtp_head_row_bytes": _mtp_head_row_bytes(model),
        # no output.weight: the embedding matrix is also the LM head (llama.cpp loads it a second time for the GPU)
        "output_tied": "output.weight" not in model.tensors,
        # the shard that holds the PLE table (strata-q4 reads it from there, `--ple-gguf`; it is in shard 2 of Qwen4-35B-A3B's
        # files), or None
        "ple_file": model.paths[ple.shard] if ple else None,
        "files": model.paths,
        # an image or video model (media.py): its family and the text encoder and VAE beside it; None otherwise
        "media": media.describe(model, family) if family else None,
        "metadata": {k: v for k, v in model.metadata.items()
                     if k.startswith("general.") and isinstance(v, (str, int, float))},
    }
    if arch == QWEN4EXP:
        descriptor["strata"] = _strata_facts(model, params, variant, pack_dir, data_dir, fingerprints)
        known = descriptor["strata"]["fingerprint"]
        if known.get("kind") == "known":
            descriptor["quant"]["label"] = known["match"].split("/", 1)[1]
    return descriptor


def _vocab(metadata: dict) -> dict:
    """The tokenizer: its kind, pre-tokenizer and size, the key of an MTP draft vocabulary (firemine/mtp_vocab)."""
    tokens = metadata.get("tokenizer.ggml.tokens")
    model, pre = metadata.get("tokenizer.ggml.model"), metadata.get("tokenizer.ggml.pre")
    return {"model": model if isinstance(model, str) else None, "pre": pre if isinstance(pre, str) else None,
            "size": tokens.count if isinstance(tokens, gguf.ArrayValue) else None}


def _mtp_block_bytes(model: gguf.GgufModel, params: dict) -> int:
    """Bytes of the tensors of the layers stored for multi-token prediction (blk.40.* of Qwen4-35B-A3B); 0 without any."""
    first, last = params["trunk_layers"], params["layers"]
    if not params["nextn_predict_layers"] or first is None:
        return 0
    prefixes = tuple("blk.%d." % layer for layer in range(first, last))
    return sum(t.stored_bytes for name, t in model.tensors.items() if name.startswith(prefixes))


def _mtp_head_row_bytes(model: gguf.GgufModel) -> int | None:
    """Bytes of one row of the LM head the MTP block multiplies by: its own shared_head_head, else the model's
    output matrix. An MTP draft vocabulary copies that many bytes per listed token into VRAM. None for a head that is not a matrix."""
    own = [t for name, t in model.tensors.items() if name.endswith(".nextn.shared_head_head.weight")]
    head = own[0] if own else model.tensors.get("output.weight")
    if head is None:
        return None
    dims = list(head.dims)
    while len(dims) > 2 and dims[-1] == 1:  # Mistral 5 Nano's converter writes (3072, 262144, 1, 1): the ones after the matrix's two dimensions are no dimension
        dims.pop()
    if len(dims) != 2 or not dims[1]:
        return None
    return head.stored_bytes // dims[1]


def _positive(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def variant_name(path: str) -> str:
    """A shard's file name without the split suffix and extension."""
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(path))


def _gguf_params(metadata: dict, arch: str) -> dict:
    def number(key):
        value = metadata.get("%s.%s" % (arch, key))
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    layers, nextn = number("block_count"), number(MTP_LAYERS_KEY)
    return {"layers": layers, "hidden_size": number("embedding_length"),
            "num_attention_heads": number("attention.head_count"),
            "num_key_value_heads": number("attention.head_count_kv"),
            "head_dim": number("attention.key_length"), "value_dim": number("attention.value_length"),
            "head_sizes": _head_sizes(number, _integers(metadata.get("%s.attention.head_count" % arch))),
            "num_experts": number("expert_count"),
            "num_experts_per_tok": number("expert_used_count"),
            "moe_intermediate_size": number("expert_feed_forward_length"),
            "max_position_embeddings": number("context_length"),
            "full_attention_interval": number("full_attention_interval"),
            # layers stored for multi-token prediction (blk.<trunk>.* in the same file), and the layers of the model proper:
            # Qwen4-35B-A3B has block_count 41 = 40 + 1
            "nextn_predict_layers": nextn,
            "trunk_layers": layers - (nextn or 0) if layers else None,
            # the indexer of qwen4exp's sparse attention layers (a GGUF without one has none of these three)
            "indexer_heads": number("attention.indexer.head_count"),
            "indexer_key_length": number("attention.indexer.key_length"),
            "indexer_block": _indexer_block(metadata.get("%s.attention.compress_ratios" % arch)),
            # nemochonk: the K/V heads of each block (an array in its header, 0 on a recurrent layer, and the MTP block's the last), and
            # the sizes of a recurrent layer's state; the cost of a context token and the fixed state follow from them
            # (matrix._llama_hybrid_kv_bytes, matrix._llama_recurrent_bytes)
            "kv_heads_by_layer": _integers(metadata.get("%s.attention.head_count_kv" % arch)),
            "ssm_conv_kernel": number("ssm.conv_kernel"), "ssm_group_count": number("ssm.group_count"),
            "ssm_state_size": number("ssm.state_size"), "ssm_inner_size": number("ssm.inner_size"),
            # deepseek41: the layers that own compressed K/V rows, and the code of every layer (0 window only, 1 a row a token, 2 a row
            # every two tokens); the cost of a context token follows from them (matrix._llama_bytes_per_token)
            "kv_source_layers": _integers(metadata.get("%s.attention.kv_source_layers" % arch)),
            "compress_codes": _integers(metadata.get("%s.attention.compress_ratios" % arch)),
            # sliding-window attention (muse-glimmer, gemma): the window in tokens, and 1 for each layer that attends to the window only, 0 for the
            # layers that attend to the whole context; both None when the header does not say (matrix._llama_swa_layout sizes the K/V from them)
            "sliding_window": number("attention.sliding_window"),
            "swa_layers": _swa_layers(metadata.get("%s.attention.sliding_window_pattern" % arch), layers, nextn),
            "present": sorted(k.split(".", 1)[1] for k in metadata if k.startswith(arch + "."))}


def _integers(array) -> list | None:
    """The values of a short integer array of the header (gguf.ArrayValue keeps them), as a list; None when the key is missing or the
    array was skipped."""
    return list(array.values) if isinstance(array, gguf.ArrayValue) and array.values is not None else None


def _head_sizes(number, heads_by_layer: list | None) -> dict:
    """The values of a K head and of a V head as llama.cpp's loader has them, whether the header names them or not (`llama_model_base::load_hparams`, src/llama-model.cpp:1743-1776 of 1579b025):
    `key` and `value` are the embedding over the heads of the first layer, unless `attention.key_length` and `attention.value_length` say otherwise; `key_swa` and `value_swa` are there when the
    header names other sizes for the sliding-window layers, and `indexer_key` when the model has an indexer. {} for a model whose first layer has no attention heads: the loader reads no size.
    llama.cpp packs each of these rows in a quantized K/V type, in whole blocks (`engines.llama.kv_f16_only`)."""
    heads = number("attention.head_count") or (heads_by_layer or [None])[0]
    if not heads:
        return {}
    size = (number("embedding_length") or 0) // heads
    named = {"key": "attention.key_length", "value": "attention.value_length", "key_swa": "attention.key_length_swa", "value_swa": "attention.value_length_swa",
             "indexer_key": "attention.indexer.key_length"}
    return {"key": size, "value": size, **{name: number(key) for name, key in named.items() if number(key) is not None}}


def _swa_layers(pattern, layers: int | None, nextn: int | None) -> list | None:
    """1 for each of the `layers` that attends to a sliding window and 0 for each that attends to the whole context, from
    `<arch>.attention.sliding_window_pattern`, in the two forms llama.cpp reads (`llama_model_base::load_swa_pattern`, `get_arr` of the key, else
    `get_key` and `llama_hparams::set_swa_pattern`): an array with one flag a layer (true: window; a layer past the array's end is a full one), or a
    number n, the period, of which every n-th layer is full (`il % n < n - 1` is a window layer; 0 makes every layer a window one) and the layers of
    the multi-token-prediction block, past the trunk, are full. A few architectures (cohere2moe, laguna, smallthinker, modern-bert) load the number with
    `dense_first`, which puts the full layer first in each period (`il % n != 0` is a window layer): when the period does not divide the layers that
    is one more full layer than the formula above counts (50 layers of a period of 4: 13 and not 12), and the file does not say which architecture's
    convention it is read with, so the first layer of the last, partial period is full here too: the count of the convention that costs more a token.
    None when the header has no pattern: an architecture whose pattern is in llama.cpp's
    own code (`load_swa_pattern(ml, 4)` of muse-glimmer when the key is missing) is not read from here, and the matrix sizes it as a model whose
    layers all attend to the whole context."""
    if not layers:
        return None
    if isinstance(pattern, gguf.ArrayValue):
        if pattern.values is None:
            return None
        flags = [1 if flag else 0 for flag in pattern.values][:layers]
        return flags + [0] * (layers - len(flags))
    if isinstance(pattern, int) and not isinstance(pattern, bool) and pattern >= 0:
        trunk = layers - (nextn or 0)
        flags = [1 if not pattern or layer % pattern < pattern - 1 else 0 for layer in range(trunk)] + [0] * (layers - trunk)
        if pattern > 1 and trunk % pattern:  # the larger of the two conventions
            flags[trunk - trunk % pattern] = 0
        return flags
    return None


def _indexer_block(ratios) -> int | None:
    """Tokens the indexer pools into one key: the one non-zero entry of the per-layer compress_ratios (0 on the
    linear-attention layers, 4 on the full-attention layers of qwen4exp). None when the array is missing, all zero,
    or holds more than one ratio, which the matrix's cost formula (llama.cpp context estimate) does not cover."""
    if not isinstance(ratios, gguf.ArrayValue) or not ratios.values:
        return None
    pooled = {ratio for ratio in ratios.values if ratio}
    return pooled.pop() if len(pooled) == 1 else None


def _expert_bytes_by_block(experts, largest: bool = False) -> list:
    """The stored bytes of the expert tensors (the ones `bytes["experts"]` adds up) of each block, indexed by block number up to the last
    block that has any; a block without experts is 0. Unsloth's dynamic quants give layers different types, so the layers differ in size,
    and llama.cpp's --n-cpu-moe N keeps the experts of the first N blocks on the host: the matrix adds up these, not an equal share. With `largest`,
    the bytes of the block's largest expert tensor instead of their sum."""
    out = []
    for tensor in experts:
        match = BLOCK_TENSOR.match(tensor.name)
        if match:  # an expert tensor outside a block has no layer to belong to
            block = int(match.group(1))
            out.extend([0] * (block + 1 - len(out)))
            out[block] = max(out[block], tensor.stored_bytes) if largest else out[block] + tensor.stored_bytes
    return out


def _expert_types_by_layer(model: gguf.GgufModel, layers: int) -> list:
    """Per layer: (gate/up type, down type); gate/up names both when they differ. A layer whose experts have no gate matrix (up and down only,
    as nemochonk's squared-ReLU experts) has its up type there."""
    out = []
    for layer in range(layers):
        found = {role: model.tensors.get("blk.%d.ffn_%s_exps.weight" % (layer, role))
                 for role in ("gate", "up", "down")}
        gate, up, down = (found[r].type_name if found[r] else None for r in ("gate", "up", "down"))
        gate_up = up if found["gate"] is None else gate if gate == up else "%s/%s" % (gate, up) if gate and up else None
        out.append((gate_up, down))
    return out


def _gguf_bytes_by_type(tensors) -> dict:
    out = {}
    for tensor in tensors:
        out[tensor.type_name] = out.get(tensor.type_name, 0) + tensor.stored_bytes
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- Strata-specific facts

def _strata_facts(model, params, variant, pack_dir, data_dir, fingerprints) -> dict:
    pack = find_pack(model.path, variant, pack_dir, data_dir)
    return {"tensor_problems": _qwen4exp_tensor_problems(model, params),
            "fingerprint": fingerprint_verdict(model, fingerprints),
            **pack}


def _qwen4exp_tensor_problems(model: gguf.GgufModel, params: dict) -> list:
    """The tensors Strata's packer and engine look up (tools/iq_pack.py expert_layout), checked by
    name and shape across all shards."""
    hidden, experts = params["hidden_size"], params["num_experts"]
    problems = []

    def expect(name, check, shape_text):
        tensor = model.tensors.get(name)
        if tensor is None:
            problems.append("%s is missing" % name)
        elif not check(tensor.dims):
            problems.append("%s has shape %s, expected %s" % (name, list(tensor.dims), shape_text))

    for name in ("token_embd.weight", "output.weight"):
        expect(name, lambda d: len(d) == 2 and d[0] == hidden, "[%s, vocab]" % hidden)
    for layer in range(params["layers"] or 0):
        for role in ("gate", "up", "down"):
            expect("blk.%d.ffn_%s_exps.weight" % (layer, role),
                   lambda d: len(d) == 3 and d[2] == experts, "[*, *, %s]" % experts)
            expect("blk.%d.ffn_%s_shexp.weight" % (layer, role), lambda d: len(d) == 2, "rank 2")
        expect("blk.%d.ffn_gate_inp.weight" % layer, lambda d: list(d) == [hidden, experts],
               "[%s, %s]" % (hidden, experts))
        if len(problems) >= MAX_LISTED_PROBLEMS:
            break
    return problems[:MAX_LISTED_PROBLEMS]


def load_fingerprints(path: str = FINGERPRINTS) -> dict:
    try:
        with open(path, encoding="utf-8") as stream:
            return {k: v for k, v in json.load(stream).items() if not k.startswith("_")}
    except (OSError, ValueError):
        return {}


def fingerprint_verdict(model: gguf.GgufModel, table: dict | None) -> dict:
    """Compare with Strata's known files (the semantics of tools/strata_inspect.py verdict())."""
    table = load_fingerprints() if table is None else table
    expert_bytes = {}
    for tensor in model.tensors.values():
        if "_exps." in tensor.name:
            expert_bytes[tensor.type_name] = expert_bytes.get(tensor.type_name, 0) + tensor.stored_bytes
    total = sum(t.stored_bytes for t in model.tensors.values())
    exact = [k for k, v in sorted(table.items()) if v.get("expert_bytes") == expert_bytes
             and v.get("bytes") == total and v.get("tensors") == len(model.tensors)]
    if exact:
        return {"kind": "known", "match": exact[0], "message": "a file Strata's setup installs (%s)" % exact[0]}
    same = [k for k, v in sorted(table.items()) if v.get("expert_bytes") == expert_bytes]
    if same:
        return {"kind": "layout", "match": same[0],
                "message": "routed experts stored exactly as in %s, but not a known file: untested"
                           % " / ".join(same)}
    return {"kind": "untested", "match": None,
            "message": "not one of the files Strata's authors run: untested"}


def find_pack(gguf_path: str, variant: str, explicit: str | None, data_dir: str | None) -> dict:
    """The Strata pack for a model: the explicit one, else <gguf dir>/<variant>.pack, else
    <data dir>/strata/packs/<variant>. Never searched by glob or modification time."""
    if explicit:
        candidates = [os.path.realpath(os.path.expanduser(explicit))]
    else:
        candidates = [os.path.join(os.path.dirname(gguf_path), variant + ".pack")]
        if data_dir:
            candidates.append(os.path.join(data_dir, "strata", "packs", variant))
    for candidate in candidates:
        if os.path.isdir(candidate) or explicit:
            problem, n_expert = check_pack(candidate)
            return {"pack_dir": candidate, "pack_problem": problem, "pack_experts": n_expert}
    return {"pack_dir": None, "pack_problem": "no pack found (looked in %s)" % ", ".join(candidates),
            "pack_experts": None}


def _first_line(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            return stream.readline().strip()
    except OSError:
        return ""


def check_pack(directory: str):
    """(problem or None, n_expert or None) for a Strata pack made by tools/iq_pack.py."""
    if not os.path.isdir(directory):
        return "%s does not exist" % directory, None
    head = _first_line(os.path.join(directory, "native_experts.txt"))
    match = re.match(r"# strata native experts v(\d+)", head)
    if not match:
        return ("%s has no native_experts.txt: an unfinished pack; build it with "
                "tools/iq_pack.py --compat-bf16" % directory), None
    if int(match.group(1)) > 4:
        return "native_experts.txt is v%s; the launcher takes packs of up to v4 (tools/iq_pack.py)" % match.group(1), None
    if not _first_line(os.path.join(directory, "index.txt")).startswith("# strata pack index"):
        return "%s has no pack index (index.txt)" % directory, None
    if not os.path.isfile(os.path.join(directory, "tokenizer", "vocab.json")):
        return "%s has no tokenizer/vocab.json" % directory, None
    experts = re.search(r"\(n_expert (\d+)", head)
    return None, int(experts.group(1)) if experts else None
