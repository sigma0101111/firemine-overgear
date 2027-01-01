"""DFlash2 and DSpark drafters: which one fits a target model. Two kinds of file hold one, and each engine reads its own.

llama.cpp loads a GGUF (`general.architecture` = "dflash") beside the target, with `-md FILE` and the `--spec-type` of its kind
(`KINDS`): a DFlash2 drafter holds a selector, a DSpark one a Markov head (and may hold a selector too), which is llama.cpp's own rule
for the two. strata-q4 loads the pack that scripts/strata-q4-prep.sh makes from a DFlash2 drafter's checkpoint: a folder of
`model.safetensors` and `config.json` (the form the drafter is published in), which is looked for the same way.

A drafter reads the hidden states of some of the target's layers and shares its token embeddings and LM head, so it fits one
target family only. The match is made from the headers, never from file names. A GGUF drafter must be of one of the two kinds, its
`dflash.embedding_length` must be the target's hidden size, its
tokenizer (model, pre-tokenizer, number of tokens: the `vocab` of the descriptor) the target's, and every layer in
`dflash.target_layers` must exist in the target's trunk. A checkpoint must declare the architecture `DFlash2DraftModel` in its
`config.json` and hold the candidate selector's tensors (`candidate_selector.*`), its `hidden_size` must be the target's, its
`vocab_size` the target's number of tokens, and every `dflash_config.target_layer_ids` entry a layer of the target's trunk.
docs/multi-engine.md, "DFlash2 drafter" and "DSpark drafter".
"""
from __future__ import annotations

import functools
import json
import os
import struct

from . import gguf

ARCH = "dflash"
SELECTOR_TENSOR = "selector_hidden.weight"  # what makes a drafter DFlash2 (llama.cpp src/models/dflash.cpp)
DSPARK_TENSOR = "markov_w1.weight"  # what makes it DSpark, whatever else it holds
DFLASH2, DSPARK = KINDS = ("dflash2", "dspark")  # the start option `drafter` of each; llama.cpp's `--spec-type` is `draft-<kind>`
NAMES = {DFLASH2: "DFlash2", DSPARK: "DSpark"}
_EXPERTS = "_exps."  # in the name of a tensor of experts, whatever the architecture


# One entry for each GGUF file of the models directory and the folders directly inside it that a lookup scans, so that a decision (made at every listing of
# the models, for a model that has no MTP head) finds them all cached: the cache is a few hundred bytes an entry and the tree holds some hundreds of files.
FACTS_CACHE_ENTRIES = 4096


@functools.lru_cache(maxsize=FACTS_CACHE_ENTRIES)
def _facts(path: str, mtime_ns: int, size: int):
    """What the matcher needs from the drafter at `path`, or None when the file is of none of the `KINDS`. Cached by file identity."""
    if gguf.read_architecture(path) != ARCH:
        return None
    try:
        model = gguf.open_model(path)
    except (gguf.GgufError, OSError):
        return None
    meta, layers = model.metadata, model.metadata.get("dflash.target_layers")
    kind = DSPARK if DSPARK_TENSOR in model.tensors else DFLASH2 if SELECTOR_TENSOR in model.tensors else None
    if kind is None or not isinstance(layers, gguf.ArrayValue) or not layers.values:
        return None
    tokens, block_size = meta.get("tokenizer.ggml.tokens"), meta.get("dflash.block_size", 16)  # llama.cpp assumes 16 without the key
    # the most tokens of a draft: one less than the block that a step denoises, which holds the bonus token too, but the whole block for a DSpark
    # drafter that samples from the anchor (common/speculative.cpp of 1579b025, `n_draft_max`)
    anchored = kind == DSPARK and meta.get("dflash.sample_from_anchor") is True
    return {"path": path, "kind": kind, "bytes": sum(t.stored_bytes for t in model.tensors.values()),
            "experts": sum(t.stored_bytes for name, t in model.tensors.items() if _EXPERTS in name),
            "hidden_size": meta.get("dflash.embedding_length"),
            "block_size": block_size, "most_drafts": block_size - (0 if anchored else 1) if isinstance(block_size, int) else None,
            "target_layers": tuple(layers.values),
            "vocab": {"model": meta.get("tokenizer.ggml.model"), "pre": meta.get("tokenizer.ggml.pre"),
                      "size": tokens.count if isinstance(tokens, gguf.ArrayValue) else None}}


def read(path: str):
    """The facts of the drafter at `path` ({path, kind, bytes, experts (those of the bytes that are experts), hidden_size, block_size, most_drafts,
    target_layers, vocab}), or None."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return _facts(path, stat.st_mtime_ns, stat.st_size)


def fits(drafter: dict, descriptor: dict) -> bool:
    """Whether `drafter` was made for the model of `descriptor`."""
    params, vocab = descriptor.get("params") or {}, descriptor.get("vocab") or {}
    trunk = params.get("trunk_layers")
    return bool(vocab.get("model") and vocab.get("pre") and vocab.get("size") and trunk
                and drafter["vocab"] == vocab and drafter["hidden_size"] == params.get("hidden_size")
                and isinstance(drafter["block_size"], int) and drafter["block_size"] >= 2
                and max(drafter["target_layers"]) < trunk)


def _gguf_files(directory: str) -> list:
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    return [os.path.join(directory, name) for name in names if name.endswith(".gguf") and not name.startswith("mmproj")]


def _fitting(descriptor: dict, directories, kind=None) -> list:
    """The drafters in `directories` that fit, of the kind `kind` when it is given, without the model's own files, each once."""
    own = {os.path.realpath(path) for path in descriptor.get("files") or ()}
    found = {}
    for directory in directories:
        for path in _gguf_files(directory):
            real = os.path.realpath(path)
            drafter = None if real in own or real in found else read(path)
            if drafter and kind in (None, drafter["kind"]) and fits(drafter, descriptor):
                found[real] = drafter
    return list(found.values())


def _places(descriptor: dict, models_dir) -> list:
    """The folders a drafter is looked for in, nearest first: the model's own, then `models_dir` and the folders directly inside it."""
    places = [[os.path.dirname(descriptor["path"])]]
    if models_dir:
        try:
            places.append([models_dir] + sorted(entry.path for entry in os.scandir(models_dir) if entry.is_dir()))
        except OSError:
            pass
    return places


class Ambiguous(str):
    """The problem of a lookup that found several drafters in the same place, as against one that found none: the sentence, and the type that says which of the two
    it is. A model that has no MTP head drafts with the drafter that fits it by default (matrix._llama_drafting); none that fits is no drafts and no problem,
    several are a start that is refused, because no file name or date chooses between them."""


def _choose(descriptor: dict, models_dir, fitting, none_text: str) -> tuple:
    """(drafter, problem): the one drafter `fitting(descriptor, folders)` finds in the nearest place that holds any. Several in the
    same place are refused: no file name or date chooses between them, and the problem is then an `Ambiguous`."""
    for directories in _places(descriptor, models_dir):
        found = fitting(descriptor, directories)
        if len(found) == 1:
            return found[0], None
        if found:
            kinds = {f.get("kind", DFLASH2) for f in found}  # a checkpoint is always a DFlash2 one
            return None, Ambiguous("several %sdrafters fit this model: keep one of %s" % (
                NAMES[kinds.pop()] + " " if len(kinds) == 1 else "", ", ".join(f.get("path") or f["safetensors"] for f in found)))
    return None, none_text


def find(descriptor: dict, models_dir=None, kind=None) -> tuple:
    """(drafter, problem): the one drafter GGUF that fits the model, of the kind `kind` when it is given and else of any, looked for in the
    model's own folder and, when that holds none, in `models_dir` and the folders directly inside it; else None and the reason in a sentence."""
    hidden = (descriptor.get("params") or {}).get("hidden_size")
    what, holds = {DFLASH2: ("DFlash2 ", "a selector"), DSPARK: ("DSpark ", "a Markov head")}.get(kind, ("", "a selector or a Markov head"))
    return _choose(descriptor, models_dir, functools.partial(_fitting, kind=kind),
                   "no %sdrafter fits this model: none beside it%s is a GGUF of architecture %s with %s, hidden size "
                   "%s and the model's tokenizer" % (what, " or in %s" % models_dir if models_dir else "", ARCH, holds, hidden))


# ---------------------------------------------------------------- checkpoints (what strata-q4 packs)

CHECKPOINT = "model.safetensors"
CHECKPOINT_CONFIG = "config.json"
CHECKPOINT_ARCH = "DFlash2DraftModel"
CHECKPOINT_SELECTOR = "candidate_selector."  # the tensors that make a checkpoint DFlash2's (the GGUF's selector_hidden.weight)
HEADER_LIMIT = 64 << 20  # a safetensors header larger than this is not one


def _tensor_names(path: str):
    """The tensor names in a safetensors file's JSON header, or None when the file is not one."""
    try:
        with open(path, "rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            if length > HEADER_LIMIT:
                return None
            return [name for name in json.loads(stream.read(length)) if name != "__metadata__"]
    except (OSError, struct.error, ValueError):
        return None


@functools.lru_cache(maxsize=64)
def _checkpoint_facts(directory: str, mtime_ns: int, size: int, config_mtime_ns: int):
    """What the matcher needs from the checkpoint in `directory`, or None when it is not a DFlash2 one. Cached by file identity."""
    safetensors, config = os.path.join(directory, CHECKPOINT), os.path.join(directory, CHECKPOINT_CONFIG)
    try:
        with open(config, encoding="utf-8") as stream:
            meta = json.load(stream)
    except (OSError, ValueError):
        return None
    inner = meta.get("dflash_config") if isinstance(meta, dict) else None
    layers = inner.get("target_layer_ids") if isinstance(inner, dict) else None
    if not (CHECKPOINT_ARCH in (meta.get("architectures") or ()) and isinstance(layers, list) and layers
            and all(isinstance(layer, int) and not isinstance(layer, bool) for layer in layers)):
        return None
    names = _tensor_names(safetensors)
    if not names or not any(name.startswith(CHECKPOINT_SELECTOR) for name in names):
        return None
    return {"dir": directory, "safetensors": safetensors, "config": config, "bytes": size, "hidden_size": meta.get("hidden_size"),
            "vocab_size": meta.get("vocab_size"), "block_size": inner.get("block_size", meta.get("block_size")),
            "target_layers": tuple(layers)}


def read_checkpoint(directory: str):
    """The facts of the DFlash2 checkpoint in `directory` ({dir, safetensors, config, bytes, mtime, hidden_size, vocab_size,
    block_size, target_layers}), or None when the folder holds none. `mtime` is the newer of the two files', as os.path.getmtime reads it."""
    try:
        weights, config = os.stat(os.path.join(directory, CHECKPOINT)), os.stat(os.path.join(directory, CHECKPOINT_CONFIG))
    except OSError:
        return None
    facts = _checkpoint_facts(directory, weights.st_mtime_ns, weights.st_size, config.st_mtime_ns)
    return None if facts is None else {**facts, "mtime": max(weights.st_mtime, config.st_mtime)}


def checkpoint_fits(checkpoint: dict, descriptor: dict) -> bool:
    """Whether the checkpoint was made for the model of `descriptor`."""
    params, vocab = descriptor.get("params") or {}, descriptor.get("vocab") or {}
    trunk = params.get("trunk_layers")
    return bool(vocab.get("size") and trunk and checkpoint["vocab_size"] == vocab["size"]
                and checkpoint["hidden_size"] == params.get("hidden_size")
                and isinstance(checkpoint["block_size"], int) and checkpoint["block_size"] >= 2
                and max(checkpoint["target_layers"]) < trunk)


def _fitting_checkpoints(descriptor: dict, directories) -> list:
    found = {}
    for directory in directories:
        real = os.path.realpath(directory)
        checkpoint = None if real in found else read_checkpoint(directory)
        if checkpoint and checkpoint_fits(checkpoint, descriptor):
            found[real] = checkpoint
    return list(found.values())


def find_checkpoint(descriptor: dict, models_dir=None) -> tuple:
    """(checkpoint, problem): the one DFlash2 checkpoint that fits the model, looked for in the model's own folder and, when that
    holds none, in `models_dir` and the folders directly inside it; else None and the reason in a sentence."""
    params = descriptor.get("params") or {}
    return _choose(descriptor, models_dir, _fitting_checkpoints,
                   "no DFlash2 checkpoint fits this model: none beside it%s is a folder of %s and %s that declares %s with a candidate "
                   "selector, hidden size %s, %s tokens and taps below layer %s"
                   % (" or in %s" % models_dir if models_dir else "", CHECKPOINT, CHECKPOINT_CONFIG, CHECKPOINT_ARCH,
                      params.get("hidden_size"), (descriptor.get("vocab") or {}).get("size"), params.get("trunk_layers")))
