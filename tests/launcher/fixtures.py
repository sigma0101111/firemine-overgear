"""Synthetic model files, a fake sysfs/procfs tree and wrappers around the fake engine.

Tensor payloads are sparse: the header is written and the file is extended with truncate(), so a
"60 GB" GGUF costs a few kilobytes of disk and every byte count stays realistic.
"""
from __future__ import annotations

import json
import os
import stat
import struct
import sys

from firemine import gguf

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE_ENGINE = os.path.join(HERE, "fake_engine.py")
FAKE_OPENCODE = os.path.join(HERE, "fake_opencode.py")

# ---------------------------------------------------------------- GGUF

_U32, _F32, _BOOL, _STRING, _ARRAY, _U64, _I32 = 4, 6, 7, 8, 9, 10, 5


def _gguf_string(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _gguf_value(value) -> bytes:
    """Type tag + payload for a Python value (int -> U32/U64, list -> ARRAY)."""
    if isinstance(value, bool):
        return struct.pack("<I?", _BOOL, value)
    if isinstance(value, int):
        return struct.pack("<IQ", _U64, value) if value >= 1 << 32 else struct.pack("<II", _U32, value)
    if isinstance(value, float):
        return struct.pack("<If", _F32, value)
    if isinstance(value, str):
        return struct.pack("<I", _STRING) + _gguf_string(value)
    if isinstance(value, list) and value and all(isinstance(v, bool) for v in value):
        return struct.pack("<IIQ", _ARRAY, _BOOL, len(value)) + b"".join(struct.pack("<?", v) for v in value)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return struct.pack("<IIQ", _ARRAY, _STRING, len(value)) + b"".join(_gguf_string(v) for v in value)
    if isinstance(value, list):
        return struct.pack("<IIQ", _ARRAY, _I32, len(value)) + b"".join(struct.pack("<i", v) for v in value)
    raise TypeError(value)


def tensor_bytes(dims, type_name: str) -> int:
    _, elems, size = gguf.GGML_TYPES[gguf.TYPE_IDS[type_name]]
    count = 1
    for dim in dims:
        count *= dim
    return -(-count // elems) * size


def write_gguf(path: str, metadata: dict, tensors: list, version: int = 3, alignment: int = 32,
               missing_bytes: int = 0) -> str:
    """tensors: [(name, dims, type name)]. missing_bytes cuts the tail to fake an incomplete file."""
    header = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(metadata))
    header += b"".join(_gguf_string(k) + _gguf_value(v) for k, v in metadata.items())
    offset = 0
    for name, dims, type_name in tensors:
        header += _gguf_string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        header += struct.pack("<IQ", gguf.TYPE_IDS[type_name], offset)
        offset += -(-tensor_bytes(dims, type_name) // alignment) * alignment
    data_start = -(-len(header) // alignment) * alignment
    with open(path, "wb") as stream:
        stream.write(header + b"\0" * (data_start - len(header)))
        stream.truncate(data_start + offset - missing_bytes)
    return path


QWEN4EXP_META = {"general.architecture": "qwen4exp", "general.name": "Qwen3.8 Flash Next test",
                 "qwen4exp.block_count": 48, "qwen4exp.embedding_length": 2560,
                 "qwen4exp.attention.head_count": 24, "qwen4exp.attention.head_count_kv": 2,
                 "qwen4exp.attention.key_length": 256, "qwen4exp.attention.value_length": 256, "qwen4exp.expert_count": 512,
                 "qwen4exp.expert_used_count": 10, "qwen4exp.expert_feed_forward_length": 640,
                 "qwen4exp.context_length": 262144,
                 "tokenizer.ggml.tokens": ["tok%d" % i for i in range(2000)],
                 "tokenizer.ggml.token_type": [1] * 2000}


def qwen4exp_tensors(layers: int = 48, experts: int = 512, gate_up: str = "IQ3_S", down: str = "IQ4_NL",
                     hidden: int = 2560, ff: int = 640, vocab: int = 248320) -> list:
    out = [("token_embd.weight", (hidden, vocab), "Q8_0"), ("output.weight", (hidden, vocab), "Q8_0"),
           ("per_layer_token_embd.weight", (7680, vocab), "I8")]
    for layer in range(layers):
        prefix = "blk.%d." % layer
        out += [(prefix + "attn_qkv.weight", (hidden, 6144), "Q8_0"),
                (prefix + "ffn_gate_inp.weight", (hidden, experts), "F32"),
                (prefix + "ffn_gate_exps.weight", (hidden, ff, experts), gate_up),
                (prefix + "ffn_up_exps.weight", (hidden, ff, experts), gate_up),
                (prefix + "ffn_down_exps.weight", (ff, hidden, experts), down),
                (prefix + "ffn_gate_shexp.weight", (hidden, ff), "Q8_0"),
                (prefix + "ffn_up_shexp.weight", (hidden, ff), "Q8_0"),
                (prefix + "ffn_down_shexp.weight", (ff, hidden), "Q8_0")]
    return out


def qwen4exp_gguf(directory: str, name: str = "Flash-Next-IQ3.gguf", **kwargs) -> str:
    metadata = dict(QWEN4EXP_META, **kwargs.pop("metadata", {}))
    if "qwen4exp.expert_count" in metadata and "experts" not in kwargs:
        kwargs["experts"] = metadata["qwen4exp.expert_count"]
    drop = set(kwargs.pop("drop", ()))
    tensors = [t for t in qwen4exp_tensors(**kwargs) if t[0] not in drop]
    return write_gguf(os.path.join(directory, name), metadata, tensors)


def split_gguf(directory: str, stem: str = "Flash-Next-UD", shards: int = 3) -> list:
    """Shard 1 holds the metadata and no tensors (as Unsloth's files do); the rest share the tensors."""
    tensors = qwen4exp_tensors()
    per = -(-len(tensors) // (shards - 1))
    paths = []
    for index in range(shards):
        part = [] if index == 0 else tensors[(index - 1) * per:index * per]
        metadata = dict(QWEN4EXP_META) if index == 0 else {}
        metadata.update({"split.no": index, "split.count": shards, "split.tensors.count": len(tensors)})
        path = os.path.join(directory, "%s-%05d-of-%05d.gguf" % (stem, index + 1, shards))
        paths.append(write_gguf(path, metadata, part))
    return paths


# Qwen4-35B-A3B (qwen4exp, 40 trunk layers + the MTP block blk.40): the geometry strata-q4's binary is compiled for. Two shards, as
# Unsloth publishes it: shard 2 holds the per-layer embedding table (PLE), shard 1 the metadata and every other tensor.
QWEN4_META = {"general.architecture": "qwen4exp", "general.name": "Qwen4 35B A3B test", "qwen4exp.block_count": 41,
              "qwen4exp.embedding_length": 2048, "qwen4exp.attention.head_count": 16, "qwen4exp.attention.head_count_kv": 2,
              "qwen4exp.attention.key_length": 256, "qwen4exp.expert_count": 256, "qwen4exp.expert_used_count": 8,
              "qwen4exp.expert_feed_forward_length": 512, "qwen4exp.context_length": 1048576,
              "qwen4exp.nextn_predict_layers": 1, "qwen4exp.full_attention_interval": 4,
              "qwen4exp.attention.indexer.head_count": 4, "qwen4exp.attention.indexer.key_length": 128,
              "qwen4exp.attention.compress_ratios": [0, 0, 0, 4] * 10 + [0],
              "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen4",
              "tokenizer.ggml.tokens": ["tok%d" % i for i in range(1000)]}


def qwen4_gguf(directory: str, stem: str = "Qwen4-35B-A3B-UD-Q3_K_XL-heretic", gate_up: str = "IQ3_S", down: str = "Q4_K",
               last: tuple = ("Q4_K", "Q4_K"), vocab: int = 1000, shards: int = 2, **metadata) -> str:
    """Shard 1 of a two-shard Qwen4-35B-A3B file: `gate_up`/`down` experts in the 40 trunk layers and `last` (gate and up, down) in
    the MTP block. With shards=1 the PLE table is in the one file."""
    meta = {key: value for key, value in dict(QWEN4_META, **metadata).items() if value is not None}  # None drops a key
    tensors = qwen4exp_tensors(layers=41, experts=256, gate_up=gate_up, down=down, hidden=2048, ff=512, vocab=vocab)
    tensors = [(name, dims, last[1 if "ffn_down_exps" in name else 0] if name.startswith("blk.40.ffn_") and "_exps" in name
                else type_name) for name, dims, type_name in tensors]
    ple = [t for t in tensors if t[0] == "per_layer_token_embd.weight"]
    rest = [t for t in tensors if t[0] != "per_layer_token_embd.weight"]
    parts = [rest + ple] if shards == 1 else [rest, ple]
    paths = []
    for index, part in enumerate(parts):
        extra = {"split.no": index, "split.count": len(parts), "split.tensors.count": len(tensors)} if len(parts) > 1 else {}
        name = "%s-%05d-of-%05d.gguf" % (stem, index + 1, len(parts)) if len(parts) > 1 else stem + ".gguf"
        paths.append(write_gguf(os.path.join(directory, name), {**(meta if index == 0 else {}), **extra}, part))
    return paths[0]


# A DFlash2 drafter for qwen4_gguf's target (the RadixArk drafter's header: architecture dflash, 5 layers reading layers 20 to 36
# of the target, hidden size 2048, block of 8, the target's tokenizer, a selector), about 0.5 GB of Q8_0 and BF16 tensors.
DFLASH2_META = {"general.architecture": "dflash", "general.name": "Qwen4 35B A3B DFlash2 test", "dflash.block_count": 5,
                "dflash.embedding_length": 2048, "dflash.block_size": 8, "dflash.selector_rank": 256,
                "dflash.target_layers": [20, 24, 28, 32, 36],
                "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen4",
                "tokenizer.ggml.tokens": ["tok%d" % i for i in range(1000)]}


def dflash2_gguf(directory: str, name: str = "DFlash2-Q8_0.gguf", drop=(), **metadata) -> str:
    """`metadata` changes the header (None drops a key), `drop` names tensors to leave out (the selector makes it DFlash2)."""
    meta = {key: value for key, value in dict(DFLASH2_META, **metadata).items() if value is not None}
    hidden = meta.get("dflash.embedding_length", 2048)
    tensors = [("fc.weight", (5 * hidden, hidden), "Q8_0"), ("output_norm.weight", (hidden,), "F32"),
               ("selector_hidden.weight", (hidden, 256), "BF16"), ("selector_predecessor.weight", (256, 1000), "BF16")]
    for layer in range(5):
        tensors += [("blk.%d.attn_k.weight" % layer, (hidden, 256), "Q8_0"), ("blk.%d.ffn_up.weight" % layer, (hidden, 6144), "Q8_0")]
    return write_gguf(os.path.join(directory, name), meta, [t for t in tensors if t[0] not in set(drop)])


# A DSpark drafter for the same target, of the shape of DeepSeek-V4.1-Flash's: a mixture of experts of its own, a block of 5 drafted from the anchor, a Markov
# and a confidence head.
DSPARK_META = {**DFLASH2_META, "general.name": "Qwen4 35B A3B DSpark test", "dflash.block_count": 1, "dflash.block_size": 5, "dflash.target_layers": [37, 38, 39],
               "dflash.expert_count": 8, "dflash.sample_from_anchor": True, "dflash.has_confidence_head": True}


def dspark_gguf(directory: str, name: str = "dspark-Q8_0.gguf", drop=(), **metadata) -> str:
    """`metadata` and `drop` as `dflash2_gguf` takes them; `markov_w1.weight` is what makes it DSpark."""
    meta = {key: value for key, value in dict(DSPARK_META, **metadata).items() if value is not None}
    tensors = [("fc.weight", (3 * 2048, 2048), "Q8_0"), ("markov_w1.weight", (256, 1000), "Q8_0"), ("markov_w2.weight", (256, 1000), "Q8_0"),
               ("conf_proj.weight", (2048,), "F32"), ("selector_hidden.weight", (2048, 256), "BF16")]
    tensors += [("blk.0.ffn_%s_exps.weight" % part, (2048, 256, 8), "Q8_0") for part in ("gate", "down", "up")]
    return write_gguf(os.path.join(directory, name), meta, [t for t in tensors if t[0] not in set(drop)])


# The RadixArk drafter as it is published, for qwen4_gguf's target: a folder of config.json (DFlash2DraftModel, hidden size 2048, the target's
# 1000 test tokens, taps at layers 19 to 35 of the 40 trunk layers, block 8) and model.safetensors, whose header lists a candidate selector.
DFLASH2_CHECKPOINT = {"hidden_size": 2048, "vocab_size": 1000, "architectures": ["DFlash2DraftModel"],
                      "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "selector_rank": 256}}


def dflash2_checkpoint(directory: str, drop=(), dflash_config=None, **config) -> str:
    """The checkpoint folder `directory`; `config` changes config.json (None drops a key), `dflash_config` its dflash_config, `drop`
    names tensors to leave out of the safetensors header. Returns the path of model.safetensors."""
    meta = {key: value for key, value in dict(DFLASH2_CHECKPOINT, **config).items() if value is not None}
    meta["dflash_config"] = {key: value for key, value in dict(DFLASH2_CHECKPOINT["dflash_config"], **(dflash_config or {})).items()
                             if value is not None}
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "config.json"), "w") as stream:
        json.dump(meta, stream)
    names = ["fc.weight", "hidden_norm.weight", "layers.0.mlp.up_proj.weight", "candidate_selector.hidden_projection.weight",
             "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"]
    header = json.dumps({"__metadata__": {"format": "pt"}, **{name: {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}
                                                           for name in names if name not in set(drop)}}).encode()
    path = os.path.join(directory, "model.safetensors")
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(header)) + header + bytes(8))
    return path


def make_pack(directory: str, experts: int = 512, version: int = 3) -> str:
    os.makedirs(os.path.join(directory, "tokenizer"), exist_ok=True)
    with open(os.path.join(directory, "native_experts.txt"), "w") as stream:
        stream.write("# strata native experts v%d: layer gu_type d_type ... (n_expert %d, total 1)\n"
                     % (version, experts))
    with open(os.path.join(directory, "index.txt"), "w") as stream:
        stream.write("# strata pack index v3 -- generated by tools/iq_pack.py (native experts)\n")
    with open(os.path.join(directory, "tokenizer", "vocab.json"), "w") as stream:
        stream.write("{}")
    return directory


# ---------------------------------------------------------------- Inkling-2-Mini GGUF

INKLING_META = {"general.architecture": "inkling2_loop", "general.name": "Inkling-2-Mini",
                "inkling2_loop.block_count": 24, "inkling2_loop.embedding_length": 2304,
                "inkling2_loop.attention.key_length": 128, "inkling2_loop.expert_count": 128,
                "inkling2_loop.expert_used_count": 8, "inkling2_loop.expert_feed_forward_length": 1152,
                "inkling2_loop.context_length": 1048576}


def inkling_gguf(directory: str, name: str = "Inkling-2-Mini-UD-Q4_K_XL.gguf", arch: str = "inkling2_loop",
                 layers: int = 24, **metadata) -> str:
    """A 24-layer, 128-expert Inkling-2-Mini of about 14 GiB: Q4_K experts (firemine/gguf.py has no block size for the
    real file's NVFP4) and Q8_0 dense matrices."""
    meta = {key.replace("inkling2_loop.", arch + ".", 1): value for key, value in INKLING_META.items()}
    meta["general.architecture"] = arch
    meta.update(metadata)
    tensors = [("token_embd.weight", (2304, 200058), "Q8_0"), ("output.weight", (2304, 200058), "Q8_0")]
    for layer in range(layers):
        prefix = "blk.%d." % layer
        tensors += [(prefix + "attn_qkv.weight", (2304, 6144), "Q8_0"),
                    (prefix + "ffn_gate_exps.weight", (2304, 1152, 128), "Q4_K"),
                    (prefix + "ffn_up_exps.weight", (2304, 1152, 128), "Q4_K"),
                    (prefix + "ffn_down_exps.weight", (1152, 2304, 128), "Q4_K")]
    return write_gguf(os.path.join(directory, name), meta, tensors)


# ---------------------------------------------------------------- DeepSeek-V4.1-Flash GGUF

# The header of DeepSeek-V4.1-Flash-1214 (deepseek41) with a smaller body: 40 layers of 64 experts, MLA attention with one K/V head of 512
# values, an indexer of 128-value keys, the per-layer compress codes of the real file (43 entries: 0 on the first two layers, 2 on the 18
# that follow (CSA, one row per two tokens), 1 on the next 20 (HCA, one row per token), 0 on the three after the 40 layers) and its four
# kv source layers, the only ones that own compressed rows. The per-layer embedding table (Engram) is larger than llama.cpp's lazy
# threshold, 4 GiB, as the real 103 GiB one is.
DEEPSEEK41_META = {"general.architecture": "deepseek41", "general.name": "DeepSeek V4.1 Flash test", "deepseek41.block_count": 40,
                   "deepseek41.context_length": 1048576, "deepseek41.embedding_length": 1024,
                   "deepseek41.attention.head_count": 64, "deepseek41.attention.head_count_kv": 1,
                   "deepseek41.attention.key_length": 512, "deepseek41.attention.value_length": 512,
                   "deepseek41.expert_count": 64, "deepseek41.expert_used_count": 6, "deepseek41.expert_feed_forward_length": 512,
                   "deepseek41.attention.indexer.head_count": 32, "deepseek41.attention.indexer.key_length": 128,
                   "deepseek41.attention.compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
                   "deepseek41.attention.kv_source_layers": [2, 8, 14, 20],
                   "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "joyai-llm",
                   "tokenizer.ggml.tokens": ["tok%d" % i for i in range(1000)]}


def deepseek41_gguf(directory: str, stem: str = "DeepSeek-V4.1-Flash-test-UD-IQ1_S", ple: tuple = (16384, 400000),
                    expert_types: dict = None, **metadata) -> str:
    """A one-file deepseek41 model of about 7 GB, 6.1 GiB of it the per-layer embedding table (`ple`: its dims, I8); `metadata` changes
    the header (None drops a key). The routed experts are 0.79 GB (19.7 MB a layer, IQ1_S) and the dense weights on the GPU 0.1 GB.
    `expert_types` gives a layer another type for its three expert tensors ({36: "IQ2_XXS"}): Unsloth's dynamic quants do that, and the
    layers are then of different sizes."""
    meta = {key: value for key, value in dict(DEEPSEEK41_META, **metadata).items() if value is not None}
    tensors = [("token_embd.weight", (1024, 1000), "Q8_0"), ("output.weight", (1024, 1000), "Q8_0"),
               ("per_layer_token_embd.weight", ple, "I8")]
    for layer in range(40):
        prefix, experts = "blk.%d." % layer, (expert_types or {}).get(layer, "IQ1_S")
        tensors += [(prefix + "attn_q_a.weight", (1024, 4096), "Q4_K"),
                    (prefix + "ffn_gate_exps.weight", (1024, 512, 64), experts),
                    (prefix + "ffn_up_exps.weight", (1024, 512, 64), experts),
                    (prefix + "ffn_down_exps.weight", (512, 1024, 64), experts)]
    return write_gguf(os.path.join(directory, stem + ".gguf"), meta, tensors)


# ---------------------------------------------------------------- Mistral 5 Nano GGUF

# The header of NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf (nemochonk, ggml-org's file of 2026-12-18) with small tensors: 41 blocks of which
# the last is the MTP block, 32 recurrent (gated DeltaProduct) layers and 8 attention layers of the trunk (one K/V head of 256 values and an
# indexer of 4 heads x 128 values each) and the MTP block's, a dense feed-forward on four blocks, 512 experts on 28 trunk blocks and on the
# MTP block, and none on the other blocks. The three per-block lists are arrays in the header, as the converter writes them.
NEMOCHONK_ATTENTION = (3, 7, 12, 17, 22, 27, 32, 36, 40)
NEMOCHONK_DENSE = (0, 1, 38, 39)
NEMOCHONK_EXPERTS = (3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37, 40)
NEMOCHONK_META = {
    "general.architecture": "nemochonk", "general.name": "NemoChonk-Nano-95B-A7B-Preview", "general.file_type": 32,
    "nemochonk.block_count": 41, "nemochonk.context_length": 1048576, "nemochonk.embedding_length": 3072,
    "nemochonk.feed_forward_length": [12288 if block in NEMOCHONK_DENSE else 0 for block in range(41)],
    "nemochonk.attention.head_count": 16,
    "nemochonk.attention.head_count_kv": [1 if block in NEMOCHONK_ATTENTION else 0 for block in range(41)],
    "nemochonk.attention.key_length": 256, "nemochonk.attention.value_length": 256, "nemochonk.nextn_predict_layers": 1,
    "nemochonk.expert_count": 512, "nemochonk.expert_used_count": 10, "nemochonk.expert_shared_count": 1,
    "nemochonk.expert_feed_forward_length": [4096 if block in NEMOCHONK_EXPERTS else 0 for block in range(41)],
    "nemochonk.moe_latent_size": 768,
    "nemochonk.attention.indexer.head_count": 4, "nemochonk.attention.indexer.key_length": 128, "nemochonk.attention.indexer.top_k": 2048,
    "nemochonk.ssm.conv_kernel": 4, "nemochonk.ssm.group_count": 24, "nemochonk.ssm.state_size": 128,
    "nemochonk.ssm.time_step_rank": 24, "nemochonk.ssm.inner_size": 1536, "nemochonk.hyper_connection.count": 3,
    "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "tekken-num3", "tokenizer.ggml.tokens": ["tok%d" % i for i in range(1000)]}


def nemochonk_gguf(directory: str, name: str = "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", mtp: bool = True, **metadata) -> str:
    """A nemochonk file of about 0.5 GB: an expert block is 17.8 MB (the real one 1.7 GB), the rest of a block a few hundred kilobytes.
    `metadata` changes the header (None drops a key); without `mtp` the file is the trunk alone (40 blocks, no blk.40, no nextn key)."""
    meta = dict(NEMOCHONK_META)
    if not mtp:
        meta["nemochonk.block_count"] = 40
        meta["nemochonk.nextn_predict_layers"] = None
        for key in ("feed_forward_length", "attention.head_count_kv", "expert_feed_forward_length"):
            meta["nemochonk." + key] = meta["nemochonk." + key][:40]
    meta = {key: value for key, value in {**meta, **metadata}.items() if value is not None}
    hidden, vocab, blocks = 256, 1000, 41 if mtp else 40
    tensors = [("token_embd.weight", (hidden, vocab), "BF16"), ("output.weight", (hidden, vocab), "BF16")]
    for block in range(blocks):
        prefix = "blk.%d." % block
        tensors += [(prefix + "attn_norm.weight", (hidden,), "F32"), (prefix + "attn_q.weight", (hidden, 128), "BF16")]
        if block in NEMOCHONK_ATTENTION:
            tensors.append((prefix + "indexer.attn_k.weight", (hidden, 128), "BF16"))
        else:
            tensors.append((prefix + "ssm_conv1d.weight", (4, 64), "F32"))
        if block in NEMOCHONK_EXPERTS:  # experts hold up and down only, no gate; MXFP4 as the converter writes them
            tensors += [(prefix + "ffn_up_exps.weight", (256, 128, 512), "MXFP4"), (prefix + "ffn_down_exps.weight", (128, 256, 512), "MXFP4"),
                        (prefix + "ffn_gate_inp.weight", (hidden, 512), "F32"), (prefix + "ffn_up_shexp.weight", (hidden, 128), "BF16")]
        elif block in NEMOCHONK_DENSE:
            tensors += [(prefix + "ffn_up.weight", (hidden, 512), "BF16"), (prefix + "ffn_down.weight", (512, hidden), "BF16")]
    if mtp:
        tensors.append(("blk.40.nextn.eh_proj.weight", (2 * hidden, hidden), "BF16"))
    return write_gguf(os.path.join(directory, name), meta, tensors)


# A dense model whose layers mostly attend to a sliding window (muse-glimmer): 52 layers, one in four full, a window of 2048 tokens, 2 K/V heads of
# 128 values, trained to 1,048,576 tokens. `sliding_window_pattern` is the per-layer array of the converter (true: window); a number or None in its
# place is the period form or no pattern at all.
SWA_META = {"general.architecture": "muse-glimmer", "general.name": "Glimmer test", "muse-glimmer.block_count": 52,
            "muse-glimmer.embedding_length": 6656, "muse-glimmer.attention.head_count": 32, "muse-glimmer.attention.head_count_kv": 2,
            "muse-glimmer.attention.key_length": 128, "muse-glimmer.attention.value_length": 128, "muse-glimmer.attention.sliding_window": 2048,
            "muse-glimmer.attention.sliding_window_pattern": [True, True, True, False] * 13, "muse-glimmer.context_length": 1048576,
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["tok%d" % i for i in range(1000)]}


def swa_gguf(directory: str, name: str = "Glimmer-Q4_K_M.gguf", **metadata) -> str:
    """A muse-glimmer file of a few megabytes (SWA_META; `metadata` changes the header, None drops a key): the matrix's tests give it the real file's byte counts."""
    meta = {key: value for key, value in {**SWA_META, **metadata}.items() if value is not None}
    tensors = [("token_embd.weight", (256, 1000), "Q8_0"), ("output.weight", (256, 1000), "Q8_0"), ("blk.0.attn_qkv.weight", (256, 768), "Q4_K")]
    return write_gguf(os.path.join(directory, name), meta, tensors)


# A hybrid model that the matrix has no terms for, in the shape of nemotron_h_moe and, without experts, of nemotron_h: 52 blocks, six of them attention with 2 K/V heads of 128 values (the header's array has
# 0 for the others) and 23 feed-forward, trained to 1,048,576 tokens.
HYBRID_BLOCKS, HYBRID_ATTENTION = 52, (5, 14, 23, 32, 41, 50)


def hybrid_gguf(directory: str, name: str = "Hybrid-Q4_K_M.gguf", experts: str | None = "Q4_K", **metadata) -> str:
    """A nemotron_h_moe file of about 9 GB, or of 31 GB with its `experts` in F16; with `experts` None a dense nemotron_h of about 7 GB. `metadata` changes the header (None drops a key)."""
    arch, hidden = "nemotron_h_moe" if experts else "nemotron_h", 2560
    meta = {"general.architecture": arch, "general.name": "Hybrid test", arch + ".block_count": HYBRID_BLOCKS, arch + ".context_length": 1048576, arch + ".embedding_length": hidden,
            arch + ".attention.head_count_kv": [2 if block in HYBRID_ATTENTION else 0 for block in range(HYBRID_BLOCKS)],
            arch + ".attention.key_length": 128, arch + ".attention.value_length": 128, arch + ".ssm.conv_kernel": 4, arch + ".ssm.state_size": 128,
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["tok%d" % i for i in range(1000)]}
    if experts:
        meta.update({arch + ".expert_count": 128, arch + ".expert_used_count": 6})
    tensors = [("token_embd.weight", (hidden, 1000), "Q8_0"), ("output.weight", (hidden, 1000), "Q8_0")]
    for block in range(HYBRID_BLOCKS):
        prefix = "blk.%d." % block
        tensors.append((prefix + ("attn_qkv.weight" if block in HYBRID_ATTENTION else "ssm_in.weight"), (hidden, 3 * hidden), "Q4_K"))
        if block % 2 and block not in HYBRID_ATTENTION:
            if experts:
                tensors += [(prefix + "ffn_up_exps.weight", (hidden, 1024, 128), experts), (prefix + "ffn_down_exps.weight", (1024, hidden, 128), experts), (prefix + "ffn_gate_inp.weight", (hidden, 128), "F32")]
            else:
                tensors += [(prefix + "ffn_up.weight", (hidden, 102400), "Q4_K"), (prefix + "ffn_down.weight", (102400, hidden), "Q4_K")]
    return write_gguf(os.path.join(directory, name), {key: value for key, value in {**meta, **metadata}.items() if value is not None}, tensors)


# ---------------------------------------------------------------- dense GGUF

def dense_gguf(directory: str, name: str = "dense.gguf", title: str = "dense", layers: int = 64, hidden: int = 5120,
               ff: int = 17408, ple: tuple = None, **metadata) -> str:
    """A 27B-class dense model for llama.cpp: about 15 GB of Q4_K weights, and a per-layer embedding table of `ple` dims (I8) when given."""
    tensors = [("token_embd.weight", (hidden, 248320), "Q8_0"), ("output.weight", (hidden, 248320), "Q8_0")]
    if ple:
        tensors.append(("per_layer_token_embd.weight", ple, "I8"))
    for layer in range(layers):
        prefix = "blk.%d." % layer
        tensors += [(prefix + "attn_qkv.weight", (hidden, 3 * hidden), "Q4_K"),
                    (prefix + "ffn_gate.weight", (hidden, ff), "Q4_K"), (prefix + "ffn_up.weight", (hidden, ff), "Q4_K"),
                    (prefix + "ffn_down.weight", (ff, hidden), "Q4_K")]
    return write_gguf(os.path.join(directory, name),
                      {"general.architecture": "llama", "general.name": title, "llama.block_count": layers,
                       "llama.embedding_length": hidden, "llama.attention.head_count_kv": 4,
                       "llama.attention.key_length": 256, "llama.context_length": 262144, **metadata}, tensors)


def chat_template(name: str) -> str:
    """The chat template of a real model, as its GGUF header holds it (tests/overgear/fixtures/templates/<name>.jinja)."""
    with open(os.path.join(os.path.dirname(HERE), "overgear", "fixtures", "templates", name + ".jinja"), encoding="utf-8") as stream:
        return stream.read()


def small_gguf(directory: str, name: str = "small.gguf", **metadata) -> str:
    """A model of a few kilobytes: it fits any GPU, so every llama.cpp row is runnable."""
    return write_gguf(os.path.join(directory, name),
                      {"general.architecture": "llama", "llama.block_count": 2, **metadata},
                      [("token_embd.weight", (64, 1000), "Q8_0")])


# ---------------------------------------------------------------- llama.cpp builds

PINNED_LLAMA = ("llama-vulkan", "llama-hip")  # the pinned build, b12977 with firemine's patches
NEXT_LLAMA = ("llama-next-vulkan", "llama-next-hip")  # the second build, b13448 without a patch, for what the pinned one does not read
WRITTEN_LLAMA = ("llama-fm-vulkan", "llama-fm-hip")  # the third build, b13448 with overgear's patches, for the architectures that overgear writes


def llama_builds(pinned=frozenset({"llama"}), new=frozenset({"llama", "nemochonk"}), defers=PINNED_LLAMA, cache=False, written=frozenset({"fm-composed"})) -> dict:
    """What httpd.App.decide hands the matrix (`llama_builds`) for the six llama.cpp engines of the default configuration: the architectures
    each pair reads (None: its build lists none), that the second pair is unpatched and defers to the first, and, with `cache`, that the
    second and the third have the expert cache that the matrix plans (`llama.<engine>.moe_cache`; the default configuration says so, and a matrix made
    without it plans none)."""
    return {**{name: {"architectures": pinned, "patched": True, "defer_to": (), "moe_cache": False} for name in PINNED_LLAMA},
            **{name: {"architectures": new, "patched": False, "defer_to": tuple(defers), "moe_cache": cache} for name in NEXT_LLAMA},
            **{name: {"architectures": written, "patched": False, "defer_to": (), "moe_cache": cache} for name in WRITTEN_LLAMA}}


# ---------------------------------------------------------------- hardware

def fake_hardware(vram_mib: int = 32624, ram_total_mib: int = 128 * 1024, ram_available_mib: int = 120 * 1024,
                  display: bool = False, gfx: str = "gfx1201", vram_used_mib=None) -> dict:
    """A machine's readings. The card's memory in use is not read unless `vram_used_mib` says (the probe gives None when sysfs has no such file): the matrix then
    reserves nothing for other clients of the card, or `display_reserve_mib` with a display, and the thresholds of the tests that count the reserve are exact."""
    gpu = {"index": 0, "card": "card0", "name": "AMD Radeon AI PRO R9700", "gfx": gfx, "pci": "0000:03:00.0",
           "vram_total_mib": vram_mib, "vram_used_mib": vram_used_mib, "busy_pct": 0, "temp_c": 40.0, "power_w": 20.0,
           "sclk_mhz": 500, "mclk_mhz": 96, "display_connected": display}
    return {"gpus": [gpu] if vram_mib else [], "ram_total_mib": ram_total_mib, "ram_available_mib": ram_available_mib,
            "cpu": {"model": "Test CPU", "threads": 16}, "rocm_version": "6.4.1"}


def _write(root: str, relative: str, text: str) -> None:
    path = os.path.join(root, relative)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as stream:
        stream.write(text)


def fake_sysfs(root: str, display: bool = True, display_enabled: bool = True) -> str:
    pci = "sys/devices/pci0000:00/0000:03:00.0"
    _write(root, pci + "/vendor", "0x1002\n")
    _write(root, pci + "/device", "0x7551\n")
    _write(root, pci + "/revision", "0xc0\n")
    _write(root, pci + "/mem_info_vram_total", "%d\n" % (32624 << 20))
    _write(root, pci + "/mem_info_vram_used", "%d\n" % (1200 << 20))
    _write(root, pci + "/gpu_busy_percent", "7\n")
    _write(root, pci + "/hwmon/hwmon4/temp1_input", "41000\n")
    _write(root, pci + "/hwmon/hwmon4/temp2_input", "45000\n")
    _write(root, pci + "/hwmon/hwmon4/power1_average", "35000000\n")
    _write(root, pci + "/hwmon/hwmon4/freq1_input", "1250000000\n")
    _write(root, pci + "/pp_dpm_mclk", "0: 96Mhz\n1: 456Mhz\n2: 1258Mhz *\n")
    os.makedirs(os.path.join(root, pci, "drm", "renderD128"))
    os.makedirs(os.path.join(root, "sys/class/drm/card0"))
    os.symlink(os.path.join(root, pci), os.path.join(root, "sys/class/drm/card0/device"))
    _write(root, "sys/class/drm/card0-DP-1/status", "connected\n" if display else "disconnected\n")
    _write(root, "sys/class/drm/card0-DP-1/enabled", "enabled\n" if display and display_enabled else "disabled\n")
    _write(root, "sys/class/drm/card1/device/vendor", "0x8086\n")  # an Intel iGPU is ignored
    _write(root, "sys/class/kfd/kfd/topology/nodes/0/properties", "gfx_target_version 0\ndrm_render_minor 0\n")
    _write(root, "sys/class/kfd/kfd/topology/nodes/1/properties",
           "cpu_cores_count 0\ngfx_target_version 120001\ndrm_render_minor 128\n")
    _write(root, "proc/meminfo", "MemTotal:       131072000 kB\nMemFree:  1000 kB\nMemAvailable:   125829120 kB\n"
                                 "Cached:   4194304 kB\nAnonPages:  2097152 kB\nSwapCached:  0 kB\nSwapTotal:  8388608 kB\nSwapFree:  7340032 kB\n")
    # an engine: its server (100), the model's process (101) and a helper of that one (102); 200 is someone else's
    # (the model's process: 1 GiB resident, of which 768 MiB anonymous, 128 MiB shared and 128 MiB mapped from a file)
    for pid, parent, resident in ((100, 1, "VmRSS:\t  2048 kB\nRssAnon:\t  2048 kB\nRssFile:\t  0 kB\n"),
                                  (101, 100, "VmRSS:\t  1048576 kB\nRssAnon:\t  786432 kB\nRssFile:\t  131072 kB\n"
                                             "RssShmem:\t  131072 kB\n"),
                                  (102, 101, ""), (200, 1, "VmRSS:\t  4096 kB\n")):
        _write(root, "proc/%d/status" % pid, "Name:\tx\nPPid:\t%d\n%s" % (parent, resident))
    _write(root, "proc/cpuinfo", "processor\t: 0\nmodel name\t: AMD Ryzen 9 Test\n\nprocessor\t: 1\n"
                                 "model name\t: AMD Ryzen 9 Test\n")
    _write(root, "opt/rocm/.info/version", "6.4.1-120\n")
    # what the packages of the system say: libdrm's list of cards, the Vulkan driver, the distribution
    _write(root, "usr/share/libdrm/amdgpu.ids", "# List of AMDGPU IDs\n\n1.0.0\n744C,\tC8,\tAMD Radeon RX 7900 XTX\n7551,\tC0,\tAMD Radeon AI PRO R9700\n")
    _write(root, "usr/lib/libvulkan_radeon.so", "\x7fELF\0Mesa \0Mesa 26.2.4-arch3.1\0")
    _write(root, "etc/os-release", 'NAME="Test Linux"\nPRETTY_NAME="Test Linux 42"\nID=test\n')
    return root


def fake_inkling_exe(directory: str, name: str = "strata-inkling", fail: str = "") -> str:
    """strata-inkling's `--export-tokenizer MODEL DIR`: writes the two files (or, with `fail`, says that on stderr and
    exits 1). Every call is appended to <directory>/<name>.calls; any other call exits 0."""
    path = os.path.join(directory, name)
    with open(path, "w") as stream:
        stream.write("""#!/bin/sh
echo "$@" >> '%s.calls'
if [ "$1" = "--export-tokenizer" ]; then
  %s
  mkdir -p "$3"
  echo '{"model": {}}' > "$3/tokenizer.hf.json"
  echo '{{ messages }}' > "$3/chat_template.jinja"
  echo "format=gguf chat_template: 15 bytes, tokenizer_json: 14 bytes"
fi
exit 0
""" % (path, "echo '%s' >&2; exit 1" % fail if fail else ":"))
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    return path


# ---------------------------------------------------------------- fake engine wrappers

def engine_wrapper(directory: str, name: str, mode: str, *fake_args: str) -> str:
    """An executable that runs the fake engine in `mode` with `fake_args`, then the engine's argv."""
    path = os.path.join(directory, name)
    args = " ".join("'%s'" % a for a in fake_args)
    with open(path, "w") as stream:
        stream.write("#!/bin/sh\nexec '%s' '%s' --fake-mode %s %s \"$@\"\n" % (sys.executable, FAKE_ENGINE, mode, args))
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    return path
