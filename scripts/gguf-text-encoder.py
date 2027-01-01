#!/usr/bin/env python3
"""Make a Q8_0 GGUF text encoder from a bf16 safetensors one that ComfyUI reads natively.

    ~/.local/share/firemine/venv-comfyui/bin/python scripts/gguf-text-encoder.py SOURCE.safetensors OUT.gguf \
        --arch gemma4 --name NAME --source "repository@revision path sha256"

scripts/fetch-media-models.py runs it for a set whose text encoder has no GGUF made from the current weights (LTX-2.5:
docs/multi-engine.md, "Image and video"). It needs numpy and gguf, which ComfyUI's environment has
(scripts/build-comfyui.sh). The file keeps ComfyUI's own tensor names, the layout ComfyUI reads from the safetensors,
so firemine's ComfyUI-GGUF patch hands the tensors to ComfyUI unchanged (scripts/comfyui-patches/ComfyUI-GGUF-0002).
The 2D bf16 weights of the language model (model.layers.*) and of the text projections (text_embedding_projection.*)
become Q8_0. Every other tensor keeps its bytes:
  - bf16 stays BF16 (norms, biases, scalars, the token embeddings, the unused vision and audio towers);
  - uint8 data such as tokenizer_json and the hf_asset__* files is stored as I8 holding the same bytes.
The conversion is deterministic, so the fetch script checks the result's SHA-256 like a downloaded file.
"""
from __future__ import annotations

import argparse
import json
import re
import struct

import gguf
import numpy as np

QUANTIZED = re.compile(r"^(model\.layers\.\d+\.|text_embedding_projection\.).*\.weight$")
CHUNK_ELEMENTS = 1 << 24  # rows are quantized in slices of about this many values, to bound memory


def read_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return 8 + size, header


def q8_0(rows: np.ndarray) -> np.ndarray:
    """bf16 values (as uint16, 2D) to Q8_0 blocks, a slice of rows at a time; bit-exact with ggml's reference."""
    count, width = rows.shape
    out = np.empty((count, width // 32 * 34), dtype=np.uint8)
    step = max(1, CHUNK_ELEMENTS // width)
    for first in range(0, count, step):
        values = (rows[first:first + step].astype(np.uint32) << 16).view(np.float32)
        out[first:first + step] = gguf.quants.quantize(values, gguf.GGMLQuantizationType.Q8_0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--arch", required=True, help="general.architecture, e.g. gemma4")
    parser.add_argument("--name", required=True, help="general.name")
    parser.add_argument("--source-id", dest="source_id", required=True,
                        help="where the source comes from (repository, revision, path, SHA-256)")
    args = parser.parse_args()

    base, header = read_header(args.source)
    data = np.memmap(args.source, dtype=np.uint8, mode="r")
    writer = gguf.GGUFWriter(args.out, args.arch)
    writer.add_name(args.name)
    writer.add_string("general.source.file", args.source_id)
    writer.add_string("general.quantized_by", "firemine scripts/gguf-text-encoder.py: Q8_0 for model.layers.* and "
                      "text_embedding_projection.* 2D weights, every other tensor byte for byte")

    plan = []
    for name in sorted(header):
        info = header[name]
        first, last = info["data_offsets"]
        raw = data[base + first:base + last]
        shape = info["shape"]
        if info["dtype"] == "BF16":
            values = raw.view(np.uint16).reshape(shape)
            if len(shape) == 2 and QUANTIZED.match(name) and shape[1] % 32 == 0:
                byte_shape = (shape[0], shape[1] // 32 * 34)
                writer.add_tensor_info(name, byte_shape, np.dtype(np.uint8), byte_shape[0] * byte_shape[1],
                                       raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                plan.append((name, "q8_0", values))
            else:
                writer.add_tensor_info(name, shape, np.dtype(np.uint16), values.nbytes,
                                       raw_dtype=gguf.GGMLQuantizationType.BF16)
                plan.append((name, "copy", values))
        elif info["dtype"] == "U8":
            values = raw.view(np.int8).reshape(shape)
            writer.add_tensor_info(name, shape, np.dtype(np.int8), values.nbytes)
            plan.append((name, "copy", values))
        else:
            raise SystemExit("unexpected dtype %s for %s" % (info["dtype"], name))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    quantized = 0
    for index, (name, how, values) in enumerate(plan):
        if how == "q8_0":
            writer.write_tensor_data(q8_0(values))
            quantized += 1
        else:
            writer.write_tensor_data(np.ascontiguousarray(values))
        print("\r  %d of %d tensors" % (index + 1, len(plan)), end="", flush=True)
    writer.close()
    print("\n%s: %d tensors, %d of them Q8_0" % (args.out, len(plan), quantized))


if __name__ == "__main__":
    main()
