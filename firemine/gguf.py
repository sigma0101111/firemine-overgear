"""GGUF v3 header reader: metadata, tensor directory and split shards.

Only headers are read. Array values are skipped (their element type and count are kept), so a
tokenizer with hundreds of thousands of entries costs one pass over its bytes and no memory. The
exception is an array of integers or booleans of up to MAX_KEPT_ARRAY elements, such as the per-layer
compress_ratios of qwen4exp or the per-layer sliding_window_pattern of muse-glimmer: its values are kept.
The split-shard rules follow Strata's reader (upstream's engine/include/strata/artifact/
gguf_split.hpp and gguf_reader.hpp GgufModel::validate_split).
"""
from __future__ import annotations

import hashlib
import os
import re
import struct
from dataclasses import dataclass, field

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
MAX_STRING_BYTES = 64 << 20
MAX_COUNT = 1 << 32
MAX_DIMS = 8
MAX_KEPT_ARRAY = 4096  # integer and boolean arrays up to this many elements keep their values (ArrayValue.values)

# ggml type id -> (name, elements per block, bytes per block); geometry None when unknown here.
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", None, None), 41: ("Q1_0", None, None),
    42: ("Q2_0", 64, 18),  # ISTA-DASLab GSQ-RCO 2-bit, Strata's type 42
}
TYPE_IDS = {name: type_id for type_id, (name, _, _) in GGML_TYPES.items()}

# GGUF metadata value types: id -> struct format of a scalar (None for string/array).
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
            10: "<Q", 11: "<q", 12: "<d"}
_INTEGER_TYPES = {0, 1, 2, 3, 4, 5, 10, 11}  # the integer entries of _SCALARS
_BOOL = 7  # GGUF type BOOL (one byte)
_KEPT_TYPES = _INTEGER_TYPES | {_BOOL}  # the element types of the short arrays whose values are kept
_STRING, _ARRAY = 8, 9
_SPLIT_RE = re.compile(r"^(?P<stem>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")


class GgufError(ValueError):
    """A file that is not a readable GGUF v3 model header. `code` is a stable identifier."""

    def __init__(self, code: str, message: str, **params):
        super().__init__(message)
        self.code = code
        self.params = params


@dataclass(frozen=True)
class ArrayValue:
    """A metadata array: its element type and length, and its values when it is a short array of integers or booleans (at most
    MAX_KEPT_ARRAY; a boolean is a Python bool; None for every other array, which is skipped)."""

    elem_type: int
    count: int
    values: tuple | None = None


@dataclass
class Tensor:
    name: str
    dims: tuple
    type_id: int
    offset: int
    shard: int = 0
    stored_bytes: int = 0  # from offsets, padding included, as Strata's quantscope measures

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.type_id, ("type#%d" % self.type_id,))[0]

    @property
    def elements(self) -> int:
        count = 1
        for dim in self.dims:
            count *= dim
        return count

    @property
    def payload_bytes(self) -> int | None:
        """Encoded size from the block geometry, or None for an unknown type or partial block."""
        _, block_elems, block_bytes = GGML_TYPES.get(self.type_id, (None, None, None))
        if not block_elems or not self.dims or self.dims[0] % block_elems:
            return None
        return self.elements // block_elems * block_bytes


@dataclass
class GgufFile:
    path: str
    version: int
    metadata: dict
    tensors: list
    data_start: int
    file_size: int
    alignment: int = DEFAULT_ALIGNMENT


@dataclass
class GgufModel:
    """All shards of one model; metadata comes from the first shard."""

    shards: list
    tensors: dict = field(default_factory=dict)  # name -> Tensor

    @property
    def metadata(self) -> dict:
        return self.shards[0].metadata

    @property
    def path(self) -> str:
        return self.shards[0].path

    @property
    def paths(self) -> list:
        return [shard.path for shard in self.shards]

    @property
    def file_bytes(self) -> int:
        return sum(shard.file_size for shard in self.shards)


class _Cursor:
    """Sequential, bounds-checked reads from a header."""

    def __init__(self, stream, size: int, path: str):
        self._stream = stream
        self._size = size
        self._path = path

    def read(self, count: int) -> bytes:
        data = self._stream.read(count)
        if len(data) != count:
            raise GgufError("gguf_truncated", "%s: the GGUF header ends early (incomplete file?)"
                            % self._path, path=self._path)
        return data

    def skip(self, count: int) -> None:
        position = self._stream.tell() + count
        if count < 0 or position > self._size:
            raise GgufError("gguf_truncated", "%s: the GGUF header ends early (incomplete file?)"
                            % self._path, path=self._path)
        self._stream.seek(position)

    def scalar(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        length = self.scalar("<Q")
        if length > MAX_STRING_BYTES:
            raise GgufError("gguf_corrupt", "%s: implausible string length %d" % (self._path, length),
                            path=self._path)
        return self.read(length).decode("utf-8", "replace")

    def tell(self) -> int:
        return self._stream.tell()


def _read_value(cursor: _Cursor, value_type: int, depth: int = 0):
    if value_type in _SCALARS:
        return cursor.scalar(_SCALARS[value_type])
    if value_type == _STRING:
        return cursor.string()
    if value_type != _ARRAY or depth > 2:
        raise GgufError("gguf_corrupt", "unknown metadata value type %d" % value_type)
    elem_type = cursor.scalar("<I")
    count = cursor.scalar("<Q")
    if count > MAX_COUNT:
        raise GgufError("gguf_corrupt", "implausible array length %d" % count)
    if elem_type in _KEPT_TYPES and count <= MAX_KEPT_ARRAY:
        fmt = _SCALARS[elem_type]
        return ArrayValue(elem_type, count,
                          struct.unpack("<%d%s" % (count, fmt[1]), cursor.read(count * struct.calcsize(fmt))))
    if elem_type in _SCALARS:
        cursor.skip(count * struct.calcsize(_SCALARS[elem_type]))
    else:
        for _ in range(count):
            _read_value(cursor, elem_type, depth + 1)
    return ArrayValue(elem_type, count)


def _read_tensor(cursor: _Cursor) -> Tensor:
    name = cursor.string()
    n_dims = cursor.scalar("<I")
    # ggml computes on at most 4 dimensions, but the format does not limit them: diffusion GGUFs store the 3D
    # convolution kernels of video models whole (Wan2.2's patch_embedding.weight has 5), and ComfyUI-GGUF reads them
    if not 1 <= n_dims <= MAX_DIMS:
        raise GgufError("gguf_corrupt", "tensor %s has %d dimensions" % (name, n_dims))
    dims = tuple(cursor.scalar("<Q") for _ in range(n_dims))
    type_id = cursor.scalar("<I")
    offset = cursor.scalar("<Q")
    return Tensor(name, dims, type_id, offset)


def _assign_stored_bytes(tensors: list, payload_size: int) -> None:
    ordered = sorted(tensors, key=lambda t: t.offset)
    ends = [t.offset for t in ordered[1:]] + ([payload_size] if ordered else [])
    for tensor, end in zip(ordered, ends, strict=True):
        tensor.stored_bytes = max(0, end - tensor.offset)


def _check_bounds(tensors: list, payload_size: int, path: str) -> None:
    for tensor in tensors:
        size = tensor.payload_bytes
        if tensor.offset > payload_size or (size is not None and tensor.offset + size > payload_size):
            raise GgufError("gguf_truncated",
                            "%s: tensor %s lies past the end of the file (incomplete download?)"
                            % (path, tensor.name), path=path, tensor=tensor.name)


def read_header(stream, size: int, path: str) -> GgufFile:
    """The header and tensor directory of a GGUF file of `size` bytes, read from the binary `stream`. The stream can hold only the first bytes of the file: when the
    header is longer than they are, it is a GgufError `gguf_truncated`. `path` names the file in the result and in the errors; nothing is opened there."""
    cursor = _Cursor(stream, size, path)
    if cursor.read(4) != MAGIC:
        raise GgufError("not_gguf", "%s is not a GGUF file" % path, path=path)
    version = cursor.scalar("<I")
    if version != 3:
        raise GgufError("gguf_version", "%s is GGUF v%d; Strata reads GGUF v3 only"
                        % (path, version), path=path, version=version)
    n_tensors = cursor.scalar("<Q")
    n_kv = cursor.scalar("<Q")
    if n_tensors > MAX_COUNT or n_kv > MAX_COUNT:
        raise GgufError("gguf_corrupt", "%s: implausible header counts" % path, path=path)
    metadata = {}
    for _ in range(n_kv):
        key = cursor.string()
        metadata[key] = _read_value(cursor, cursor.scalar("<I"))
    tensors = [_read_tensor(cursor) for _ in range(n_tensors)]
    alignment = metadata.get("general.alignment") or DEFAULT_ALIGNMENT
    if not isinstance(alignment, int) or alignment <= 0:
        alignment = DEFAULT_ALIGNMENT
    data_start = (cursor.tell() + alignment - 1) // alignment * alignment
    if data_start > size:
        if tensors:
            raise GgufError("gguf_truncated", "%s: the data section starts past the end of the file"
                            % path, path=path)
        data_start = size  # a file with no tensor may end right after its metadata (unsloth's split shard 1): no data section
    _check_bounds(tensors, size - data_start, path)
    _assign_stored_bytes(tensors, size - data_start)
    return GgufFile(path, version, metadata, tensors, data_start, size, alignment)


def read_file(path: str) -> GgufFile:
    """Parse one GGUF file's header and tensor directory."""
    with open(path, "rb", buffering=1 << 20) as stream:
        return read_header(stream, os.path.getsize(path), path)


def read_architecture(path: str):
    """`general.architecture` of the GGUF v3 file at `path`, or None when it is not one or names none. The scan stops at that
    key, which the converters write first, so a folder of large models is looked through without reading their tokenizers."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as stream:
            cursor = _Cursor(stream, size, path)
            if cursor.read(4) != MAGIC or cursor.scalar("<I") != 3:
                return None
            cursor.scalar("<Q")  # tensor count
            for _ in range(min(cursor.scalar("<Q"), MAX_COUNT)):
                key = cursor.string()
                value = _read_value(cursor, cursor.scalar("<I"))
                if key == "general.architecture":
                    return value if isinstance(value, str) else None
    except (OSError, GgufError, struct.error):
        pass
    return None


def value_digest(path: str, key: str):
    """The sha256 (hex) of the bytes of the metadata value `key` of the GGUF v3 file at `path`, as they are stored: for a string array such as
    `tokenizer.ggml.tokens` the element type, the count and every string with its length, which `read_file` skips and keeps only the count of; for
    a number its bytes. None when the header has no such key. Two files that give the same digest for the tokens have the same vocabulary in the
    same order, whatever else differs between them. The scan walks the header only, as `read_file` does, and stops at the key. A file that is not a
    GGUF v3 or whose header ends early is a GgufError, and a file that cannot be opened an OSError, as for `read_file`."""
    size = os.path.getsize(path)
    with open(path, "rb", buffering=1 << 20) as stream:
        cursor = _Cursor(stream, size, path)
        if cursor.read(4) != MAGIC:
            raise GgufError("not_gguf", "%s is not a GGUF file" % path, path=path)
        version = cursor.scalar("<I")
        if version != 3:
            raise GgufError("gguf_version", "%s is GGUF v%d; Strata reads GGUF v3 only" % (path, version), path=path, version=version)
        cursor.scalar("<Q")  # tensor count
        n_kv = cursor.scalar("<Q")
        if n_kv > MAX_COUNT:
            raise GgufError("gguf_corrupt", "%s: implausible header counts" % path, path=path)
        for _ in range(n_kv):
            name = cursor.string()
            value_type = cursor.scalar("<I")
            start = cursor.tell()
            _read_value(cursor, value_type)
            if name != key:
                continue
            digest, left = hashlib.sha256(), cursor.tell() - start
            stream.seek(start)
            while left:
                chunk = stream.read(min(left, 1 << 20))
                digest.update(chunk)
                left -= len(chunk)
            return digest.hexdigest()
    return None


def split_paths(path: str) -> list:
    """All shards of the split model `path` belongs to, shard 1 first; [path] if it is not split.

    Mirrors strata::gguf_split_paths: the directory and stem keep the caller's spelling and a
    missing shard is an error that names it.
    """
    directory, name = os.path.split(path)
    match = _SPLIT_RE.match(name)
    if not match:
        return [path]
    number, count = int(match.group("no")), int(match.group("count"))
    if count < 1 or not 1 <= number <= count:
        return [path]
    paths = []
    for index in range(1, count + 1):
        shard = os.path.join(directory, "%s-%05d-of-%05d.gguf" % (match.group("stem"), index, count))
        if not os.path.isfile(shard):
            raise GgufError("missing_shard",
                            "missing model shard %s (shard %d of %d; is the download complete?)"
                            % (shard, index, count), path=shard, index=index, count=count)
        paths.append(shard)
    return paths


def _meta_int(gguf: GgufFile, key: str):
    value = gguf.metadata.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _validate_split(shards: list) -> None:
    first = shards[0]
    declared = _meta_int(first, "split.count")
    if len(shards) == 1:
        if declared and declared > 1:
            raise GgufError("split_mismatch", "%s is shard 1 of %d but is not named as a split shard"
                            % (first.path, declared), path=first.path)
        return
    total = _meta_int(first, "split.tensors.count")
    for index, shard in enumerate(shards):
        if (_meta_int(shard, "split.count") != len(shards) or _meta_int(shard, "split.no") != index
                or (total is not None and _meta_int(shard, "split.tensors.count") != total)):
            raise GgufError("split_mismatch",
                            "%s does not declare itself shard %d of %d of this model"
                            % (shard.path, index + 1, len(shards)), path=shard.path)
    count = sum(len(shard.tensors) for shard in shards)
    if total is not None and count != total:
        raise GgufError("split_mismatch", "the %d shards hold %d tensors, split.tensors.count is %d"
                        % (len(shards), count, total), path=first.path)


def model_of(shards: list) -> GgufModel:
    """The model that these files (GgufFile, shard 1 first) are together."""
    _validate_split(shards)
    model = GgufModel(shards)
    for index, shard in enumerate(shards):
        for tensor in shard.tensors:
            tensor.shard = index
            if tensor.name in model.tensors:
                raise GgufError("duplicate_tensor", "tensor %s is in two shards" % tensor.name,
                                path=shard.path, tensor=tensor.name)
            model.tensors[tensor.name] = tensor
    return model


def open_model(path: str) -> GgufModel:
    """Read every shard of the model that `path` (any shard) belongs to."""
    return model_of([read_file(shard) for shard in split_paths(path)])
