"""`cpukernels`: how fast the processor's kernels of a llama.cpp build read the experts that a start keeps in the RAM, against what the RAM gives.

The floor of the experts in RAM is their bytes over the RAM's bandwidth (`overgear.machine`), and it takes for granted that the kernel keeps up with the memory. For some packed types it does not: `ggml_vec_dot_iq3_s`
looks each group of weights up in a table, and twelve threads of it take less from the RAM than the RAM has. The bytes a second are measured, and not guessed from the instruction set or from the width of the registers
that a kernel is written for: one that uses the wide ones may be slow, and one that does not may be fast enough.

`facts` gives the measure of one build: `native/vecdot.cpp`, built with g++ against the headers of the checkout that the build was made of (its `CMakeCache.txt` names it) and the libraries beside the server, reads 1.5 GB of
each type at the threads of the engine, and the same bytes with nothing to compute (`read`). Both are of the same minute, so their ratio is the kernel's and not the day's. It takes a few seconds and every core it is
given, so it runs inside the GPU hold, when no engine runs. What was measured is kept in `<lab>/machine/kernels/` under the hash of all that it depends on: the boot configuration, the program, the library of the
kernels, the threads and the types.

A type that llama.cpp may store in another layout for the processor (`CPU_REPACK`: Q4_0, Q4_K and others) is measured in its own: the other layout is made to be faster, so a type that keeps up here keeps up there.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Callable

from firemine import gguf
from overgear import fsio, machine, paths, series

DIRECTORY = "kernels"  # under `<lab>/machine/`
SOURCE = "vecdot.cpp"
LIBRARIES = ("libggml-cpu.so", "libggml-base.so")
MIN_AVAILABLE_GIB = 4  # the program takes 1.5 GB
_READ = re.compile(r"^vecdot read threads \d+: median ([\d.]+) GB/s", re.M)
_KERNEL = re.compile(r"^vecdot (\S+) (?:columns \d+ threads \d+: median ([\d.]+) GB/s best [\d.]+|none \((.*)\))$", re.M)
_CHECKOUT = re.compile(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$", re.M)


def kinds(path: str, layers: int) -> dict:
    """`{type: {"columns", "bytes"}}` of the matrices of experts in the first `layers` layers of the model at `path`, those that a start with so many `cpu_moe_layers` keeps in the RAM: the columns of the shape that has the
    most bytes of the type, and all its bytes. `{}` for a model with none, and gguf's errors for a file that is no GGUF."""
    found: dict = {}
    for name, tensor in gguf.open_model(path).tensors.items():
        block = re.match(r"blk\.(\d+)\..*_exps\.weight$", name)
        if block and int(block.group(1)) < layers and tensor.payload_bytes:
            shapes = found.setdefault(tensor.type_name, {})
            shapes[tensor.dims[0]] = shapes.get(tensor.dims[0], 0) + tensor.payload_bytes
    return {name: {"columns": max(shapes, key=lambda columns: (shapes[columns], columns)), "bytes": sum(shapes.values())} for name, shapes in sorted(found.items())}


def parse(text: str) -> dict:
    """`{"read": GB/s, "types": {type: GB/s or None}, "why": {type: why it has none}}` of what `vecdot` prints. MachineError, with its last line, when it has no plain read."""
    read = _READ.search(text)
    if not read:
        raise machine.MachineError("vecdot printed no plain read: %s" % machine._last_line(text))
    rows = [row for row in _KERNEL.findall(text) if row[0] != "read"]
    return {"read": float(read.group(1)), "types": {name: float(rate) if rate else None for name, rate, _ in rows}, "why": {name: why for name, rate, why in rows if not rate}}


def _checkout(directory: str) -> str:
    """The llama.cpp checkout that the build whose `bin/` is `directory` was made of."""
    cache = os.path.join(os.path.dirname(directory), "CMakeCache.txt")
    try:
        with open(cache, encoding="utf-8", errors="replace") as stream:
            found = _CHECKOUT.search(stream.read())
    except OSError as error:
        raise machine.MachineError("cannot read %s: %s" % (cache, error.strerror or error)) from None
    if not found:
        raise machine.MachineError("%s does not name its source" % cache)
    return found.group(1)


def _sha(path: str) -> str:
    try:
        with open(path, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        raise machine.MachineError("cannot read %s: %s" % (path, error.strerror or error)) from None


def facts(server: str, wanted: dict, threads: int, root: str = "/", measure: bool = True, *, config: dict | None = None, note: Callable[[str], None] = print) -> dict | None:
    """What the kernels of the build of the llama-server `server` read at `threads` threads, for the types `wanted` (`kinds`): `{"threads", "read", "types", "why", "at"}` (`parse`). It is read from the lab when it was measured
    before, and measured in a hold of the card that this takes otherwise; None when it was not and `measure` is false. MachineError when the build cannot be measured, `series.SeriesError` when the card is not free."""
    directory = os.path.dirname(os.path.realpath(server))
    asked = ["%s:%d" % (name, wanted[name]["columns"]) for name in sorted(wanted)]
    key = {"machine": machine.read_key(root), "program": hashlib.sha256(machine._source(SOURCE)).hexdigest(), "library": _sha(os.path.join(directory, LIBRARIES[0])), "threads": threads, "types": asked}
    home = os.path.join(paths.lab_root(), machine.MACHINE_DIR)
    path = os.path.join(home, DIRECTORY, hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:16] + ".json")
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        pass
    if not measure:
        return None
    if config is None:
        raise machine.MachineError("the kernels are measured inside the GPU hold: give the launcher's configuration")
    headers = os.path.join(_checkout(directory), "ggml", "include")
    compiler = ["g++", "-O3", "-march=native", "-std=c++17", "-pthread", "-I" + headers, "-DHEADERS=\"%s\"" % "".join(_sha(os.path.join(headers, name))[:12] for name in ("ggml.h", "ggml-cpu.h"))]
    program = machine._program(SOURCE, compiler, os.path.join(home, machine.BIN_DIR), note, after=(*(os.path.join(directory, name) for name in LIBRARIES), "-Wl,-rpath," + directory))
    with series.hold_gpu(config, "overgear machine: the processor's kernels", note):
        machine._check_free(root, note, MIN_AVAILABLE_GIB, "the test of the processor's kernels takes 1.5 GB")
        note("measuring how fast the processor's kernels read %s at %d threads (1.5 GB each, the median of 7 passes)" % (", ".join(sorted(wanted)), threads))
        found = {"threads": threads, **parse(machine._checked([program, str(threads), *asked], "vecdot")), "at": machine._now()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fsio.write_json(path, found)
    return found


def of_profile(doc: dict, table: dict, model: str, root: str = "/", measure: bool = False, *, config: dict | None = None, note: Callable[[str], None] = print) -> dict | None:
    """`facts` for the start that the llama.cpp profile `doc` read (its `table` is the engine's), with `kinds`: which experts it kept in the RAM. None for a start that kept none there and for figures that nobody measured;
    with an `error` and no figures when they could not be."""
    start = doc[table["section"]].get("start") or {}
    layers = (start.get("options") or {}).get("cpu_moe_layers") or 0
    if not layers or not start.get("program") or not start.get("threads"):
        return None
    try:
        wanted = kinds(model, layers)
        found = facts(start["program"], wanted, start["threads"], root, measure, config=config, note=note) if wanted else None
    except (gguf.GgufError, OSError, *machine.ERRORS) as error:
        return {"error": str(error)}
    return None if found is None else {**found, "kinds": wanted}
