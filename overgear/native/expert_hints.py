#!/usr/bin/env python3
"""expert_hints: which bytes of the experts a build of llama.cpp asks the kernel to read ahead (`MADV_WILLNEED`) when its CPU backend multiplies by them, when it asks and what the
kernel answers.

    python3 -I overgear/native/expert_hints.py <directory of the build's libraries> <scratch directory> on|off

It loads no model and touches no GPU: with the build's own `libggml-base.so` and `libggml-cpu.so` it computes a graph of two `mul_mat_id` nodes that share their ids, as the
projections of a MoE layer do. Each node has 8 experts of 6 MiB in a new file that is mapped (`ggml_backend_cpu_buffer_from_ptr`, as llama.cpp maps a model), and two tokens use the
experts 1, 4 and 6. As in a GGUF file, an expert starts where the tensors before it end and not on a page of its own. The program starts itself again with `madvise_log.c` (built with
`cc` into the scratch directory) in `LD_PRELOAD`, which writes a line for each hint, and with `GGML_CPU_MOE_WILLNEED=1` (`on`) or without that variable (`off`).

`on` asks that every used expert of both nodes is hinted whole by hints that the kernel took, before its pages are read (nothing of a new file is in RAM until a thread touches it), that
all the hints of a node come before the first read of its experts (between them the program has no more than a few page faults, its own), that no expert the tokens do not use is hinted,
that no byte is hinted twice and that no hint is longer than 4 MiB; less than a page more, at either end of a hint, is no matter. `off` asks that there is no hint at all.

Exit code: 0 as asked, 1 not (a `FAIL:` line for each reason), 2 nothing was measured (no compiler, no library, a graph that did not compute)."""

from __future__ import annotations

import ctypes
import mmap
import os
import re
import subprocess
import sys
from typing import NamedTuple

VARIABLE = "GGML_CPU_MOE_WILLNEED"
STARTED = "OVERGEAR_EXPERT_HINTS"
F32, I32 = 0, 26  # enum ggml_type
WIDTH, ROWS, EXPERTS = 1024, 1536, 8
EXPERT_BYTES = WIDTH * ROWS * 4
IDS = ((1, 4), (4, 6))  # the experts of each token
STEP_BYTES = 4 << 20
PAGE = 4096
OFFSET = 2080  # where the first expert starts in the file: a multiple of the 32 bytes a GGUF file aligns its tensors to, and not of a page
READ_FAULTS = EXPERT_BYTES // (64 << 10) // 2  # half of what reading an expert takes at the least: for one page fault the kernel maps 64 KiB at the most
_HINT = re.compile(r"^\[hint\] ([0-9a-f]+) ([0-9]+) ([0-9]+) (-?[0-9]+) ([0-9]+)$", re.MULTILINE)


class NotMeasured(Exception):
    """The program could not do its work: exit code 2."""


class Hint(NamedTuple):
    first: int     # address
    last: int      # the address after its last byte
    error: int     # what the kernel answered: 0, or the errno
    resident: int  # the pages of the range that were in RAM when the hint was given
    faults: int    # the page faults that the program had until then, in all its threads


# ------------------------------------------------------------------ the verdict

def hints_of(text: str) -> list[Hint]:
    """The hints in the log, in the order they were given. `NotMeasured` when the kernel did not say which pages were in RAM."""
    found = [Hint(int(address, 16), int(address, 16) + int(size), *map(int, rest)) for address, size, *rest in _HINT.findall(text)]
    if any(hint.resident < 0 for hint in found):
        raise NotMeasured("the kernel did not say which pages of a hint were in RAM (mincore)")
    return found


def covered(hints: list[Hint], begin: int, end: int) -> int:
    """How many bytes of [begin, end) at least one hint covers."""
    total, reached = 0, begin
    for first, last in sorted((hint.first, hint.last) for hint in hints):
        first, last = max(first, reached), min(last, end)
        if last > first:
            total += last - first
            reached = last
    return total


def verdict(hints: list[Hint], tensors: list[int], mode: str) -> tuple[str, list[str]]:
    """(the line that says what was hinted, the reasons why it is not what `mode` asks). `tensors` is the address of the first expert of each node."""
    used = sorted({expert for token in IDS for expert in token})
    slices = {(node, expert): (base + expert * EXPERT_BYTES, base + (expert + 1) * EXPERT_BYTES) for node, base in enumerate(tensors) for expert in range(EXPERTS)}
    taken = [hint for hint in hints if not hint.error]
    refused = sorted({hint.error for hint in hints if hint.error})
    late = [hint for hint in taken if hint.resident * PAGE * 2 > hint.last - hint.first]
    # each node alone: the threads read the experts of the first before the hints of the second
    faults = [[hint.faults for hint in taken if base < hint.last <= base + EXPERTS * EXPERT_BYTES] for base in tensors]
    waited = max((max(counts) - min(counts) for counts in faults if counts), default=0)
    whole = [key for key, (begin, end) in slices.items() if key[1] in used and covered(taken, begin, end) == EXPERT_BYTES]
    unused = [key for key, (begin, end) in slices.items() if key[1] not in used and covered(taken, begin, end) >= 2 * PAGE]  # a page at each end belongs to a neighbour's hint
    wanted = len(tensors) * len(used)
    line = ("hints: %d (%d refused, %d late), %d of %d used experts whole, %d unused experts touched"
            % (len(hints), len(hints) - len(taken), len(late), len(whole), wanted, len(unused)))
    if mode == "off":
        return line, ["%d hints without %s" % (len(hints), VARIABLE)] if hints else []
    problems = []
    if refused:
        problems.append("the kernel refused %d hints: %s" % (len(hints) - len(taken), ", ".join(os.strerror(error) for error in refused)))
    if late:
        problems.append("%d hints came when their pages were in RAM already: the threads had read them" % len(late))
    if waited >= READ_FAULTS:
        problems.append("%d page faults came between the hints of one node: the threads read an expert before the kernel was asked for the last one" % waited)
    if len(whole) != wanted:
        problems.append("only %d of the %d used experts are hinted whole" % (len(whole), wanted))
    if unused:
        problems.append("%d experts that no token uses are hinted" % len(unused))
    given = sum(hint.last - hint.first for hint in taken)
    once = covered(taken, 0, 1 << 64)
    if given - once >= PAGE * max(1, len(taken)):
        problems.append("%d bytes are hinted more than once" % (given - once))
    longest = max((hint.last - hint.first for hint in taken), default=0)
    if longest >= STEP_BYTES + PAGE:
        problems.append("a hint of %d bytes is longer than a step of %d" % (longest, STEP_BYTES))
    return line, problems


# ------------------------------------------------------------------ the graph

class _InitParams(ctypes.Structure):
    _fields_ = [("mem_size", ctypes.c_size_t), ("mem_buffer", ctypes.c_void_p), ("no_alloc", ctypes.c_bool)]


def _libraries(directory: str) -> tuple:
    """`libggml-base.so` and `libggml-cpu.so` of the build, with the types of the functions that are called."""
    pointer, size, number, wide = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int64
    try:
        base = ctypes.CDLL(os.path.join(directory, "libggml-base.so"), mode=ctypes.RTLD_GLOBAL)
        cpu = ctypes.CDLL(os.path.join(directory, "libggml-cpu.so"), mode=ctypes.RTLD_GLOBAL)
        for library, name, result, arguments in (
                (base, "ggml_init", pointer, [_InitParams]),
                (base, "ggml_tensor_overhead", size, []),
                (base, "ggml_graph_overhead", size, []),
                (base, "ggml_new_tensor_2d", pointer, [pointer, number, wide, wide]),
                (base, "ggml_new_tensor_3d", pointer, [pointer, number, wide, wide, wide]),
                (base, "ggml_mul_mat_id", pointer, [pointer, pointer, pointer, pointer]),
                (base, "ggml_add", pointer, [pointer, pointer, pointer]),
                (base, "ggml_new_graph", pointer, [pointer]),
                (base, "ggml_build_forward_expand", None, [pointer, pointer]),
                (base, "ggml_backend_cpu_buffer_from_ptr", pointer, [pointer, size]),
                (base, "ggml_backend_tensor_alloc", number, [pointer, pointer, pointer]),
                (base, "ggml_backend_alloc_ctx_tensors", pointer, [pointer, pointer]),
                (base, "ggml_backend_tensor_set", None, [pointer, pointer, size, size]),
                (base, "ggml_backend_graph_compute", number, [pointer, pointer]),
                (cpu, "ggml_backend_cpu_init", pointer, []),
                (cpu, "ggml_backend_cpu_set_n_threads", None, [pointer, number])):
            function = getattr(library, name)
            function.restype, function.argtypes = result, arguments
    except (OSError, AttributeError) as error:
        raise NotMeasured("the libraries of %s cannot be used: %s" % (directory, error)) from None
    return base, cpu


def _need(value, what: str):
    if not value:
        raise NotMeasured("%s failed" % what)
    return value


def compute(directory: str, scratch: str) -> list[int]:
    """Computes the graph and returns the address of the first expert of each node."""
    base, cpu = _libraries(directory)
    backend = _need(cpu.ggml_backend_cpu_init(), "ggml_backend_cpu_init")
    cpu.ggml_backend_cpu_set_n_threads(backend, 2)
    path = os.path.join(scratch, "experts.bin")
    total = OFFSET + 2 * EXPERTS * EXPERT_BYTES
    with open(path, "wb") as stream:
        stream.truncate(total)  # a hole: the experts are zeros, and nothing is written to the disk
    with open(path, "rb") as stream:
        mapped = mmap.mmap(stream.fileno(), total, access=mmap.ACCESS_COPY)
    os.unlink(path)
    address = ctypes.addressof(ctypes.c_char.from_buffer(mapped))
    weights = _need(base.ggml_init(_InitParams(4 * base.ggml_tensor_overhead(), None, True)), "ggml_init")
    buffer = _need(base.ggml_backend_cpu_buffer_from_ptr(address, total), "ggml_backend_cpu_buffer_from_ptr")
    tensors, addresses = [], []
    for node in range(2):
        tensor = _need(base.ggml_new_tensor_3d(weights, F32, WIDTH, ROWS, EXPERTS), "ggml_new_tensor_3d")
        addresses.append(address + OFFSET + node * EXPERTS * EXPERT_BYTES)
        if base.ggml_backend_tensor_alloc(buffer, tensor, addresses[-1]):
            raise NotMeasured("ggml_backend_tensor_alloc failed")
        tensors.append(tensor)
    context = _need(base.ggml_init(_InitParams(16 * base.ggml_tensor_overhead() + base.ggml_graph_overhead(), None, True)), "ggml_init")
    ids = base.ggml_new_tensor_2d(context, I32, len(IDS[0]), len(IDS))
    hidden = base.ggml_new_tensor_3d(context, F32, WIDTH, 1, len(IDS))
    up, gate = (base.ggml_mul_mat_id(context, tensor, hidden, ids) for tensor in tensors)
    result = base.ggml_add(context, up, gate)
    graph = _need(base.ggml_new_graph(context), "ggml_new_graph")
    base.ggml_build_forward_expand(graph, result)
    _need(base.ggml_backend_alloc_ctx_tensors(context, backend), "ggml_backend_alloc_ctx_tensors")
    chosen = (ctypes.c_int32 * (len(IDS) * len(IDS[0])))(*(expert for token in IDS for expert in token))
    base.ggml_backend_tensor_set(ids, ctypes.addressof(chosen), 0, ctypes.sizeof(chosen))
    values = (ctypes.c_float * (WIDTH * len(IDS)))()
    base.ggml_backend_tensor_set(hidden, ctypes.addressof(values), 0, ctypes.sizeof(values))
    status = base.ggml_backend_graph_compute(backend, graph)
    if status:
        raise NotMeasured("ggml_backend_graph_compute returned %d" % status)
    return addresses


# ------------------------------------------------------------------ the program

def start_again(arguments: list[str], scratch: str, mode: str) -> None:
    """Builds the library that logs the hints and starts this program again with it. Does not return."""
    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "madvise_log.c")
    library = os.path.join(scratch, "madvise_log.so")
    try:
        built = subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", library, source], capture_output=True, text=True)
    except OSError as error:
        raise NotMeasured("cc cannot be started: %s" % error) from None
    if built.returncode:
        raise NotMeasured("madvise_log.c did not build:\n" + built.stderr.strip())
    env = {name: value for name, value in os.environ.items() if name != VARIABLE} | {"LD_PRELOAD": library, STARTED: "1"}
    if mode == "on":
        env[VARIABLE] = "1"
    os.execve(sys.executable, [sys.executable, "-I", os.path.abspath(__file__), *arguments], env)


def measure(directory: str, scratch: str, mode: str) -> int:
    log = os.path.join(scratch, "hints.log")
    kept = os.dup(2)
    handle = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND, 0o644)
    os.dup2(handle, 2)
    try:
        tensors = compute(directory, scratch)
    finally:
        os.dup2(kept, 2)
    with open(log, encoding="utf-8", errors="replace") as stream:
        line, problems = verdict(hints_of(stream.read()), tensors, mode)
    print(line)
    for problem in problems:
        print("FAIL: " + problem)
    if not problems:
        print("ok: the hints are as asked with the variable " + mode)
    return 1 if problems else 0


def main(arguments: list[str]) -> int:
    if len(arguments) != 3 or arguments[2] not in ("on", "off"):
        print("usage: expert_hints.py <directory of the build's libraries> <scratch directory> on|off", file=sys.stderr)
        return 2
    directory, scratch, mode = arguments
    try:
        if STARTED not in os.environ:
            start_again(arguments, scratch, mode)
        return measure(directory, scratch, mode)
    except NotMeasured as error:
        print("expert_hints: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
