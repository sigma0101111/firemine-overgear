"""The check `shader-bench` of a code job that asks for faster matrix products of a Vulkan build of llama.cpp: the products alone, at the model's shapes, the build of the base against that of the change, how long they take and how exact they are.

A change of a shader compiles and gives the right numbers long before anybody knows whether it is faster, and the series that says so takes an hour of the card. On 2026-12-30 the brain
wrote its first change for the family `vk-matvec` (eight rows a workgroup instead of four, on a guess): it passed every check, and the first arm of the series ran at half the speed of the
base. `test-backend-ops perf` times one operation of any shape that a file names (`--test-file`) with the binary of each build as it is, so the same answer takes under two minutes, before
the series, and the driver of the next attempt reads the table in its task.

- **The shapes** are the profile's: `type:m:n:k:count` for each, the last the number of nodes of that shape in a decode step (`families.mul_mat_shapes`).
- **Each product is timed twice, and the longer time counts.** The bench runs the same product again and again on the same matrix. One of less than 96 MB is then read from the cache of the RX
  7900 XTX and not from its memory, which no decode step does, so it is also timed with the rows taken as many times as it needs for `LEAST_BYTES` (the tokens and the columns, which decide how
  a row is computed, stay), and that time is divided by their number. But in a large matrix the start of the dispatch costs nothing, and a product of 256 rows is little else: its own size shows
  that. In the engine a product pays for both, so neither time can be too long.
- **The order is base, change, change, base**, a process each. A side's time is the mean of its two; the step's is the sum over the shapes, each with its count.
- **How exact each product is**, on both builds (`native/products.cpp`: the error against the same product in double precision). The backend has a kernel that computes with floats (an error of
  1e-7) and one that rounds the activations to 8 bits first (1e-2), and a change can move a product from the first to the second without a word: `test-backend-ops` compares with the CPU, which
  rounds too. On 2026-12-30 a change with 12 % less time passed every check and an hour of series, and the numerics then refused it: one product of 256 rows, 0.3 % of the step, was rounded now.
- **The verdict** is about the sum: the change must take `MIN_GAIN_PERCENT` % less time than the base, and more than the two runs of a side differ; and a product that it computes less exactly than
  the base (`LESS_EXACT` times the error, and over `FLOAT_ERROR`) must save `ROUNDING_PAYS_PERCENT` % of the step's products by itself, or the base's kernel must stay for it. The exit code is 0
  then, 1 when not (the base against itself is not faster, which is what the runner asks of the check first), and 2 when a build cannot be measured.

It is a statement about the products alone and no speed of the engine: a change that passes gets the A-B-B-A as before, and only that says faster. A rounding that pays may stay, and whether the
answers stay good enough with it is the numerics' to say.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys

from firemine import gguf
from overgear import fsio, trees

CHECK_NAME = "shader-bench"
TOOL = "test-backend-ops"
SHAPES_FILE = "shapes.txt"
RECORD_JSON = "SHADERBENCH.json"
# Twice the cache of the RX 7900 XTX (96 MB) and more: what a pass leaves in it is gone when the next one comes there. A larger matrix only takes longer to fill, on the CPU.
LEAST_BYTES = 200_000_000
MIN_GAIN_PERCENT = 3.0
# A product is computed less exactly than the base computes it when its error is more than this many times the base's and more than any that the order of a sum of floats explains.
LESS_EXACT = 2.0
FLOAT_ERROR = 1e-6
# What such a product must save by itself, of the time of all the products of a step.
ROUNDING_PAYS_PERCENT = 1.0
RUN_TIMEOUT_S = 300
HEADER = os.path.join("ggml", "include", "ggml.h")
COMPILE_AND_RUN, PRODUCTS = (os.path.join(trees.REPO_ROOT, "overgear", "native", name) for name in ("llama_program.sh", "products.cpp"))
BASE, NEW = "base", "change"
ORDER = (BASE, NEW, NEW, BASE)
# The words of a run that found nothing faster, which the check must also print on the base itself (`base_stdout_matches`).
NOT_FASTER = "the products are not faster"
_BLOCKS = {name.lower(): (type_id, elements, size) for type_id, (name, elements, size) in gguf.GGML_TYPES.items() if size}
# The line of a product in the program's own words; its csv leaves the times out.
_TIME = re.compile(r"^\s*MUL_MAT\(.*\):\s+\d+ runs -\s+([\d.]+) us/run", re.MULTILINE)
_ERROR = re.compile(r"^(\S+) error (\S+)$", re.MULTILINE)
_OP = re.compile(r"^\s*(GGML_OP_\w+)", re.MULTILINE)
# A product as the backend's logger names it: the type of the weights, the rows, the tokens, the columns.
SHAPE = re.compile(r"\bMUL_MAT(?:_VEC)? (\w+) m=(\d+) n=(\d+) k=(\d+)")
F32 = 0


class ShaderBenchError(ValueError):
    """The products cannot be timed: a shape that is none, a header without the operation, a build that does not run them."""


def is_weights(type_name: str) -> bool:
    """Whether `type_name` is a type of blocks, which only weights have: a product of two results of the graph is of plain numbers (f16, f32)."""
    return _BLOCKS.get(type_name.lower(), (0, 1, 0))[1] > 1


def read_shapes(text: str) -> list[dict]:
    """The shapes of `text` (`q4_K:19968:6:6656:104,...`), each `{"type", "m", "n", "k", "count"}`."""
    found = []
    for word in text.split(","):
        parts = word.split(":")
        numbers = parts[1:]
        if len(parts) != 5 or parts[0].lower() not in _BLOCKS or not all(each.isdigit() and int(each) for each in numbers):
            raise ShaderBenchError("%r is no shape: type:m:n:k:count, with a type that gguf knows" % word)
        shape = dict(zip(("m", "n", "k", "count"), map(int, numbers)), type=parts[0])
        if shape["k"] % _BLOCKS[parts[0].lower()][1]:
            raise ShaderBenchError("%r: a row of %d weights is no whole number of blocks of %s" % (word, shape["k"], parts[0]))
        found.append(shape)
    return found


def weight_bytes(shape: dict, rows: int | None = None) -> int:
    """The bytes of the matrix of a shape, with `rows` rows in the place of its own."""
    _, elements, size = _BLOCKS[shape["type"].lower()]
    return (rows or shape["m"]) * (shape["k"] // elements) * size


def times_larger(shape: dict) -> int:
    """By how much the rows are multiplied so that the matrix does not fit in the card's cache."""
    return -(-LEAST_BYTES // weight_bytes(shape))


def op_number(header: str) -> int:
    """The number of GGML_OP_MUL_MAT in the `ggml.h` of the build that reads the file: an enumerator moves with every operation that upstream adds before it."""
    start = header.find("enum ggml_op {")
    names = _OP.findall(header[start:header.find("}", start)]) if start >= 0 else []
    if "GGML_OP_MUL_MAT" not in names:
        raise ShaderBenchError("the header names no GGML_OP_MUL_MAT")
    return names.index("GGML_OP_MUL_MAT")


def file_line(shape: dict, op: int, larger: int = 1) -> str:
    """A line of the bench's file for a shape whose rows are taken `larger` times: the operation, its result (f32), no parameter, and the two sources with their strides in bytes."""
    type_id, elements, size = _BLOCKS[shape["type"].lower()]
    m, n, k = shape["m"] * larger, shape["n"], shape["k"]
    row = k // elements * size
    numbers = [op, F32, m, n, 1, 1, 0, 2,
               type_id, k, m, 1, 1, size, row, row * m, row * m,
               F32, k, n, 1, 1, 4, 4 * k, 4 * k * n, 4 * k * n]
    return " ".join(map(str, numbers)) + " -"


def file_text(shapes: list[dict], op: int) -> str:
    """The file of the bench: two lines for each shape, its own size and the larger one."""
    return "".join(file_line(shape, op, larger) + "\n" for shape in shapes for larger in (1, times_larger(shape)))


def of_products(shapes: list[dict], times: list[float]) -> list[float]:
    """The time of each product from those of the file's lines: the longer of its own size's and its share of the larger one's."""
    return [max(times[2 * index], times[2 * index + 1] / times_larger(shape)) for index, shape in enumerate(shapes)]


def read_times(text: str, count: int) -> list[float]:
    """The microseconds of each of the `count` lines of the file that a run printed, in the order of the file. ShaderBenchError when one was not timed: of a shape that the build does not support the program says so and no time."""
    times = [float(each) for each in _TIME.findall(text)]
    if len(times) != count or not all(times):
        raise ShaderBenchError("%d of %d products were timed: %s" % (sum(map(bool, times)), count, text.strip()[-400:] or "no output"))
    return times


def output(argv: list[str], name: str, runner) -> str:
    """What the program of `argv` printed. ShaderBenchError with its last words when it did not end well; `name` is what the error calls it."""
    try:
        done = runner(argv, capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ShaderBenchError("%s: %s" % (name, error)) from None
    if done.returncode:
        raise ShaderBenchError("%s ended with %d: %s" % (name, done.returncode, (done.stderr or done.stdout).strip()[-400:]))
    return done.stdout


def run(binary: str, shapes_file: str, count: int, runner=subprocess.run) -> list[float]:
    """The times of one process of `test-backend-ops perf` at `binary` on the shapes of the file."""
    return read_times(output([binary, "perf", "-b", "Vulkan0", "--test-file", shapes_file], binary, runner), count)


def errors(tree: str, bin_dir: str, out: str, shapes: list[dict], runner=subprocess.run) -> list[float]:
    """The error of each product on the build at `bin_dir`, whose source is `tree`: `native/products.cpp`, compiled into `out` with the build's own headers and libraries. A result that is no number is infinitely wrong."""
    os.makedirs(out, exist_ok=True)
    words = ["%s:%d:%d:%d" % (shape["type"], shape["m"], shape["n"], shape["k"]) for shape in shapes]
    said = output(["bash", COMPILE_AND_RUN, PRODUCTS, tree, bin_dir, out, *words], "%s for %s" % (os.path.basename(PRODUCTS), bin_dir), runner)
    found = _ERROR.findall(said)
    if len(found) != len(words):
        raise ShaderBenchError("the error of %d of %d products was measured: %s" % (len(found), len(words), said.strip()[-400:] or "no output"))
    for word, (name, _) in zip(words, found):
        if name != word:
            raise ShaderBenchError("%s printed %s in the place of %s" % (os.path.basename(PRODUCTS), name, word))
    return [error if math.isfinite(error) else math.inf for error in (float(error) for _, error in found)]


def judge(shapes: list[dict], runs: list[tuple[str, list[float]]], apart_from_exact: dict[str, list[float]]) -> dict:
    """What the four runs (`(side, the microseconds of each product)`) and the errors of the products on each side say: a row for each shape with the time of the profile's product on each side, its rate, its
    error, the part of the step's products that the change saves with it and whether the change computes it less exactly; the sums of a decode step, by how much the two runs of a side differ, whether the change
    is faster, and whether it passes."""
    sides = {side: [times for each, times in runs if each == side] for side in (BASE, NEW)}
    rows = []
    for index, shape in enumerate(shapes):
        us = {side: sum(times[index] for times in found) / len(found) for side, found in sides.items()}
        rows.append(dict(shape, us=us, gbps={side: weight_bytes(shape) / each / 1000 for side, each in us.items()}, less_percent=100 * (1 - us[NEW] / us[BASE])))
    totals = {side: [sum(us * shape["count"] for us, shape in zip(times, shapes)) / 1000 for times in found] for side, found in sides.items()}
    ms = {side: sum(each) / len(each) for side, each in totals.items()}
    apart = max(100 * (max(each) - min(each)) / min(each) for each in totals.values())
    less = 100 * (1 - ms[NEW] / ms[BASE])
    for index, row in enumerate(rows):
        row["error"] = {side: apart_from_exact[side][index] for side in (BASE, NEW)}
        row["saves_percent"] = 100 * (row["us"][BASE] - row["us"][NEW]) * row["count"] / 1000 / ms[BASE]
        row["rounds"] = row["error"][NEW] > max(FLOAT_ERROR, LESS_EXACT * row["error"][BASE])
    faster = less >= max(MIN_GAIN_PERCENT, apart)
    return {"rows": rows, "ms": ms, "less_percent": less, "apart_percent": apart, "faster": faster, "passes": faster and not any(map(_rounds_for_nothing, rows))}


def _rounds_for_nothing(row: dict) -> bool:
    """Whether the change computes the product less exactly than the base and saves too little with it."""
    return row["rounds"] and row["saves_percent"] < ROUNDING_PAYS_PERCENT


def _name(row: dict) -> str:
    return "%s m=%d n=%d k=%d" % (row["type"], row["m"], row["n"], row["k"])


def table(found: dict) -> str:
    """The verdict as the driver of the next attempt reads it: a line for each shape, the sum, and a sentence for each product that is less exact than the base's."""
    lines = ["| product | in a step | base us | change us | base GB/s | change GB/s | less time | base error | change error |", "|---|---|---|---|---|---|---|---|---|"]
    for row in found["rows"]:
        lines.append("| %s | %d | %.1f | %.1f | %.0f | %.0f | %+.1f %% | %.0e | %.0e |" % (
            _name(row), row["count"], row["us"][BASE], row["us"][NEW], row["gbps"][BASE], row["gbps"][NEW], row["less_percent"], row["error"][BASE], row["error"][NEW]))
    lines.append("")
    lines.append("All of them in a decode step: base %.2f ms, change %.2f ms, %+.1f %% less time (the two runs of a side differ by %.1f %% at the most)." % (
        found["ms"][BASE], found["ms"][NEW], found["less_percent"], found["apart_percent"]))
    for row in found["rows"]:
        if row["rounds"]:
            lines.append("The change rounds: %s is %.0e from the exact product and the base's %.0e, for %.1f %% of the step's products: %s." % (
                _name(row), row["error"][NEW], row["error"][BASE], row["saves_percent"],
                "keep the kernel of the base for it (it must save %.0f %%)" % ROUNDING_PAYS_PERCENT if _rounds_for_nothing(row) else "it may stay, and the numerics say whether the answers are good enough with it"))
    if not found["faster"]:
        lines.append("%s: the change must take %.0f %% less time than the base, and more than two runs of one build differ. A negative number is a slower product." % (NOT_FASTER, MIN_GAIN_PERCENT))
    elif found["passes"]:
        lines.append("The change takes less time: it goes on to the series.")
    return "\n".join(lines)


def main(argv: list[str] | None = None, runner=subprocess.run) -> int:
    """`python3 -m overgear.shaderbench --base <bin> --change <bin> --base-tree <source> --change-tree <source> --shapes S --out DIR`, run by the batch runner inside its hold of the card."""
    parser = argparse.ArgumentParser(prog="python3 -m overgear.shaderbench", description=__doc__.split("\n")[0])
    for name, text in ((BASE, "the directory of the base's binaries"), (NEW, "the directory of the change's binaries"), ("base-tree", "the base's source"), ("change-tree", "the change's source"),
                       ("shapes", "type:m:n:k:count, separated by commas"), ("out", "where the file of the shapes and the record go")):
        parser.add_argument("--" + name, required=True, help=text)
    args = vars(parser.parse_args(argv))
    try:
        shapes = read_shapes(args["shapes"])
        with open(os.path.join(args["base_tree"], HEADER), encoding="utf-8") as stream:
            op = op_number(stream.read())
        path = os.path.join(args["out"], SHAPES_FILE)
        fsio.write_text(path, file_text(shapes, op))
        lines = [(side, run(os.path.join(args[side], TOOL), path, 2 * len(shapes), runner)) for side in ORDER]
        apart = {side: errors(args[side + "_tree"], args[side], os.path.join(args["out"], side), shapes, runner) for side in (BASE, NEW)}
    except (ShaderBenchError, OSError) as error:
        print("shader bench: %s" % error)
        return 2
    found = judge(shapes, [(side, of_products(shapes, times)) for side, times in lines], apart)
    fsio.write_json(os.path.join(args["out"], RECORD_JSON), dict(found, runs=[{"side": side, "us": times} for side, times in lines]))
    print(table(found))
    return 0 if found["passes"] else 1


if __name__ == "__main__":
    sys.exit(main())
