"""`kernel`: the bench of one kernel alone, the old one against the new one.

An idea for a kernel takes minutes to time and to check when the kernel is alone, and an engine's build and its load take tens of them. On 2026-12-19 and 20 the idea of each kernel
of a campaign for a model with experts in RAM was a small HIP program with the model's shapes, written by hand (`<lab>/work/gpukern/`): the experts of a prompt's chunk from 10.57 to 2.58 ms a layer, the
attention from 14.4 to 2.1 ms, the threads of a block (512 for one matrix, 256 for the other), the thresholds by number of tokens, and several ideas that gave nothing. This module is
that, as a command:

- the program is written from `overgear/native/kernbench.hpp` (buffers from a seed, warm-up, samples with the queue drained and the old and the new alternating, medians and spread,
  the largest absolute and relative distance of both outputs from a reference in double precision that the program computes) and prints one JSON line for each shape and nothing
  else on stdout. `overgear/native/kernbench-example.hip` is the shape of a program;
- `kernel <slug> <program> [--shapes tokens=1,2,4] [--link <object>...] [--cflag=<word>...] [--name WORD]` checks what can be checked before the card is asked for and submits the
  job `kernel-run`, which builds the program with the `hipcc` of the configuration for the card's gfx name (the first that `rocm_agent_enumerator` names: what `HIP_VISIBLE_DEVICES=0`
  sees), runs it **inside the GPU hold** (`series.gpu_hold`) with a time limit, and writes `KERNEL.json` and `KERNEL.md` to `<campaign>/kernels/<name>/`. A program made of an engine's
  own kernels is linked with `--link` (its objects or its archive) and given the engine's include paths and defines with `--cflag`. A shader (`.comp`) is not timed here: llama.cpp's
  are timed by `test-backend-ops perf`, which the repository builds (`scripts/build-llama.sh --tests`), and `overgear.shaderbench` runs it as a check of the jobs that ask for faster matrix products;
- a code job of a family that has a recipe here (`ENGINE_BENCH`) gets a check, `kernel-bench` (`check_of`), which builds and runs `overgear-kernbench/bench.hip` of the job's tree when the
  driver wrote one, inside the hold of the batch runner (`python3 -m overgear.kernel check`), and keeps `KERNEL.json` and `KERNEL.md` in the check's `{out}`. The check fails when the new
  kernel gives other results and when the bench is wrong, and, for a job that asks for a faster kernel (`FASTER`), when none of its shapes is faster.

The words are the ratio and `same results`, `other results` or `a wrong bench`. `faster` and `slower` are a series' words and `better` and `worse` an exploration's: a kernel alone has none
of them, and every file says that **a kernel alone is no speed of the engine** (`NOTE`). The ratio is the old kernel's median over the new one's; the new kernel **takes 3 % less time** at a
shape when its median is 97 % of the old one's or less. The **threshold** is the smallest shape from which the new kernel takes 3 % less time, with the same results, at every larger shape that
was measured; there is none when the largest shape does not. A shape is **a wrong bench** when the old kernel's distance from the reference is not finite, or is 10 % of the largest
|reference| or more (any distance from a reference that is all zeros): the bench's copy of the old kernel, or its reference, is not the engine's computation, and the shape judges nothing.
Otherwise the results are **the same** when the new kernel's largest absolute distance from the reference is at most twice the old kernel's (the arithmetic of another order moves the last
bits as much as the old kernel's own rounding does) or at most the program's tolerance of the largest |reference|, whichever is more, the tolerance counting for 1 % at most; a distance
that is not finite is other results.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable

from firemine import config as firemine_config
from overgear import arms, cli, fsio, gate, handoff, jobs, machine, paths, phases, series
from overgear.campaign import Campaign
from overgear.common import is_int as _is_int, now as _now, say as _say
from overgear.fsio import sha256_of as _sha256_of

KERNELS_DIR = "kernels"
KERNEL_JSON = "KERNEL.json"
KERNEL_MD = "KERNEL.md"
# Where the program and its header are, and what the program is built as, in the directory of a bench.
NATIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
HEADER = "kernbench.hpp"
BINARY = "bench"
BUILD_LOG = "build.log"
RUN_LOG = "run.log"
# A build and a run that do not end in this many seconds are stopped (the whole process group) and are an error: the run is inside the hold of the GPU.
BUILD_TIMEOUT_S = 1800
RUN_TIMEOUT_S = 600
# The ROCm directory when the configuration names none, under the root.
DEFAULT_ROCM = os.path.join("opt", "rocm")
# What hipcc is given: the program's own extensions (a `.comp` shader is not timed here).
PROGRAM_EXTENSIONS = (".hip", ".cpp")
# What a code job's driver writes in its tree, and the name of the check that builds and runs it.
BENCH_FILE = "overgear-kernbench/bench.hip"
CHECK_NAME = "kernel-bench"
# The word of the check's command that makes it judge the time too: a cure that asks for a faster kernel has it (`"faster": true` in a table of findings).
FASTER = "--faster"
CHECK_TIMEOUT_S = 1800
# The recipe of an engine family's kernel bench: the objects to link and the words for the compiler, with `{tree}` and `{build}` of the variant that the check runs on. Only the family of the
# hand-made benches of 2026-12-19 (`<lab>/work/gpukern/idx/go.sh`: the engine's own kernels linked from its library) has one; a family with none gets no bench check and no bench section in
# the task of its code jobs.
ENGINE_BENCH = {
    "strata-nemochonk": {
        "link": ["{build}/libnemochonk_core.a"],
        "cflags": ["-DSTRATA_USE_HIP=1", "-include", "{tree}/engine/include/strata/hip_compat/cuda_runtime.h", "-I{tree}/engine/include/strata/hip_compat", "-I{tree}/engine/src/nemochonk",
                   "-I{tree}/engine/include", "-I{tree}/engine", "-I{tree}/engine/src/quant", "-lhipblas", "-lpthread", "-latomic"],
    },
}
SAME, OTHER, WRONG = "same results", "other results", "a wrong bench"
# The new kernel takes this many percent less time than the old one at a shape that counts.
MIN_GAIN_PERCENT = 3
# The new kernel's distance from the reference may be this many times the old kernel's.
ERROR_FACTOR = 2
# An old kernel this share of the largest |reference| away from the reference is not what the reference computes: the bench is wrong (no rounding of a float sum comes near it).
OLD_FAR = 0.1
# The tolerance that a bench says counts for this share of the largest |reference| at most, so that no bench lets a far-off new kernel be called the same (a bfloat16 output is within it).
TOLERANCE_CAP = 0.01
NOTE = ("A kernel alone is no speed of the engine: these are the times of one launch of one kernel at the shapes above, with nothing else on the card. What an engine's step "
        "gives for it is measured by an exploration and then by a series.")
_SHAPES = re.compile(r"([a-z][a-z0-9_]*)=([0-9]+(?:,[0-9]+)*)")
_SIDE_KEYS = ("median_us", "min_us", "max_us", "spread", "runs", "inner")
_ROW_KEYS = ("shape", "old", "new", "old_error", "new_error", "between", "ref_max", "tolerance")


class KernelError(ValueError):
    pass


# ------------------------------------------------------------------ the shapes and the rows

def parse_shapes(text: str) -> tuple[str, list[int]]:
    """(the axis, the shapes in ascending order, each once) of `tokens=1,2,4`: whole numbers of 1 or more after a lower-case name. KernelError, quoting what was written, for any other form."""
    found = _SHAPES.fullmatch(text) if isinstance(text, str) else None
    values = sorted({int(word) for word in found.group(2).split(",")}) if found else []
    if not found or values[0] < 1:
        raise KernelError("the shapes are written <axis>=<whole numbers of 1 or more>, as in --shapes tokens=1,2,4, not %r" % (text,))
    return found.group(1), values


def shapes_text(text: str) -> str:
    """`parse_shapes` written again as the program is given it: the axis, then the shapes in ascending order, each once."""
    axis, values = parse_shapes(text)
    return "%s=%s" % (axis, ",".join(str(value) for value in values))


def _shorten(text: str, limit: int = 160) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + "..."


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _side(number: int, key: str, side) -> dict:
    """The figures of the old or the new kernel of line `number`, checked: the median above 0, the other times numbers of 0 or more, and `tflops` and `gbps` a number or none."""
    if not isinstance(side, dict):
        raise KernelError("line %d has `%s` that is not an object" % (number, key))
    for name in _SIDE_KEYS:
        if name not in side:
            raise KernelError("line %d has `%s` with no `%s`" % (number, key, name))
    if not _is_number(side["median_us"]) or side["median_us"] <= 0:
        raise KernelError("line %d has `%s`.`median_us` = %r, not a number above 0" % (number, key, side["median_us"]))
    for name in ("min_us", "max_us", "spread"):
        if not _is_number(side[name]) or side[name] < 0:
            raise KernelError("line %d has `%s`.`%s` = %r, not a number of 0 or more" % (number, key, name, side[name]))
    for name in ("runs", "inner"):
        if not _is_int(side[name]) or side[name] < 1:
            raise KernelError("line %d has `%s`.`%s` = %r, not a whole number of 1 or more" % (number, key, name, side[name]))
    return {**{name: side[name] for name in _SIDE_KEYS}, **{name: side.get(name) if _is_number(side.get(name)) else None for name in ("tflops", "gbps")}}


def _error(number: int, key: str, error) -> dict | None:
    """The distance from the reference of line `number`: `{"max_abs", "max_rel"}`, or None when the program printed `null` for it or for one of its figures (the output was not finite)."""
    if error is None:
        return None
    if not isinstance(error, dict) or "max_abs" not in error or "max_rel" not in error:
        raise KernelError("line %d has `%s` that is neither null nor an object with `max_abs` and `max_rel`" % (number, key))
    if error["max_abs"] is None or error["max_rel"] is None:
        return None
    for name in ("max_abs", "max_rel"):
        if not _is_number(error[name]) or error[name] < 0:
            raise KernelError("line %d has `%s`.`%s` = %r, not a number of 0 or more or null" % (number, key, name, error[name]))
    return {"max_abs": error["max_abs"], "max_rel": error["max_rel"]}


def _row(number: int, data: dict) -> dict:
    for key in _ROW_KEYS:
        if key not in data:
            raise KernelError("line %d has no `%s`" % (number, key))
    shape = data["shape"]
    if not isinstance(shape, dict) or len(shape) != 1 or not all(isinstance(name, str) and _is_int(value) and value >= 1 for name, value in shape.items()):
        raise KernelError("line %d has a `shape` that is not one axis and a whole number of 1 or more: %r" % (number, shape))
    ((axis, value),) = shape.items()
    between = data["between"]
    if not isinstance(between, dict) or not isinstance(between.get("identical"), bool):
        raise KernelError("line %d has `between` that is not an object with `identical`, true or false" % number)
    for key in ("ref_max", "tolerance"):
        if not _is_number(data[key]) or data[key] < 0:
            raise KernelError("line %d has `%s` = %r, not a number of 0 or more" % (number, key, data[key]))
    return {"axis": axis, "value": value, "shape": {axis: value}, "old": _side(number, "old", data["old"]), "new": _side(number, "new", data["new"]),
            "old_error": _error(number, "old_error", data["old_error"]), "new_error": _error(number, "new_error", data["new_error"]), "identical": between["identical"],
            "ref_max": data["ref_max"], "tolerance": data["tolerance"]}


def parse_rows(text: str) -> list[dict]:
    """The rows of what the program printed, in ascending order of the shape: one JSON object on each line, blank lines left out. A line that is not a row, a row that lacks a figure, two
    rows of one shape and two axes are KernelError with the line's number (the program prints nothing else on stdout, so a stray line is a program that is not the bench's)."""
    rows: list[dict] = []
    first_line: dict[int, int] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except ValueError:
            raise KernelError("line %d of what the program printed is not JSON: %s" % (number, _shorten(line))) from None
        if not isinstance(data, dict):
            raise KernelError("line %d of what the program printed is not a JSON object: %s" % (number, _shorten(line)))
        found = _row(number, data)
        if rows and found["axis"] != rows[0]["axis"]:
            raise KernelError("line %d has the axis '%s' where the rows before have '%s'" % (number, found["axis"], rows[0]["axis"]))
        if found["value"] in first_line:
            raise KernelError("%s=%d twice (lines %d and %d)" % (found["axis"], found["value"], first_line[found["value"]], number))
        first_line[found["value"]] = number
        rows.append(found)
    if not rows:
        raise KernelError("the program printed no row")
    return sorted(rows, key=lambda each: each["value"])


# ------------------------------------------------------------------ the words

def _results(row: dict) -> str:
    """`same results`, `other results` or `a wrong bench` for a row. The old kernel is the engine's computation that the reference is written for: when its distance from the reference is
    not finite, or is above 0 and `OLD_FAR` or more of the largest |reference| (any distance at all from a reference that is all zeros), the old kernel of the bench (a copy that the bench
    holds) or its reference is not that computation, and the row judges nothing (2026-12-21: a bench whose old kernel was 59 % of the largest value away let a new kernel be called the
    same because it was nearer than twice that). An old kernel exactly on the reference is never far. Else the new kernel's largest distance from the reference against `_allowed`."""
    old = row["old_error"]
    if old is None or (old["max_abs"] > 0 and old["max_abs"] >= OLD_FAR * row["ref_max"]):
        return WRONG
    if row["new_error"] is None:
        return OTHER
    return SAME if row["new_error"]["max_abs"] <= _allowed(row) else OTHER


def _allowed(row: dict) -> float:
    """The largest distance from the reference that the new kernel may have at a row that is no wrong bench and still give the same results: twice the old kernel's, or the bench's
    tolerance (`TOLERANCE_CAP` at most) of the largest |reference|, whichever is more."""
    return max(ERROR_FACTOR * row["old_error"]["max_abs"], min(row["tolerance"], TOLERANCE_CAP) * row["ref_max"])


def _far(row: dict) -> str:
    """How far the old kernel of a wrong bench's row is from the reference, in words (no share of a largest |reference| of 0)."""
    old = row["old_error"]
    if old is None:
        return "its old kernel's distance from the reference is not finite (the output of the old kernel, or the reference, is not a number)"
    if row["ref_max"] == 0:
        return "its old kernel is %.3g from a reference that is all zeros" % old["max_abs"]
    return "its old kernel is %.3g from the reference, %.0f %% of the largest |reference| (%.3g)" % (old["max_abs"], 100 * old["max_abs"] / row["ref_max"], row["ref_max"])


def _list(axis: str, values: list[int]) -> str:
    return "%s=%s" % (axis, ", ".join(str(value) for value in values))


def judge(rows: list[dict]) -> dict:
    """The rows of `parse_rows` with their words, the threshold and the sentence: `{"rows", "threshold", "says"}`. Each row gets `ratio` (the old median over the new one), `gain` (1 minus the
    new median over the old one), `results` (`same results`, `other results` or `a wrong bench`: `_results`) and `counts` (the new kernel takes `MIN_GAIN_PERCENT` % less time **and** gives
    the same results).
    `threshold` is None, or `{"axis", "value", "sentence"}` for the smallest shape from which every shape measured counts."""
    axis = rows[0]["axis"]
    rows = [dict(each) for each in rows]
    for each in rows:
        old, new = each["old"]["median_us"], each["new"]["median_us"]
        each.update(ratio=old / new, gain=1 - new / old, results=_results(each))
        each["counts"] = each["results"] == SAME and new * 100 <= old * (100 - MIN_GAIN_PERCENT)
    start = None
    for each in reversed(rows):
        if not each["counts"]:
            break
        start = each
    less = "takes at least %d %% less time than the old one" % MIN_GAIN_PERCENT
    if start is not None:
        covered = [each for each in rows if each["value"] >= start["value"]]
        threshold = {"axis": axis, "value": start["value"], "sentence": "From %s=%d up the new kernel %s at every shape measured (the old time over the new one: %s), with the same results." % (
            axis, start["value"], less, ", ".join("%.2f at %d" % (each["ratio"], each["value"]) for each in covered))}
        says = [threshold["sentence"]]
    else:
        threshold = None
        counting = [each["value"] for each in rows if each["counts"]]
        stated = ("it does so at %s and does not at %s" % (_list(axis, counting), _list(axis, [each["value"] for each in rows if not each["counts"]])) if counting
                  else "it does so at none of the %d shapes measured" % len(rows))
        says = ["There is no shape from which the new kernel %s at every larger shape measured: %s." % (less, stated)]
    other = [each for each in rows if each["results"] == OTHER]
    if other:
        worst = max(other, key=lambda each: math.inf if each["new_error"] is None else each["new_error"]["max_abs"])
        capped = (" (the tolerance of a bench counts for %d %% of the largest |reference| at most, and this one says %g)" % (round(100 * TOLERANCE_CAP), worst["tolerance"])
                  if worst["tolerance"] > TOLERANCE_CAP else "")
        figure = ("its output is not a number (NaN or infinite) at %s=%d" % (axis, worst["value"]) if worst["new_error"] is None else
                  "its largest difference from the reference is %.3g at %s=%d, where the old kernel's is %.3g and the most it may have is %.3g%s" % (
                      worst["new_error"]["max_abs"], axis, worst["value"], worst["old_error"]["max_abs"], _allowed(worst), capped))
        says.append("At %s the new kernel gives other results: %s, so its time there says nothing." % (_list(axis, [each["value"] for each in other]), figure))
    wrong = [each for each in rows if each["results"] == WRONG]
    if wrong:
        says.append("At %s the bench is wrong: %s, so the old kernel of the bench or its reference is not the engine's computation and nothing is judged there: fix the bench (the copy of "
                    "the old kernel, or the reference)." % (_list(axis, [each["value"] for each in wrong]), _far(wrong[0])))
    return {"rows": rows, "threshold": threshold, "says": " ".join(says)}


def _rate(row: dict) -> str:
    for key, unit in (("tflops", "TFLOP/s"), ("gbps", "GB/s")):
        if row["old"][key] is not None and row["new"][key] is not None:
            return "%.3g to %.3g %s" % (row["old"][key], row["new"][key], unit)
    return "-"


def _distance(error: dict | None) -> str:
    return "not finite" if error is None else "%.2g (%.2g)" % (error["max_abs"], error["max_rel"])


def markdown(record: dict) -> str:
    """`KERNEL.md`: the table of the rows, the threshold and the note, in words that are the ratio and `same results`, `other results` or `a wrong bench`."""
    axis = record["axis"]
    head = "# Kernel bench %s%s" % (record["name"], " of %s" % record["slug"] if record.get("slug") else "")
    lines = [head, "",
             "Run %s. The program is `%s` (sha256 %s...), built for %s in %.0f s." % (record["at"], record["program"]["path"], record["program"]["sha256"][:12], record["build"]["arch"],
                                                                                   record["build"]["seconds"]), "", record["says"], "",
             "| %s | old, us (median, spread) | new, us (median, spread) | old over new | rate, old to new | distance from the reference, old | distance from the reference, new | results |" % axis,
             "|---|---|---|---|---|---|---|---|"]
    for each in record["rows"]:
        lines.append("| %d | %.4g (%.0f %%) | %.4g (%.0f %%) | %.2f | %s | %s | %s | %s |" % (
            each["value"], each["old"]["median_us"], each["old"]["spread"] * 100, each["new"]["median_us"], each["new"]["spread"] * 100, each["ratio"], _rate(each),
            _distance(each["old_error"]), _distance(each["new_error"]), each["results"]))
    lines += ["", "A distance is the largest absolute one (the largest relative one in brackets) of the kernel's output from the reference in double precision. The spread is the range of the samples over their median.",
              "", record["note"], ""]
    if record.get("machine_state"):
        lines += ["The machine: `%s`." % json.dumps(record["machine_state"], sort_keys=True), ""]
    if record["notes"]:
        lines += ["Notes:", ""] + ["- " + text for text in record["notes"]] + [""]
    return "\n".join(lines)


# ------------------------------------------------------------------ the toolchain, the build and the run

def _last_lines(text: str, count: int = 6) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(_shorten(line, 300) for line in lines[-count:]) or "no output"


def _run(argv: list[str], timeout: float, env: dict | None = None, merge: bool = False) -> tuple[int, str, str]:
    """Run `argv` with no input in a process group of its own: (its exit code, its standard output, its standard error); with `merge` the error is in the output and the third is empty.
    KernelError for a program that cannot be started or does not end in `timeout` seconds (its group is stopped, as a check's is, on every way out)."""
    try:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT if merge else subprocess.PIPE, text=True, errors="replace", env=env,
                                   start_new_session=True)
    except OSError as error:
        raise KernelError("cannot run %s: %s" % (argv[0], error.strerror or error)) from None
    try:
        try:
            out, err = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise KernelError("%s did not end in %g s and was stopped" % (os.path.basename(argv[0]), timeout)) from None
    finally:
        arms.stop_group(process, arms.KILL_GRACE_S)
    return process.returncode, out or "", err or ""


def rocm_of(config: dict | None, root: str = "/") -> str:
    """The ROCm directory of the configuration (`rocm_path`), else `<root>/opt/rocm`."""
    return (config or {}).get("rocm_path") or os.path.join(root, DEFAULT_ROCM)


def toolchain(rocm: str) -> tuple[str, str]:
    """(the `hipcc` of `rocm`, the card's gfx name): the first GPU that `rocm_agent_enumerator` names (the placeholder `gfx000` is not one), which is the one `HIP_VISIBLE_DEVICES=0` sees. KernelError
    for a ROCm with no hipcc and for a machine that names no GPU."""
    hipcc = os.path.join(rocm, "bin", "hipcc")
    if not os.path.exists(hipcc):
        raise KernelError("no hipcc at %s: no kernel can be built" % hipcc)
    code, text, _ = _run([os.path.join(rocm, "bin", "rocm_agent_enumerator")], 60, merge=True)
    names = [line.strip() for line in text.splitlines() if code == 0 and line.strip().startswith("gfx") and line.strip() != "gfx000"]
    if not names:
        raise KernelError("rocm_agent_enumerator names no GPU (%s): no kernel can be built for the card" % _last_lines(text, 1))
    return hipcc, names[0]


def _is_library_word(word: str) -> bool:
    """A word of the compiler's that must come after the objects it resolves: `-lname` and the linker's `-Wl,...`."""
    return word.startswith(("-l", "-Wl,"))


def check_program(program: str, links: list[str]) -> None:
    """KernelError for a shader (it is not timed here: llama.cpp's are timed by `test-backend-ops perf`), for a program of another kind than `PROGRAM_EXTENSIONS`, and for a program or a link that is
    not a file."""
    extension = os.path.splitext(program)[1]
    if extension == ".comp":
        raise KernelError("%s is a shader, and shaders are not timed here: llama.cpp's are timed by `test-backend-ops perf` (scripts/build-llama.sh --tests builds it, and it runs on the Vulkan device)" % program)
    if extension not in PROGRAM_EXTENSIONS:
        raise KernelError("%s is not a program that is built here: its name ends in one of %s" % (program, ", ".join(PROGRAM_EXTENSIONS)))
    for path in (program, *links):
        if not os.path.isfile(path):
            raise KernelError("%s is not a file" % path)


def build(program: str, directory: str, rocm: str, links: list[str], cflags: list[str], note: Callable[[str], None]) -> dict:
    """Build `program` into `<directory>/bench` with the hipcc of `rocm` for the card's gfx name, in two steps: `hipcc -O3 -std=c++17 --offload-arch=<gfx> -I overgear/native <the cflags> -c
    <program> -o bench.o`, then `hipcc --offload-arch=<gfx> bench.o <links> <the libraries> -o bench`. The `-l` and `-Wl,` words of `cflags` are the libraries and go to the second step, the others to
    the first. (One step, `hipcc <program> <archive>`, read the archive as a source file on 2026-12-20: the objects of an engine's build are given to the link only.) The output of both is
    `<directory>/build.log`. Returns `{"binary", "arch", "compiler", "argv", "seconds"}`, `argv` being the two command lines. KernelError, before the compiler starts, for a shader, a program of
    another kind, a program or a link that is not a file and a ROCm that has no hipcc or no GPU, and with the compiler's last lines for a step that fails."""
    check_program(program, links)
    hipcc, arch = toolchain(rocm)
    os.makedirs(directory, exist_ok=True)
    binary, objects = os.path.join(directory, BINARY), os.path.join(directory, BINARY + ".o")
    steps = [[hipcc, "-O3", "-std=c++17", "--offload-arch=" + arch, "-I" + NATIVE, *[word for word in cflags if not _is_library_word(word)], "-c", program, "-o", objects],
             [hipcc, "--offload-arch=" + arch, objects, *links, *[word for word in cflags if _is_library_word(word)], "-o", binary]]
    note("building %s with %s for %s" % (os.path.basename(program), os.path.basename(hipcc), arch))
    started = time.monotonic()
    log = ""
    for what, argv in zip(("hipcc on %s", "hipcc linking %s"), steps):
        code, text, _ = _run(argv, BUILD_TIMEOUT_S, machine.hipcc_environment(rocm), merge=True)
        log += text
        fsio.write_text(os.path.join(directory, BUILD_LOG), log)
        if code != 0:
            raise KernelError("%s failed (exit code %d): %s (the log: %s)" % (what % os.path.basename(program), code, _last_lines(text), os.path.join(directory, BUILD_LOG)))
    return {"binary": binary, "arch": arch, "compiler": hipcc, "argv": steps, "seconds": round(time.monotonic() - started, 1)}


def time_program(binary: str, shapes: str | None, directory: str, note: Callable[[str], None]) -> str:
    """The standard output of `binary` run with `--shapes <shapes>` (none: the program's own shapes), on the first GPU unless `HIP_VISIBLE_DEVICES` says another, inside `RUN_TIMEOUT_S` seconds.
    Its standard error is `<directory>/run.log`. KernelError, with the last line of that, for a program that exits with a code other than 0. The caller holds the GPU."""
    argv = [binary] + (["--shapes", shapes] if shapes else [])
    note("running %s" % " ".join(os.path.basename(word) if word == binary else word for word in argv))
    code, out, err = _run(argv, RUN_TIMEOUT_S, {**os.environ, "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES", "0")})
    fsio.write_text(os.path.join(directory, RUN_LOG), err)
    if code != 0:
        raise KernelError("%s exited with code %d: %s (the log: %s)" % (os.path.basename(binary), code, _last_lines(err, 1), os.path.join(directory, RUN_LOG)))
    return out


def _settle(root: str, name: str, note: Callable[[str], None]) -> tuple[list[str], dict]:
    """Inside the hold: wait for a card that holds no engine and for a quiet machine. (the notes, the machine's state): a machine that is not quiet is a note, and the program runs."""
    try:
        series.wait_for_card(root, note)
    except series.SeriesError as error:
        raise KernelError("a kernel is timed on a free card: %s" % error) from None
    sample = series._wait_for_quiet(root, name, note)
    notes = ["the machine was not quiet when the program started (%s): the times may be off" % json.dumps(sample)] if sample else []
    return notes, gate.machine_state(root)


def measure(program: str, directory: str, *, name: str, slug: str | None, rocm: str, links: tuple | list = (), cflags: tuple | list = (), shapes: str | None = None,
            hold: Callable | None = None, root: str = "/", note: Callable[[str], None] = print) -> dict:
    """Build `program` into `directory`, run it and judge what it printed: the record that `KERNEL.json` holds (`judge`'s `rows`, `threshold` and `says`, and `name`, `slug`, `at`, `program`,
    `build`, `run`, `axis`, `note`, `machine_state`, `notes`). `hold` is a function that returns the context manager that holds the GPU, taken for the run only and after the build (None: the
    caller holds it already). Nothing is written but the files of the build and the run. KernelError for everything that the pieces refuse."""
    shapes = shapes_text(shapes) if shapes else None
    program = os.path.abspath(program)
    built = build(program, directory, rocm, list(links), list(cflags), note)
    with (hold or contextlib.nullcontext)():
        notes, state = _settle(root, name, note)
        started = time.monotonic()
        text = time_program(built["binary"], shapes, directory, note)
        seconds = time.monotonic() - started
    found = judge(parse_rows(text))
    rows = [{key: value for key, value in each.items() if key != "axis"} for each in found["rows"]]
    return {"name": name, "slug": slug, "at": _now(), "program": {"path": program, "sha256": _sha256_of(program), "kernbench_sha256": _sha256_of(os.path.join(NATIVE, HEADER))},
            "build": {"compiler": built["compiler"], "arch": built["arch"], "argv": built["argv"], "seconds": built["seconds"]},
            "run": {"argv": [built["binary"]] + (["--shapes", shapes] if shapes else []), "shapes": shapes, "seconds": round(seconds, 1)}, "axis": found["rows"][0]["axis"], "rows": rows,
            "threshold": found["threshold"], "says": found["says"], "note": NOTE, "machine_state": state, "notes": notes}


# ------------------------------------------------------------------ the job

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def kernel_dir(campaign: Campaign, name: str) -> str:
    return os.path.join(campaign.dir, KERNELS_DIR, name)


def _check_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise KernelError("the name %r is not one directory name (letters, digits, `.`, `_` and `-`, not starting with a dot)" % (name,))
    return name


def _read_record(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError) as error:
        raise KernelError("cannot read %s: %s" % (path, error)) from None


def run(campaign: Campaign, config: dict, program: str, name: str, shapes: str | None, links: list[str], cflags: list[str], root: str = "/",
        note: Callable[[str], None] = print) -> dict:
    """The job `kernel-run`: build `program`, run it inside the hold of the GPU (`series.gpu_hold`: the GPU lock, then the launcher's reservation, refused first for the model that drives it), and
    write `KERNEL.json` and `KERNEL.md` to `<campaign>/kernels/<name>/`, beside `program.<ext>` (the program as it ran), `bench` (what it was built as), `build.log` and `run.log`. A bench that
    has its `KERNEL.json` is not run again (`kernel <name>: done before, skipped`, no hold); one that has not (the job was killed) is built and run again. A program that fails to build or to run
    is a KernelError, with its logs kept and no record. Returns the record."""
    directory = kernel_dir(campaign, _check_name(name))
    finished = os.path.join(directory, KERNEL_JSON)
    if os.path.exists(finished):
        note("kernel %s: done before, skipped" % name)
        return _read_record(finished)
    program = os.path.abspath(program)
    os.makedirs(directory, exist_ok=True)
    if os.path.isfile(program):
        shutil.copyfile(program, os.path.join(directory, "program" + os.path.splitext(program)[1]))
    jobs.set_status("kernel %s" % name)
    record = measure(program, directory, name=name, slug=campaign.state["slug"], rocm=rocm_of(config, root), links=links, cflags=cflags, shapes=shapes, root=root, note=note,
                     hold=lambda: series.gpu_hold(campaign, config, "overgear kernel %s of %s" % (name, campaign.state["slug"]), note))
    fsio.write_json(finished, record)
    fsio.write_text(os.path.join(directory, KERNEL_MD), markdown(record))
    campaign.journal("kernel", "%s: %s\nfile: %s" % (name, record["says"], finished))
    return json.loads(json.dumps(record))


def _free_name(campaign: Campaign, program: str) -> str:
    """The first of the program's name without its extension, then that with `-2`, `-3`, ... that has no directory under `kernels/`."""
    stem = re.sub(r"[^A-Za-z0-9._-]", "-", os.path.splitext(os.path.basename(program))[0]).lstrip(".-") or "kernel"
    name, number = stem, 1
    while os.path.exists(kernel_dir(campaign, name)):
        number += 1
        name = "%s-%d" % (stem, number)
    return name


def submit(campaign: Campaign, config: dict, program: str, name: str | None, shapes: str | None, links: list[str], cflags: list[str], root: str = "/") -> dict:
    """The command `kernel`: check everything that can be checked before the GPU is asked for (the model that drives it is not the campaign's own, the program is a program that is built here, it
    and its links are files, the shapes are shapes, the ROCm has a hipcc and names a GPU, the name is free), then submit `kernel-run`. Returns `{"job", "name"}`. `name` None is the first free
    name that the program's file gives. KernelError for a refusal, with no job and no directory made."""
    handoff.refuse_own_driver(campaign, config, os.environ)
    program = os.path.abspath(program)
    check_program(program, links)
    text = shapes_text(shapes) if shapes else None
    toolchain(rocm_of(config, root))
    if name is None:
        name = _free_name(campaign, program)
    elif os.path.exists(kernel_dir(campaign, _check_name(name))):
        raise KernelError("kernel %r exists: %s: give another name (a bench that was started and killed is run again by hand: scripts/overgear run %s -- kernel-run ...)"
                          % (name, kernel_dir(campaign, name), campaign.state["slug"]))
    argv = ["kernel-run", campaign.state["slug"], program, "--name", name]
    if text:
        argv += ["--shapes", text]
    for link in links:
        argv += ["--link", os.path.abspath(link)]
    argv += ["--cflag=" + word for word in cflags]
    return {"job": jobs.submit(campaign, argv), "name": name}


# ------------------------------------------------------------------ the check of a code job

def has_bench(family: str) -> bool:
    """Whether the code jobs of an engine family have a kernel bench: the family has a recipe in `ENGINE_BENCH`."""
    return family in ENGINE_BENCH


def check_of(family: str, rocm: str | None = None, faster: bool = False) -> dict | None:
    """The check `kernel-bench` of a code job of `family`, as `overgear.checks` has it, or None for a family with no recipe: `python3 -m overgear.kernel <tree>/overgear-kernbench/bench.hip --out
    {out}` with the recipe's objects (`--link`) and words (`--cflag=`), `{tree}` and `{build}` those of the variant it runs on. It needs the GPU, which the batch runner holds for it, and it is not a
    took-effect check: on the unchanged base there is no bench in the tree and it passes. `sources` copies the header and the example to `<job>/checks/kernel-bench/`, the only place the driver can
    read them. `rocm` is the configuration's ROCm directory, given only when it names one. With `faster` (the job is of a cure that asks for a faster kernel) a bench with no shape that counts fails too."""
    recipe = ENGINE_BENCH.get(family)
    if recipe is None:
        return None
    argv = ["python3", "-m", "overgear.kernel", "{tree}/" + BENCH_FILE, "--out", "{out}"] + (["--rocm", rocm] if rocm else [])
    for link in recipe["link"]:
        argv += ["--link", link]
    argv += ["--cflag=" + word for word in recipe["cflags"]] + ([FASTER] if faster else [])
    return {"name": CHECK_NAME, "argv": argv, "gpu": True, "timeout_s": CHECK_TIMEOUT_S, "env": {"PYTHONPATH": "{repo}", "HIP_VISIBLE_DEVICES": "0"},
            "sources": ["overgear/native/" + HEADER, "overgear/native/kernbench-example.hip"]}


def check_main(argv: list[str]) -> int:
    """`python3 -m overgear.kernel <program> --out <directory> [--link F]... [--cflag=W]... [--shapes S] [--rocm DIR] [--faster]`: the check of a code job, run by the batch runner inside its hold of the GPU
    (no hold of its own). The program is not there: exit 0 and one line that says nothing was timed. Otherwise it is built and run as `kernel-run` does, `KERNEL.json` and `KERNEL.md` are written to
    the directory, the table is printed, and the exit code is 0 when no shape has other results or is a wrong bench, 1 when one has other results or is a wrong bench, and 2 when the bench
    cannot be built or run. A time is judged only with `--faster`: then the exit code is 1 also when no shape counts (`rows`: the same results and at least `MIN_GAIN_PERCENT` % less time)."""
    parser = argparse.ArgumentParser(prog="python3 -m overgear.kernel", description=check_main.__doc__.split("\n")[0])
    parser.add_argument("program")
    parser.add_argument("--out", required=True)
    parser.add_argument("--link", action="append", default=[])
    parser.add_argument("--cflag", action="append", default=[])
    parser.add_argument("--shapes")
    parser.add_argument("--rocm")
    parser.add_argument(FASTER, action="store_true")
    parser.add_argument("--root", default="/", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not os.path.isfile(args.program):
        print("no kernel bench at %s: the change is no kernel, or it has no bench; nothing was timed" % args.program)
        return 0
    try:
        os.makedirs(args.out, exist_ok=True)
        record = measure(args.program, args.out, name=CHECK_NAME, slug=None, rocm=args.rocm or rocm_of(None, args.root), links=args.link, cflags=args.cflag, shapes=args.shapes, root=args.root,
                         note=lambda text: print(text, flush=True))
    except (KernelError, OSError) as error:
        print("kernel bench: %s" % error)
        return 2
    fsio.write_json(os.path.join(args.out, KERNEL_JSON), record)
    fsio.write_text(os.path.join(args.out, KERNEL_MD), markdown(record))
    print(markdown(record))
    print("file: " + os.path.join(args.out, KERNEL_JSON))
    if any(each["results"] in (OTHER, WRONG) for each in record["rows"]):
        return 1
    if args.faster and not any(each["counts"] for each in record["rows"]):
        print("no shape where the new kernel takes %d %% less time than the old one" % MIN_GAIN_PERCENT)
        return 1
    return 0


# ------------------------------------------------------------------ the commands

ERRORS = phases.ERRORS + (KernelError,)


def describe(record: dict, path: str) -> list[str]:
    """The lines `kernel-run` prints: the sentence, a line for each shape, the note, the notes and the file."""
    lines = ["kernel %s: %s" % (record["name"], record["says"])]
    for each in record["rows"]:
        lines.append("  %s=%d: old %.4g us, new %.4g us, ratio %.2f, %s" % (record["axis"], each["value"], each["old"]["median_us"], each["new"]["median_us"], each["ratio"], each["results"]))
    lines.append("  note: " + record["note"])
    lines += ["  note: " + text for text in record["notes"]]
    lines.append("file: " + path)
    return lines


def _cmd_kernel(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    found = submit(campaign, firemine_config.load(), args.program, args.name, args.shapes, args.link, args.cflag, root=args.root)
    jobs.announce(campaign, found["job"])
    return 0


def _cmd_kernel_run(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    with jobs.sigterm_unwinds():  # a kill leaves the GPU lock and the reservation
        record = run(campaign, firemine_config.load(), args.program, args.name, args.shapes, args.link, args.cflag, root=args.root, note=_say)
    for line in describe(record, os.path.join(kernel_dir(campaign, args.name), KERNEL_JSON)):
        print(line)
    return 0


def register(subparsers) -> None:
    def common(command: argparse.ArgumentParser, name_required: bool) -> None:
        command.add_argument("slug")
        command.add_argument("program", help="a HIP program made from overgear/native/kernbench.hpp (.hip or .cpp); a shader (.comp) is refused")
        command.add_argument("--shapes", metavar="AXIS=N,N,...", help="the shapes to time, in the program's own axis (tokens=1,2,4,8); without it the program's own list")
        command.add_argument("--link", action="append", default=[], metavar="FILE", help="an object or an archive to link (an engine's build): the engine's own kernels as the old side; repeatable")
        command.add_argument("--cflag", action="append", default=[], metavar="WORD", help="one word for the compiler, written with an equals sign (--cflag=-I/path/include, --cflag=-DNAME=1, --cflag=-lhipblas); repeatable")
        command.add_argument("--name", required=name_required, help="the name of the bench, one directory name under kernels/ that nothing has yet (without it: the program's file name, then -2, -3, ...)")
        command.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests

    common(cli.add_command(subparsers, "kernel", "time one kernel alone, the old one against the new one, at the model's shapes: check the program and submit the job kernel-run",
                           cli.guarded(_cmd_kernel, ERRORS)), False)
    common(cli.add_command(subparsers, "kernel-run", "the job of `kernel`: build the program, run it inside the GPU hold, write KERNEL.json and KERNEL.md",
                           cli.guarded(_cmd_kernel_run, ERRORS)), True)


if __name__ == "__main__":
    sys.exit(check_main(sys.argv[1:]))
