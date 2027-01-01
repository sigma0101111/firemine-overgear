"""The check `attention-bench` of a code job that changes the attention of a Vulkan build of llama.cpp: a node of attention alone, the build of the base against that of the change, how long it takes and how exact it
is (`overgear/docs/REFERENCE.md`, section "The attention bench of a code job").

The attention is the one part of a decode step that grows with the text, and the profile's graph logger reads a step at a few hundred cells of the K/V cache, where it is 3 % of Muse Glimmer's step; at 78,000 cells it was
a fifth. On 2026-12-30 two edits of its shader were written by hand (patch 0054), and what they needed is here:

- **The shapes** are `type:head:heads:kv_heads:tokens:cells:count`, the model's at the lengths of text that its series judge, the last the number of layers with it (`families.attention_shapes`). `native/attention.cpp` times a
  chain of nodes with K/V of their own that the card's cache does not hold; `test-backend-ops perf` repeats one node on one K/V, which it reads from the cache.
- **The shapes of others** (`OTHERS`, with no count) are timed too, and none may become slower. The shader is one for every model: the first form of the rule that made Muse's attention twice as fast switched off what the backend
  already did for a model with 2, 4 or 8 heads a K/V head, whose attention then took up to 2.9 times as long. Every test of the operation passed, and no series of Muse could have seen it.
- **The order is base, change, change, base**, a process each. One run of each, in that order, had read five of the shapes of others 12 to 14 % slower with a build that was not: something else had used the card for a while.
- **How exact it is**: against the same attention in double precision. The backend computes the scores in f32 and the products in f16, so the error is 1e-3 and not 1e-7; a change may not pass `LESS_EXACT` times the base's.
- **The verdict**: the attention of a step (the model's shapes, each with its count) must take `MIN_GAIN_PERCENT` % less time than the base's, and more than the two runs of a side differ; no shape, of the model or of others, may
  take `SLOWER_PERCENT` % more time than with the base, or be less exact. The exit code is 0 then, 1 when not (the base against itself is not faster), and 2 when a build cannot be measured.

It is a statement about the attention alone and no speed of the engine: a change that passes gets the A-B-B-A as before.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys

from overgear import fsio, shaderbench, trees
from overgear.shaderbench import BASE, NEW, ORDER, ShaderBenchError

CHECK_NAME = "attention-bench"
RECORD_JSON = "ATTENTIONBENCH.json"
ATTENTION = os.path.join(trees.REPO_ROOT, "overgear", "native", "attention.cpp")
MIN_GAIN_PERCENT = 5.0
SLOWER_PERCENT = 6.0
LESS_EXACT = 1.25
# The attention of other models: as many heads as K/V heads and 2 to 16 times as many, heads of 64 to 256 values, K/V in the types that the launcher uses, a token alone and a step with five drafts.
OTHERS = tuple("%s:%s:%d:%d:0" % (kind, heads, tokens, cells)
               for heads, kinds in (("128:32:2", ("q4_0", "f16", "q8_0")), ("128:16:16", ("q4_0", "f16", "q8_0")), ("64:32:4", ("q4_0", "f16", "q8_0")), ("256:8:4", ("q4_0", "f16", "q8_0")), ("80:16:4", ("f16",)))
               for kind in kinds for tokens, cells in ((1, 8192), (6, 8192)))
# The words of a run that found nothing faster, which the check must also print on the base itself (`base_stdout_matches`).
NOT_FASTER = "the attention is not faster"
_KEYS = ("head", "heads", "kv_heads", "tokens", "cells", "count")
_LINE = re.compile(r"^(\S+) us ([\d.]+) error (\S+)$", re.MULTILINE)


def read_shapes(text: str) -> list[dict]:
    """The shapes of `text` (`q4_0:128:32:2:6:33792:13,...`), each `{"type", "head", "heads", "kv_heads", "tokens", "cells", "count"}`; a count of 0 is a shape of another model."""
    found = []
    for word in text.split(","):
        kind, *numbers = word.split(":")
        if not kind or len(numbers) != len(_KEYS) or not all(each.isdigit() for each in numbers) or not all(map(int, numbers[:-1])):
            raise ShaderBenchError("%r is no shape: type:head:heads:kv_heads:tokens:cells:count" % word)
        found.append(dict(zip(_KEYS, map(int, numbers)), type=kind))
    return found


def name(shape: dict) -> str:
    """The shape as `native/attention.cpp` reads and prints it."""
    return ":".join([shape["type"], *(str(shape[key]) for key in _KEYS[:-1])])


def with_others(shapes: list[dict]) -> list[dict]:
    """The model's shapes and, of the others', those that are not among them."""
    own = {name(shape) for shape in shapes}
    return shapes + [shape for shape in read_shapes(",".join(OTHERS)) if name(shape) not in own]


def run(tree: str, bin_dir: str, out: str, shapes: list[dict], runner=subprocess.run) -> list[tuple[float, float]]:
    """`(microseconds, error)` of each shape in one process of `native/attention.cpp` on the build at `bin_dir`, whose source is `tree`. An error that is no number is infinite."""
    os.makedirs(out, exist_ok=True)
    words = [name(shape) for shape in shapes]
    said = shaderbench.output(["bash", shaderbench.COMPILE_AND_RUN, ATTENTION, tree, bin_dir, out, *words], "%s for %s" % (os.path.basename(ATTENTION), bin_dir), runner)
    found = _LINE.findall(said)
    if [each for each, _, _ in found] != words or not all(float(us) for _, us, _ in found):
        raise ShaderBenchError("%d of %d shapes were timed: %s" % (len(found), len(words), said.strip()[-400:] or "no output"))
    return [(float(us), float(error) if math.isfinite(float(error)) else math.inf) for _, us, error in found]


def judge(shapes: list[dict], runs: list[tuple[str, list[tuple[float, float]]]]) -> dict:
    """What the four runs say: a row for each shape with its time and its error on each side, whether the change is slower there or less exact; the attention of a step on each side; whether it is faster, and whether it passes."""
    sides = {side: [found for each, found in runs if each == side] for side in (BASE, NEW)}
    rows = []
    for index, shape in enumerate(shapes):
        times = {side: [found[index][0] for found in each] for side, each in sides.items()}
        us = {side: sum(each) / len(each) for side, each in times.items()}
        error = {side: max(found[index][1] for found in each) for side, each in sides.items()}
        more = 100 * (us[NEW] / us[BASE] - 1)
        # slower only when both runs of the change are over both of the base: a card that something else used for a while shows in one of them
        rows.append(dict(shape, us=us, error=error, less_percent=-more, slower=more >= SLOWER_PERCENT and min(times[NEW]) > max(times[BASE]), less_exact=error[NEW] > LESS_EXACT * error[BASE]))
    totals = {side: [sum(us * shape["count"] for (us, _), shape in zip(found, shapes)) / 1000 for found in each] for side, each in sides.items()}
    ms = {side: sum(each) / len(each) for side, each in totals.items()}
    if not ms[BASE]:
        raise ShaderBenchError("no shape has a count: the attention of a step is not known")
    apart = max(100 * (max(each) - min(each)) / min(each) for each in totals.values())
    less = 100 * (1 - ms[NEW] / ms[BASE])
    faster = less >= max(MIN_GAIN_PERCENT, apart)
    return {"rows": rows, "ms": ms, "less_percent": less, "apart_percent": apart, "faster": faster, "passes": faster and not any(row["slower"] or row["less_exact"] for row in rows)}


def _whose(row: dict) -> str:
    return "%d layers" % row["count"] if row["count"] else "another model's"


def table(found: dict) -> str:
    """The verdict as the driver of the next attempt reads it: a line for each shape, the attention of a step, and a sentence for each shape that is slower or less exact."""
    lines = ["| K/V | head | heads / K/V heads | tokens | cells | of | base us | change us | less time | base error | change error |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in found["rows"]:
        lines.append("| %s | %d | %d / %d | %d | %d | %s | %.1f | %.1f | %+.1f %% | %.1e | %.1e |" % (
            row["type"], row["head"], row["heads"], row["kv_heads"], row["tokens"], row["cells"], _whose(row), row["us"][BASE], row["us"][NEW], row["less_percent"], row["error"][BASE], row["error"][NEW]))
    lines += ["", "The model's shapes, each with its layers: base %.2f ms, change %.2f ms, %+.1f %% less time (the two runs of a side differ by %.1f %% at the most)." % (
        found["ms"][BASE], found["ms"][NEW], found["less_percent"], found["apart_percent"])]
    for row in found["rows"]:
        if row["slower"]:
            lines.append("Slower: %s (%s) takes %.1f %% more time than with the base: keep what the base does for it." % (name(row), _whose(row), -row["less_percent"]))
        if row["less_exact"]:
            lines.append("Less exact: %s (%s) is %.1e from the exact attention and the base's %.1e; %.2f times the base's is the most." % (name(row), _whose(row), row["error"][NEW], row["error"][BASE], LESS_EXACT))
    if not found["faster"]:
        lines.append("%s: the change must take %.0f %% less time than the base, and more than two runs of one build differ. A negative number is a slower attention." % (NOT_FASTER, MIN_GAIN_PERCENT))
    elif found["passes"]:
        lines.append("The change takes less time, and no other model pays for it: it goes on to the series.")
    return "\n".join(lines)


def main(argv: list[str] | None = None, runner=subprocess.run) -> int:
    """`python3 -m overgear.attentionbench --base <bin> --change <bin> --base-tree <source> --change-tree <source> --shapes S --out DIR`, run by the batch runner inside its hold of the card."""
    parser = argparse.ArgumentParser(prog="python3 -m overgear.attentionbench", description=__doc__.split("\n")[0])
    for flag, text in ((BASE, "the directory of the base's binaries"), (NEW, "the directory of the change's binaries"), ("base-tree", "the base's source"), ("change-tree", "the change's source"),
                       ("shapes", "type:head:heads:kv_heads:tokens:cells:count, separated by commas"), ("out", "where the programs and the record go")):
        parser.add_argument("--" + flag, required=True, help=text)
    args = vars(parser.parse_args(argv))
    try:
        shapes = with_others(read_shapes(args["shapes"]))
        runs = [(side, run(args[side + "_tree"], args[side], os.path.join(args["out"], side), shapes, runner)) for side in ORDER]
        found = judge(shapes, runs)
    except (ShaderBenchError, OSError) as error:
        print("attention bench: %s" % error)
        return 2
    fsio.write_json(os.path.join(args["out"], RECORD_JSON), dict(found, runs=[{"side": side, "us": [us for us, _ in each]} for side, each in runs]))
    print(table(found))
    return 0 if found["passes"] else 1


if __name__ == "__main__":
    sys.exit(main())
