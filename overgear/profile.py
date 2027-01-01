"""Phase 6, profile: where the time of a decode step goes, from the engines' own loggers.

- `profile <slug> --arm <arm.json>` takes the arm that is to be profiled (the baseline's winner, as a file) and makes the series `profile`:
  a sweep of its two companions, the same arm with the loggers of its engine on (`COMPANIONS`), named `<arm>-<suffix>`, on one workload
  (default `w1`) with `runs` 2 and `warmup` 1, and submits `series run` of it as a job. Of several workloads the concurrent companion of llama.cpp runs the first alone (`COUNTS`). The loggers slow decode (llama.cpp's by a fifth,
  Strata's `STRATA_VERIFY_PROFILE` by about a tenth; strata-nemochonk's step times by no amount that was measured, and its kernel recorder by one that was not), so the companions are never the
  measured arms: nothing judges them, and the speeds of the baseline come from the arm without a logger (`speed_note` says it for each engine). Only `llama-vulkan`, `llama-next-vulkan`, `llama-fm-vulkan`, `strata-q4`, `strata` and `strata-nemochonk` have a logger.
  The companions of `strata-nemochonk` are `<arm>-timing` (the engine's `--step-times 64`, which prints where the time of a drafted decode step goes) and `<arm>-kprof` (the same, and
  `native/kprof.cpp` loaded into the engine with `LD_PRELOAD`, which writes every kernel the card ran to `profile/kprof/<arm>-kprof.records`); they run `u2`, `u5` and `ccn` unless
  `--workloads` says otherwise, and the report is `overgear.nemoprofile`'s.
- `profile-report <slug>` reads the logs the companions wrote in the series, writes `profile/PROFILE.json` and `profile/PROFILE.md` in
  the dossier, and prints the report. The parsers are here: `parse_vk_blocks` (the Vulkan perf logger), `parse_strata_windows` and
  `parse_strata_stages` (Strata's decode timing and GPU stages lines), and the two summaries, `vk_summary` and `strata_summary`.

What the numbers are (read from the pinned llama.cpp and Strata sources and from the lab's logs of 2026-12-04):

- The stock Vulkan logger counts graph nodes (a fusion group is one node) and prints no barrier. The concurrent mode of the logger
  prints a line only where the backend needs a barrier anyway, so its count is the barrier intervals. The true dispatch and barrier
  counts need a counting build of llama.cpp, which is not carried here. No stock llama.cpp output splits host time from GPU time (the
  logger waits for the fence of every graph), so the report gives no such figure, except for a model whose experts are on the CPU: its
  step is made of about 24 graphs of the card, the report sums them (`_steps`), and the time of a step that is not on the card is the
  engine's wall time of a step (its `eval time` lines) less the logger's `Total time` (`_off_gpu`, an estimate).
- Strata prints the split itself: the GPU-reach wait (the host waiting for the GPU to reach a layer), the per-layer host work, the host
  staging, the draft and the adaptive tier's wait and join, per window. `STRATA_VERIFY_PROFILE` adds the GPU stages of a window; it is a
  different program (it turns fusions off) and prints its line only with `STRATA_DECODE_TIMING`, so the window split is read from the
  companion that has the timing alone and the stages from the one that has the profile.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import re
import statistics
from collections import Counter

from firemine import classify, config as firemine_config, dflash2, matrix
from firemine.engines import llama
from overgear import arms, changes, cli, enginetable, fsio, handoff, jobs, logs, machine, nemoprofile, numerics, paths, phases, series, workloads
from overgear.campaign import COMMAND_LINES, REPORT_STEPS, Campaign
from overgear.common import markdown_table

PROFILE_SID = "profile"
# The directory of a profile's dossier that holds what the kernel recorder wrote.
KPROF_DIR = "kprof"
# The rules of the series: two timed runs after one warm-up are enough for a log that holds hundreds of decode graphs.
RULES = {"runs": 2, "warmup": 1}
DEFAULT_WORKLOADS = ["w1"]
# The workloads of the user's use of Mistral 5 Nano: prose, code, and the coding assistant's long prompts; its profile reads decode steps of each and the speed of reading the last one's prompts.
NEMOCHONK_WORKLOADS = ["u2", "u5", "ccn"]
NO_ANATOMY = "%s prints no window anatomy: skip the phase with this reason"
# What the loggers cost, as the report says it. `SPEED_NOTE` is of llama.cpp's loggers and of the Strata engines that print a GPU stage (`STRATA_VERIFY_PROFILE`); strata-nemochonk's companions switch on
# other things (`nemoprofile`): the engine's own `--step-times 64`, host clocks around the parts of a drafted step that cost nothing that was measured, and, in the second companion only, `LD_PRELOAD` of
# `native/kprof.cpp`, which makes roctracer record every kernel and copy of the card and write them out every two seconds, at a cost that was not measured (a stall in the engine's own timers every flush).
SPEED_NOTE = "loggers slow decode (llama -18 to -23 %, STRATA_VERIFY_PROFILE about -9 %): read shares, not speeds"
SPEED_NOTES = {nemoprofile.ENGINE: "strata-nemochonk's step times (--step-times) read the host's clock around the parts of a step, at a cost that was not measured; its kernel recorder (kprof: roctracer on every kernel and copy of the card, written out every two seconds) "
                                   "slows decode by an amount that was not measured: read shares, not speeds"}

PLAIN_NOTE = "the engine has no logger: nothing here is timed, and the start is what an arm of the campaign recorded"


def speed_note(engine: str) -> str:
    """The sentence that a profile of `engine` carries about what its loggers cost: its own (`SPEED_NOTES`), else `SPEED_NOTE`."""
    return SPEED_NOTES.get(engine, SPEED_NOTE)

# The loggers of each engine, as (the suffix of the companion's name, the variables it adds).
COMPANIONS: dict[str, list[tuple[str, dict]]] = {name: list(engine.loggers) for name, engine in enginetable.ENGINES.items() if engine.loggers}
_VULKAN_VARIABLES = frozenset(name for _, variables in COMPANIONS["llama-vulkan"] for name in variables)

# The companion that is read for one number that every step of a start repeats, the barrier intervals of its decode graph, whatever the prompts: it runs the first workload of the profile and no other. In the loops
# on record it took as long as the companion that is read for everything else.
COUNTS = "conc"

# The graphs of the end of a log are the steady decode: a graph is part of it when it was seen at least REPEATS times among the last TAIL
# blocks (the lab's `count.py` read "the modal total of the last 30"; the start of a log holds the server's warm-up graphs, three of the
# same size, which a count over the whole log would take for the largest repeating graph).
TAIL = 30
REPEATS = 3
TOP = 15
STAGES_TOP = 12
OPS_SHOWN = 12  # the rows of the time-by-op table of PROFILE.md
# A model with experts on the CPU is cut by the scheduler into splits: the card runs about 25 graphs a token, the logger prints a block for each, and
# the CPU's part between them prints nothing. The last split of a verification holds the output head, a matrix product of as many rows as the
# vocabulary (131072 to 262144 here); a vocabulary under 20000 is not told from a layer's own matrices, and then a block is a graph (`_steps`).
HEAD_MIN_M = 20000
# The block of the head ends a step. When it holds at least this share of the nodes of the step it is the step, as in a model that the card holds
# whole (the verification graph, a drafter's small graphs before it): the summary describes that block and does not add anything.
SPLIT_SHARE = 0.5

ERRORS = phases.ERRORS

# ------------------------------------------------------------------ the Vulkan perf logger

_NUM = r"[0-9.]+(?:e[+-]?[0-9]+)?"  # the logger prints with the default precision of ostream: 1.23457e+06 above a million
# A node of attention as the logger names it: the size of a head, the tokens, the heads, then of K its size, the cells and the K/V heads.
ATTENTION = re.compile(r"\bFLASH_ATTN_EXT dst\([\d,]+\),\s+q\((\d+),(\d+),(\d+),\d+\),\s+k\((\d+),(\d+),(\d+),\d+\)")
_VK_ENTRY = re.compile(r"(?P<name>.+): (?P<count>\d+) x (?P<avg>%s) us = (?P<total>%s) us(?: \((?P<gflops>%s) GFLOPS/s\))?\s*$" % (_NUM, _NUM, _NUM))
_VK_TOTAL = re.compile(r"Total time: (%s) us\.\s*$" % _NUM)
_VK_HEADER = "Vulkan Timings:"
_VK_RULE = "----------------"
_OP = re.compile(r"[A-Z][A-Z0-9_]*")
_OP_START = re.compile(r"[A-Z][A-Z0-9_]*(?=$|[ (])")
# b13448 names a fusion by joining its ops with `+`, one word, a destination in brackets possible: `MUL_MAT+SILU MUL_MAT_VEC q8_0 m=1536 ...`,
# `RMS_NORM+MUL+[SET_ROWS,x] RMS_NORM(3072,2,1,1)`; the pinned build's are one op's name (`MUL_MAT_ID_MUL MUL_MAT_ID_VEC ...`)
_FUSION_PLUS = re.compile(r"[A-Z][A-Z0-9_]*(?:\+(?:[A-Z][A-Z0-9_]*|\[[A-Z0-9_,a-z]*\]))+$")
_M_ROWS = re.compile(r"\bm=(\d+)")
_N_ROWS = re.compile(r"\bn=(\d+)")
_DRAFTER_START = "common_speculative_init_result"  # the line llama-server prints when it makes a drafter's context


def _float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def split_name(name: str) -> tuple:
    """(fusion, op) of a node name of the logger: `[<FUSION> ]<OP>[ <details>]`. A fusion is the first word when it and the next word are
    both names of an op in capitals (`MUL_MAT_ID_MUL MUL_MAT_ID_VEC iq3_s m=2048 ...`, `RMS_NORM_MUL RMS_NORM(2048,4,1,1)`); `MUL_MAT_VEC q6_K
    ...` and `TOP_K K=64 ...` are ops alone. A barrier interval of the concurrent logger joins names with `, `: the first node's name is read."""
    first, _, rest = name.partition(" ")
    second = _OP_START.match(rest)
    if rest and (_OP.fullmatch(first) or _FUSION_PLUS.match(first)) and second:
        return first, second.group()
    found = _OP.match(name)
    return None, found.group() if found else first


def _close_block(block: dict) -> dict:
    entries = block["entries"]
    block["nodes"] = sum(entry["count"] for entry in entries)
    block["sum_us"] = round(sum(entry["total_us"] for entry in entries), 3)
    return block


def _vk_entry(line: str) -> dict | None:
    found = _VK_ENTRY.match(line)
    if not found:
        return None
    numbers = [_float(found.group(key)) for key in ("avg", "total")]
    gflops = _float(found.group("gflops")) if found.group("gflops") else None
    if None in numbers:
        return None
    name = found.group("name")
    fusion, op = split_name(name)
    return {"name": name, "count": int(found.group("count")), "avg_us": numbers[0], "total_us": numbers[1], "gflops": gflops,
            "fusion": fusion, "op": op}


def parse_vk_blocks(text: str) -> list[dict]:
    """The blocks of `Vulkan Timings:` in a log (llama-server's, with the logger's lines among its own), in order. Each is
    `{"line", "entries", "nodes", "total_us", "sum_us"}`: `line` the 1-based line where the record starts (the dashes above the header
    when they are there), `entries` one `{"name", "count", "avg_us", "total_us", "gflops", "fusion", "op"}` for each line of the block
    (`gflops` is `None` when the line has no GFLOPS/s), `nodes` the sum of the counts (graph nodes, not dispatches; barrier intervals in
    the concurrent mode), `total_us` the `Total time` line (`None` for a block that the log cut off, or that another header followed),
    `sum_us` the sum of the entries' totals. Numbers in exponent form are read. Lines that are not the logger's are ignored."""
    blocks: list = []
    current = None
    previous = ""
    for number, line in enumerate(text.splitlines(), 1):
        if line.rstrip() == _VK_HEADER:
            if current is not None:
                blocks.append(_close_block(current))
            current = {"line": number - 1 if previous.rstrip() == _VK_RULE else number, "entries": [], "total_us": None}
        elif current is not None:
            total = _VK_TOTAL.match(line)
            if total:
                current["total_us"] = _float(total.group(1))
                blocks.append(_close_block(current))
                current = None
            else:
                entry = _vk_entry(line)
                if entry:
                    current["entries"].append(entry)
        previous = line
    if current is not None:
        blocks.append(_close_block(current))
    return blocks


def _repeating(blocks: list) -> list:
    """The node totals seen at least REPEATS times among the last TAIL of `blocks`, in the order of their first appearance in `blocks`."""
    counts = Counter(block["nodes"] for block in blocks[-TAIL:])
    return [nodes for nodes in dict.fromkeys(block["nodes"] for block in blocks) if counts[nodes] >= REPEATS]


def _head_rows(block: dict) -> int:
    """The most rows (`m=`) of a matrix product in `block`: 0 when it has none. A concurrent block's names are joined by `, ` and each keeps its `m=`."""
    return max((int(rows) for entry in block["entries"] for rows in _M_ROWS.findall(entry["name"])), default=0)


def _round(group: list) -> dict:
    """The blocks of a step as one graph: the entries of the same name added, `line` the first block's, `splits` their number. The GFLOPS/s of a
    name that several blocks print is not added (it is the engine's own figure of one run of the op)."""
    merged: dict = {}
    for block in group:
        for entry in block["entries"]:
            found = merged.get(entry["name"])
            if found is None:
                merged[entry["name"]] = dict(entry, gflops=None if len(group) > 1 else entry["gflops"])
            else:
                found["count"] += entry["count"]
                found["total_us"] += entry["total_us"]
    for entry in merged.values():
        entry["avg_us"] = entry["total_us"] / entry["count"]
    graph = {"line": group[0]["line"], "entries": list(merged.values()), "total_us": round(sum(block["total_us"] for block in group), 3),
             "splits": len(group)}
    return _close_block(graph)


def _steps(blocks: list, warnings: list) -> tuple:
    """(graphs, bounds): what the summary reads of the complete `blocks` of the serial log. `graphs` are the blocks themselves and `bounds` is None, as
    a model that the card holds whole needs. Or, when the card runs a token in several graphs, `graphs` are the steps and `bounds` the
    `(first, last)` index in `blocks` of each.

    The scheduler cuts a token whose experts are on the CPU into splits, one block of the logger each, and the last holds the output head: a block
    with a matrix product of at least `HEAD_MIN_M` rows. The head block that the end of the log repeats (among the head blocks only: the last
    TAIL of them) and that has the most nodes is the verification's; when it is under `SPLIT_SHARE` of the nodes between the previous one and
    itself it closes a step of several splits, and a step is those blocks (the drafter's graphs of the step before it are in it, as the engine
    runs them in that order). Blocks after the last head are the start of a step that the log cut off, and are left out. A log with no head
    block is read block by block, with a warning."""
    heads = [block for block in blocks if _head_rows(block) >= HEAD_MIN_M]
    if blocks and not heads:
        warnings.append("no block holds the output head (a matrix product of at least %d rows): every block is read as a whole graph, so a model "
                        "with experts on the CPU would be described by one split" % HEAD_MIN_M)
        return blocks, None
    anchors = _repeating(heads)
    if not anchors:
        return blocks, None
    anchor = max(anchors)
    bounds: list = []
    first = 0
    for index, block in enumerate(blocks):
        if block["nodes"] == anchor and _head_rows(block) >= HEAD_MIN_M:
            bounds.append((first, index))
            first = index + 1
    sizes = [sum(block["nodes"] for block in blocks[start:end + 1]) for start, end in bounds]
    tail = Counter(sizes[-TAIL:])
    repeated = [size for size in dict.fromkeys(sizes) if tail[size] >= REPEATS]
    if not repeated or anchor >= SPLIT_SHARE * max(repeated):
        return blocks, None
    return [_round(blocks[start:end + 1]) for start, end in bounds], bounds


def _attention(blocks: list) -> dict | None:
    """The attention of a decode step at the longest text of the log, which is the one part of a step that grows with it: the entries that are read as the step (`_decode_graph`) are those of the median block, and most requests
    of a profile are short. `{"cells", "blocks", "total_us", "us", "entries"}`: the cells of the K/V cache that its widest node reads, the number of `blocks` of that length (the longest that REPEATS of them have), the time of
    their median, and of its nodes of attention the time and the entries (`{"name", "count", "total_us"}`, the largest first). None when no node of the step is one."""
    lengths: dict = {}
    for block in blocks:
        cells = max((int(found.group(5)) for found in (ATTENTION.search(entry["name"]) for entry in block["entries"]) if found), default=0)
        lengths.setdefault(cells, []).append(block)
    cells = max((each for each, same in lengths.items() if each and len(same) >= REPEATS), default=None)
    if cells is None:
        return None
    middle = statistics.median_low(block["total_us"] for block in lengths[cells])
    read = [block for block in lengths[cells] if block["total_us"] == middle][-1]
    entries = sorted((entry for entry in read["entries"] if ATTENTION.search(entry["name"])), key=lambda entry: (-entry["total_us"], entry["name"]))
    return {"cells": cells, "blocks": len(lengths[cells]), "total_us": middle, "us": round(sum(entry["total_us"] for entry in entries), 3),
            "entries": [{key: entry[key] for key in ("name", "count", "total_us")} for entry in entries]}


def _decode_graph(blocks: list, nodes: int) -> dict:
    same = [block for block in blocks if block["nodes"] == nodes]
    middle = statistics.median_low(block["total_us"] for block in same)
    read = [block for block in same if block["total_us"] == middle][-1]
    whole = read["sum_us"] or 1.0
    ranked = sorted(read["entries"], key=lambda entry: (-entry["total_us"], entry["name"]))
    fused: Counter = Counter()
    by_op: Counter = Counter()
    for entry in read["entries"]:
        by_op[entry["op"]] += entry["total_us"]
        if entry["fusion"]:
            fused[entry["fusion"]] += entry["count"]
    return {"nodes": nodes, "total_us": middle, "blocks": len(same), "line": read["line"],
            "top": [{"name": entry["name"], "count": entry["count"], "total_us": entry["total_us"], "share": round(entry["total_us"] / whole, 4)}
                    for entry in ranked[:TOP]],
            "fused": dict(sorted(fused.items(), key=lambda item: (-item[1], item[0]))),
            "by_op": {op: round(total / whole, 4) for op, total in sorted(by_op.items(), key=lambda item: (-item[1], item[0]))},
            "attention": _attention(same)}


def _cut_warning(count: int) -> str:
    return "1 block cut before its Total time line was left out" if count == 1 else "%d blocks cut before their Total time line were left out" % count


def _off_gpu(steps: list, cycle: list, wall: dict | None, warnings: list) -> dict | None:
    """The time of a step that is not on the card: `{"source", "step_ms", "gpu_ms", "off_gpu_ms", "share", "tokens_per_step"}`, or None with a warning
    that says why it is not known. The step's wall time is `wall["ms_per_token"]` times its tokens (`wall["tokens_per_step"]`, one when it is None and
    the log shows no drafter: `step_wall`). The card's time is the logger's `Total time` of the steps the log repeats, each kind of step as often as
    the log has it (a step that follows a draft and one that does not differ by the drafter's graphs). The logger's own waits are in the wall time and
    the logger's timestamps hold the card's waits for its inputs, so the difference is an estimate: the first cannot be told from the CPU's own work."""
    why = None
    if wall is None:
        why = "no eval time line in the log and no decode speed of the arm"
    elif wall.get("tokens_per_step") is None:
        why = "the decode speed of the arm gives the time of a token, and the tokens a step make are in the engine's draft counts, which the log has not"
    if why:
        warnings.append("time off the GPU not known: " + why)
        return None
    counts = Counter(step["nodes"] for step in steps)
    kinds = {nodes: statistics.median(step["total_us"] for step in steps if step["nodes"] == nodes) for nodes in cycle}
    gpu_ms = sum(counts[nodes] * total for nodes, total in kinds.items()) / sum(counts[nodes] for nodes in kinds) / 1000
    step_ms = wall["ms_per_token"] * wall["tokens_per_step"]
    off = {"source": wall["source"], "step_ms": round(step_ms, 3), "gpu_ms": round(gpu_ms, 3), "off_gpu_ms": round(step_ms - gpu_ms, 3),
           "share": round(1 - gpu_ms / step_ms, 4), "tokens_per_step": wall["tokens_per_step"]}
    if off["off_gpu_ms"] < 0:
        warnings.append("the GPU time of a step is larger than its wall time (%g ms against %g ms): the two figures do not belong to the same run" % (off["gpu_ms"], off["step_ms"]))
    return off


def vk_summary(perf_blocks: list, conc_blocks: list, wall: dict | None = None, conc_reaches: int | None = None) -> dict:
    """What the Vulkan logger says of a decode step, from the blocks of the serial log (`perf_blocks`) and of the concurrent one
    (`conc_blocks`): `{"blocks", "cycle", "decode", "barrier_intervals", "warnings"}`.

    The decode graph is the largest node total among those the end of the log repeats (seen at least 3 times among the last 30 blocks):
    the verification graph of a speculative round, the one-token graph without drafts. `decode` holds its `nodes`, the median `total_us`
    of its blocks, their number (`blocks`), the `line` of the block that took it (whose entries are read: those of another belong to another
    time, and with a long prompt before it the attention of the last one takes several times the median's), the 15 largest entries by time
    (`top`, each with its `share` of the block), the count of groups per fusion (`fused`), the share of the time of each op (`by_op`) and the
    attention of the same graph at the longest text of the log (`attention`, of another block: `_attention`).
    `cycle` is every node total the end repeats, in the order of its first appearance in the log (the MTP round of one draft:
    `[87, 2428, 77]`). `barrier_intervals` is the same graph's count in the concurrent log, or `None`. A block that the log cut off is
    left out. `decode` is `None`, with a warning, when no total repeats.

    A model with experts on the CPU runs a token in several graphs of the card (`_steps`): then a graph is a step, all its splits and the drafter's
    graphs next to them added (`nodes`, `total_us`, entries, `barrier_intervals`), `blocks` of `decode` the number of steps, and the summary has two
    keys more: `splits`, the blocks of the decode step, and `off_gpu`, how much of the wall time of a step is not on the card (`_off_gpu`; None when
    the wall time is not known). `wall` is `{"source", "ms_per_token", "tokens_per_step"}` (`step_wall`) or None. `conc_reaches` is the line of the serial log where the requests of the concurrent one end
    (`_conc_reaches`), None when both had the same."""
    warnings = []
    complete = [block for block in perf_blocks if block["total_us"] is not None]
    if len(complete) != len(perf_blocks):
        warnings.append(_cut_warning(len(perf_blocks) - len(complete)))
    graphs, bounds = _steps(complete, warnings)
    cycle = _repeating(graphs)
    decode = _decode_graph(graphs, max(cycle)) if cycle else None
    if decode is None:
        warnings.append("no graph repeats at least %d times in the last %d blocks: the log holds no steady decode" % (REPEATS, TAIL))
    conc_complete = [block for block in conc_blocks if block["total_us"] is not None]
    if bounds is None:
        conc_cycle = _repeating(conc_complete)
        barriers = max(conc_cycle) if conc_cycle else None
        if conc_blocks and not conc_cycle:
            warnings.append("no graph repeats at least %d times in the last %d concurrent blocks: barrier intervals not measured" % (REPEATS, TAIL))
    else:
        reached = len(complete) if conc_reaches is None else sum(block["line"] <= conc_reaches for block in complete)
        barriers = _paired_barriers(graphs, bounds, decode, reached, conc_complete, warnings)
    summary = {"blocks": len(complete), "cycle": cycle, "decode": decode, "barrier_intervals": barriers, "warnings": warnings}
    if bounds is not None and decode:
        summary["splits"] = [graph for graph in graphs if graph["nodes"] == decode["nodes"]][-1]["splits"]
        summary["off_gpu"] = _off_gpu(graphs, cycle, wall, warnings)
    return summary


def _paired_barriers(steps: list, bounds: list, decode: dict | None, serial_blocks: int, conc_complete: list, warnings: list) -> int | None:
    """The barrier intervals of the decode step of a model that runs in splits, from the concurrent log read against the serial log's steps. The
    concurrent logger prints a block only up to the last barrier of a graph: the nodes after it, the output head among them, are in no block, so the
    concurrent log has no head block to end a step with. The requests of the concurrent log are the first ones of the serial log (`companion_specs`), so its blocks are the same graphs in the same order as the first
    `serial_blocks` of the serial log, and the steps are cut out of it at the same places, when it has as many blocks; the intervals are the median over the steps that the serial log counts as the decode step. None, with a
    warning, when the logs do not pair, or None when there is no concurrent log."""
    if not conc_complete or decode is None:
        return None
    if len(conc_complete) != serial_blocks:
        warnings.append("concurrent log: it has %d blocks and the serial log %d for the same requests, so its steps cannot be cut out where the serial log's are: barrier "
                        "intervals not measured" % (len(conc_complete), serial_blocks))
        return None
    sizes = [sum(block["nodes"] for block in conc_complete[start:end + 1]) for (start, end), step in zip(bounds, steps) if end < serial_blocks and step["nodes"] == decode["nodes"]]
    if not sizes:
        warnings.append("concurrent log: no decode step is among its requests: barrier intervals not measured")
        return None
    return statistics.median_low(sizes)


def _conc_reaches(perf_text: str, conc_text: str) -> int | None:
    """The line of the serial log `perf_text` where the last request ends that the concurrent log `conc_text` has too, or None when it has them all: the engine writes a line of its own at the end of each request."""
    ends = [number for number, line in enumerate(perf_text.splitlines(), 1) if logs.LLAMA_EVAL.search(line)]
    made = sum(1 for _ in logs.LLAMA_EVAL.finditer(conc_text))
    return ends[made - 1] if 0 < made < len(ends) else None


def step_wall(engine: str, text: str, summary: dict) -> dict | None:
    """The wall time of a decode step of the arm that the log `text` belongs to, as `vk_summary` takes it: `{"source", "ms_per_token",
    "tokens_per_step"}`, or None when nothing gives it. The engine's own lines come first (`logs.parse`: the `eval time` of its requests, a token
    in `ms_per_token`, and the `draft acceptance` of them): a step makes its token and the drafts it accepts, so a log's steps are its eval tokens
    less its accepted drafts (`tokens_per_step` their ratio; one without a draft line). Then the arm's decode speed, `summary` of its result
    (`{workload: {"median": tok/s}}`): `tokens_per_step` is 1 only when the log shows no drafter at its start, else None. The loggers slow
    decode, so the time of a step is the logger run's own."""
    found = logs.parse(engine, text)
    tokens, speed = found.get("eval_tokens"), found.get("eval_tok_s")
    if tokens and speed:
        steps = tokens - found.get("draft_accepted", 0)
        return {"source": "the eval time lines of the engine's log", "ms_per_token": round(1000 / speed, 4), "tokens_per_step": round(tokens / steps, 4)}
    medians = [entry["median"] for entry in summary.values() if entry.get("median")]
    if medians:
        return {"source": "the arm's decode speed", "ms_per_token": round(1000 / statistics.median(medians), 4),
                "tokens_per_step": None if _DRAFTER_START in text else 1.0}
    return None


def round_graphs(blocks: list, summary: dict) -> list | None:
    """The graphs of the card that a decode step is made of, beside `vk_summary`'s: one `{"nodes", "total_us", "per_step"}` for each node total of its `cycle`, in that order, `total_us` the median of the
    complete blocks (`blocks`) with that total and `per_step` how many of them the log has for each verification graph (2 for a drafter that is asked twice before a verification). None for a step that the card
    runs in splits (its graph holds the drafter's already) and for a log with no steady decode."""
    if "splits" in summary or summary["decode"] is None:
        return None
    found = {nodes: [block["total_us"] for block in blocks if block["nodes"] == nodes] for nodes in summary["cycle"]}
    steps = len(found[summary["decode"]["nodes"]])
    return [{"nodes": nodes, "total_us": statistics.median(times), "per_step": round(len(times) / steps, 3)} for nodes, times in found.items()]


def read_graph(blocks: list, steps: list) -> dict | None:
    """Where the time of reading a whole micro-batch goes, from the complete `blocks` of the serial log: `{"chunk", "nodes", "blocks", "ms", "top": [{"name", "count", "ms", "share"}], "by_op": {op: share}}`. The graphs of a
    prompt are those that hold a matrix product of as many rows (`n=`) as one of `steps` (`numerics.read_steps`); they are grouped by those rows (`chunk`) and their nodes, and of the groups with `REPEATS` graphs or more the one that took the most time in all is read (the model's:
    the drafter reads the prompt too). The times and the counts are the means over the graphs of the group, `top` its `TOP` largest entries. None when no such group is there (no prompt filled its micro-batches), and for
    an engine that runs a token in splits (`_steps`): the time of a node holds the card's waits for the CPU's part there."""
    if _steps(blocks, [])[1] is not None:
        return None
    groups: dict = {}
    for block in blocks:
        rows = {int(found) for entry in block["entries"] if entry["op"].startswith("MUL_MAT") for found in _N_ROWS.findall(entry["name"])}
        if rows.intersection(steps):
            groups.setdefault((max(rows.intersection(steps)), block["nodes"]), []).append(block)
    groups = {kind: group for kind, group in groups.items() if len(group) >= REPEATS}
    if not groups:
        return None
    (chunk, nodes), group = max(groups.items(), key=lambda item: (sum(block["total_us"] for block in item[1]), item[0]))
    entries = _round(group)["entries"]
    whole, by_op = sum(entry["total_us"] for entry in entries) or 1.0, Counter()
    for entry in entries:
        by_op[entry["op"]] += entry["total_us"]
    ranked = sorted(entries, key=lambda entry: (-entry["total_us"], entry["name"]))
    return {"chunk": chunk, "nodes": nodes, "blocks": len(group), "ms": round(sum(block["total_us"] for block in group) / len(group) / 1000, 3),
            "top": [{"name": entry["name"], "count": round(entry["count"] / len(group), 2), "ms": round(entry["total_us"] / len(group) / 1000, 3), "share": round(entry["total_us"] / whole, 4)} for entry in ranked[:TOP]],
            "by_op": {op: round(total / whole, 4) for op, total in sorted(by_op.items(), key=lambda item: (-item[1], item[0]))}}


def decode_steps(requests: list) -> dict:
    """What the drafts gave, from the engine's own counts of the timed `requests` of an arm: `{workload: {"requests", "steps", "tokens", "drafts", "accepted"}}`, `tokens` and `drafts` a step (a step makes its
    token and the drafts that it accepts, so the steps are the tokens less the accepted drafts) and `accepted` the share of the drafts that were taken, None with no drafts. A workload whose requests have no
    count of the engine's is None."""
    sums: dict = {}
    for request in requests:
        if not request["timed"]:
            continue
        found = sums.setdefault(request["workload"], [0, 0, 0, 0])
        engine = request.get("engine") or {}
        if engine.get("eval_tokens"):
            for index, value in enumerate((1, engine["eval_tokens"], engine.get("draft_accepted", 0), engine.get("draft_generated", 0))):
                found[index] += value
    steps = {}
    for workload, (count, tokens, accepted, drafted) in sums.items():
        made = tokens - accepted
        steps[workload] = None if not count or made <= 0 else {"requests": count, "steps": made, "tokens": round(tokens / made, 3), "drafts": round(drafted / made, 3),
                                                              "accepted": round(accepted / drafted, 4) if drafted else None}
    return steps


# ------------------------------------------------------------------ Strata

_SNUM = r"(-?[0-9]+(?:\.[0-9]+)?)"  # `%.2f` prints "-0.00" for a small negative
_WINDOW_HEAD = re.compile(r"strata decode timing: (\d+) windows, avg T %s, %s tokens/window, %s ms/window" % (_SNUM, _SNUM, _SNUM))
# the pieces of the line, each read on its own so that a missing or renamed piece costs only itself (the serial format of generate.cpp and the
# pipelined one, which puts `adapt wait` and `join` at the end, are both read by these)
_WINDOW_PIECES = {
    "adapt_wait_ms": r"adapt wait %s", "verify_ms": r"verify %s \(", "gpu_wait_ms": r"GPU-reach wait %s", "host_ms": r"per-layer host %s",
    "plan_ms": r"\[plan %s", "actq_ms": r"actq %s", "jobs_ms": r"jobs %s", "cpu_ms": r"CPU %s\]", "stage_ms": r"\+ stage %s",
    "commit_ms": r"commit/emit %s", "draft_ms": r"\+ draft %s", "join_ms": r"join %s", "other_ms": r"\+ other %s",
}
_LAYER_PIECES = {"cpu_experts": r"CPU experts %s", "cpu_entries": r"\(%s entries\)", "vram_hits": r"VRAM hits %s", "pcie": r"PCIe %s"}
_SWAPS = r"%s swaps/window"
_COMPILED_WINDOW = {key: re.compile(pattern % _SNUM) for key, pattern in _WINDOW_PIECES.items()}
_COMPILED_LAYER = {key: re.compile(pattern % _SNUM) for key, pattern in _LAYER_PIECES.items()}
_COMPILED_SWAPS = re.compile(_SWAPS % _SNUM)
_STAGES_LINE = re.compile(r"strata decode GPU stages \(ms/window\):(?P<body>.*)\| total (?P<total>-?[0-9]+(?:\.[0-9]+)?) ms/window over "
                          r"(?P<windows>\d+) windows\s*$")
# one stage of the profile: a name (it holds spaces, `+`, `/` and parentheses) and its ms; a value is printed only when positive
_STAGE = re.compile(r"(?:^|\s)(\S.*?) (-?\d+\.\d+)(?=\s|$)")
WINDOW_FIELDS = ("avg_t", "tokens_per_window", "ms_per_window", *_WINDOW_PIECES, "swaps_per_window")
LAYER_FIELDS = tuple(_LAYER_PIECES)


def parse_strata_windows(text: str) -> list[dict]:
    """The `strata decode timing` lines of an engine log, one per request, in order, each as `{"line", "pipelined", "windows", "avg_t",
    "tokens_per_window", "ms_per_window"}` and the pieces the line has: `adapt_wait_ms`, `verify_ms`, `gpu_wait_ms`, `host_ms`, `plan_ms`,
    `actq_ms`, `jobs_ms`, `cpu_ms`, `stage_ms`, `commit_ms`, `draft_ms`, `join_ms`, `other_ms` (ms per window), `layer_window` (`cpu_experts`,
    `cpu_entries`, `vram_hits`, `pcie`, per layer and window) and `swaps_per_window`. Both formats of the line are read: the serial one
    (`= adapt wait ... + verify ...`) and the pipelined one (`= verify ...`, with `adapt wait` and `join` at the end), which has no `other`."""
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        head = _WINDOW_HEAD.search(line)
        if not head:
            continue
        window = {"line": number, "pipelined": " = adapt wait " not in line, "windows": int(head.group(1)), "avg_t": float(head.group(2)),
                  "tokens_per_window": float(head.group(3)), "ms_per_window": float(head.group(4))}
        for key, pattern in _COMPILED_WINDOW.items():
            piece = pattern.search(line, head.end())
            if piece:
                window[key] = float(piece.group(1))
        layer = {}
        for key, pattern in _COMPILED_LAYER.items():
            piece = pattern.search(line, head.end())
            if piece:
                layer[key] = float(piece.group(1))
        if layer:
            window["layer_window"] = layer
        swaps = _COMPILED_SWAPS.search(line, head.end())
        if swaps:
            window["swaps_per_window"] = float(swaps.group(1))
        found.append(window)
    return found


def parse_strata_stages(text: str) -> list[dict]:
    """The `strata decode GPU stages (ms/window)` lines (printed with STRATA_VERIFY_PROFILE and STRATA_DECODE_TIMING) as
    `{"windows", "total_ms", "gdn": {stage: ms}, "qsa": {stage: ms}}`: the milliseconds per window that the stages of the gated-delta-net layers
    and of the sparse-attention layers add up to over all the layers of that kind, by the stage's name (spaces inside kept, the leading
    spaces of the engine's own names stripped). A stage that took no time is not printed and not in the dict. The line of a second card
    (`stages, stage 1 (ms/window)`) is not read: it is not the first card's profile."""
    found = []
    for line in text.splitlines():
        match = _STAGES_LINE.search(line)
        if not match:
            continue
        sections = {"gdn": {}, "qsa": {}}
        for part in match.group("body").split("|"):
            part = part.strip()
            for kind, label in (("gdn", "GDN layers:"), ("qsa", "QSA layers:")):
                if part.startswith(label):
                    sections[kind] = {name.strip(): float(value) for name, value in _STAGE.findall(part[len(label):].strip())}
        found.append({"windows": int(match.group("windows")), "total_ms": float(match.group("total")), "gdn": sections["gdn"], "qsa": sections["qsa"]})
    return found


def _weighted(pairs: list) -> float | None:
    weight = sum(count for count, _ in pairs)
    return sum(count * value for count, value in pairs) / weight if weight else None


def _share(part, whole) -> float | None:
    return None if part is None or not whole else round(part / whole, 4)


def _stage_summary(stages: list) -> dict:
    """The profile lines of `stages` as one: each stage the mean over their windows (a line that did not print it counts 0)."""
    stages = [stage for stage in stages if stage["windows"] > 0]
    weight = sum(stage["windows"] for stage in stages)
    named = {(kind, name) for stage in stages for kind in ("gdn", "qsa") for name in stage[kind]}
    means = {key: sum(stage["windows"] * stage[key[0]].get(key[1], 0.0) for stage in stages) / weight for key in named} if weight else {}
    total = _weighted([(stage["windows"], stage["total_ms"]) for stage in stages])
    ranked = sorted(means.items(), key=lambda item: (-item[1], item[0]))[:STAGES_TOP]
    return {"stages": [{"kind": kind, "name": name, "ms": round(ms, 4), "share": _share(ms, total)} for (kind, name), ms in ranked],
            "stages_windows": weight, "stages_total_ms": None if total is None else round(total, 4)}


def strata_summary(windows: list, stages: list) -> dict:
    """What the engine says of a decode window, from the decode timing lines (`windows`, `parse_strata_windows`) and the GPU stages lines
    (`stages`, `parse_strata_stages`): `requests` (lines), `windows`, the mean of every field of a window weighted by the windows of each line
    (a field that no line has is absent), the shares of a window (`shares`: `gpu` the GPU-reach wait, `host` the per-layer host work and
    the staging, `draft`, `adapt` the adaptive tier's wait and join; each `None` when a part is missing), `ms_per_token`, the 12 largest
    `stages` (kind, name, ms per window, share of the profile), `stages_windows`, `stages_total_ms` and `warnings`. The parts of a window
    overlap, so the shares need not add to 1."""
    lines = [window for window in windows if window["windows"] > 0]
    summary: dict = {"requests": len(windows), "windows": sum(window["windows"] for window in windows)}
    for key in WINDOW_FIELDS:
        value = _weighted([(window["windows"], window[key]) for window in lines if key in window])
        if value is not None:
            summary[key] = round(value, 4)
    layer = {}
    for key in LAYER_FIELDS:
        value = _weighted([(window["windows"], window["layer_window"][key]) for window in lines if key in window.get("layer_window", {})])
        if value is not None:
            layer[key] = round(value, 4)
    if layer:
        summary["layer_window"] = layer
    window_ms = summary.get("ms_per_window")
    parts = {"gpu": summary.get("gpu_wait_ms"),
             "host": None if "host_ms" not in summary or "stage_ms" not in summary else summary["host_ms"] + summary["stage_ms"],
             "draft": summary.get("draft_ms"),
             "adapt": None if "adapt_wait_ms" not in summary or "join_ms" not in summary else summary["adapt_wait_ms"] + summary["join_ms"]}
    summary["shares"] = {key: _share(part, window_ms) for key, part in parts.items()}
    tokens = summary.get("tokens_per_window")
    summary["ms_per_token"] = None if not window_ms or not tokens else round(window_ms / tokens, 4)
    summary.update(_stage_summary(stages))
    summary["warnings"] = []
    if not lines:
        summary["warnings"].append("no `strata decode timing` line: the arm needs STRATA_DECODE_TIMING and a request that ran decode windows")
    if not summary["stages"]:
        summary["warnings"].append("no `strata decode GPU stages` line: STRATA_VERIFY_PROFILE prints it only with STRATA_DECODE_TIMING too")
    return summary


# ------------------------------------------------------------------ the plan

def companion_specs(base: arms.ArmSpec, workload_names: list, recorder: tuple | None = None) -> list:
    """The companions of the arm `base`: for each logger set of its engine (`COMPANIONS`), the arm itself (its options, `extra_argv`, `env`
    and `config_patch`) with the logger's variables added and `workload_names` as its workloads (the first of them for the companion `COUNTS`), named `<arm>-<suffix>`. For llama.cpp the
    variables go in the arm's `env` (they are llama-server's own environment). For `strata-q4` and `strata` they go in `config_patch`
    `<section>.env`, which reaches the engine (the run config's `env`): the engine reads them, and the arm's `env` reaches only the Python
    server. `strata-nemochonk` has two companions of another kind (`_nemochonk_companions`: `recorder` is the library of the kernel recorder and the directory its files go to).
    `base` is not changed. PhaseError (`NO_ANATOMY`) for an engine that has no logger."""
    if base.engine == nemoprofile.ENGINE:
        return _nemochonk_companions(base, workload_names, recorder)
    if base.engine not in COMPANIONS:
        raise phases.PhaseError(NO_ANATOMY % base.engine)
    specs = []
    for suffix, variables in COMPANIONS[base.engine]:
        spec = dataclasses.replace(copy.deepcopy(base), name="%s-%s" % (base.name, suffix), workloads=list(workload_names[:1] if suffix == COUNTS else workload_names))
        if logs.family(base.engine) == "llama":
            spec.env = {**spec.env, **variables}
        else:
            spec.config_patch = arms.patch_config(spec.config_patch or {}, {base.engine.replace("-", "_"): {"env": dict(variables)}})
        specs.append(spec)
    return specs


def _nemochonk_companions(base: arms.ArmSpec, workload_names: list, recorder: tuple | None) -> list:
    """The companions of a strata-nemochonk arm: `<arm>-timing` has the engine's `--step-times` (the extra arguments of its section of the configuration) and `<arm>-kprof` has it too and the
    kernel recorder, `LD_PRELOAD` of the library and `KPROF_OUT` the file of its records, both in the section's `env` (they are the engine's, not the Python server's). The base's arguments and
    environment stay. PhaseError without a `recorder`, `(library, directory)`."""
    if recorder is None:
        raise phases.PhaseError("the companion kprof needs the kernel recorder's library and the directory its records go to: `overgear.nemoprofile.kprof_library` builds the first")
    library, directory = recorder
    specs = []
    for suffix in nemoprofile.COMPANION_SUFFIXES:
        name = "%s-%s" % (base.name, suffix)
        patch: dict = {"extra_args": ["--step-times", str(nemoprofile.STEP_TIMES_EVERY)]}
        if suffix == "kprof":
            patch["env"] = {"LD_PRELOAD": library, "KPROF_OUT": os.path.join(directory, "%s.records" % name)}
        spec = dataclasses.replace(copy.deepcopy(base), name=name, workloads=list(workload_names))
        spec.config_patch = arms.patch_config(spec.config_patch or {}, {base.engine.replace("-", "_"): patch})
        specs.append(spec)
    return specs


def _workloads(asked: list | None, context: int, engine: str | None = None) -> list:
    if asked is None:
        return list(NEMOCHONK_WORKLOADS if engine == nemoprofile.ENGINE else DEFAULT_WORKLOADS)
    wanted = phases.resolve_workloads(asked, context)
    for name in wanted:
        if workloads.WORKLOADS[name].kind == workloads.PROBE:
            raise phases.PhaseError("workload %s is the exactness probe: a profile reads decode steps, `overgear exact` compares answers" % name)
    return wanted


def profile_dir(campaign: Campaign, sid: str = PROFILE_SID) -> str:
    """Where the report of the profile series `sid` and the records of the kernel recorder go: `<campaign>/profile/` for the phase's own (`PROFILE_SID`), `<campaign>/profile/<sid>/` for any
    other (`improve` profiles the base of each of its rounds)."""
    directory = os.path.join(campaign.dir, "profile")
    return directory if sid == PROFILE_SID else os.path.join(directory, sid)


def _plan_companions(campaign: Campaign, config: dict, base: arms.ArmSpec, workload_names: list | None, sid: str) -> list:
    """The companions of the arm `base` for the profile series `sid`, on `workload_names` (None: the engine's defaults). Nothing of the dossier is written; the library of the kernel
    recorder is built for a strata-nemochonk arm. PhaseError as `plan` says."""
    wanted = _workloads(workload_names, campaign.state["invariants"]["context"], base.engine)
    recorder = None
    if base.engine == nemoprofile.ENGINE:
        try:
            recorder = (nemoprofile.kprof_library(config, paths.lab_root(), print), os.path.join(profile_dir(campaign, sid), KPROF_DIR))
        except machine.MachineError as error:
            raise phases.PhaseError(str(error)) from None
    return companion_specs(dataclasses.replace(base, workloads=wanted), wanted, recorder)


def _make_recorder_dir(campaign: Campaign, engine: str, sid: str) -> None:
    if engine == nemoprofile.ENGINE:
        os.makedirs(os.path.join(profile_dir(campaign, sid), KPROF_DIR), exist_ok=True)


def companions(campaign: Campaign, config: dict, base: arms.ArmSpec, workload_names: list | None, sid: str) -> list:
    """The companions of `base` as the arms of a profile series `sid` that is not the phase's: what the caller makes the series of (a sweep with the rules `RULES` that judges nothing) and
    `report(campaign, sid)` reads. The directory of the kernel recorder's file is made."""
    specs = _plan_companions(campaign, config, base, workload_names, sid)
    _make_recorder_dir(campaign, base.engine, sid)
    return specs


def plan(campaign: Campaign, config: dict, arm_file: str, workload_names: list | None, root: str = "/", rule_overrides: dict | None = None) -> dict:
    """Phase 6. Make the series `profile` of the companions of the arm in `arm_file` (a JSON object with the fields of an `ArmSpec`; a
    `workloads` key in it is replaced) on `workload_names` (default `w1`), with the rules `RULES` and, over them, the `rule_overrides` that `--rule` gave
    (`rules.parse_overrides`: a model that needs more than the 900 s of `ready_timeout_s` to start asks for it), and submit its run as a job. Returns
    {"sid", "job", "arms", "workloads", "warnings"} (`warnings` as in `phases.confirm`).

    The model that drives the command is checked first (`handoff.refuse_own_driver`), then the engine of the arm (`NO_ANATOMY`), the
    series (`series.check`) and every companion against the registry and the matrix as the first hold will check it, all before the phase
    starts: a refusal leaves it pending and makes no series and no job. A series that exists already is refused. For a strata-nemochonk arm the library of the kernel recorder is
    built first (`nemoprofile.kprof_library`: a machine without hipcc refuses the phase), the workloads default to `NEMOCHONK_WORKLOADS` and the records go to `profile/kprof/`."""
    handoff.refuse_own_driver(campaign, config, os.environ)
    specs = _plan_companions(campaign, config, series.spec_file(arm_file, ["w1"], replace_workloads=True), workload_names, PROFILE_SID)
    wanted = specs[0].workloads
    overrides = {**RULES, **(rule_overrides or {})}
    series.check(campaign, PROFILE_SID, "sweep", specs, [], overrides)
    warned = phases.check_arms(config, specs, root, campaign)
    _make_recorder_dir(campaign, specs[0].engine, PROFILE_SID)
    campaign.start_phase("profile")
    sid = series.create(campaign, PROFILE_SID, "sweep", specs, [], overrides)
    job = jobs.submit(campaign, ["series", "run", campaign.state["slug"], sid])
    return {"sid": sid, "job": job, "arms": [spec.name for spec in specs], "workloads": wanted, "warnings": warned}


# ------------------------------------------------------------------ the report

def _arm_text(campaign: Campaign, name: str, engine: str, sid: str) -> str:
    """The log of the arm `name` of the series `sid`. For llama.cpp its `engine.log` whole (`vk_summary` reads the end of it). For a Strata engine the lines it wrote
    during the timed requests only, from the `log_spans` of the arm's `arm.json` (`_timed_text`): the first request of a fresh engine runs on an expert cache that
    has not adapted yet (in the profile of qwen4-q8-1m its stage line had the host waiting for the CPU 4.69 ms a window against 0.31 in the timed ones), the
    series' warm-up exists to keep it out, and the profile read every line of the log, that request's included: a stage total of 20.45 ms a window where the
    timed requests had 16.99, and a wait that was second in the table and is out of the first eight."""
    directory = os.path.join(campaign.dir, "series", sid, "arms", name)
    if logs.family(engine) == "strata":
        return _timed_text(directory, name)
    try:
        with open(os.path.join(directory, "engine.log"), encoding="utf-8", errors="replace") as stream:
            return stream.read()
    except OSError:
        return ""


def _timed_requests(directory: str, name: str) -> list:
    """The timed requests of the arm in `directory` with what the engine wrote, in `engine.log` and its own log under `state/logs/`, while each was answered: `[(the request's record,
    the bytes of each file that its `log_spans` name, joined)]` in the order of the requests. `[]` for an arm with no `arm.json` (it never ran), PhaseError for one whose requests do
    not say where their lines are (it was run before the arms recorded that: run the profile again)."""
    try:
        with open(os.path.join(directory, "arm.json"), encoding="utf-8") as stream:
            arm = json.load(stream)
    except OSError:
        return []
    except ValueError as error:
        raise phases.PhaseError("arm %s: arm.json is not JSON: %s" % (name, error)) from None
    found = []
    for record in arm["requests"]:
        if not record["timed"]:
            continue
        if "log_spans" not in record:
            raise phases.PhaseError("arm %s: its requests do not say where in the engine's log their lines are (`log_spans` of arm.json): it ran before the arms "
                                    "recorded that, so the warm-up cannot be left out of the profile: run the profile series again" % name)
        texts = []
        for relative, (first, last) in sorted(record["log_spans"].items()):
            try:
                with open(os.path.join(directory, relative), "rb") as stream:
                    stream.seek(first)
                    texts.append(stream.read(last - first).decode("utf-8", errors="replace"))
            except OSError:
                continue
        found.append((record, "\n".join(texts)))
    return found


def _timed_text(directory: str, name: str) -> str:
    """What the engine wrote while the timed requests of the arm in `directory` were answered (`_timed_requests`), the requests' texts joined."""
    return "\n".join(text for _, text in _timed_requests(directory, name))


def _companion_names(data: dict) -> tuple:
    """(the base arm's name, the engine, {suffix: companion name}) of a profile series; PhaseError when it is not one that `plan` or `companions` made."""
    engine = data["arms"][0]["engine"] if data.get("arms") else None
    suffixes = list(nemoprofile.COMPANION_SUFFIXES) if engine == nemoprofile.ENGINE else [suffix for suffix, _ in COMPANIONS.get(engine, [])]
    if not suffixes:
        raise phases.PhaseError("the series %s is not a profile: %s has no loggers" % (data["sid"], engine))
    base = data["order"][0][:-len(suffixes[0]) - 1]
    names = {suffix: "%s-%s" % (base, suffix) for suffix in suffixes}
    if data["order"] != list(names.values()):
        raise phases.PhaseError("the series %s is not the profile `overgear profile` makes: its arms are %s, not %s"
                                % (data["sid"], " ".join(data["order"]), " ".join(names.values())))
    return base, engine, names


def report_files(campaign: Campaign, sid: str = PROFILE_SID) -> tuple:
    """(PROFILE.json, PROFILE.md) of the profile series `sid`: the phase's first one is the file `next_step` looks for (`campaign.REPORT_STEPS`)."""
    json_path = os.path.join(profile_dir(campaign, sid), os.path.basename(REPORT_STEPS["profile"][0]))
    return json_path, os.path.join(os.path.dirname(json_path), "PROFILE.md")


def report(campaign: Campaign, sid: str = PROFILE_SID) -> dict:
    """Write PROFILE.json and PROFILE.md (`report_files`) from the logs of the profile series `sid` (the phase's unless another is named) and return the document:
    `{"arm", "engine", "llama" | "strata" | "nemochonk": the summary, "speed_note"}`. `arm` is the profiled arm, `llama` is `vk_summary` of the logs of the two
    companions of llama.cpp, `strata` is `strata_summary` of the window lines of the timing companion and the stage lines of the stages
    companion, `nemochonk` is `nemoprofile.profile_section` of the two companions of strata-nemochonk. A companion that failed is a warning of the summary, and the report is made from what the other one wrote. PhaseError while
    the series has no `RESULT.json` (`the profile series has not finished: <next step>`) or does not exist. The files may be written again."""
    slug = campaign.state["slug"]
    directory = os.path.join(campaign.dir, "series", sid)
    if not os.path.isfile(os.path.join(directory, "SERIES.json")):
        raise phases.PhaseError("there is no profile series: scripts/overgear %s" % COMMAND_LINES["profile"].format(slug=slug) if sid == PROFILE_SID else "there is no series %s" % sid)
    if not os.path.isfile(os.path.join(directory, "RESULT.json")):
        raise phases.PhaseError("the profile series has not finished: %s" % campaign.next_step() if sid == PROFILE_SID else "the series %s has not finished" % sid)
    base, engine, names = _companion_names(series.load(campaign, sid))
    with open(os.path.join(directory, "RESULT.json"), encoding="utf-8") as stream:
        result = json.load(stream)
    notes = []
    for name in names.values():
        arm = result["arms"].get(name)
        if arm is None:
            notes.append("arm %s has no result" % name)
        elif arm["failed"]:
            notes.append("arm %s failed: %s" % (name, arm["failed"]))
    if engine == nemoprofile.ENGINE:
        key, summary = "nemochonk", _nemochonk_section(campaign, names, sid)
    else:
        key, summary = _logger_summary(campaign, engine, names, result, sid)
    summary["warnings"] += notes
    doc = {"arm": base, "engine": engine, key: summary, "speed_note": speed_note(engine)}
    return _write_report(campaign, doc, sid)


def _nemochonk_arm(campaign: Campaign, name: str, sid: str) -> dict:
    """What a companion of strata-nemochonk wrote, as `nemoprofile.profile_section` takes it: `{"windows": {workload: [the `[nc] step times` windows printed while its timed requests were
    answered]}, "requests": [their records], "load": what the engine's own log says of its start (`logs.nc_load`; None when it never loaded)}`."""
    directory = os.path.join(campaign.dir, "series", sid, "arms", name)
    windows: dict = {}
    requests = []
    for record, text in _timed_requests(directory, name):
        requests.append(record)
        windows.setdefault(record["workload"], []).extend(logs.nc_step_times(text))
    state = ""
    try:
        for each in sorted(os.listdir(os.path.join(directory, "state", "logs"))):
            if each.startswith("strata-nemochonk-engine-"):
                with open(os.path.join(directory, "state", "logs", each), encoding="utf-8", errors="replace") as stream:
                    state = stream.read()
    except OSError:
        pass
    return {"windows": windows, "requests": requests, "load": logs.nc_load(state)}


def _model_params(campaign: Campaign) -> dict | None:
    """The parameters of the campaign's model as `classify` reads them from its header (`intake.json` names the file), None when they cannot be read."""
    try:
        with open(os.path.join(campaign.dir, "intake.json"), encoding="utf-8") as stream:
            path = json.load(stream)["model"]["path"]
        return classify.classify(path)["params"]
    except (OSError, ValueError, KeyError, TypeError, classify.Rejection):
        return None


def _nemochonk_section(campaign: Campaign, names: dict, sid: str) -> dict:
    """`PROFILE.json["nemochonk"]` from the logs of the two companions and the kernel recorder's file (`nemoprofile.profile_section`). The step, the reading and the card's memory are the timing
    companion's (the kprof companion's own timers are only what its records are compared with); a companion that did not load is left out. PhaseError when neither loaded."""
    timing, kprof = (_nemochonk_arm(campaign, names[suffix], sid) for suffix in nemoprofile.COMPANION_SUFFIXES)
    first = timing if timing["load"] else kprof
    if not first["load"]:
        raise phases.PhaseError("neither companion's log has the engine's load line (`[nc] Loaded in`): the engine did not load, so there is nothing to profile; run the profile again")
    warnings: list = []
    params = _model_params(campaign)
    if params is None:
        warnings.append("the model's header could not be read from intake.json: the K/V cache's share of the card's memory is not known")
    records = None
    if kprof["load"]:
        base = os.path.join(profile_dir(campaign, sid), KPROF_DIR, names["kprof"] + ".records")
        try:
            with open(base, "rb") as stream:
                data = stream.read()
            with open(base + ".names", encoding="utf-8") as stream:
                records = (data, stream.read())
        except OSError:
            warnings.append("the kernel recorder's file %s was not written: the card's kernels are not profiled" % base)
    section = nemoprofile.profile_section(timing=first, kprof=kprof if kprof["load"] and records else None, params=params, warnings=warnings, kprof_records=records)
    section["warnings"] = warnings
    return section


def _arm_record(directory: str) -> dict | None:
    """The `arm.json` in `directory`, None when there is none that can be read (an arm that never ran)."""
    try:
        with open(os.path.join(directory, "arm.json"), encoding="utf-8") as stream:
            found = json.load(stream)
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def _launch_of(record: dict, without: set = frozenset()) -> tuple:
    """What an arm started, for a comparison with another: its binary, its command line less the port (a free one is picked at each start) and the variables that the launch set less those of `without`."""
    argv = [word for at, word in enumerate(record.get("argv") or []) if word != "--port" and (at == 0 or record["argv"][at - 1] != "--port")]
    return record.get("binary_sha256"), argv, {name: value for name, value in (record.get("env_set") or {}).items() if name not in without}


def _base_read(campaign: Campaign, sid: str, name: str, record: dict, ubatch: int) -> dict | None:
    """How the profiled arm's start reads a prompt (`nemoprofile.read_summary`, a chunk being the engine's micro-batch), with `from`, the `<sid>/<arm>` it was seen in, and `logger`, whether the logger was on. The
    logger slows the engine, so the newest arm of the campaign that ran the same launch without it (the same binary, command line and variables) and read a prompt cold is the source; without one it is the
    companion `name` of the profile series `sid` itself. None when neither read a prompt cold."""
    launch, root, found = _launch_of(record, _VULKAN_VARIABLES), os.path.join(campaign.dir, "series"), []
    for other in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        arms_dir = os.path.join(root, other, "arms")
        for arm in sorted(os.listdir(arms_dir)) if os.path.isdir(arms_dir) else []:
            each = _arm_record(os.path.join(arms_dir, arm))
            if each is not None and not each.get("failed") and _launch_of(each) == launch and nemoprofile.read_summary(each.get("requests") or [], ubatch):
                found.append((each.get("started") or "", "%s/%s" % (other, arm), each["requests"]))
    if found:
        _, source, requests = max(found, key=lambda each: each[:2])
        return {**nemoprofile.read_summary(requests, ubatch), "from": source, "logger": False}
    own = nemoprofile.read_summary(record.get("requests") or [], ubatch)
    return None if own is None else {**own, "from": "%s/%s" % (sid, name), "logger": True}


def _drafters(campaign: Campaign, engine: str, program: str) -> dict:
    """What the model can draft with, whatever the profiled start used: `{"mtp": whether its file holds an MTP head, "dflash2": {"path", "block_size"} of the DFlash2 drafter that the launcher would find for it
    (`firemine.dflash2.find`) or None (a DSpark one is the default of the model it fits, and no finding offers it), "arch": its GGUF architecture, "list": the draft vocabulary of its tokenizer (`matrix.mtp_draft_vocab`) or None, "patched": whether the engine's
    build has firemine's patches, "reads_list": whether the build of the server `program` drafts among a list for that architecture, None when it does not say (`firemine.engines.llama.draft_architectures`)}`. The last
    four are None for a model whose file cannot be read."""
    found: dict = {"mtp": False, "dflash2": None, "arch": None, "list": None, "patched": None, "reads_list": None}
    try:
        with open(os.path.join(campaign.dir, "intake.json"), encoding="utf-8") as stream:
            model = json.load(stream)["model"]
        found["mtp"] = bool(model.get("mtp"))
        descriptor, config = classify.classify(model["path"]), firemine_config.load()
        drafter, _ = dflash2.find(descriptor, config.get("models_dir"), dflash2.DFLASH2)
    except (OSError, ValueError, KeyError, TypeError, classify.Rejection, firemine_config.ConfigError):
        return found
    if drafter is not None:
        found["dflash2"] = {"path": drafter["path"], "block_size": drafter["block_size"]}
    listed, patched = matrix.mtp_draft_vocab(descriptor), config["llama"].get(engine, {}).get("patched", True)
    among = llama.draft_architectures(program, patched)
    found.update(arch=descriptor["arch"], list=listed["path"] if listed else None, patched=patched, reads_list=None if among is None else descriptor["arch"] in among)
    return found


_THREADS = re.compile(r"\bn_threads = (\d+)")


def _llama_facts(campaign: Campaign, engine: str, name: str, sid: str, text: str, blocks: list, summary: dict) -> dict:
    """What `overgear.llamafindings` reads beside the decode graph: `graphs` (`round_graphs`), `start` (how the engine was started: the `program`, `options`, the `flags` of its command line, the `env` that the launch set less the
    logger's, the `ubatch` and the CPU `threads`), `workloads` (`decode_steps`), `prompts` (the longest of each workload), `read` (`_base_read`), `read_graph` (where the time of a reading goes: `read_graph`), `memory` (the card's and the RAM's, in bytes) and `drafters`
    (`_drafters`). The start and what follows from the requests are None or empty for a companion that left no record."""
    record = _arm_record(os.path.join(campaign.dir, "series", sid, "arms", name))
    facts: dict = {"graphs": round_graphs(blocks, summary), "start": None, "workloads": {}, "prompts": {}, "read": None, "read_graph": None, "memory": None,
                   "drafters": _drafters(campaign, engine, record["argv"][0] if record and record.get("argv") else "")}
    if record is None or not record.get("argv"):
        return facts
    flags = changes.start_flags(record["argv"])
    flags.pop("--port", None)
    ubatch = int(flags.get("-ub", matrix.LLAMA_UBATCHES[0]))
    threads = _THREADS.search(text)
    facts["start"] = {"program": record["argv"][0], "options": dict(record.get("options") or {}), "flags": flags, "env": {key: value for key, value in (record.get("env_set") or {}).items() if key not in _VULKAN_VARIABLES}, "ubatch": ubatch,
                      "threads": int(threads.group(1)) if threads else int(flags["-t"]) if "-t" in flags else None}
    facts["workloads"], facts["prompts"] = decode_steps(record["requests"]), nemoprofile.prompts(record["requests"])
    facts["read"], facts["read_graph"] = _base_read(campaign, sid, name, record, ubatch), read_graph(blocks, numerics.read_steps(ubatch, facts["start"]["env"]))
    facts["memory"] = {key: record.get(key) for key in ("vram_before", "vram_ready", "gtt_ready", "mem_available_min")}
    return facts


def _logger_summary(campaign: Campaign, engine: str, names: dict, result: dict, sid: str) -> tuple:
    """(`"llama"` or `"strata"`, the summary) of the logs of the companions of an engine whose loggers print blocks and windows."""
    text = {suffix: _arm_text(campaign, name, engine, sid) for suffix, name in names.items()}
    if logs.family(engine) == "llama":
        wall = step_wall(engine, text["perf"], (result["arms"].get(names["perf"]) or {}).get("summary") or {})
        blocks = parse_vk_blocks(text["perf"])
        summary = vk_summary(blocks, parse_vk_blocks(text["conc"]), wall, _conc_reaches(text["perf"], text["conc"]))
        return "llama", {**summary, **_llama_facts(campaign, engine, names["perf"], sid, text["perf"], [block for block in blocks if block["total_us"] is not None], summary)}
    return "strata", strata_summary(parse_strata_windows(text["timing"]), parse_strata_stages(text["stages"]))


def plain(campaign: Campaign, sid: str, source: str, spec: arms.ArmSpec) -> dict:
    """Write PROFILE.json and PROFILE.md of the start `spec` of an engine that has no logger, and return the document: its section `plain` is `{"start": {"flags", "options", "env"}, "from": source, "warnings"}`, and
    nothing in it is timed. `source` is the `<sid>/<arm>` of the campaign that ran the start; `sid` only names where the report goes. The start is that arm's record (its options, its command line, the variables that its
    launch set) with the words and the variables of the arm itself over it: a Strata engine gets those through a file, and its command line does not show them. PhaseError when the arm left no record."""
    series_id, _, name = source.partition("/")
    record = _arm_record(os.path.join(campaign.dir, "series", series_id, "arms", name))
    if record is None or not record.get("argv"):
        raise phases.PhaseError("the arm %s left no record of its start" % source)
    flags = {**changes.start_flags(record["argv"]), **changes.start_flags(["", *changes.engine_args(spec)])}
    flags.pop("--port", None)
    start = {"options": dict(record.get("options") or {}), "flags": flags, "env": {**(record.get("env_set") or {}), **changes.engine_env(spec)}}
    return _write_report(campaign, {"arm": name, "engine": spec.engine, "plain": {"start": start, "from": source, "warnings": []}, "speed_note": PLAIN_NOTE}, sid)


def _write_report(campaign: Campaign, doc: dict, sid: str) -> dict:
    """Write PROFILE.json and PROFILE.md of `doc` and the journal's lines of it; return `doc`."""
    json_path, markdown_path = report_files(campaign, sid)
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    fsio.write_json(json_path, doc)
    with open(markdown_path, "w", encoding="utf-8") as stream:
        stream.write(markdown(doc))
    campaign.journal("profile", "\n".join(summary_lines(doc) + ["file: %s" % json_path]))
    return doc


# ------------------------------------------------------------------ the text of the report

def _percent(share) -> str:
    return "-" if share is None else "%.1f %%" % (share * 100)


def summary_lines(doc: dict) -> list:
    """The few lines of a report that the journal keeps."""
    head = "profile of %s (%s)" % (doc["arm"], doc["engine"])
    if "nemochonk" in doc:
        return _nemochonk_lines(head, doc["nemochonk"]) + ["warning: " + warning for warning in doc["nemochonk"]["warnings"]]
    if "plain" in doc:
        return ["%s: no logger, the start is that of %s" % (head, doc["plain"]["from"])] + ["warning: " + warning for warning in doc["plain"]["warnings"]]
    if "llama" in doc:
        summary = doc["llama"]
        decode = summary["decode"]
        if decode is None:
            return [head + ": no steady decode graph in the logs"]
        lines = ["%s: decode graph %d nodes, median Total time %g us (logger time, not a speed); barrier intervals %s"
                 % (head, decode["nodes"], decode["total_us"], summary["barrier_intervals"] if summary["barrier_intervals"] is not None else "not measured"),
                 "largest: " + "; ".join("%s %s" % (entry["name"], _percent(entry["share"])) for entry in decode["top"][:3])]
        if "splits" in summary:
            lines.append("a step is %d splits of the card; %s" % (summary["splits"], _off_gpu_text(summary["off_gpu"])))
    else:
        summary = doc["strata"]
        shares = summary["shares"]
        lines = ["%s: %d windows, %s ms/window (%s ms/token): GPU-reach wait %s, host and staging %s, draft %s, adapt %s"
                 % (head, summary["windows"], summary.get("ms_per_window", "-"), "%.2f" % summary["ms_per_token"] if summary["ms_per_token"] is not None else "-",
                    _percent(shares["gpu"]), _percent(shares["host"]), _percent(shares["draft"]), _percent(shares["adapt"]))]
        if summary["stages"]:
            lines.append("largest stages: " + "; ".join("%s %s %s ms" % (entry["kind"], entry["name"], entry["ms"]) for entry in summary["stages"][:3]))
    return lines + ["warning: " + warning for warning in summary["warnings"]]


def _nemochonk_lines(head: str, section: dict) -> list:
    """The journal's lines of a strata-nemochonk profile: the step, the card and the reading."""
    step = section["step"]
    if step is None:
        lines = ["%s: no window of the engine's step timers could be trusted" % head]
    else:
        parts = step["parts"]
        lines = ["%s: %.1f ms a step, %.2f tokens (%d windows, %d left out for a prompt and %d for a stall): drafts %.1f, router wait %.1f, CPU wait %.1f, head %.1f ms"
                 % (head, step["ms"], step["tokens"], step["windows"], step["left_out"]["prompt"], step["left_out"]["stall"], parts["draft"], parts["router_wait"],
                    parts["cpu_wait"], parts["head"])]
    card = section["card"]
    if card is not None:
        lines.append("the card: %.1f ms of kernels in %.0f launches a step; gaps under 10 us %.1f ms, waits over 50 us %.1f ms" % (card["kernel_ms"], card["launches"],
                                                                                                                       section["gaps"]["under_10us"]["ms"], section["gaps"]["over_50us"]["ms"]))
    chunk = section["read_card"]
    if chunk is not None:
        lines.append("the card, reading: %.0f ms of kernels in %.0f launches a chunk; gaps under 10 us %.0f ms, waits over 1 ms %.0f ms" % (
            chunk["kernel_ms"], chunk["launches"], section["read_card"]["gaps"]["under_10us"]["ms"], section["read_card"]["gaps"]["over_1ms"]["ms"]))
    if section["read"] is not None:
        lines.append("reading: %.0f tok/s (a chunk of %d tokens in %.0f ms)" % (section["read"]["tok_s"], section["read"]["chunk"], section["read"]["chunk_ms"]))
    return lines


def _off_gpu_text(off: dict | None) -> str:
    if off is None:
        return "the part of a step that is not on the GPU: not known"
    return ("%.1f ms of a step of %.1f ms are not on the GPU (%s; GPU %.1f ms, from %s, %s tokens a step)"
            % (off["off_gpu_ms"], off["step_ms"], _percent(off["share"]), off["gpu_ms"], off["source"], off["tokens_per_step"]))


def _vk_markdown(summary: dict) -> list:
    decode = summary["decode"]
    lines = ["Counts are graph nodes of the Vulkan logger (a fusion group is one node), nodes, not dispatches: the stock logger prints no barrier and an "
             "MMVQ mat-vec quantizes its input inside its own node. Barrier intervals are the groups of the logger's concurrent mode. The loggers "
             "wait for the GPU after every graph, and no stock llama.cpp output splits host time from GPU time: "
             + ("the only figure of it here is the difference named under the decode graph." if "splits" in summary else "this report gives no such number."),
             ""]
    if decode is None:
        return lines + ["No steady decode graph was found in the logs.", ""]
    barriers = summary["barrier_intervals"]
    lines += ["## Decode graph", "",
              "- nodes of the graph: %d; median Total time %g us over %d blocks (the block of that time is at line %d of the arm's log)"
              % (decode["nodes"], decode["total_us"], decode["blocks"], decode["line"]),
              "- the cycle the end of the log repeats, in nodes: %s" % " ".join(str(nodes) for nodes in summary["cycle"]),
              "- barrier intervals of the concurrent logger: %s" % (barriers if barriers is not None else "not measured")]
    if "splits" in summary:
        lines += ["- splits: %d. The card runs a step in that many graphs (a block of the logger each), with the CPU's part of the layers between "
                  "them, so this graph is the step: its nodes, entries, times and shares add the splits and the drafter's graphs that run between "
                  "two verifications, and `blocks` above counts steps" % summary["splits"],
                  "- " + _off_gpu_text(summary["off_gpu"]),
                  "  (the wall time of a step is the logger run's own, from the engine's eval time lines; the GPU time is the logger's `Total time`, "
                  "timestamps that also hold the card's waits for its inputs, so what is left is the CPU's work, the copies between the backends "
                  "and the loggers' waits, not told apart)"]
    lines += ["", "### Largest entries", ""]
    lines += markdown_table(["Entry", "Count", "Total us", "Share"], [(entry["name"], entry["count"], entry["total_us"], _percent(entry["share"]))
                                                             for entry in decode["top"]])
    lines += ["", "### Fused groups", ""] + markdown_table(["Fusion", "Count"], list(decode["fused"].items()))
    lines += ["", "### Time by op (the largest %d; PROFILE.json has them all)" % OPS_SHOWN, ""]
    lines += markdown_table(["Op", "Share"], [(op, _percent(share)) for op, share in list(decode["by_op"].items())[:OPS_SHOWN]])
    return lines + _requests_markdown(summary) + [""]


def _requests_markdown(summary: dict) -> list:
    """What the requests of a llama.cpp profile did: the drafter's graphs, the drafts by workload and the reading of a prompt."""
    lines: list = []
    others = [each for each in summary.get("graphs") or [] if each["nodes"] != summary["decode"]["nodes"]]
    steps = {name: each for name, each in (summary.get("workloads") or {}).items() if each is not None}
    if others or steps:
        lines += ["", "## Drafts", ""]
    if others:
        lines += ["The drafter's graphs of a step: %s." % ", ".join("%g of %d nodes, %g us each" % (each["per_step"], each["nodes"], each["total_us"]) for each in others), ""]
    if steps:
        lines += markdown_table(["Workload", "tokens a step", "drafts a step", "accepted"], [(name, each["tokens"], each["drafts"], _percent(each["accepted"])) for name, each in steps.items()])
    read = summary.get("read")
    if read:
        lines += ["", "## Reading", "", "A prompt is read cold at %g tok/s in arm %s (%s): %d tokens, a micro-batch, take %s ms." % (
            read["tok_s"], read["from"], "the logger was on, which slows it" if read["logger"] else "no logger", read["chunk"], read["chunk_ms"])]
    graph = summary.get("read_graph")
    if graph:
        lines += ["", "## The reading of a prompt", "", "The graph of %d tokens by the logger, which waits after every node: %d nodes, %g ms, the mean of %d graphs. Read the shares, not the time." % (graph["chunk"], graph["nodes"], graph["ms"], graph["blocks"]), ""]
        lines += markdown_table(["Entry", "Count", "ms", "Share"], [(entry["name"], "%g" % entry["count"], entry["ms"], _percent(entry["share"])) for entry in graph["top"]])
        lines += ["", "By op: " + ", ".join("%s %s" % (op, _percent(share)) for op, share in list(graph["by_op"].items())[:OPS_SHOWN]) + "."]
    elif read:
        lines += ["", "No graph of a whole micro-batch repeats %d times in the log, or the card runs a token in splits: nothing here says where that time goes." % REPEATS]
    return lines


def _strata_markdown(summary: dict) -> list:
    shares = summary["shares"]
    lines = ["The window split is the engine's own (`STRATA_DECODE_TIMING`), read from the arm that has no `STRATA_VERIFY_PROFILE`. The GPU stages "
             "come from the arm that has it: a different program (it turns fusions off), so read their proportions only. The parts of a window "
             "overlap: read each share on its own and do not add them.", ""]
    if not summary["windows"]:
        lines += ["No decode timing line was found in the logs."]  # the stages of the other arm are still reported
    else:
        lines += ["## Window", "",
                  "%d windows in %d request%s: avg T %s, %s tokens per window, %s ms per window, %s ms per token."
                  % (summary["windows"], summary["requests"], "" if summary["requests"] == 1 else "s", summary.get("avg_t", "-"),
                     summary.get("tokens_per_window", "-"), summary.get("ms_per_window", "-"),
                     "%.2f" % summary["ms_per_token"] if summary["ms_per_token"] is not None else "-"),
                  ""]
        lines += markdown_table(["Part", "ms per window", "Share"], [
            ("GPU-reach wait", summary.get("gpu_wait_ms", "-"), _percent(shares["gpu"])),
            ("per-layer host + staging", "%s + %s" % (summary.get("host_ms", "-"), summary.get("stage_ms", "-")), _percent(shares["host"])),
            ("draft", summary.get("draft_ms", "-"), _percent(shares["draft"])),
            ("adapt wait + join", "%s + %s" % (summary.get("adapt_wait_ms", "-"), summary.get("join_ms", "-")), _percent(shares["adapt"]))])
    if summary["stages"]:
        lines += ["", "## GPU stages (STRATA_VERIFY_PROFILE)", "",
                  "%g ms per window over %d windows; the largest stages, summed over the layers of their kind:" % (summary["stages_total_ms"], summary["stages_windows"]), ""]
        lines += markdown_table(["Layers", "Stage", "ms per window", "Share"], [(entry["kind"], entry["name"], entry["ms"], _percent(entry["share"]))
                                                                        for entry in summary["stages"]])
    return lines + [""]


def _nemochonk_markdown(section: dict) -> list:
    lines = ["The step is the engine's own timers (`--step-times 64`) of the companion that has nothing else on, a window counting its steps and a workload its tokens. A window whose waits are "
             "longer than the part they belong to holds a prompt, and one whose part took three times the others' is a stall: both are left out and counted. The card's kernels, launches "
             "and gaps are the kernel recorder's, from the second companion; they are of the decode window of the whole run, and its step is a pass of the trunk, the launches of one kernel over the recurrent layers. "
             "The reading's are of the slots in which its kernels last, all the cold reads of the run (the file has no mark of the request a kernel belongs to), and a chunk is the launches of "
             "one expert kernel over the MoE layers.", ""]
    start = section["start"]
    lines += ["## Start", "",
              "CPU expert kernels: %s; %d threads; promote %d, heat %s; K/V %s, chunk %d; context %s, %s; the drafts read %s." % (
                  ", ".join("%s %s" % item for item in section["isa"].items()), section["threads"], section["promote"], section["heat"], section["kv"],
                  section["chunk"], start["ctx"], "elastic from %s tokens" % start["kv_init"] if start["elastic"] else "all reserved",
                  "%d of %d rows of the LM head (%.0f MiB)" % (start["draft_rows"]["rows"], start["draft_rows"]["vocab"], start["draft_rows"]["mib"]) if start["draft_rows"] else "the whole LM head"),
              ""]
    rows = []
    for name, step in [("all", section["step"]), *section["workloads"].items()]:
        if step is None:
            rows.append((name, "-", "-", "-", "-", "-", "-", "-", "-", "-", "no window"))
            continue
        parts = step["parts"]
        rows.append((name, step["ms"], step["tokens"], step["drafts"], parts["draft"], parts["router_wait"], parts["cpu_wait"], parts["routing"] + parts["rest"], parts["head"],
                     "%s / %s" % (step["experts_card"], step["experts_cpu"]), "%d (left out: %d prompt, %d stall)" % (step["windows"], step["left_out"]["prompt"], step["left_out"]["stall"])))
    lines += ["## Decode step (ms)", ""]
    lines += markdown_table(["Workload", "step", "tokens", "drafts", "draft", "router wait", "CPU wait", "host", "head", "experts card / CPU", "windows"], rows)
    if section["read"] is not None:
        read = section["read"]
        lines += ["", "## Reading", "", "%.0f tok/s over %d requests (%d tokens): a chunk of %s tokens takes %s ms." % (read["tok_s"], read["requests"], read["tokens"], read["chunk"], read["chunk_ms"]),
                  "", "### Prompts read cold, by workload", ""]
        lines += markdown_table(["Workload", "requests", "tokens", "tok/s", "longest prompt"], [(name, each["requests"], each["tokens"], each["tok_s"], each["longest"]) for name, each in read["workloads"].items()])
    vram = section["vram"]
    lines += ["", "## The card's memory (GiB)", "",
              "dense %s, K/V cache reserved %s (%s tokens%s), scratch %s, experts %s (%d of %d slots a MoE layer)." % (
                  vram["dense"], vram["context"], vram["context_tokens"], ", elastic" if vram["elastic"] else "", vram["scratch"], vram["experts"], vram["slots"], vram["slots_total"])]
    longest = ", ".join("%s %d" % (name, found["max"]) for name, found in section["prompts"].items())
    lines += ["", "The longest prompt of each workload, in tokens: %s." % (longest or "none")]
    if section["card"] is not None:
        card = section["card"]
        lines += ["", "## The card", "",
                  "%.1f steps in a decode window of %.1f s (%d slots; %.1f s idle between steps are not counted): %.1f ms of kernels and %.0f launches a step; the records add up to %s ms a step "
                  "and the timers of the same run say %s." % (card["steps"], card["window_s"], card["slots"], card["idle_s"], card["kernel_ms"], card["launches"], card["step_ms"], card["timers_ms"]),
                  "", "### Largest kernels (a step)", ""]
        lines += markdown_table(["Kernel", "ms", "launches"], [(each["name"], each["ms"], each["launches"]) for each in section["kernels"][:12]])
        lines += ["", "### Gaps between kernels (a step)", ""]
        lines += markdown_table(["Gap", "ms", "count"], [(name, each["ms"], each["count"]) for name, each in section["gaps"].items()])
    if section["read_card"] is not None:
        chunk = section["read_card"]
        lines += ["", "## The card, reading", "",
                  "%.1f chunks in a reading window of %.1f s (%d slots; %.1f s idle between requests are not counted): %.1f ms of kernels and %.0f launches a chunk; a chunk takes %.1f ms on the queue." % (
                      chunk["chunks"], chunk["window_s"], chunk["slots"], chunk["idle_s"], chunk["kernel_ms"], chunk["launches"], chunk["chunk_ms"]),
                  "", "### Largest kernels (a chunk)", ""]
        lines += markdown_table(["Kernel", "ms", "launches"], [(each["name"], each["ms"], each["launches"]) for each in chunk["kernels"][:12]])
        lines += ["", "### Gaps between kernels (a chunk)", ""]
        lines += markdown_table(["Gap", "ms", "count"], [(name, each["ms"], each["count"]) for name, each in chunk["gaps"].items()])
    return lines + [""]


def _plain_markdown(section: dict) -> list:
    start = section["start"]
    rows = [[kind, "`%s`" % name, "`%s`" % value] for kind, held in (("option", start["options"]), ("flag", start["flags"]), ("variable", start["env"])) for name, value in held.items()]
    return ["## The start", "", "As the arm `%s` ran it." % section["from"], "", *markdown_table(["what", "name", "value"], rows), ""]


def markdown(doc: dict) -> str:
    """PROFILE.md: the report in words and tables."""
    lines = ["# Profile of %s (%s)" % (doc["arm"], doc["engine"]), "", doc["speed_note"], ""]
    section, words = next((section, words) for section, words in (("llama", _vk_markdown), ("nemochonk", _nemochonk_markdown), ("plain", _plain_markdown), ("strata", _strata_markdown)) if section in doc)
    summary = doc[section]
    lines += words(summary)
    if summary["warnings"]:
        lines += ["## Warnings", ""] + ["- " + warning for warning in summary["warnings"]] + [""]
    return "\n".join(lines)


# ------------------------------------------------------------------ commands

def _cmd_profile(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    result = plan(campaign, firemine_config.load(), args.arm, phases.words(args.workloads), root=args.root, rule_overrides=series.rule_overrides(args))
    phases.created(campaign, result["sid"])
    print("workloads: %s" % " ".join(result["workloads"]))
    for arm, why in result["warnings"].items():
        print(phases.memory_warning("arm %s: %s" % (arm, why)))
    jobs.announce(campaign, result["job"])
    return 0


def _cmd_report(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    doc = report(campaign)
    print(markdown(doc))
    for path in report_files(campaign):
        print("file: %s" % path)
    print("next: %s" % campaign.next_step())
    return 0


def register(subparsers) -> None:
    profile_ = cli.add_command(subparsers, "profile", "phase 6: the arm with the loggers of its engine on, as a job",
                               cli.guarded(_cmd_profile, ERRORS))
    profile_.add_argument("slug")
    profile_.add_argument("--arm", required=True, metavar="arm.json", help="the arm to profile, a JSON object with the fields of an ArmSpec")
    profile_.add_argument("--workloads", help="comma-separated workloads (default: w1)")
    series.add_rule_option(profile_)
    profile_.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests

    report_ = cli.add_command(subparsers, "profile-report", "phase 6: read what the loggers wrote and write PROFILE.json and PROFILE.md",
                              cli.guarded(_cmd_report, ERRORS))
    report_.add_argument("slug")
