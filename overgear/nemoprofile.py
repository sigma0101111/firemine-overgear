"""`nemoprofile`: where the time of a decode step of strata-nemochonk goes.

The profile of strata-nemochonk is read from two runs of the engine that the profile phase makes of the arm that is profiled (`overgear.profile`, companions `timing` and `kprof`):

- the timers. The engine's `--step-times N` prints, every N drafted decode steps, the milliseconds a step takes and where they go (`logs.nc_step_times`): the drafts, the trunk's pass with
  the host's waits for the card's router and for the CPU's experts, the output head, and the experts that the pass computed on each side. The windows of one request are the lines that the
  engine printed while it answered, so that a workload has its own. `step_summary` is their mean, a window counting its steps, and `combine` the mean of the workloads, a workload counting
  its tokens. Two kinds of window are left out and counted: a window that holds a prompt (the first words of the timers counted the waits of a prompt's passes into the trunk's, so a wait
  that is longer than the part it is a part of cannot be a decode's; the build that came after counts only drafted steps and has none) and a window with a stall (a part that took more than
  three times what it takes in the others and five milliseconds more: the driver's pauses and the profiler's own flush). The waits of a log that is all prompt cannot be trusted, and
  the summary is then None with a warning, not a figure;
- the kernels. `native/kprof.cpp` is a library that is loaded into the engine (`LD_PRELOAD`) and writes every kernel and copy that the card ran with its begin and end (roctracer: the
  machine has no rocprof): `{u32 name, u32 queue, u64 begin_ns, u64 end_ns}` and a list of the names. `decode_window` takes the stretch of the file in which the card decodes, `kernel_profile`
  turns it into the kernels, the launches and the gaps of one step.

The decode window of a file of records is its slots (a quarter of a second) in which the busiest queue holds at least a quarter of the records of its busiest slot and is busy for at least
a third of the slot: a load makes many short kernels with the card idle, a prompt makes a thousand kernels a second where a decode makes forty thousand. A step of the window is a **pass of
the trunk**, whatever the tokens that it holds: the launches of the kernel that runs once in every recurrent layer of a pass (`STEP_ANCHORS`) over the recurrent layers of the model. The counts of
the engine's own log are not needed, and the window cannot hold a step too many for a pause between two requests. The experts' kernels do not count the passes: a pass that verifies drafts launches
the grouped ones and a pass of one token, whose drafts were all dropped, the batched ones, which the MTP block runs for each draft too. (The steps were the launches of the grouped kernel until
2026-12-21: on the four profiles of that day 28 to 43 % of the passes were not counted, and every figure `a step` was 1.39 to 1.75 times too large.) A pass is a step of the timers when every step
drafts (`--mtp-min-p`: within 2 % on three of those profiles); with `--mtp-adaptive` the engine also makes steps that draft nothing, which the timers leave out and the records hold: the two then differ (18.5 ms
and 24.0 on the fourth), and a warning says so.
A gap on the busiest queue is the time between a kernel's end and the next one's begin: under `LAUNCH_NS` it is the
price of a launch, over `WAIT_NS` the card waited (for the CPU's experts or the host), and one over `IDLE_NS` is the card idle between steps (between two requests), counted apart.

The reading of a prompt is the other stretch of the same file. A chunk of the engine's prefill makes kernels that last (60 to 180 microseconds on average, a decode's 12 to 19) and
there are few of them in a second, so the **reading window** is the slots in which the busiest queue's kernels average at least `READ_MEAN_NS` and the queue is busy for a tenth of the slot, and the
decode window is the slots whose kernels average less (the two windows never share a slot). A chunk is `moe_layers` launches of the kernel that runs once in each MoE layer of a chunk
(`READ_ANCHORS`: the engine's expert kernel of the second matrix, one launch a layer, and the matrix-unit kernel of the patch that carries the prompts' experts there, two launches a layer) that lasts at
least `READ_ANCHOR_NS`: a decode step's pass and a short prompt's launch the same kernels for a few microseconds, and are no chunk. The reading's kernels, launches and gaps are those of a
chunk, as the decode's are those of a step; a gap is `under_10us`, `10_to_50us`, `50us_to_1ms` or `over_1ms` (the card waited for the CPU's experts: a chunk's layer waits for them for
milliseconds), and one over `READ_IDLE_NS` is the card idle between two requests. A chunk that a prompt's tail makes is counted whole, so a chunk here is a little shorter than a full one.
**The recorder's file has no mark of the request that a kernel belongs to**: the kernels, the launches and the gaps are those of every cold read of the run (the warm-up's too), and what is
told apart by workload is the client's own (`read_summary`: the speed, the tokens and the longest prompt of each workload that read cold, and the positions, `spans`, that each read covered,
which the attention's arithmetic needs).

`profile_section` makes `PROFILE.json["nemochonk"]`; `overgear.findings` reads it.
"""

from __future__ import annotations

import os
import re
import statistics
import struct
from collections import Counter
from collections.abc import Callable

from firemine import matrix
from overgear import machine

ENGINE = "strata-nemochonk"
# The arm's companions: timers alone (the speed of the arm without a profiler's own cost) and timers with the kernel recorder.
COMPANION_SUFFIXES = ("timing", "kprof")
STEP_TIMES_EVERY = 64
# A window's waits cannot be longer than the part they are part of; the engine prints two decimals, so three of them may add 0.015 ms of rounding.
SLACK_MS = 0.03
# A part that takes more than STALL_FACTOR times the median of the windows' and STALL_MIN_MS more is a stall; with fewer windows than STALL_MIN_WINDOWS the median says nothing.
STALL_FACTOR = 3.0
STALL_MIN_MS = 5.0
STALL_MIN_WINDOWS = 5

# The record of kprof.cpp: u32 name, u32 queue, u64 begin_ns, u64 end_ns.
RECORD = struct.Struct("<IIQQ")
SLOT_S = 0.25
SLOT_SHARE = 0.25
SLOT_BUSY = 0.3
LAUNCH_NS = 10_000
WAIT_NS = 50_000
IDLE_NS = 10_000_000
KERNELS_SHOWN = 30
# The names that kprof.cpp gives the copies between the host and the card. It names every record that is not a kernel by HIP's command, in brackets: the others that a chunk has are
# `[CopyDeviceToDevice]` and `[FillBuffer]`, the card's own work, and `[Marker]`.
HOST_COPIES = ("[CopyHostToDevice]", "[CopyDeviceToHost]", "[CopyHostToDevice2D]", "[CopyDeviceToHost2D]")
# The kernels of which a recurrent layer launches one, once, in every pass of a decode, whatever its tokens: the fused launch of patch 0003, and the recurrence alone where that one does not take the build or the
# model's shapes. The first of them that a window has counts its passes. The MTP block, which a draft runs, has no recurrent layer.
STEP_ANCHORS = ("k_gdp_step", "k_gdp_recurrence_warp128x8", "k_gdp_recurrence_128x8")
# The decode's gap classes by the size at which each begins (a gap of nothing is no gap), and the reading's: the same, and a wait of a millisecond or more, which is the card waiting for the CPU's experts.
DECODE_GAPS = (("under_10us", 0), ("10_to_50us", LAUNCH_NS), ("over_50us", WAIT_NS))
READ_GAP_CLASSES = ("under_10us", "10_to_50us", "50us_to_1ms", "over_1ms")
READ_GAPS = (("under_10us", 0), ("10_to_50us", LAUNCH_NS), ("50us_to_1ms", WAIT_NS), ("over_1ms", 1_000_000))
# The reading's slots: kernels that average at least this long (a decode's slot averages 12 to 19 us, a chunk's 60 to 180 us on the files of 2026-12-19), the queue busy for a tenth of the slot.
READ_MEAN_NS = 40_000
READ_BUSY = 0.1
# A gap over this is the card idle between two requests. A wait for the CPU's experts is a layer's, up to about 100 ms at a chunk of 4,096 tokens.
READ_IDLE_NS = 200_000_000
# The kernels that run once in each MoE layer of a chunk, and how many launches a layer makes of each: the engine's expert kernel of the second matrix, and the matrix-unit kernel of patch 0005 (its two products
# are two launches of one template). A launch counts for a chunk only when it lasts: a decode step's pass and a short prompt's make the same launches in a few microseconds.
READ_ANCHORS = (("k_mxfp4_w2_accum_grouped", 1), ("k_mxfp4_wmma_grouped", 2))
READ_ANCHOR_NS = 250_000
# The kprof run's own steps and what the card's records add up to may differ by this much before the profile says they do not describe the same step.
CARD_STEP_TOLERANCE = 0.15


# ------------------------------------------------------------------ the timers

def holds_prompt(window: dict) -> bool:
    """Whether the waits of a window are longer than the part they belong to, which only the passes of a prompt (counted by the first words of the timers) can make."""
    trunk = window["router_wait"] + window["cpu_wait"] + window["routing"]
    drafts = window["draft_router_wait"] + window["draft_cpu_wait"] + window["draft_routing"]
    return trunk > window["trunk_ms"] + SLACK_MS or drafts > window["draft_ms"] + SLACK_MS


def _stalls(windows: list) -> set:
    """The indices of the windows in which a part took more than `STALL_FACTOR` times its median and `STALL_MIN_MS` more."""
    if len(windows) < STALL_MIN_WINDOWS:
        return set()
    stalled = set()
    for key in ("draft_ms", "trunk_ms", "head_ms", "end_ms"):
        median = statistics.median(window[key] for window in windows)
        for index, window in enumerate(windows):
            if window[key] > STALL_FACTOR * median and window[key] - median > STALL_MIN_MS:
                stalled.add(index)
    return stalled


def _weighted(pairs: list) -> float | None:
    weight = sum(weight for weight, _ in pairs)
    return sum(weight * value for weight, value in pairs) / weight if weight else None


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


STEP_KEYS = ("ms", "tokens", "drafts", "experts_card", "experts_cpu")
PART_KEYS = ("draft", "router_wait", "cpu_wait", "routing", "rest", "head", "end")


def _window_parts(window: dict) -> dict:
    """The parts of a step in a window: the drafts, the trunk's waits (`rest` is what is neither of them: the host's own launching), the head and the rest of the step."""
    return {"draft": window["draft_ms"], "router_wait": window["router_wait"], "cpu_wait": window["cpu_wait"], "routing": window["routing"],
            "rest": window["trunk_ms"] - window["router_wait"] - window["cpu_wait"] - window["routing"], "head": window["head_ms"], "end": window["end_ms"]}


def step_summary(windows: list, warnings: list | None = None) -> dict | None:
    """The decode step of the `windows` of one workload (`logs.nc_step_times`), a window counting its steps: `{"ms", "tokens", "drafts", "experts_card", "experts_cpu", "parts": {"draft",
    "router_wait", "cpu_wait", "routing", "rest", "head", "end"}, "windows", "steps", "left_out": {"prompt", "stall"}}`. The parts add up to `ms`. The experts are None when no window counts
    them. None, with a warning in `warnings`, when no window is left: the waits of a log that is all prompt cannot be trusted."""
    prompt = [window for window in windows if holds_prompt(window)]
    clean = [window for window in windows if not holds_prompt(window)]
    stalled = _stalls(clean)
    kept = [window for index, window in enumerate(clean) if index not in stalled]
    if not kept:
        if warnings is not None and windows:
            warnings.append("every one of the %d step-time windows holds a prompt or a stall (its waits are longer than the part they belong to): the waits cannot be trusted and no step "
                            "is summarized" % len(windows))
        return None
    weights = [window["steps"] for window in kept]
    summary: dict = {}
    for key in STEP_KEYS:
        pairs = [(weight, window[key]) for weight, window in zip(weights, kept) if window[key] is not None]
        summary[key] = _round(_weighted(pairs))
    parts = [_window_parts(window) for window in kept]
    summary["parts"] = {key: _round(_weighted([(weight, part[key]) for weight, part in zip(weights, parts)])) for key in PART_KEYS}
    summary.update({"windows": len(kept), "steps": sum(weights), "left_out": {"prompt": len(prompt), "stall": len(stalled)}})
    return summary


def combine(summaries: dict) -> dict | None:
    """The step of several workloads as one: the mean of their summaries (`step_summary`), each counting its tokens (its steps times the tokens of a step), so that a workload that makes more
    of the answers weighs more. None when no workload has a step."""
    present = {name: summary for name, summary in summaries.items() if summary}
    if not present:
        return None
    weights = {name: summary["steps"] * summary["tokens"] for name, summary in present.items()}
    result: dict = {}
    for key in STEP_KEYS:
        result[key] = _round(_weighted([(weights[name], summary[key]) for name, summary in present.items() if summary[key] is not None]))
    result["parts"] = {key: _round(_weighted([(weights[name], summary["parts"][key]) for name, summary in present.items()])) for key in PART_KEYS}
    result["windows"] = sum(summary["windows"] for summary in present.values())
    result["steps"] = sum(summary["steps"] for summary in present.values())
    result["left_out"] = {kind: sum(summary["left_out"][kind] for summary in present.values()) for kind in ("prompt", "stall")}
    return result


def read_summary(requests: list, chunk: int | None) -> dict | None:
    """What prompt reading took: `{"chunk", "chunk_ms", "tok_s", "tokens", "requests", "workloads", "spans"}` from the requests of the arm that read a prompt from nothing (`read` of a request
    record, the client's own measure), `tok_s` the tokens over the seconds of all of them and `chunk_ms` the time a chunk of the engine takes at that speed. `workloads` is `{name: {"requests",
    "tokens", "tok_s", "longest"}}` for each workload that read cold (`longest` is the longest prompt of those requests, in tokens) and `spans` is `[[from, tokens], ...]`, one for each read, in
    the order of the requests: the positions that it covered, from what the server reused of the prompt (`usage.cached_tokens`, 0 when it did not say) to the end of the prompt. None when no
    request read one."""
    reads = [request for request in requests if request.get("read") and request["read"].get("tok_s")]
    if not reads:
        return None
    tokens, seconds = sum(request["read"]["tokens"] for request in reads), sum(request["read"]["seconds"] for request in reads)
    rate = tokens / seconds
    by_workload: dict = {}
    for request in reads:
        found = by_workload.setdefault(request["workload"], {"requests": 0, "tokens": 0, "seconds": 0.0, "longest": 0})
        found["requests"] += 1
        found["tokens"] += request["read"]["tokens"]
        found["seconds"] += request["read"]["seconds"]
        found["longest"] = max(found["longest"], (request.get("usage") or {}).get("prompt_tokens") or request["read"]["tokens"])
    workloads = {name: {"requests": found["requests"], "tokens": found["tokens"], "tok_s": round(found["tokens"] / found["seconds"], 1), "longest": found["longest"]} for name, found in by_workload.items()}
    spans = [[((request.get("usage") or {}).get("cached_tokens") or 0), request["read"]["tokens"]] for request in reads]
    return {"chunk": chunk, "chunk_ms": None if not chunk else round(chunk / rate * 1000, 1), "tok_s": round(rate, 1), "tokens": tokens, "requests": len(reads), "workloads": workloads, "spans": spans}


def prompts(requests: list) -> dict:
    """The longest prompt of each workload that the arm answered, `{workload: {"max": tokens, "requests": n}}`, from the requests' own `usage`."""
    found: dict = {}
    for request in requests:
        tokens = (request.get("usage") or {}).get("prompt_tokens")
        if tokens is None:
            continue
        entry = found.setdefault(request["workload"], {"max": 0, "requests": 0})
        entry["max"], entry["requests"] = max(entry["max"], tokens), entry["requests"] + 1
    return found


# ------------------------------------------------------------------ the card's memory

def kv_bytes_per_token(params: dict, kv: str, chunk: int, drafts: bool) -> int:
    """The bytes that one token of context costs on the card, as the launcher's matrix counts them (`matrix._nc_memory`: a K row and a V row of the cache's type and the indexer's key row for
    each attention layer, the MTP block's one too when the drafts are on, and the indexer's score buffer of `min(chunk, tile)` rows). `params` are the model's, as `classify` reads them."""
    heads, trunk = params["kv_heads_by_layer"], params["trunk_layers"]
    attention = sum(1 for each in heads[:trunk] if each) + (1 if drafts and len(heads) > trunk and heads[trunk] else 0)
    row = matrix._nc_kv_row_bytes(params["head_dim"], kv)
    return attention * (2 * row + 2 * params["indexer_key_length"]) + 4 * min(chunk, matrix.NC_IDX_TILE)


def vram_section(load: dict, params: dict | None) -> dict:
    """Where the card's memory went (GiB): `dense` (what is neither the context nor the scratch), `context` (the K/V cache that the engine reserves: all the context of `--ctx`, or the
    first `--kv-init` tokens of it with `--elastic 1`), `context_tokens`, `scratch`, `experts` and the `slots` of `slots_total` a MoE layer holds. The engine's own line counts the K/V cache in
    its dense part; `params` (None when the model's header was not read) are what takes it out. `elastic` says whether the memory of the context is borrowed."""
    flags = load["flags"]
    elastic = flags.get("--elastic") == "1"
    ctx = int(flags["--ctx"]) if "--ctx" in flags else None
    reserved = int(flags.get("--kv-init", 4096)) if elastic else ctx
    if elastic and ctx is not None:
        reserved = min(reserved, ctx)
    context = None
    if params is not None and reserved is not None:
        context = reserved * kv_bytes_per_token(params, load["kv"], load["chunk"], load["mtp"]) / (1 << 30)
    return {"dense": _round(load["dense_gib"] - (context or 0.0), 2), "context": _round(context, 2), "context_tokens": reserved, "elastic": elastic, "scratch": load["kv_scratch_gib"],
            "experts": load["experts_gib"], "slots": load["slots"], "slots_total": load["slots_total"]}


# ------------------------------------------------------------------ the kernels

_NESTED = re.compile(r"(\d+)")
_TENSILE = re.compile(r"(Cijk_\w*?_MT\d+x\d+x\d+)")


def short_name(name: str) -> str:
    """A kernel's name as a reader wants it: a mangled C++ name (`_ZN6strata9nemochonk22k_mxfp4_w1_act_groupedEPK...`) is its function's own name (`k_mxfp4_w1_act_grouped`, the template
    arguments and the anonymous namespace left out: the instances of one template are one row); a Tensile kernel (`Cijk_Alik_Bljk_BBS_BH_MT64x64x32_MI16x...`) is its name up to the tile; a copy
    (`[CopyHostToDevice]`) and anything else is as it is, less the `.kd` that the runtime adds."""
    name = name[:-3] if name.endswith(".kd") else name
    if name.startswith("_ZN") or name.startswith("_Z"):
        position = 3 if name.startswith("_ZN") else 2
        identifier = None
        while True:
            found = _NESTED.match(name, position)
            if not found:
                break
            length = int(found.group(1))
            start = found.end()
            word = name[start:start + length]
            if not word.startswith("_GLOBAL__N"):
                identifier = word
            position = start + length
        if identifier:
            return identifier
        return name
    tensile = _TENSILE.match(name)
    return tensile.group(1) if tensile else name


def read_records(data: bytes) -> list:
    """The records of kprof.cpp's file as tuples `(name, queue, begin_ns, end_ns)`, sorted by their begin. A file that ends inside a record (the engine was killed) loses that record, and so
    does a record that ends before it begins: the runtime stamps some asynchronous copies of a load backwards (90 of the 2.3 million records of a real file), and no kernel is one."""
    count = len(data) // RECORD.size
    found = (RECORD.unpack_from(data, RECORD.size * index) for index in range(count))
    return sorted((record for record in found if record[3] >= record[2]), key=lambda record: record[2])


def decode_window(records: list, slot_s: float = SLOT_S) -> tuple:
    """`(selected, info)`: the records that the card made while it decoded, and `{"queue", "slots", "slot_s"}`. The busiest queue is the one with most records; its slots (`slot_s` seconds) in which it
    holds at least `SLOT_SHARE` of the records of its busiest slot and is busy for at least `SLOT_BUSY` of the slot are the decode's, and the selected records are all those that begin in them."""
    if not records:
        return [], {"queue": None, "slots": 0, "slot_s": slot_s}
    queue = Counter(record[1] for record in records).most_common(1)[0][0]
    slot_ns = slot_s * 1e9
    first = records[0][2]
    count: Counter = Counter()
    busy: Counter = Counter()
    for _, record_queue, begin, end in records:
        if record_queue == queue:
            slot = int((begin - first) / slot_ns)
            count[slot] += 1
            busy[slot] += end - begin
    most = max(count.values())
    kept = {slot for slot in count if count[slot] >= SLOT_SHARE * most and busy[slot] >= SLOT_BUSY * slot_ns and busy[slot] < READ_MEAN_NS * count[slot]}
    selected = [record for record in records if int((record[2] - first) / slot_ns) in kept]
    return selected, {"queue": queue, "slots": len(kept), "slot_s": slot_s}


def read_window(records: list, slot_s: float = SLOT_S) -> tuple:
    """`(selected, info)`: the records that the card made while it read a prompt, and `{"queue", "slots", "slot_s"}`. The busiest queue is the one with most records, as for the decode; its
    slots (`slot_s` seconds) in which its kernels average at least `READ_MEAN_NS` and it is busy for `READ_BUSY` of the slot are the reading's (a decode's slots have shorter kernels: the two
    windows share no slot), and the selected records are all those that begin in them."""
    if not records:
        return [], {"queue": None, "slots": 0, "slot_s": slot_s}
    queue = Counter(record[1] for record in records).most_common(1)[0][0]
    slot_ns = slot_s * 1e9
    first = records[0][2]
    count: Counter = Counter()
    busy: Counter = Counter()
    for _, record_queue, begin, end in records:
        if record_queue == queue:
            slot = int((begin - first) / slot_ns)
            count[slot] += 1
            busy[slot] += end - begin
    kept = {slot for slot in count if busy[slot] >= READ_MEAN_NS * count[slot] and busy[slot] >= READ_BUSY * slot_ns}
    selected = [record for record in records if int((record[2] - first) / slot_ns) in kept]
    return selected, {"queue": queue, "slots": len(kept), "slot_s": slot_s}


def _gaps(on_queue: list, classes: tuple, idle_ns: int) -> tuple:
    """`({class: [nanoseconds, count]}, idle nanoseconds)` of the gaps of the records of one queue (sorted by their begin): a gap is the time from the end of the latest kernel to the begin of the
    next, in the class of `classes` (`(name, the size at which it begins)`, the first beginning at nothing) that holds it; one over `idle_ns` is the card idle and is counted apart."""
    found = {name: [0, 0] for name, _ in classes}
    idle = 0
    end_of_last = None
    for _, _, begin, end in on_queue:
        if end_of_last is not None:
            gap = begin - end_of_last
            if gap > idle_ns:
                idle += gap
            elif gap > 0:
                name = next(name for name, low in reversed(classes) if gap >= low)
                found[name][0], found[name][1] = found[name][0] + gap, found[name][1] + 1
        end_of_last = max(end_of_last or 0, end)
    return found, idle


def kernel_profile(records: list, names: list, recurrent_layers: int, window: dict, anchors: tuple = STEP_ANCHORS) -> dict | None:
    """What one decode step makes the card do, from the `records` of a decode window (`decode_window`; `window` is its `info`) and the list of kernel `names` they index: `{"steps", "window_s",
    "slots", "queue", "idle_s", "kernel_ms", "launches", "kernels", "gaps"}`. A step is a pass of the trunk, `recurrent_layers` launches of the first of `anchors` that the window's busiest queue has; `kernel_ms` and
    `launches` are what the kernels of that queue add up to in a step (the copies that the engine queues there are counted as kernels), `kernels` the `KERNELS_SHOWN` largest, each `{"name", "ms", "launches"}`
    a step, and `gaps` `{class: {"ms", "count"}}` a step for the three sizes of `DECODE_GAPS`. A gap over `IDLE_NS` is not in a step: the seconds of them are `idle_s`. None when the window
    holds no launch of an anchor."""
    queue = window["queue"]
    short = [short_name(name) for name in names]
    on_queue = [record for record in records if record[1] == queue]
    time: Counter = Counter()
    launched: Counter = Counter()
    for name, _, begin, end in on_queue:
        time[short[name]] += end - begin
        launched[short[name]] += 1
    passes = next((launched[anchor] for anchor in anchors if launched[anchor]), 0)
    steps = passes / recurrent_layers if recurrent_layers else 0
    if not steps:
        return None
    gaps, idle = _gaps(on_queue, DECODE_GAPS, IDLE_NS)
    ranked = sorted(time.items(), key=lambda item: (-item[1], item[0]))[:KERNELS_SHOWN]
    return {"steps": round(steps, 1), "window_s": round(window["slots"] * window["slot_s"], 2), "slots": window["slots"], "queue": queue, "idle_s": round(idle / 1e9, 2),
            "kernel_ms": round(sum(time.values()) / 1e6 / steps, 3), "launches": round(sum(launched.values()) / steps, 1),
            "kernels": [{"name": name, "ms": round(total / 1e6 / steps, 3), "launches": round(launched[name] / steps, 2)} for name, total in ranked],
            "gaps": {kind: {"ms": round(total / 1e6 / steps, 3), "count": round(count / steps, 1)} for kind, (total, count) in gaps.items()}}


def read_profile(records: list, names: list, moe_layers: int, window: dict, anchors: tuple = READ_ANCHORS) -> dict | None:
    """What one chunk of a prompt makes the card do, from the `records` of a reading window (`read_window`; `window` is its `info`) and the list of kernel `names` they index: `{"chunks",
    "window_s", "slots", "queue", "idle_s", "kernel_ms", "launches", "chunk_ms", "kernels", "rest", "gaps"}`. A chunk is `moe_layers` launches of an anchor (`anchors`: `(kernel, launches a layer)`) that
    last at least `READ_ANCHOR_NS`: the launches of each anchor over its launches a layer, added, over `moe_layers`. `kernel_ms` and `launches` are what the kernels of the window's busiest
    queue add up to in a chunk, `kernels` the `KERNELS_SHOWN` largest, each `{"name", "ms", "launches"}` a chunk, `rest` the others summed, `{"kernels" (how many), "ms", "host_ms" (the copies of
    `HOST_COPIES` among them)}` a chunk, `gaps` `{class: {"ms", "count"}}` a chunk for the four sizes of
    `READ_GAP_CLASSES` and `chunk_ms` the kernels and the gaps together: the time that a chunk takes on the queue. A gap over `READ_IDLE_NS` is the card idle between two requests, in `idle_s`.
    None when the window holds no chunk."""
    queue = window["queue"]
    short = [short_name(name) for name in names]
    on_queue = [record for record in records if record[1] == queue]
    wanted = dict(anchors)
    launches = sum(1 / wanted[short[record[0]]] for record in on_queue if short[record[0]] in wanted and record[3] - record[2] >= READ_ANCHOR_NS)
    chunks = launches / moe_layers if moe_layers else 0
    if not chunks:
        return None
    time: Counter = Counter()
    launched: Counter = Counter()
    for name, _, begin, end in on_queue:
        time[short[name]] += end - begin
        launched[short[name]] += 1
    gaps, idle = _gaps(on_queue, READ_GAPS, READ_IDLE_NS)
    ordered = sorted(time.items(), key=lambda item: (-item[1], item[0]))
    ranked, past = ordered[:KERNELS_SHOWN], ordered[KERNELS_SHOWN:]
    kernel_ms = sum(time.values()) / 1e6 / chunks
    gap_ms = {kind: total / 1e6 / chunks for kind, (total, _) in gaps.items()}
    return {"chunks": round(chunks, 1), "window_s": round(window["slots"] * window["slot_s"], 2), "slots": window["slots"], "queue": queue, "idle_s": round(idle / 1e9, 2),
            "kernel_ms": round(kernel_ms, 3), "launches": round(sum(launched.values()) / chunks, 1), "chunk_ms": round(kernel_ms + sum(gap_ms.values()), 3),
            "kernels": [{"name": name, "ms": round(total / 1e6 / chunks, 3), "launches": round(launched[name] / chunks, 2)} for name, total in ranked],
            "rest": {"kernels": len(past), "ms": round(sum(total for _, total in past) / 1e6 / chunks, 3),
                     "host_ms": round(sum(total for name, total in past if name in HOST_COPIES) / 1e6 / chunks, 3)},
            "gaps": {kind: {"ms": round(gap_ms[kind], 3), "count": round(count / chunks, 1)} for kind, (_, count) in gaps.items()}}


def read_names(text: str) -> list:
    """The names of kprof.cpp's `.names` file, one a line, in the order of their numbers."""
    return text.split("\n")[:-1] if text.endswith("\n") else text.split("\n")


# ------------------------------------------------------------------ the section of PROFILE.json

def profile_section(*, timing: dict, kprof: dict | None, params: dict | None, warnings: list, kprof_records: tuple | None = None, slot_s: float | None = None) -> dict:
    """`PROFILE.json["nemochonk"]` from what the two companions of the profile arm wrote. `timing` is `{"windows": {workload: [windows]}, "requests": [request records], "load": logs.nc_load}` of
    the companion that has the timers alone; `kprof` is `{"windows": ...}` of the one that also has the kernel recorder (the timers of the same run), or None; `kprof_records` is `(bytes of its records file, text of its names)`,
    or None when it was not made, `slot_s` the size of the slots of its decode window (`SLOT_S` unless given). `params` are the model's, as `classify` reads them (None: the header was not read). The keys are in REFERENCE.md."""
    load = timing["load"]
    summaries = {name: step_summary(windows, warnings) for name, windows in timing["windows"].items()}
    section: dict = {"isa": load["isa"], "threads": load["threads"], "chunk": load["chunk"], "kv": load["kv"], "mtp": load["mtp"], "promote": load["promote"], "heat": load["heat"],
                     "blocks": load["blocks"],
                     "start": {"ctx": int(load["flags"]["--ctx"]) if "--ctx" in load["flags"] else None, "elastic": load["flags"].get("--elastic") == "1",
                               "kv_init": int(load["flags"]["--kv-init"]) if "--kv-init" in load["flags"] else None, "draft_rows": load["draft_rows"], "flags": load["flags"]},
                     "step": combine(summaries), "workloads": summaries, "read": read_summary(timing["requests"], load["chunk"]), "prompts": prompts(timing["requests"]),
                     "vram": vram_section(load, params), "kernels": None, "gaps": None, "card": None, "read_card": None}
    if kprof_records is not None:
        records, names = read_records(kprof_records[0]), read_names(kprof_records[1])
        selected, window = decode_window(records, SLOT_S if slot_s is None else slot_s)
        result = kernel_profile(selected, names, load["blocks"]["gdp"], window)
        if result is None:
            warnings.append("the kernel records hold no decode window with a launch of %s: the card's kernels are not profiled" % " or ".join(STEP_ANCHORS))
        else:
            own = step_summary([window for windows in kprof["windows"].values() for window in windows], warnings) if kprof else None
            card = {key: result[key] for key in ("steps", "window_s", "slots", "queue", "idle_s", "kernel_ms", "launches")}
            card["step_ms"] = _round(result["kernel_ms"] + sum(each["ms"] for each in result["gaps"].values()))
            card["timers_ms"] = None if own is None else own["ms"]
            if own is not None and abs(card["step_ms"] - own["ms"]) > CARD_STEP_TOLERANCE * own["ms"]:
                warnings.append("the card's records add up to %.1f ms a step and the timers of the same run say %.1f: they do not describe the same step by more than %d %% (the records count every "
                                "pass, the timers the steps that drafted)" % (card["step_ms"], own["ms"], round(CARD_STEP_TOLERANCE * 100)))
            section["kernels"], section["gaps"], section["card"] = result["kernels"], result["gaps"], card
        reading, window = read_window(records, SLOT_S if slot_s is None else slot_s)
        chunk = read_profile(reading, names, load["blocks"]["moe"], window)
        asked = read_summary((kprof or {}).get("requests") or [], load["chunk"])
        if chunk is None:
            if asked is not None:
                warnings.append("the kernel records hold no reading window with a launch of %s that lasts: the card's kernels of the reading are not profiled"
                                % " or ".join(name for name, _ in READ_ANCHORS))
        else:
            section["read_card"] = chunk
            if asked is not None and asked["chunk_ms"] and abs(chunk["chunk_ms"] - asked["chunk_ms"]) > CARD_STEP_TOLERANCE * asked["chunk_ms"]:
                warnings.append("the card's records add up to %.1f ms a chunk and the client's reading speed of the same run says %.1f: they do not describe the same chunk by more than %d %%"
                                % (chunk["chunk_ms"], asked["chunk_ms"], round(CARD_STEP_TOLERANCE * 100)))
    return section


# ------------------------------------------------------------------ the recorder's library

KPROF_SOURCE = "kprof.cpp"


def kprof_library(config: dict, lab: str, note: Callable[[str], None]) -> str:
    """The path of `libkprof.so`, built from `native/kprof.cpp` with hipcc into `<lab>/machine/bin/` (as `machine` builds its programs: an unchanged source is not built again). MachineError,
    with the compiler's last line, when it cannot be built; the library needs roctracer, which ships with ROCm."""
    rocm = (config or {}).get("rocm_path") or os.path.join("/", machine.DEFAULT_ROCM)
    hipcc = os.path.join(rocm, "bin", "hipcc")
    if not os.path.exists(hipcc):
        raise machine.MachineError("no hipcc at %s: the kernel recorder (native/kprof.cpp) cannot be built" % hipcc)
    compiler = [hipcc, "-O2", "-shared", "-fPIC", "-I" + os.path.join(rocm, "include"), "-L" + os.path.join(rocm, "lib"), "-Wl,-rpath," + os.path.join(rocm, "lib"),
                "-Wl,--no-as-needed", "-lroctracer64"]
    return machine._program(KPROF_SOURCE, compiler, os.path.join(lab, machine.MACHINE_DIR, machine.BIN_DIR), note)
