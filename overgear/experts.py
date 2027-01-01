"""The experts of a strata-nemochonk engine: `experts trace` records which experts every MoE call asked for, `experts simulate` replays that record under rules for the cache of the card.

The engine keeps `slots` experts of each MoE layer in VRAM and computes the others on the CPU from RAM. Which experts hold the slots is a rule: the engine's own moves an expert in when the layer has
asked for it `promote` times and a slot has not been used for 40 uses of the layer (`lru`); the rule of patch 0003 counts uses with a half-life and moves an expert in when its uses are over twice
the coldest slot's plus 2 (`heat`). A move costs: the expert crosses the bus and the slot's old expert is gone. What a rule saves is read from a recording of the experts that a real run asked for,
because no formula says it: the same rule saves 16 % on one trace and nothing on another.

**The trace** is what the engine writes with `--expert-trace FILE` (little-endian): records of four int32 {layer, rows, K, experts} followed by `rows * K` uint16 expert ids, one record for each call
of each MoE layer; the first time a layer is seen, a record {layer | 1<<30, slots, 1, experts} comes first, followed by the `slots` experts that the layer's slots hold (65535: an empty slot).
A layer's number is the order in which the layers were first seen, so layer 0 is the first MoE layer of the model, and the last is the draft block's. A call of fewer than 32 rows is a decode step
(the engine itself separates a prompt chunk by `T >= 32`); a prompt chunk moves experts too, but its look-ups are not counted: only the decode steps are. A step is a decode call of layer 0.

**The simulator** (`simulate`) replays the calls of every layer and counts, over the decode steps, the cold experts (each distinct expert of a call that no slot held, summed over the layers), the moves, and
the look-ups that hit; it ranks the rules by the figure `cold experts a step + move_cost x moves a step`, `move_cost` being what a move costs in cold experts (3 unless given: measure it with two arms, the
expert cache's start-to-start times, when it matters). It was written first as two C++ programs by hand (the lab's `sim3`, which printed the table that `tests/overgear/test_experts.py` pins on small traces and
that `default_rules` reproduces); `overgear/native/expsim.cpp` is the same program with the rules on its standard input, built on demand with g++ and used for long traces, and `_python_counts` is the
same rules in Python, for short ones and for the tests. Both give the same integer counts on every trace.

**The ceiling**: the rule kind `future` is no rule that an engine can run: the heat of an expert is the number of its uses in the next `half` rows of its layer, which only a recording knows. The table
is not ranked with it; the cheapest of `ceiling_rules` is how little a rule of the form "the experts that the next rows will use" could cost, and the distance from the best rule that an option of the
engine runs to it (`room_percent`) says whether looking for a better rule is worth an arm.

`experts trace <slug> <arm file> --name N` runs the arm with the trace on (the job `experts trace-run`, one GPU hold like `probe-run`) and keeps the trace whole as `<campaign>/experts/<N>/expert.trace`.
`experts simulate <trace>` writes `SIM.md` and `SIM.json` beside the trace: the table, the best rule, and what it saves against the engine's rule.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from array import array
from collections.abc import Callable
from typing import NamedTuple

from firemine import config as firemine_config
from overgear import arms, cli, fsio, handoff, jobs, launcher, paths, phases, rules as overgear_rules, series, workloads
from overgear.campaign import Campaign
from overgear.common import say as _say

FIRST_SIGHT = 1 << 30  # set in the layer of the record that a layer's first call is preceded by
EMPTY_SLOT = 65535
DECODE_ROWS = 32  # a call of fewer rows is a decode step (the engine's own boundary: `T >= 32` is a prompt chunk)
ENGINE_PROMOTE = 8  # the engine's `--promote`, which the table compares the others with
ENGINE_RULE = "lru promote %d" % ENGINE_PROMOTE
ENGINE_RULE_STAMPED = ENGINE_RULE + " stamped"  # the engine's commit gives a moved slot a fresh stamp (nc_engine.cu `commit_moe_promotions`), which the hand-made simulator did not
ENGINE_HEAT_CHUNK_MOVES = 4  # the most moves a layer makes in a prompt chunk under patch 0003's `--expert-heat` (and 2 in a decode step)
ENGINE_HEAT_MARGIN = (2.0, 2.0)  # the patch's `times` and `more`: the option sets the half-life only
DEFAULT_MOVE_COST = 3.0
DEFAULT_CHUNK_MOVES = 12  # the hand-made table's: a heat rule moves at most 12 experts of a layer in a prompt chunk
NATIVE_FROM_CALLS = 20000  # a trace with more calls than this goes to the C++ twin when g++ is there
TRACE_FILE = "expert.trace"
DEFAULT_WORKLOADS = "u2,u5,ccn"  # the hand-made trace's: two prose lengths and the user's coding requests
ENGINE = "strata-nemochonk"
TRACE_FLAG = "--expert-trace"
COMPILER = "g++"
SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "expsim.cpp")
native_cache: str | None = None  # where the C++ twin is built; None is `<campaign root>/native` (the tests give a directory of their own)
_HALVING_ROWS = 128  # the engine's `lru` rule halves the uses of every expert each time a layer's decode rows pass a multiple of this
_STALE_USES = 40  # a slot is taken by the engine's rule only when its stamp is this many uses of the layer old (a decode step)


class ExpertsError(ValueError):
    pass


ERRORS = phases.ERRORS + (ExpertsError,)


# ------------------------------------------------------------------ the trace

@dataclasses.dataclass
class Trace:
    """A trace in memory: for each call, its layer, its rows and the offset of its first id in `ids`; `slots` maps each layer to the experts its slots held at first sight (-1: none).
    `dropped` is the bytes of a torn last record that were left out (the engine was killed in the middle of a write)."""
    path: str
    experts: int
    k: int
    slots: dict
    layers: array
    rows: array
    at: array
    ids: array
    dropped: int = 0

    @property
    def calls(self) -> int:
        return len(self.layers)

    @property
    def decode_steps(self) -> int:
        """The decode calls of layer 0: a step of the engine is one of them."""
        return sum(1 for layer, rows in zip(self.layers, self.rows) if layer == 0 and rows < DECODE_ROWS)

    @property
    def prompt_rows(self) -> int:
        """The rows of the prompt chunks of layer 0: the prompt tokens that went through the engine."""
        return sum(rows for layer, rows in zip(self.layers, self.rows) if layer == 0 and rows >= DECODE_ROWS)

    @property
    def slot_count(self) -> int:
        """The slots of layer 0 at first sight: what the engine had on the card (every MoE layer has the same number)."""
        return len(self.slots[0])

    def ids_of(self, call: int) -> list:
        start = self.at[call]
        return list(self.ids[start:start + self.rows[call] * self.k])


def load(path: str) -> Trace:
    """The trace in `path`. A torn last record is left out (`Trace.dropped`); ExpertsError for a file that is not a trace, a call of a layer with no first-sight record, a layer seen twice and a K that changes."""
    try:
        stream = open(path, "rb")
    except OSError as error:
        raise ExpertsError("cannot read %s: %s" % (path, error.strerror or error)) from None
    slots, layers, rows, at, ids = {}, array("i"), array("i"), array("q"), array("H")
    experts_total = k = None
    dropped = 0
    with stream:
        while True:
            head = stream.read(16)
            if not head:
                break
            if len(head) < 16:
                dropped = len(head)
                break
            layer, count, width, total = struct.unpack("<4i", head)
            first = bool(layer & FIRST_SIGHT)
            layer &= ~FIRST_SIGHT
            if not (0 <= layer < 65536 and 0 <= count < (1 << 24) and 1 <= width < 65536 and 1 <= total < 65536) or (first and width != 1) or (not first and width > total):
                raise ExpertsError("%s is not a trace of experts: the record at byte %d has layer %d, %d rows, K %d and %d experts" % (path, stream.tell() - 16, layer, count, width, total))
            if experts_total not in (None, total):
                raise ExpertsError("%s: the number of experts changes from %d to %d" % (path, experts_total, total))
            experts_total = total
            size = 2 * (count if first else count * width)
            body = stream.read(size)
            if len(body) < size:
                dropped = 16 + len(body)
                break
            if first:
                if layer in slots:
                    raise ExpertsError("%s: layer %d is seen twice" % (path, layer))
                slots[layer] = [-1 if e == EMPTY_SLOT else e for e in struct.unpack("<%dH" % count, body)]
                continue
            if layer not in slots:
                raise ExpertsError("%s: layer %d has no first-sight record before its first call" % (path, layer))
            if k not in (None, width):
                raise ExpertsError("%s: K changes from %d to %d" % (path, k, width))
            k = width
            layers.append(layer)
            rows.append(count)
            at.append(len(ids))
            ids.frombytes(body)
    if not layers:
        raise ExpertsError("%s is not a trace of experts: it holds no complete call" % path)
    if 0 not in slots:
        raise ExpertsError("%s: layer 0 has no record: a step is a decode call of layer 0" % path)
    return Trace(path, experts_total, k, slots, layers, rows, at, ids, dropped)


# ------------------------------------------------------------------ the rules

@dataclasses.dataclass(frozen=True)
class Rule:
    """A rule for the cache of one layer. `kind` is `lru` (the engine's: an expert asked for `promote` times moves into the slot not used for the longest time, when that was 40 uses of the layer ago;
    `stamp` gives a slot that has just received an expert a fresh stamp, as the engine's commit of a move does), `heat` (every use counts one, half after `half` rows; the hottest expert that has no
    slot moves in when its heat is over `times` x the coldest slot's + `more`), `future` (the same choice, with the heat of an expert its uses in the next `half` rows of its layer: the calls after this one
    until that many rows are covered, the last calls of a layer seeing what is left; a rule that knows what no engine can) or `never` (the slots stay as they were). `moves` and `chunk_moves` are the most
    moves a layer makes in a decode step and in a prompt chunk. A slot that is empty takes the hottest expert at once under `heat` and `future`."""
    name: str
    kind: str
    promote: int = 0
    half: float = 0.0
    times: float = 0.0
    more: float = 0.0
    moves: int = 0
    chunk_moves: int = 0
    stamp: bool = False


def _number(value: float, one_decimal: bool = False) -> str:
    return "%.1f" % value if one_decimal and round(value, 1) == value else "%g" % value


def _check_moves(moves: int, chunk_moves: int) -> None:
    if moves < 0 or chunk_moves < 0:
        raise ExpertsError("the moves a decode step and a prompt chunk allow are whole numbers from 0, got %d and %d" % (moves, chunk_moves))


def lru(promote: int = ENGINE_PROMOTE, *, moves: int = 1, chunk_moves: int = 6, stamp: bool = False) -> Rule:
    if promote < 1:
        raise ExpertsError("promote is the number of uses before an expert moves in, at least 1, got %d" % promote)
    _check_moves(moves, chunk_moves)
    return Rule("lru promote %d%s" % (promote, " stamped" if stamp else ""), "lru", promote=promote, moves=moves, chunk_moves=chunk_moves, stamp=stamp)


def heat(half: float, times: float = 2.0, more: float = 2.0, *, moves: int = 2, chunk_moves: int = DEFAULT_CHUNK_MOVES) -> Rule:
    if half <= 0:
        raise ExpertsError("the half-life of a heat rule is a number of rows over 0, got %g" % half)
    _check_moves(moves, chunk_moves)
    return Rule("heat %s x%s +%s" % (_number(half), _number(times, True), _number(more)), "heat", half=float(half), times=float(times), more=float(more), moves=moves, chunk_moves=chunk_moves)


def future(half: float, times: float = 1.0, more: float = 1.0, *, moves: int = 2, chunk_moves: int = DEFAULT_CHUNK_MOVES) -> Rule:
    if half <= 0:
        raise ExpertsError("the window of a future rule is a number of rows over 0, got %g" % half)
    _check_moves(moves, chunk_moves)
    return Rule("knows the next %s rows x%s +%s" % (_number(half), _number(times, True), _number(more)), "future", half=float(half), times=float(times), more=float(more), moves=moves, chunk_moves=chunk_moves)


NEVER = Rule("never moves", "never")


def default_rules(chunk_moves: int = DEFAULT_CHUNK_MOVES) -> list:
    """The table of the hand-made simulator: the engine's rule at promote 8, 3 and 16, no moves, and heat with a half-life of 64 to 512 rows, a margin of x1.0, x1.5 and x2.0 and a floor of 1, 2, 4 and 6;
    and, last, the engine's rule at promote 8 with the stamp that its commit gives a moved slot (on the hand-made trace it costs 166 where the unstamped rule costs 185)."""
    return ([lru(8), lru(3), lru(16), NEVER] + [heat(half, times, more, chunk_moves=chunk_moves) for half in (64, 128, 256, 512) for times in (1.0, 1.5, 2.0) for more in (1, 2, 4, 6)]
            + [lru(8, stamp=True)])


def ceiling_rules(chunk_moves: int = DEFAULT_CHUNK_MOVES) -> list:
    """The rules that know the next 64, 128 and 256 rows of their layer, with a margin of x1.0 and a floor of 1 and 3, two moves a step: simulated with the table and never ranked in it. The cheapest of them is
    the ceiling (`split_ceiling`): what a rule that knew the next uses would cost; the distance from the best rule that an option of the engine runs to it (`room_percent`) is the room a better rule has."""
    return [future(half, 1.0, more, chunk_moves=chunk_moves) for half in (64, 128, 256) for more in (1, 3)]


def engine_option(rule: Rule) -> list | None:
    """The engine's command line words that run `rule` (`--expert-heat N` of patch 0003: a heat rule with the patch's margin and a half-life of whole rows), None for a rule that no option of the engine runs."""
    if rule.kind == "heat" and (rule.times, rule.more) == ENGINE_HEAT_MARGIN and rule.half >= 1 and rule.half == int(rule.half):
        return ["--expert-heat", str(int(rule.half))]
    return None


# ------------------------------------------------------------------ the counts

class Counts(NamedTuple):
    """What one rule did over the decode steps of a trace: the cold experts (distinct, summed over the layers), the moves, the steps, the look-ups and the look-ups that hit."""
    cold: int
    moves: int
    steps: int
    looks: int
    hits: int


class _Layer:
    __slots__ = ("slot_of", "held", "heat", "last", "hits", "clock", "rows")

    def __init__(self, experts_total: int, start: list):
        self.held = list(start)
        self.slot_of = [-1] * experts_total
        for slot, expert in enumerate(self.held):
            if expert >= 0:
                self.slot_of[expert] = slot
        self.heat = [0.0] * experts_total
        self.last = [0] * len(self.held)
        self.hits = [0] * experts_total
        self.clock = 0
        self.rows = 0


class _Ahead:
    """The calls of one layer in order, and the window of the `future` rule over them: `lo` to `hi` (excluded) are the calls after the layer's current one, `rows` their rows."""
    __slots__ = ("order", "now", "lo", "hi", "rows")

    def __init__(self, order: list):
        self.order, self.now, self.lo, self.hi, self.rows = order, 0, 0, 0, 0


def _uses(trace: Trace, y: _Layer, call: int, sign: int) -> None:
    start = trace.at[call]
    total = trace.experts
    for expert in trace.ids[start:start + trace.rows[call] * trace.k]:
        if expert < total:
            y.heat[expert] += sign


def _slide(trace: Trace, y: _Layer, ahead: _Ahead, half: float) -> None:
    """Moves the window to the calls after the layer's current one and leaves in `y.heat` the uses of each expert in it: calls are added until their rows reach `half` or the layer has no more."""
    now = ahead.now
    ahead.now += 1
    if ahead.hi <= now:  # the window is empty (the layer's first call, or past its end): its heat is zero already
        ahead.lo = ahead.hi = now + 1
        ahead.rows = 0
    while ahead.lo <= now:  # the current call was in the window of the one before: it leaves
        _uses(trace, y, ahead.order[ahead.lo], -1)
        ahead.rows -= trace.rows[ahead.order[ahead.lo]]
        ahead.lo += 1
    while ahead.hi < len(ahead.order) and ahead.rows < half:
        _uses(trace, y, ahead.order[ahead.hi], 1)
        ahead.rows += trace.rows[ahead.order[ahead.hi]]
        ahead.hi += 1


def _python_counts(trace: Trace, rule: Rule, slots: int | None) -> Counts:
    """The rule on the trace, in Python: the program `overgear/native/expsim.cpp` is written from, and the same counts."""
    total, k = trace.experts, trace.k
    state = {}
    for layer, start in trace.slots.items():
        held = list(start)
        if slots:
            held = held[:slots] + [-1] * (slots - len(held))
        state[layer] = _Layer(total, held)
    ahead = {}
    if rule.kind == "future":
        for call, layer in enumerate(trace.layers):
            ahead.setdefault(layer, _Ahead([])).order.append(call)
    cold = moves = steps = looks = hit = 0
    for call in range(trace.calls):
        layer, rows = trace.layers[call], trace.rows[call]
        y = state[layer]
        decode = rows < DECODE_ROWS
        wanted = {}
        start = trace.at[call]
        for expert in trace.ids[start:start + rows * k]:
            if expert < total:
                wanted[expert] = wanted.get(expert, 0) + 1
        if decode and layer == 0:
            steps += 1
        before = y.clock
        if decode:
            if y.rows // _HALVING_ROWS != (y.rows + rows) // _HALVING_ROWS:
                y.hits = [h >> 1 for h in y.hits]
            y.rows += rows
        for expert, number in wanted.items():
            slot = y.slot_of[expert]
            if decode:
                looks += number
                if slot >= 0:
                    hit += number
                else:
                    cold += 1
            if slot >= 0:
                y.clock += number
                y.last[slot] = y.clock
            else:
                y.hits[expert] += number
        limit = rule.moves if decode else rule.chunk_moves
        if rule.kind == "lru":
            moved = _lru_moves(y, rule, wanted, before, decode, limit)
        elif rule.kind == "heat":
            moved = _heat_moves(y, rule, wanted, rows, limit)
        elif rule.kind == "future":
            _slide(trace, y, ahead[layer], rule.half)
            moved = _hot_moves(y, rule, limit)
        else:
            moved = 0
        if decode:
            moves += moved
    return Counts(cold, moves, steps, looks, hit)


def _lru_moves(y: _Layer, rule: Rule, wanted: dict, before: int, decode: bool, limit: int) -> int:
    hot = sorted((-y.hits[e], e) for e in wanted if y.slot_of[e] < 0 and y.hits[e] >= rule.promote)
    cap = min(before, y.clock - _STALE_USES if y.clock > _STALE_USES else 0) if decode else before
    done = 0
    for _, expert in hot[:limit]:
        victim, oldest = -1, None
        for slot, held in enumerate(y.held):
            if held < 0:
                victim = slot
                break
            if y.last[slot] <= cap and (oldest is None or y.last[slot] < oldest):
                oldest, victim = y.last[slot], slot
        if victim < 0:
            break
        if y.held[victim] >= 0:
            y.slot_of[y.held[victim]] = -1
        y.held[victim] = expert
        y.slot_of[expert] = victim
        y.hits[expert] = 0
        if rule.stamp:
            y.clock += 1
            y.last[victim] = y.clock
        done += 1
    return done


def _heat_moves(y: _Layer, rule: Rule, wanted: dict, rows: int, limit: int) -> int:
    decay = math.exp2(-rows / rule.half)
    y.heat = [h * decay for h in y.heat]
    for expert, number in wanted.items():
        y.heat[expert] += number
    return _hot_moves(y, rule, limit)


def _hot_moves(y: _Layer, rule: Rule, limit: int) -> int:
    """The moves of a layer by its heat: the hottest expert that has no slot takes the place of the coldest slot while it is over `times` x that slot's heat + `more`."""
    done = 0
    for _ in range(limit):
        best = -1
        for expert, slot in enumerate(y.slot_of):
            if slot < 0 and (best < 0 or y.heat[expert] > y.heat[best]):
                best = expert
        victim = -1
        for slot, held in enumerate(y.held):
            if held < 0:
                victim = slot
                break
            if victim < 0 or y.heat[held] < y.heat[y.held[victim]]:
                victim = slot
        if best < 0 or victim < 0 or (y.held[victim] >= 0 and y.heat[best] <= y.heat[y.held[victim]] * rule.times + rule.more):
            break
        if y.held[victim] >= 0:
            y.slot_of[y.held[victim]] = -1
        y.held[victim] = best
        y.slot_of[best] = victim
        done += 1
    return done


# ------------------------------------------------------------------ the C++ twin

def _cache_dir() -> str:
    return native_cache or os.path.join(paths.campaign_root(), "native")


def build_native() -> str:
    """The C++ simulator's binary, built from `overgear/native/expsim.cpp` into the cache directory under a name that holds the source's digest (a changed source is another binary) and kept. ExpertsError when there
    is no compiler or the build fails (the compiler's last line is said)."""
    with open(SOURCE, "rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()[:12]
    target = os.path.join(_cache_dir(), "expsim-" + digest)
    if os.access(target, os.X_OK):
        return target
    os.makedirs(_cache_dir(), exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=_cache_dir(), prefix=".expsim.", suffix=".tmp")
    os.close(handle)
    try:
        done = subprocess.run([COMPILER, "-O2", "-std=c++17", "-o", temporary, SOURCE], capture_output=True, text=True, check=False)
        if done.returncode:
            lines = [line for line in (done.stderr or done.stdout).strip().splitlines() if line.strip()]
            raise ExpertsError("could not build the C++ simulator (%s -O2 -std=c++17 %s): %s" % (COMPILER, SOURCE, lines[-1] if lines else "exit code %d" % done.returncode))
        os.replace(temporary, target)
    except FileNotFoundError:
        raise ExpertsError("the C++ simulator needs g++ (%s was not found): run with --python for a short trace" % COMPILER) from None
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def _native_counts(trace: Trace, rules: list, slots: int | None) -> list:
    program = build_native()
    kinds = {"lru": 0, "heat": 1, "never": 2, "future": 3}
    text = "".join("%d %d %r %r %r %d %d %d\n" % (kinds[r.kind], r.promote, r.half, r.times, r.more, r.moves, r.chunk_moves, int(r.stamp)) for r in rules)
    done = subprocess.run([program, trace.path, str(slots or 0)], input=text, capture_output=True, text=True, check=False)
    if done.returncode:
        raise ExpertsError("the C++ simulator failed (exit %d): %s" % (done.returncode, (done.stderr.strip().splitlines() or ["no message"])[-1]))
    found = [Counts(*(int(word) for word in line.split())) for line in done.stdout.splitlines() if line.strip()]
    if len(found) != len(rules):
        raise ExpertsError("the C++ simulator answered %d lines for %d rules" % (len(found), len(rules)))
    return found


def use_native(trace: Trace, native: bool | None) -> bool:
    """Whether `counts` runs the C++ twin: yes when asked, no when asked not to, else for a trace of more than `NATIVE_FROM_CALLS` calls when the compiler is there."""
    if native is not None:
        return native
    return trace.calls > NATIVE_FROM_CALLS and shutil.which(COMPILER) is not None


def counts(trace: Trace, rules: list, slots: int | None = None, native: bool | None = None) -> list:
    """`Counts` of each rule of `rules` on `trace` with `slots` slots a layer (None: the trace's own). ExpertsError for a trace with no decode step and for fewer than one slot."""
    if slots is not None and slots < 1:
        raise ExpertsError("slots must be at least 1, got %d" % slots)
    if not trace.decode_steps:
        raise ExpertsError("%s has no decode step (a call of layer 0 with fewer than %d rows): there is nothing to count a step of" % (trace.path, DECODE_ROWS))
    if use_native(trace, native):
        return _native_counts(trace, rules, slots)
    return [_python_counts(trace, rule, slots) for rule in rules]


@dataclasses.dataclass(frozen=True)
class Row:
    """One rule's figures a decode step: the cold experts, the moves, the figure that ranks (`cold + move_cost x moves`) and the share of look-ups that hit, in percent."""
    rule: Rule
    cold: float
    moves: float
    cost: float
    hit: float


def simulate(trace: Trace, rules: list, slots: int | None = None, move_cost: float = DEFAULT_MOVE_COST, native: bool | None = None) -> list:
    """The rows of `rules` on `trace`, the cheapest first (the order of `rules` between equal figures)."""
    rows = []
    for rule, found in zip(rules, counts(trace, rules, slots, native)):
        per = found.cold / found.steps
        moved = found.moves / found.steps
        rows.append(Row(rule, per, moved, per + move_cost * moved, 100.0 * found.hits / found.looks if found.looks else 0.0))
    return sorted(rows, key=lambda row: row.cost)


# ------------------------------------------------------------------ the report

def _engine_row(rows: list, name: str = ENGINE_RULE) -> Row | None:
    return next((row for row in rows if row.rule.name == name), None)


def _saved(best: Row, engine: Row | None) -> float | None:
    """What `best` saves of the figure of `engine`, in percent; None without an engine row (or one that costs nothing)."""
    return 100.0 * (1 - best.cost / engine.cost) if engine and engine.cost else None


def _option_row(rows: list) -> Row | None:
    return next((row for row in rows if engine_option(row.rule)), None)


def split_ceiling(rows: list) -> tuple:
    """(the rows of the table, the cheapest row of the rules that know the next uses or None): `simulate` of the table's rules together with `ceiling_rules` ranks them all, and the ceiling is not a rule of the table."""
    table = [row for row in rows if row.rule.kind != "future"]
    ceiling = [row for row in rows if row.rule.kind == "future"]
    return table, min(ceiling, key=lambda row: row.cost) if ceiling else None


def room_percent(ceiling: Row | None, rule: Row | None) -> float | None:
    """How much less `ceiling` costs than `rule`, in percent: the most that a better rule could save of it. None without either, and for a rule that costs nothing. Negative when `rule` costs less."""
    return 100.0 * (1 - ceiling.cost / rule.cost) if ceiling and rule and rule.cost else None


def document(trace: Trace, rows: list, move_cost: float, slots: int | None, program: str, chunk_moves: int | None = None, ceiling: Row | None = None) -> dict:
    """`SIM.json`: the trace's sizes, the figures of every rule, the best one, the engine's and what the best saves, the best rule that an option of the engine runs and the ceiling (the cheapest rule
    that knows the next uses, with the room it leaves against that option), None when it was not simulated."""
    engine, stamped, best, option = _engine_row(rows), _engine_row(rows, ENGINE_RULE_STAMPED), rows[0], _option_row(rows)

    def figures(row: Row) -> dict:
        return {"rule": row.rule.name, "kind": row.rule.kind, "cold": row.cold, "moves": row.moves, "cost": row.cost, "hit_percent": row.hit}

    return {"trace": {"path": os.path.abspath(trace.path), "layers": len(trace.slots), "calls": trace.calls, "decode_steps": trace.decode_steps, "prompt_rows": trace.prompt_rows,
                      "experts": trace.experts, "k": trace.k, "slots": trace.slot_count, "dropped_bytes": trace.dropped},
            "slots": slots or trace.slot_count, "move_cost": move_cost, "chunk_moves": chunk_moves, "program": program,
            "best": figures(best), "engine": figures(engine) if engine else None, "saved_percent": _saved(best, engine),
            "engine_stamped": figures(stamped) if stamped else None, "saved_percent_stamped": _saved(best, stamped),
            "engine_option": {**figures(option), "argv": engine_option(option.rule)} if option else None,
            "ceiling": {**figures(ceiling), "room_percent": room_percent(ceiling, option)} if ceiling else None,
            "rows": [figures(row) for row in rows]}


def markdown(trace: Trace, rows: list, move_cost: float, slots: int | None, program: str, chunk_moves: int | None = None, ceiling: Row | None = None) -> str:
    """`SIM.md`: what was simulated, the table of the rules ranked by their figure, the best rule, what it saves against the engine's, the engine option of the best rule that has one and, with a ceiling,
    what a rule that knew the next uses would cost and how much of that the option already reaches."""
    engine, stamped, best, option = _engine_row(rows), _engine_row(rows, ENGINE_RULE_STAMPED), rows[0], _option_row(rows)
    lines = ["# Expert rules on %s" % os.path.basename(trace.path), "",
             "%d layers, %d slots a layer%s, %d calls of which %d are decode steps of layer 0 (%d prompt rows); K %d, %d experts a layer. A move costs %g cold experts. Run by %s."
             % (len(trace.slots), slots or trace.slot_count, "" if not slots else " (the trace's own: %d)" % trace.slot_count, trace.calls, trace.decode_steps, trace.prompt_rows,
                trace.k, trace.experts, move_cost, program)]
    if trace.dropped:
        lines.append("A torn last record of %d bytes was left out." % trace.dropped)
    lines += ["", "The figure that ranks the rules is the cold experts a step plus %g times the moves a step: the experts that the CPU computes from RAM and the experts that cross the bus to a slot, summed over the layers." % move_cost, "",
              "| rank | rule | cold a step | moves a step | figure | hits % |", "|---|---|---|---|---|---|"]
    lines += ["| %d | %s | %.1f | %.2f | %.1f | %.1f |" % (number, row.rule.name, row.cold, row.moves, row.cost, row.hit) for number, row in enumerate(rows, 1)]
    lines.append("")
    if engine is None:
        lines.append("Best: %s, figure %.1f. No rule of the engine's (%s) was simulated: no saving to state." % (best.rule.name, best.cost, ENGINE_RULE))
    elif best.rule.name == ENGINE_RULE:
        lines.append("Best: %s, figure %.1f: the engine's own rule is the cheapest of the table, so nothing is saved." % (best.rule.name, best.cost))
    else:
        lines.append("Best: %s, figure %.1f: %.0f %% less than the engine's rule (%s) at %.1f, %.1f cold experts and %.2f moves a step instead of %.1f and %.2f."
                     % (best.rule.name, best.cost, 100 * (1 - best.cost / engine.cost), ENGINE_RULE, engine.cost, best.cold, best.moves, engine.cold, engine.moves))
    if stamped is not None and engine is not None and best.rule.name not in (ENGINE_RULE, ENGINE_RULE_STAMPED):
        lines.append("Against the engine's rule with the stamp that its commit gives a moved slot (%s, figure %.1f): %.0f %% less. The engine's commit stamps a moved slot and the hand-made simulator's rule did not, which makes the rule of its table dearer than the engine's own: "
                     "the saving above is against that table's rule, this one against the engine's as its code reads." % (ENGINE_RULE_STAMPED, stamped.cost, _saved(best, stamped)))
    if option is None:
        lines.append("No rule of the table is an option of the engine: `--expert-heat N` is a heat rule of margin x%g +%g." % ENGINE_HEAT_MARGIN)
    else:
        lines.append("The best rule that the engine has an option for is %s, figure %.1f: `%s` (patch 0003: margin x%g +%g, at most 2 moves a layer in a decode step and %d in a prompt chunk)."
                     % (option.rule.name, option.cost, " ".join(engine_option(option.rule)), *ENGINE_HEAT_MARGIN, ENGINE_HEAT_CHUNK_MOVES))
        if chunk_moves is not None and chunk_moves != ENGINE_HEAT_CHUNK_MOVES:
            lines.append("The table moved at most %d experts of a layer in a prompt chunk, the engine's option at most %d: the engine's figure is not exactly this one (`--chunk-moves %d` simulates it)."
                         % (chunk_moves, ENGINE_HEAT_CHUNK_MOVES, ENGINE_HEAT_CHUNK_MOVES))
    if ceiling is not None:
        lines.append(_ceiling_sentence(ceiling, option, engine))
    lines += ["", "This is a simulation of rules on a recorded trace, not a measurement: it ranks the rules and does not judge them. `explore` measures an arm that has the option, and a series judges it."]
    return "\n".join(lines) + "\n"


def _ceiling_sentence(ceiling: Row, option: Row | None, engine: Row | None) -> str:
    """The figure of a rule that knows the next uses and, against the best option of the engine, the room it leaves and how far from the engine's own rule that option already goes."""
    text = "Room left: a rule that knows the uses of the next %s rows (`%s`, which no engine can run) would cost %.1f." % (_number(ceiling.rule.half), ceiling.rule.name, ceiling.cost)
    room = room_percent(ceiling, option)
    if option is None:
        return text + " No rule of the table is an option of the engine to put against it."
    if room is None or room <= 0:
        return text + " The best rule that the engine has an option for (%s) costs %.1f, no more than that figure: a rule that knows the next uses leaves no room for a better one." % (option.rule.name, option.cost)
    text += " The best rule that the engine has an option for (%s) costs %.1f: the rule that knows the next uses costs %.0f %% less, so no better rule can save more than about %.0f %%" % (option.rule.name, option.cost, room, room)
    if engine is not None and engine.cost > ceiling.cost:
        return text + "; it already goes %.0f %% of the way from the engine's rule (%s, %.1f) to that figure." % (100 * (engine.cost - option.cost) / (engine.cost - ceiling.cost), engine.rule.name, engine.cost)
    return text + "."


# ------------------------------------------------------------------ the arm that records a trace

def experts_dir(campaign: Campaign) -> str:
    return os.path.join(campaign.dir, "experts")


def trace_dir(campaign: Campaign, name: str) -> str:
    return os.path.join(experts_dir(campaign), name)


def trace_path(campaign: Campaign, name: str) -> str:
    return os.path.join(trace_dir(campaign, name), TRACE_FILE)


def _intake_done(campaign: Campaign) -> None:
    status = campaign.state["phases"]["intake"]["status"]
    if status != "done":
        raise ExpertsError("intake is %s: the arm is checked against the files of the model, which a finished intake recorded; next: %s" % (status, campaign.next_step()))


def _with_trace_flag(spec: arms.ArmSpec, path: str) -> arms.ArmSpec:
    """The arm with `--expert-trace <path>` added to the engine's words (`config_patch`: a Strata engine's flags are not `extra_argv`'s, `arms.check_additions`)."""
    patch = copy.deepcopy(spec.config_patch or {})
    patch.setdefault("strata_nemochonk", {}).setdefault("extra_args", []).extend([TRACE_FLAG, path])
    return dataclasses.replace(spec, config_patch=patch)


def _trace_spec(arm_file: str, name: str, names: list, variant: str | None) -> arms.ArmSpec:
    """The arm of `arm_file` as the trace's: its name, the workloads of the trace, the variant when one is given. ExpertsError for an engine that is not strata-nemochonk, an unknown workload and an arm that
    names the trace flag itself; the rest `arms.check_spec` refuses."""
    for workload in names:
        if workload not in workloads.WORKLOADS:
            raise ExpertsError("unknown workload %r (the workloads are %s)" % (workload, ", ".join(workloads.WORKLOADS)))
    spec = dataclasses.replace(series.spec_file(arm_file, names, replace_workloads=True), name=name)
    if variant is not None:
        spec = dataclasses.replace(spec, variant=variant)
    if spec.engine != ENGINE:
        raise ExpertsError("only %s writes a trace of experts (its option %s, patch 0003); the arm file's engine is %s" % (ENGINE, TRACE_FLAG, spec.engine))
    words = ((spec.config_patch or {}).get("strata_nemochonk") or {}).get("extra_args") or []
    if TRACE_FLAG in words:
        raise ExpertsError("the arm file already has %s in its extra_args: the trace job gives the flag its own path" % TRACE_FLAG)
    arms.check_spec(_with_trace_flag(spec, os.path.join(os.sep, "trace")))
    return spec


def _names(text: str) -> list:
    return [word for word in text.split(",") if word]


def submit(campaign: Campaign, config: dict, arm_file: str, name: str, names: list, variant: str | None, root: str = "/") -> dict:
    """The command `experts trace`: check everything that can be checked before the GPU is asked for, then submit `experts trace-run`. Returns {"job", "warnings"} as `probe.submit` does. The model that drives
    the command is refused first (the job's reservation would stop it); a name that has a directory is refused (a trace that was started and killed is run again by hand with `run`)."""
    handoff.refuse_own_driver(campaign, config, os.environ)
    _intake_done(campaign)
    spec = _trace_spec(arm_file, name, names, variant)
    directory = trace_dir(campaign, name)
    if os.path.exists(directory):
        raise ExpertsError("trace %r exists: %s: give another name (a trace that was started and killed is run again by hand: scripts/overgear run %s -- experts trace-run %s <arm file> %s)"
                           % (name, directory, campaign.state["slug"], campaign.state["slug"], name))
    warned = phases.check_arms(config, [spec], root, campaign)
    argv = ["experts", "trace-run", campaign.state["slug"], os.path.abspath(arm_file), name, "--workloads", ",".join(names)]
    if variant is not None:
        argv += ["--variant", variant]
    return {"job": jobs.submit(campaign, argv), "warnings": warned}


def run_trace(campaign: Campaign, config: dict, arm_file: str, name: str, names: list, variant: str | None, root: str = "/", note: Callable[[str], None] = print) -> str:
    """The job `experts trace-run`: run the arm with the engine's trace on and return the path of the trace. The engine writes `expert.trace.partial`; when the arm ended well the file is synced and renamed to
    `expert.trace`, so a trace that exists is a whole one. A trace that exists is not made again (said, the GPU not held). ExpertsError when the arm failed (its `arm.json` stays with the reason, the partial file is
    removed) and when the arm ended well but the engine wrote no trace (an engine built without patch 0003 does not know the flag)."""
    _intake_done(campaign)
    final = trace_path(campaign, name)
    if os.path.exists(final):
        note("trace %s: done before, skipped" % name)
        return final
    spec = _trace_spec(arm_file, name, names, variant)
    partial = final + ".partial"
    os.makedirs(os.path.dirname(final), exist_ok=True)
    if os.path.exists(partial):
        os.unlink(partial)  # what a killed run left
    spec = _with_trace_flag(spec, partial)
    with series.gpu_hold(campaign, config, "overgear experts trace %s of %s" % (name, campaign.state["slug"]), note) as rid:
        series._wait_for_quiet(root, name, note)
        launcher.check_held(rid)  # the wait can be long: an engine that starts after the launcher dropped the reservation starts beside whatever it loaded
        jobs.set_status("experts trace %s" % name)
        result = arms.run_arm(spec, os.path.join(os.path.dirname(final), "arm"), copy.deepcopy(overgear_rules.DEFAULTS), config, root=root, note=note, invariants=campaign.state["invariants"])
    record = os.path.join(os.path.dirname(final), "arm", name, "arm.json")
    if result["failed"]:
        if os.path.exists(partial):
            os.unlink(partial)
        raise ExpertsError("trace %s failed: %s; its record is %s, and another name runs it again" % (name, result["failed"], record))
    if not os.path.exists(partial):
        raise ExpertsError("trace %s: the engine wrote no trace: the arm ended well but %s was not created, so the engine was built without %s (patch 0003 of strata-nemochonk): "
                           "give --variant the variant that has it" % (name, partial, TRACE_FLAG))
    with open(partial, "rb") as stream:
        os.fsync(stream.fileno())
    os.replace(partial, final)
    campaign.journal("experts", "trace %s: %.1f MiB of experts asked for, by the arm file %s (workloads %s, engine %s%s)\nfile: %s"
                     % (name, os.path.getsize(final) / (1 << 20), os.path.abspath(arm_file), ",".join(names), spec.engine, ", variant %s" % spec.variant if spec.variant else "", final))
    return final


# ------------------------------------------------------------------ commands

def _cmd_trace(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    found = submit(campaign, firemine_config.load(), args.arm_file, args.name, _names(args.workloads), args.variant, root=args.root)
    for arm, why in found["warnings"].items():
        print(phases.memory_warning("arm %s: %s" % (arm, why)))
    jobs.announce(campaign, found["job"])
    return 0


def _cmd_trace_run(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    with jobs.sigterm_unwinds():  # a kill leaves the GPU lock and the reservation
        final = run_trace(campaign, firemine_config.load(), args.arm_file, args.name, _names(args.workloads), args.variant, root=args.root, note=_say)
    print("file: %s" % final)
    print("next: scripts/overgear experts simulate %s" % final)
    return 0


def _cmd_simulate(args) -> int:
    trace = load(args.trace)
    rules = default_rules(args.chunk_moves) + ceiling_rules(args.chunk_moves)
    out = args.out or os.path.dirname(os.path.abspath(args.trace))
    os.makedirs(out, exist_ok=True)
    program = "the C++ twin (overgear/native/expsim.cpp)" if use_native(trace, False if args.python else None) else "Python"
    # no CPU work while a measurement runs: the lock is the one that every arm holds, and no engine of the launcher is stopped for this; the load log has it as a step of its own (`overgear.powerlog`)
    with series.gpu_lock(_say, "overgear experts simulate %s" % os.path.basename(os.path.dirname(os.path.abspath(args.trace)))):
        rows, ceiling = split_ceiling(simulate(trace, rules, slots=args.slots, move_cost=args.move_cost, native=False if args.python else None))
    for name, text in (("SIM.md", markdown(trace, rows, args.move_cost, args.slots, program, args.chunk_moves, ceiling)),
                       ("SIM.json", json.dumps(document(trace, rows, args.move_cost, args.slots, program, args.chunk_moves, ceiling), indent=2, allow_nan=False) + "\n")):
        fsio.write_text(os.path.join(out, name), text)
        print("file: %s" % os.path.join(out, name))
    best = rows[0]
    print("best: %s, figure %.1f, %.1f cold experts and %.2f moves a step (%d rules, run by %s)" % (best.rule.name, best.cost, best.cold, best.moves, len(rows), program))
    room = room_percent(ceiling, _option_row(rows))
    print("ceiling: %s, figure %.1f%s" % (ceiling.rule.name, ceiling.cost, "" if room is None else ", %.1f %% less than the best rule that an option of the engine runs" % room))
    return 0


def _cmd_experts(args) -> int:
    return {"trace": _cmd_trace, "trace-run": _cmd_trace_run, "simulate": _cmd_simulate}[args.experts_command](args)


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "experts", "the experts of strata-nemochonk: trace which experts every MoE call asked for, simulate rules for the card's expert cache on it",
                            cli.guarded(_cmd_experts, ERRORS))
    actions = group.add_subparsers(dest="experts_command", metavar="ACTION", required=True)
    text = "record the experts of every MoE call: check the arm and submit the job `experts trace-run`, which runs it with the engine's --expert-trace on"
    trace = actions.add_parser("trace", help=text, description=text)
    text = "the job of `experts trace`: hold the GPU, run the arm with the trace on and keep the trace whole as <campaign>/experts/<name>/expert.trace"
    run = actions.add_parser("trace-run", help=text, description=text)
    naming = "the name of the trace and of its arm: one directory name under <campaign>/experts/ that nothing has yet"
    for parser in (trace, run):
        parser.add_argument("slug")
        parser.add_argument("arm_file", metavar="arm-file", help="the arm of strata-nemochonk to run with the trace on (its workloads are replaced by --workloads)")
        if parser is trace:
            parser.add_argument("--name", required=True, help=naming)
        else:
            parser.add_argument("name", help=naming)
        parser.add_argument("--workloads", default=DEFAULT_WORKLOADS, help="the workloads the trace is recorded on (default %(default)s)")
        parser.add_argument("--variant", help="the id of an engine variant that has patch 0003 (default: the arm file's own, else the pinned engine)")
        parser.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests
    text = "replay a trace under rules for the card's expert cache and write SIM.md and SIM.json beside it: the table, the best rule and what it saves"
    simulate_ = actions.add_parser("simulate", help=text, description=text)
    simulate_.add_argument("trace", help="a trace file (<campaign>/experts/<name>/expert.trace, or the file of an engine run with --expert-trace)")
    simulate_.add_argument("--out", help="the directory of SIM.md and SIM.json (default: the trace's)")
    simulate_.add_argument("--slots", type=int, help="slots of each layer to simulate (default: the trace's own)")
    simulate_.add_argument("--move-cost", type=float, default=DEFAULT_MOVE_COST, help="what a move costs in cold experts (default %(default)g)")
    simulate_.add_argument("--chunk-moves", type=int, default=DEFAULT_CHUNK_MOVES, help="the most moves a layer makes in a prompt chunk under a heat rule (default %(default)d; patch 0003's option moves " + str(ENGINE_HEAT_CHUNK_MOVES) + ")")
    simulate_.add_argument("--python", action="store_true", help="run the rules in Python even for a long trace (slow: the C++ twin is for traces of more than %d calls)" % NATIVE_FROM_CALLS)
