"""What the readers of a profile share (`overgear.findings` asks them): the bytes of a model's header, a part with its floor, and the base of a reader.

A **reader** is the piece of `findings` that belongs to one kind of engine: it knows the section of PROFILE.json that the engine's profile writes, splits it into parts, and holds the rules that its table
(`overgear/findings/<engine>.json`) names. The table says which reader it is for (`reader`), so nothing else asks which engine it is: `overgear.nemofindings` reads the step timers and the kernel
recorder of strata-nemochonk. What a part, a floor and a finding are is in the docstring of `overgear.findings`.
"""

from __future__ import annotations

import re

from firemine import gguf
from overgear import machine

GIB = 1 << 30
MIB = 1 << 20
# A tensor with a dimension under this is no matrix (a norm, a bias, a state of a few numbers, a convolution of 4 taps): no product of the matrix units is made with it.
MATRIX_MIN = 16
RECOMMENDED = re.compile(r"(\S+) = recommended|recommended:? (\S+)")
# A number as an option takes it, the text between the brackets of an argument that lists its values (`<0|1>`, `[on|off|auto]`, `{none,linear}`), and a value that the help itself lists, one to a line (`- isolate: ...`).
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
LISTED_ARGUMENT = re.compile(r"[<\[{]?([^<>\[\]{}|,]+(?:[|,][^<>\[\]{}|,]+)+)[>\]}]?")
LISTED_VALUE = re.compile(r"(?:^| )- ([\w.-]+):")


class FindingsError(ValueError):
    pass


def gib(value) -> str:
    return "%.2f" % value


def percent(share: float) -> str:
    return "%d %%" % round(share * 100)


def rounded(value, digits: int = 1):
    """`value` to `digits` decimals (a whole number, not `462.0`, for none); None stays None."""
    if value is None:
        return None
    return int(round(value)) if digits == 0 else round(value, digits)


# ------------------------------------------------------------------ the bytes of the model

def tensor_groups(path: str, table: dict) -> dict:
    """The bytes and the flops that the model's header gives for what a pass reads, from the file at `path` (the header only: any shard) and the table's `groups`: `{"arch", "layers",
    "trunk_layers", "experts", "experts_used", "vocab", "moe_layers", "mtp_moe_layers", "expert_bytes" (one expert of a MoE layer: its matrices over the number of experts), "fixed_bytes" (the trunk's
    tensors that are not experts: a pass reads each of them once whatever the number of rows), "tail_bytes" (those of them in the blocks after the last one that has experts, 0 for a model without
    experts), "head_bytes", "head_row_bytes", "embedding_bytes", "mtp_dense_bytes" (the MTP block's tensors that are not experts), "expert_pair_flops" (what one routed expert of a MoE layer does for one token: twice the weights of its matrices), "trunk_flops" (what one token meets in the trunk's
    matrices that are not experts: twice their weights), "attention" (`{"layers", "heads", "key_length", "value_length", "top_k"}` of the layers that have an indexer, None when the header
    lacks one of the numbers), "expert_layers", "head_tied", "groups": {"trunk" | "mtp" | "outside": {group: bytes}}}`. A matrix is a tensor of two dimensions of `MATRIX_MIN` or more: a product of a row of one token by it is
    twice its elements in flops. The first of the table's `groups` whose pattern is in a tensor's name holds it, else `other`. A model without experts has 0 for every number of them. `expert_layers`
    is `[[block, bytes], ...]`, the experts of each MoE layer of the trunk (an engine may keep those of the first layers in RAM), and `head_tied` says that the file has no output head of its own: the
    embedding is the head, and `head_bytes` are its bytes. FindingsError for a file that is not a GGUF."""
    try:
        model = gguf.open_model(path)
    except (gguf.GgufError, OSError) as error:
        raise FindingsError("cannot read the header of %s: %s" % (path, error)) from None
    arch = model.metadata.get("general.architecture")

    def number(key: str, default=None):
        value = model.metadata.get("%s.%s" % (arch, key))
        return value if isinstance(value, int) and not isinstance(value, bool) else default

    layers, nextn = number("block_count", 0), number("nextn_predict_layers", 0)
    trunk = layers - nextn
    patterns = [(each["id"], re.compile(each["match"])) for each in table["groups"]]
    groups: dict = {"trunk": {}, "mtp": {}, "outside": {}}
    expert_blocks: dict = {}
    fixed_blocks: dict = {}  # {a block of the trunk: the bytes of its tensors that are not experts}
    expert_flops: dict = {}
    trunk_flops = 0
    indexed: set = set()
    for name, tensor in model.tensors.items():
        size = tensor.payload_bytes if tensor.payload_bytes is not None else tensor.stored_bytes
        block = re.match(r"blk\.(\d+)\.", name)
        scope = "outside" if not block else "mtp" if int(block.group(1)) >= trunk else "trunk"
        group = next((each for each, pattern in patterns if pattern.search(name)), "other")
        groups[scope][group] = groups[scope].get(group, 0) + size
        matrix = len(tensor.dims) >= 2 and tensor.dims[0] >= MATRIX_MIN and tensor.dims[1] >= MATRIX_MIN
        if group == "experts" and block:
            expert_blocks[int(block.group(1))] = expert_blocks.get(int(block.group(1)), 0) + size
            if matrix:  # one expert of the stack: the first two dimensions
                expert_flops[int(block.group(1))] = expert_flops.get(int(block.group(1)), 0) + 2 * tensor.dims[0] * tensor.dims[1]
        elif scope == "trunk":
            fixed_blocks[int(block.group(1))] = fixed_blocks.get(int(block.group(1)), 0) + size
            trunk_flops += 2 * tensor.dims[0] * tensor.dims[1] if matrix else 0
        if scope == "trunk" and ".indexer." in name:
            indexed.add(int(block.group(1)))
    experts = number("expert_count", 0)
    in_trunk = sorted(block for block in expert_blocks if block < trunk)
    first = (in_trunk or sorted(expert_blocks) or [None])[0]
    attention = {"layers": len(indexed), "heads": number("attention.head_count"), "key_length": number("attention.key_length"), "value_length": number("attention.value_length"),
                 "top_k": number("attention.indexer.top_k")}
    if not indexed or any(value is None for value in attention.values()):
        attention = None
    vocab = number("vocab_size") or (model.metadata["tokenizer.ggml.tokens"].count if hasattr(model.metadata.get("tokenizer.ggml.tokens"), "count") else 0)
    tied = not groups["outside"].get("head", 0)
    head = groups["outside"].get("embedding" if tied else "head", 0)
    return {"arch": arch, "layers": layers, "trunk_layers": trunk, "experts": experts, "experts_used": number("expert_used_count", 0), "vocab": vocab,
            "moe_layers": sum(1 for block in expert_blocks if block < trunk), "mtp_moe_layers": sum(1 for block in expert_blocks if block >= trunk),
            "expert_bytes": expert_blocks[first] // experts if first is not None and experts else 0, "fixed_bytes": sum(fixed_blocks.values()),
            "tail_bytes": sum(size for block, size in fixed_blocks.items() if block > in_trunk[-1]) if in_trunk else 0,
            "head_bytes": head, "head_row_bytes": head // vocab if vocab else 0, "embedding_bytes": groups["outside"].get("embedding", 0),
            "mtp_dense_bytes": sum(size for group, size in groups["mtp"].items() if group != "experts"), "expert_pair_flops": expert_flops.get(first, 0), "trunk_flops": trunk_flops,
            "attention": attention, "expert_layers": [[block, expert_blocks[block]] for block in in_trunk], "head_tied": tied, "groups": groups}


# ------------------------------------------------------------------ parts and floors

def part(name: str, ms: float, bytes_: float | None, bandwidth: float | None, by: str | None, view: str, thresholds: dict, total_ms: float | None = None, flops: float | None = None,
          flops_max: float | None = None, rate: float | None = None, least: tuple | None = None) -> dict:
    """One part: its time, and, when its bytes and the bandwidth are known, or its flops and the rate (TFLOP/s) are, or the caller says its `least` (`(ms, by, how it was counted)`), its floor (the largest of them) and
    what is left. `by` is what the floor is of (`ram`, `vram`, `matrix` or `launches`), `flops` the least that the part did, `flops_max` the most (the same where they are known exactly), `tflops_max` the most that it can have done a second,
    `room_share` what is left over the time of the view (`total_ms`). `bound` says that it is within `bound_share` of its floor (never of the price of its launches: fewer of them cost less), and `error` that it is faster than it: then the figures cannot be
    right and there is no room."""
    floors = [least] if least else []
    if bytes_ and bandwidth:
        floors.append((bytes_ / (bandwidth * 1e9) * 1000, by, "%.0f MB at %.1f GB/s" % (bytes_ / 1e6, bandwidth)))
    if flops and rate:
        floors.append((flops / (rate * 1e12) * 1000, "matrix", "%.0f GFLOP at %.1f TFLOP/s" % (flops / 1e9, rate)))
    floor, floor_by, what = max(floors) if floors else (None, None, None)
    entry = {"part": name, "view": view, "ms": rounded(ms, 3), "floor_ms": rounded(floor, 3), "bytes": None if bytes_ is None else int(bytes_), "by": floor_by,
             "flops": None if flops is None else int(flops), "flops_max": None if flops_max is None else int(flops_max),
             "tflops_max": None if not flops_max or not ms else rounded(flops_max / (ms / 1000) / 1e12, 2), "room_ms": None, "room_share": None, "bound": False, "error": None}
    if floor is None:
        return entry
    if floor > ms * (1 + thresholds["error_share"]):
        entry["error"] = ("the floor (%.2f ms: %s) is above the time that was measured (%.2f ms): the figures cannot be right, the bytes, the flops or the rates are wrong "
                          "(or the profile and the machine's figures are of other runs)" % (floor, what, ms))
        return entry
    entry["room_ms"] = rounded(ms - floor, 3)
    entry["room_share"] = rounded((ms - floor) / total_ms, 4) if total_ms else None
    entry["bound"] = floor_by != "launches" and ms <= floor * (1 + thresholds["bound_share"])
    return entry


# ------------------------------------------------------------------ a reader

class Reader:
    """What a rule reads: the section of the profile and the table, the machine's figures, the bytes of the model, and the numbers that follow from them. A reader of one kind of engine adds its own.

    A reader gives `RULES` (`{the name that a table uses: the rule}`, a rule being a function of the reader and the table's entry that returns the hits, `{"value", "fields"}` and, when they are the hit's own and not
    the entry's, `part`, `workload`, `min`), `TABLE_KEYS` (the keys that its table has besides the common ones), `CLASSED` (whether every `arm` cure of its table says if the arithmetic of the engine changes), and, of
    an engine that started, `start`: `{"flags", "options", "env"}`, what the start that the profile read was made of, which a cure is compared with. `notes` is what could not be judged and why. `drafting` is what no
    profile says and `overgear.findings.ask` lays on the reader: what one draft more costs, by the arms that the campaign ran (`overgear.counters.draft_cost`), None when it is not known. `steps` is laid on it too: the larger
    steps for a prompt that fit in the buffers of the start (`measured_steps` of `overgear.screen.base_row`), "" when none does, None when nobody measured them. So is `cache_room`, the MiB of the expert cache that
    fits where the start keeps whole layers on the card (`cache_room_mib` of the same row), None when there is no such room."""

    RULES: dict = {}
    TABLE_KEYS: tuple = ()
    CLASSED = False

    def __init__(self, profile: dict, machine_facts: dict, intake: dict, groups: dict, table: dict, flags: dict | None = None):
        self.table, self.section, self.engine = table, profile[table["section"]], profile["engine"]
        self.machine, self.intake, self.groups, self.flags = machine_facts, intake, groups, flags
        self.start: dict = {"flags": {}, "options": {}, "env": {}}
        self.drafting: dict | None = None
        self.steps: str | None = None
        self.cache_room: int | None = None
        self.notes: list = []
        self.ram_gbps = self.vram_gbps = self.matrix_tflops = None

    def read_machine(self, threads: int) -> None:
        """Take the bandwidths of the machine file, the RAM's at the engine's `threads`, and say in the notes what it does not have."""
        facts = self.machine
        self.matrix_tflops = facts.get("matrix_tflops")
        replaced = facts.get("replaced")
        if facts.get("at") is None and replaced:
            self.notes.append("the machine file is not used (%s): `scripts/overgear machine` measures it" % replaced["why"])
        self.ram_gbps = machine.ram_gbps(facts, threads)
        self.vram_gbps = facts.get("vram_read_gbps")
        if self.ram_gbps is None:
            self.notes.append("the machine file has no RAM figure: the floors of what the CPU reads are not given (scripts/overgear machine measures it)")
        if self.vram_gbps is None:
            self.notes.append("the machine file has no figure for the card's memory%s: the floors of what the card reads are not given" % (
                " (%s)" % facts["gpu_note"] if facts.get("gpu_note") else ""))

    def row(self) -> dict:
        """The start as the catalog's predicates read a row of the matrix (`knobs.applicable`)."""
        return {**self.start["options"], "kv_type": self.start["flags"].get("-ctk", "f16"), "measured_steps": self.steps, "cache_room_mib": self.cache_room}

    def fields(self) -> dict:
        """The fields every `says` and every cure may use, besides the hit's own."""
        return {}

    def threads(self) -> int:
        """The CPU threads of the engine: the RAM's bandwidth depends on them."""
        raise NotImplementedError

    def parts(self) -> list:
        """The parts of a decode step and of a prompt chunk with their floors (`part`), in any order."""
        raise NotImplementedError


def ranked(parts: list) -> list:
    """The parts, the largest `room_share` first, and the ones with no room after those that have one, by their names."""
    return sorted(parts, key=lambda entry: (entry["room_share"] is None, -(entry["room_share"] or 0.0), entry["part"]))


def recommended_value(option: dict) -> str | None:
    """The value that the help of an option (`overgear.flags.parse_help`) recommends, None when it recommends none that the option can have: the word after `recommended` is a value only when it is one of those that the
    argument lists, or that the help lists for it, and for an option that lists none when it is a number. An option without an argument has no value. (llama.cpp's `--numa TYPE` says that "it is recommended to drop the
    system page cache": `to` is no strategy of it, and the engine would not start.)"""
    argument, help_ = option.get("argument"), option["help"]
    if not argument:
        return None
    listed = LISTED_ARGUMENT.fullmatch(argument)
    choices = re.split(r"[|,]", listed.group(1)) if listed else LISTED_VALUE.findall(help_)
    for found in RECOMMENDED.finditer(help_):
        value = (found.group(1) or found.group(2)).strip(".,;)(")
        if (value in choices) if choices else NUMBER.fullmatch(value):
            return value
    return None


def rule_unused_switch(ctx: Reader, entry: dict) -> list:
    """A switch of the engine's help that nothing in firemine passes (`overgear.flags`) and whose help says which value it recommends (`recommended_value`), when the start does not have it."""
    if ctx.flags is None:
        return []
    excluded = set(ctx.table["not_a_speed_switch"])
    hits = []
    for option in ctx.flags.get("unused", []):
        value = recommended_value(option)
        long_flags = [flag for flag in option["flags"] if flag.startswith("--")]
        if value is None or not long_flags or set(option["flags"]) & excluded:
            continue
        flag = long_flags[0]
        if any(ctx.start["flags"].get(each) == value for each in option["flags"]):
            continue
        text = (" ".join(option["flags"]) + " " + option["help"]).lower()
        part = next((each["part"] for each in ctx.table["switch_parts"] if any(word in text for word in each["words"])), "any")
        hits.append({"value": value, "part": part, "fields": {"flags": ", ".join(option["flags"]), "flag": flag, "value": value, "help": option["help"]}})
    return hits
