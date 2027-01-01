"""`nemofindings`: the reader of a strata-nemochonk profile for `overgear.findings`: the parts of a decode step and of a prompt chunk, their floors, and the rules of
the table `overgear/findings/strata-nemochonk.json`. The section is `PROFILE.json["nemochonk"]` (`overgear.nemoprofile`): the engine's step timers and the kernel recorder's records.

**The timers and the records each have a step of their own**, in milliseconds of two runs, and count it in two ways: the timers the steps that drafted, the records every pass of the trunk. A share of a step is
therefore always of the step that its milliseconds are of (`timers`, `card`), and the bytes of a step, which the timers counted (the experts that ran on the card), are put over the records' milliseconds only when
the two count the same step (`NemochonkReader.one_step`: within `nemoprofile.CARD_STEP_TOLERANCE`); else the parts `card experts` and `card dense products` have no floor, `card_kernels` is not judged and a note says why.

**The parts of a decode step.** `timers`: `trunk`, whose floor is what a layer has to do one thing after the other (`_trunk`), `head`, `drafts` and `end`. The engine's last wait of a pass is in its last layer with experts,
so the card's work of the blocks after it (`tail_bytes`: two of Nano's 40, 292 MB) is in the time of `head`, and its bytes are in that floor. `card`: the kernels of each of the table's `kernel_groups` with the bytes that they
read, `card other kernels` (what no group names), `card launches` and `card gaps` (the gaps under and over ten microseconds: at least the card's own gap between two kernels, `launch_gap_us` of the machine, for each) and
`card waits`. When the two count the same step, the milliseconds of the trunk are in the parts of `card` too, cut by what the card did, each with its own floor or its own rule: `cut_by` of the trunk names them, and whoever
looks for room that nothing explains looks at those.

The rules of a decode step:

- `cpu_isa`: the kernel set that the engine's load line names for the CPU's experts is narrower than the widest of `isa_sets` that the CPU has, and the CPU holds up a tenth of a decode
  step, or a fifth of a prompt chunk at the RAM's floor;
- `cpu_experts`: the CPU's experts hold up at least a tenth of a step (the card's own waits of over 50 us when the recorder's records are there, else the timers' wait);
- `draft_head`: the rows of the LM head that a draft reads are more than a quarter of its bytes, and the list of rows (`--draft-vocab`) leaves more than half the vocabulary;
- `idle_vram`: the context's K/V memory that the card reserves is over a gibibyte and the longest prompt of the workloads leaves three quarters of it empty;
- `card_kernels`: a kernel group's bytes over its time is under three quarters of the card's memory bandwidth (the experts' kernels, those of the passes that verify and those of the passes of one token: the experts
  that ran on the card and the drafts' own, times one expert's bytes; and the products by the matrices that are no experts);
- `card_other`: the part `card other kernels` is over a tenth of a step: the kernels that no group of the table names, which read little and are many (the routers, the recurrent mixers' states, the norms);
- `card_launches`: the gaps under ten microseconds between kernels add up to a seventh of a step;
- `few_accepted`: a workload gives under 1.6 tokens a step;
- `unused_switch`: `overgear.findbase.rule_unused_switch`.

The **reading of a prompt** has its own parts, `view` `read`, a chunk's and not a step's (`read experts`, `read trunk matrices`, `read attention`, `read dequantization`,
`read other kernels`, `read host copies`, `read launches`, `read gaps` and `read waits`, from the table's `read_groups` and the profile's `read_card`), and its own rules. A part's floor is the larger of two:
its bytes over the card's memory (the experts that the slots hold are read once a chunk) and its **flops over a rate**. The flops come from the header like the bytes (`tensor_groups`): the
trunk's matrices are twice their weights for each token of the chunk; a routed expert does `expert_pair_flops` for each token, and the chunk's routed experts are `chunk x experts_used x
moe_layers`, of which the card ran a number that is not known (all of them at most, the share of its slots at least: `flops_max` and `flops`, and the floor is of the least); the attention of
a query is `2 x heads x (key_length + value_length)` for each key it attends to, which is its position and at most `top_k` (the positions are those of the client's reads, `spans`). The rate is
the best that the card has been seen to reach: the machine's `matrix_tflops`, or the rate of a group of the chunk whose flops are exact (the trunk's products) when that is higher; with neither
no arithmetic is a floor. A figure is not stated when its numbers are not known. The rules:

- `read_card_arithmetic`: a group of matrix products that takes over a tenth of a chunk does at most (`flops_max` over its time) under a quarter of that rate; one finding for each such group;
- `read_rows`: the experts take over a tenth of a chunk on the matrix units' kernel, which reads and decodes the weights of an expert once for a group of up to 64 tokens, and a chunk gives an expert fewer than those;
- `read_cpu`: the card's waits of over a millisecond (the CPU's experts) are over a fifth of a chunk;
- `read_chunk`: what a chunk costs whatever its length is over a tenth of it: the dequantization of the weights, the launches and the card's waits for the CPU's experts, which read their weights
  from the RAM again for every chunk (a larger chunk pays them fewer times for the same prompt);
- `read_other`: the part `read other kernels` is over a fifth of a chunk: the kernels that no group of the table names, with the card's own copies and fills, and the kernels past the 30 rows of
  the profile (`read_card.rest`); the copies between the host and the card are the part `read host copies`.
"""

from __future__ import annotations

from overgear.findbase import MIB, FindingsError, Reader, gib, part, percent, ranked, rounded, rule_unused_switch
from overgear.nemoprofile import CARD_STEP_TOLERANCE, HOST_COPIES, KERNELS_SHOWN

# The first context of an elastic start that is given to the engine, when no prompt of the workloads asks for more.
KV_INIT_FLOOR = 32768
# How many of the kernels that no group names a finding lists.
OTHER_SHOWN = 6


class NemochonkReader(Reader):
    """The section `nemochonk` of PROFILE.json, with what its rules read in one place."""

    TABLE_KEYS = ("isa_sets", "kernel_groups", "read_groups")

    def __init__(self, profile: dict, machine_facts: dict, intake: dict, groups: dict, table: dict, flags: dict | None = None):
        super().__init__(profile, machine_facts, intake, groups, table, flags)
        if not groups["moe_layers"] and not groups["mtp_moe_layers"]:
            raise FindingsError("%s has no expert tensors: the table of %s is for a model with experts" % (intake["model"]["path"], self.engine))
        if "read_card" not in self.section:
            raise FindingsError("this PROFILE.json was written before the reading of a prompt was profiled (the section has no `read_card`): `scripts/overgear profile-report <slug>` writes it again")
        if self.section["read_card"] is not None and "rest" not in self.section["read_card"]:
            # A profile of before the kernels past the listed ones were summed (the loop of `improve` takes the profile of a round before when the engine has not changed, and there is no
            # command that writes a profile series of the loop again): judged on the listed kernels, which leave out a few milliseconds of a chunk, and said so.
            self.notes.append("this PROFILE.json was written before the profile summed the kernels of a chunk past the %d it lists (its `read_card` has no `rest`): the kernels in no group "
                              "are counted from the listed ones only" % KERNELS_SHOWN)
        self.step = self.section["step"]
        self.start = {**self.section["start"], "options": {"chunk": self.section["chunk"], "cpu_threads": self.section["threads"]}, "env": {}}
        self.card = self.section["card"]
        self.vram = self.section["vram"]
        self.read_card = self.section["read_card"]
        self._read: dict | None = None
        if self.step is None:
            self.notes.append("the profile has no decode step that can be trusted (no window of the step timers, or every one holds a prompt or a stall): the parts of a step and the findings "
                              "that read them are not judged")
        self.one_step = self._one_step()
        self.read_machine(self.threads())

    def _one_step(self) -> bool:
        """Whether the step of the kernel recorder's records is the one that the engine's timers count, so that the bytes of one can be put over the milliseconds of the other; a note says why when it is not. The timers
        are those of the same run, or the other companion's when no window of them can be trusted."""
        if self.card is None or self.step is None:
            return False
        timers = self.step["ms"] if self.card["timers_ms"] is None else self.card["timers_ms"]
        if abs(self.card["step_ms"] - timers) <= CARD_STEP_TOLERANCE * timers:
            return True
        self.notes.append("a step of the card's records takes %.1f ms and one of the engine's timers %.1f: they are not the same step (the records count every pass and the timers the steps that drafted; a profile of before "
                          "2026-12-22 counted in the records only the passes that verify drafts), so the bytes that the timers counted are not put over the card's time: `card experts` and `card dense products` have no floor "
                          "and card-kernels is not judged" % (self.card["step_ms"], timers))
        return False

    def threads(self) -> int:
        return self.section["threads"]

    def parts(self) -> list:
        return _parts(self)

    def fields(self) -> dict:
        """The fields every `says` and every cure may use."""
        prompts = [found["max"] for found in self.section["prompts"].values()]
        longest = max(prompts) if prompts else 0
        kv_init = KV_INIT_FLOOR
        while kv_init < longest:
            kv_init *= 2
        return {"kv_init": kv_init, "launch_gap": self.table["thresholds"]["launch_gap_us"], "wait_gap": self.table["thresholds"]["wait_gap_us"]}

    def isa_state(self) -> tuple:
        """(the kernel set of the engine's CPU experts, the widest of the table's sets that the CPU has, whether the first is narrower: None when the table has no order for the first)."""
        experts = self.intake["model"]["quant"].get("expert_gate_up") or []
        word, widest = self.section["isa"]["mxfp4" if "MXFP4" in experts or not experts else "sk"], self.widest_set()
        rank = self.isa_rank(word)
        return word, widest, (None if rank is None or widest is None else rank < self.isa_rank(widest))

    def isa_rank(self, word: str) -> int | None:
        names = [each["name"] for each in self.table["isa_sets"]]
        return names.index(word) if word in names else None

    def widest_set(self) -> str | None:
        have = set(self.machine.get("cpu_isa") or [])
        wide = [each["name"] for each in self.table["isa_sets"] if set(each["needs"]) <= have]
        return wide[-1] if wide else None


def _draft_bytes(ctx: NemochonkReader) -> float | None:
    """The bytes of one draft: the MTP block's matrices, `experts_used` of its experts and the rows of the LM head that it reads."""
    groups, rows = ctx.groups, ctx.start["draft_rows"]
    read = rows["rows"] if rows else groups["vocab"]
    return groups["mtp_dense_bytes"] + groups["experts_used"] * groups["expert_bytes"] + read * groups["head_row_bytes"]


def _card_expert_bytes(ctx: NemochonkReader) -> float:
    """The bytes that the card's expert kernels read in a step: the experts that the trunk's passes ran on the card, and the `experts_used` of each draft, which the MTP block computes with the same kernels (as if the
    card held them all: the timers do not count them, so this is the most that it read)."""
    drafts = ctx.step["drafts"] * ctx.groups["experts_used"] if ctx.section["mtp"] else 0
    return (ctx.step["experts_card"] + drafts) * ctx.groups["expert_bytes"]


def _card_dense_bytes(ctx: NemochonkReader, tensors: list) -> float:
    """The bytes that the card's products by the matrices that are no experts read in a step: the `tensors` (groups of the table's `groups`) of the trunk and the LM head once, and for each draft those of the MTP block and the
    rows of the head that it reads."""
    groups, rows = ctx.groups, ctx.start["draft_rows"]
    trunk, block = (sum(groups["groups"][scope].get(name, 0) for name in tensors) for scope in ("trunk", "mtp"))
    draft = block + (rows["rows"] if rows else groups["vocab"]) * groups["head_row_bytes"]
    return trunk + groups["head_bytes"] + (ctx.step["drafts"] * draft if ctx.section["mtp"] else 0)


def _of_group(entry: dict, listed: list) -> list:
    """The kernels of the profile (`listed`) that a group of the table names, by their name or by how it begins (`prefixes`), in the table's order and then the profile's."""
    names = entry.get("kernels", [])
    mine = [each for each in listed if each["name"] in names or each["name"].startswith(tuple(entry.get("prefixes", ())))]
    return sorted(mine, key=lambda each: names.index(each["name"]) if each["name"] in names else len(names))


def _kernel_groups(ctx: NemochonkReader) -> list:
    """`[{"entry" (the table's), "kernels" (the names that the profile has, in the table's order), "ms", "bytes"}]`, the `kernel_groups` that ran in a step of the records. `bytes` is None when the timers count another
    step, or do not count the experts."""
    known = ctx.one_step and ctx.step["experts_card"] is not None
    found = []
    for entry in ctx.table["kernel_groups"]:
        mine = _of_group(entry, ctx.section["kernels"])
        ms = sum(each["ms"] for each in mine)
        if ms:
            bytes_ = (_card_expert_bytes(ctx) if entry["bytes"] == "experts_card" else _card_dense_bytes(ctx, entry["tensors"])) if known else None
            found.append({"entry": entry, "kernels": [each["name"] for each in mine], "ms": ms, "bytes": bytes_})
    return found


def _listed(names: list) -> str:
    """The names in words: `a`, `a and b`, `a, b and c`."""
    return " and ".join(filter(None, (", ".join(names[:-1]), names[-1])))


def _attended(position: int, top_k: int) -> int:
    """The keys that the queries of the first `position` tokens of a prompt attend to, summed: the query at `t` attends to the `t + 1` before it and itself, at most `top_k` of them."""
    return position * (position + 1) // 2 if position <= top_k else top_k * (top_k + 1) // 2 + top_k * (position - top_k)


def _mean_chunk(ctx: NemochonkReader, chunk: int) -> float:
    """The tokens of a chunk on average: the reads' tokens over their chunks, from the client's `spans` (the last chunk of a read holds what is left of it, so the mean is under `chunk`, and
    the more so the larger the chunk is against the reads). `chunk` when the profile has no spans."""
    reads = (ctx.section["read"] or {}).get("spans")
    chunks = sum(-(-tokens // chunk) for _, tokens in reads) if reads else 0
    return sum(tokens for _, tokens in reads) / chunks if chunks else chunk


def _read_flops(ctx: NemochonkReader, kind: str, chunk: int | None) -> tuple:
    """`(the least, the most)` flops that the kernels of a group do in a chunk of `chunk` tokens at most (`_mean_chunk` on average: the profile's time of a chunk is the mean of its chunks'), from the
    header: None where the numbers are not known. The trunk's matrices and the attention are
    known exactly (the least is the most); the card ran an unknown share of the routed experts, so the least is the share of the experts that its slots hold (those are the used ones) and the
    most is all of them. The attention of a read covers the positions that the client's `spans` say, at the header's `top_k` keys a query at most."""
    groups, section = ctx.groups, ctx.section
    if not chunk:
        return None, None
    tokens = _mean_chunk(ctx, chunk)
    if kind == "trunk":
        total = tokens * groups["trunk_flops"]
        return (total, total) if groups["trunk_flops"] else (None, None)
    if kind == "experts":
        if not (groups["expert_pair_flops"] and groups["experts_used"] and groups["moe_layers"]):
            return None, None
        every = tokens * groups["experts_used"] * groups["moe_layers"] * groups["expert_pair_flops"]
        slots, total = ctx.vram["slots"], ctx.vram["slots_total"]
        return (every * slots / total if slots and total else None), every
    if kind == "attention":
        attention, reads = groups["attention"], (section["read"] or {}).get("spans")
        if not attention or not reads:
            return None, None
        pairs = sum(_attended(first + tokens, attention["top_k"]) - _attended(first, attention["top_k"]) for first, tokens in reads)
        chunks = sum(-(-tokens // chunk) for _, tokens in reads)
        total = attention["layers"] * 2 * attention["heads"] * (attention["key_length"] + attention["value_length"]) * pairs / chunks
        return total, total
    return None, None


def _read_figures(ctx: NemochonkReader) -> dict | None:
    """What the reading's rules and parts are made of, `{"chunk", "chunk_ms", "groups", "ref", "ref_who", "ref_verb", "others", "other_ms", "host_ms"}`, None for a profile with no chunk of a
    reading. A group is `{"entry" (the table's), "ms", "kernels" (the names that the profile has, the table's order first), "flops", "flops_max", "bytes"}`; `ref` is the rate, in TFLOP/s, that the
    arithmetic is judged by: the machine's `matrix_tflops`, or the rate of a group that the table calls a `reference` (a library's products, whose flops are exact) when that is higher: the card
    has been seen to reach it. None when there is neither. A group that is slow is never a reference, whatever its flops.

    `others` are the profile's rows that no group names and that are no copy between the host and the card (`HOST_COPIES`), the largest first: the card's own copies and fills are among them.
    `other_ms` is their time and that of the kernels past the rows (`read_card.rest`, less its copies of the host): the profile has only their sum, so a kernel of a group among them, smaller than
    the last row, is counted here too. `host_ms` is the copies between the host and the card, of the rows and past them. The groups, `other_ms` and `host_ms` add up to the kernels of a chunk."""
    if ctx._read is not None:
        return ctx._read or None
    card = ctx.read_card
    if card is None:
        ctx._read = {}
        return None
    chunk = ctx.section["chunk"]
    listed = card["kernels"]
    taken: set = set()
    found = []
    for entry in ctx.table["read_groups"]:
        mine = _of_group(entry, listed)
        taken.update(each["name"] for each in mine)
        flops, flops_max = _read_flops(ctx, entry["flops"], chunk) if entry.get("flops") else (None, None)
        bytes_ = None
        if entry.get("bytes") == "experts_slots" and ctx.vram["slots"] and ctx.groups["moe_layers"]:
            bytes_ = ctx.vram["slots"] * ctx.groups["moe_layers"] * ctx.groups["expert_bytes"]
        found.append({"entry": entry, "ms": sum(each["ms"] for each in mine), "kernels": [each["name"] for each in mine], "flops": flops, "flops_max": flops_max, "bytes": bytes_})
    best, who, verb = ctx.matrix_tflops, "the card's matrix units", "reach (`scripts/overgear machine`)"
    for each in found:
        if each["entry"].get("reference") and each["flops"] is not None and each["flops"] == each["flops_max"] and each["ms"]:
            rate = each["flops"] / (each["ms"] / 1000) / 1e12
            if best is None or rate > best:
                best, who, verb = rate, each["entry"].get("ref_what", each["entry"]["what"]), "reach in this chunk"
    if ctx.matrix_tflops is None:
        ctx.notes.append("the machine file has no rate of the card's matrix units (%s): the arithmetic of the reading is judged by the best group of the chunk, when it has one (`scripts/overgear machine --again` measures it)"
                         % (ctx.machine.get("matrix_note") or ctx.machine.get("gpu_note") or "not measured"))
    if best is None:
        ctx.notes.append("the profile of the reading has no rate to judge its arithmetic by (no matrix rate on the machine and no group of the chunk whose flops are exact): the floors of the arithmetic are not stated")
    rest = card.get("rest") or {"kernels": 0, "ms": 0.0, "host_ms": 0.0}
    others = sorted((each for each in listed if each["name"] not in taken and each["name"] not in HOST_COPIES), key=lambda each: -each["ms"])
    ctx._read = {"chunk": chunk, "chunk_ms": card["chunk_ms"], "groups": found, "ref": best, "ref_who": who, "ref_verb": verb, "others": others,
                 "other_ms": sum(each["ms"] for each in others) + rest["ms"] - rest["host_ms"],
                 "host_ms": sum(each["ms"] for each in listed if each["name"] in HOST_COPIES) + rest["host_ms"]}
    return ctx._read


def _read_parts(ctx: NemochonkReader) -> list:
    figures = _read_figures(ctx)
    if figures is None:
        return []
    thresholds, total = ctx.table["thresholds"], figures["chunk_ms"]
    gaps = ctx.read_card["gaps"]
    found = [part(each["entry"]["part"], each["ms"], each["bytes"], ctx.vram_gbps, "vram", "read", thresholds, total, each["flops"], each["flops_max"], figures["ref"]) for each in figures["groups"]]
    found.append(part("read other kernels", figures["other_ms"], None, None, None, "read", thresholds, total))
    found.append(part("read host copies", figures["host_ms"], None, None, None, "read", thresholds, total))
    found.append(part("read launches", gaps["under_10us"]["ms"], None, None, None, "read", thresholds, total))
    found.append(part("read gaps", gaps["10_to_50us"]["ms"] + gaps["50us_to_1ms"]["ms"], None, None, None, "read", thresholds, total))
    found.append(part("read waits", gaps["over_1ms"]["ms"], None, None, None, "read", thresholds, total))
    return found


def _trunk(ctx: NemochonkReader, ms: float) -> dict:
    """The part `trunk`. A layer's products by the matrices that are no experts come one after the other. Its experts do not: while the CPU computes its own, the card computes those that it holds and the shared expert, and the
    next product waits for the later of the two. So the floor is the first, at the card's memory, and the longer of the two sides, each at its own memory. Without the card's figure it is what the CPU reads, without the
    RAM's what the card does. The blocks after the last layer with experts are in the time of `head`."""
    step, groups, thresholds = ctx.step, ctx.groups, ctx.table["thresholds"]
    if step["experts_card"] is None or step["experts_cpu"] is None:
        ctx.notes.append("the step timers of this profile do not count the experts that ran on each side (the first words of `--step-times`): the trunk has no floor")
        return part("trunk", ms, None, None, None, "timers", thresholds, step["ms"])
    shared = groups["groups"]["trunk"].get("shared_expert", 0)
    beside, cpu = shared + step["experts_card"] * groups["expert_bytes"], step["experts_cpu"] * groups["expert_bytes"]
    first = groups["fixed_bytes"] - groups["tail_bytes"] - shared
    vram, ram = ((rate or 0) * 1e6 for rate in (ctx.vram_gbps, ctx.ram_gbps))  # bytes a millisecond
    if vram and (not ram or beside / vram >= cpu / ram):
        return part("trunk", ms, first + beside, ctx.vram_gbps, "vram", "timers", thresholds, step["ms"])
    before = first / vram if vram else 0.0
    least = (before + cpu / ram, "ram", "%.0f MB at %.1f GB/s after %.2f ms of the card's products" % (cpu / 1e6, ctx.ram_gbps, before)) if ram else None
    return part("trunk", ms, cpu, None, None, "timers", thresholds, step["ms"], least=least)


def _between(ctx: NemochonkReader, name: str, kind: str) -> dict:
    """The part `name` of the view `card` that is the gaps of `kind` between kernels (`gaps` of the profile): each is at least the card's own gap between two kernels that wait for each other."""
    gaps, own = ctx.section["gaps"][kind], ctx.machine.get("launch_gap_us")
    least = (gaps["count"] * own / 1000, "launches", "%.0f launches at %.2f us" % (gaps["count"], own)) if own else None
    return part(name, gaps["ms"], None, None, None, "card", ctx.table["thresholds"], ctx.card["step_ms"], least=least)


def _parts(ctx: NemochonkReader) -> list:
    thresholds = ctx.table["thresholds"]
    found: list = []
    step, groups = ctx.step, ctx.groups
    if ctx.card is not None and ctx.section["gaps"] is not None:
        total, named = ctx.card["step_ms"], _kernel_groups(ctx)
        found += [part(each["entry"]["part"], each["ms"], each["bytes"], ctx.vram_gbps, "vram", "card", thresholds, total) for each in named]
        found.append(part("card other kernels", ctx.card["kernel_ms"] - sum(each["ms"] for each in named), None, None, None, "card", thresholds, total))
        found.append(_between(ctx, "card launches", "under_10us"))
        found.append(_between(ctx, "card gaps", "10_to_50us"))
        found.append(part("card waits", ctx.section["gaps"]["over_50us"]["ms"], None, None, None, "card", thresholds, total))
    if step is not None:
        p, total = step["parts"], step["ms"]
        drafts = step["drafts"] * _draft_bytes(ctx) if ctx.section["mtp"] else None
        found.append(part("drafts", p["draft"], drafts, ctx.vram_gbps, "vram", "timers", thresholds, total))
        found.append({**_trunk(ctx, p["router_wait"] + p["cpu_wait"] + p["routing"] + p["rest"]), "cut_by": [each["part"] for each in found if each["view"] == "card"] if ctx.one_step else []})
        found.append(part("head", p["head"], groups["head_bytes"] + groups["tail_bytes"], ctx.vram_gbps, "vram", "timers", thresholds, total))
        found.append(part("end", p["end"], None, None, None, "timers", thresholds, total))
    found += _read_parts(ctx)
    return ranked(found)


# ------------------------------------------------------------------ the rules

def _rule_cpu_isa(ctx: NemochonkReader, entry: dict) -> list:
    section = ctx.section
    word, widest, narrow = ctx.isa_state()
    if narrow is None:
        ctx.notes.append("cpu-isa: the engine's CPU kernels are `%s`, which the table of findings has no order for (%s)" % (word, ", ".join(each["name"] for each in ctx.table["isa_sets"])))
        return []
    if not narrow:
        return []
    wait = None if ctx.step is None else ctx.step["parts"]["cpu_wait"] / ctx.step["ms"]
    read, floor = section["read"], None
    if read is not None and ctx.ram_gbps and section["vram"]["slots_total"] and ctx.groups["moe_layers"]:
        outside = ctx.groups["experts"] - section["vram"]["slots"]
        floor = outside * ctx.groups["moe_layers"] * ctx.groups["expert_bytes"] / (ctx.ram_gbps * 1e9) * 1000
        read_share = floor / read["chunk_ms"] if read["chunk_ms"] else None
    else:
        read_share = None
    if wait is not None and wait >= entry["min"]:
        return [{"value": wait, "fields": {"engine_set": word, "machine_set": widest, "share": percent(wait), "where": "a decode step", "what": "its experts' bytes",
                                           "gbps": rounded(ctx.ram_gbps) if ctx.ram_gbps else "-"}}]
    if read_share is not None and read_share >= entry["min_read"]:
        return [{"value": read_share, "min": entry["min_read"], "fields": {"engine_set": word, "machine_set": widest, "share": percent(read_share), "where": "a prompt chunk (%.0f ms at %.0f tok/s)" % (read["chunk_ms"], read["tok_s"]),
                                                                       "what": "%.1f GB of experts a chunk: %.0f ms" % (outside * ctx.groups["moe_layers"] * ctx.groups["expert_bytes"] / 1e9, floor),
                                                                       "gbps": rounded(ctx.ram_gbps)}}]
    return []


def _rule_cpu_experts(ctx: NemochonkReader, entry: dict) -> list:
    if ctx.step is None:
        return []
    recorded = ctx.section["gaps"] is not None
    wait, step_ms = (ctx.section["gaps"]["over_50us"]["ms"], ctx.card["step_ms"]) if recorded else (ctx.step["parts"]["cpu_wait"], ctx.step["ms"])
    share = wait / step_ms
    if share < entry["min"]:
        return []
    counted = ctx.step["experts_cpu"] is not None and ctx.step["experts_card"] is not None and (ctx.one_step or not recorded)
    experts = " (%d experts a step ran on the CPU, %d on the card)" % (round(ctx.step["experts_cpu"]), round(ctx.step["experts_card"])) if counted else ""
    return [{"value": share, "fields": {"share": percent(share), "ms": rounded(wait), "step": rounded(step_ms), "experts": experts}}]


def _rule_draft_head(ctx: NemochonkReader, entry: dict) -> list:
    if not ctx.section["mtp"]:
        return []
    groups, rows = ctx.groups, ctx.start["draft_rows"]
    read = rows["rows"] if rows else groups["vocab"]
    if not groups["vocab"] or read / groups["vocab"] <= entry["max_listed"]:
        return []
    head = read * groups["head_row_bytes"]
    total = _draft_bytes(ctx)
    share = head / total
    if share <= entry["min"]:
        return []
    return [{"value": share, "fields": {"share": percent(share), "head_mib": rounded(head / MIB, 0), "draft_mib": rounded(total / MIB, 0), "rows": read, "vocab": groups["vocab"]}}]


def _rule_idle_vram(ctx: NemochonkReader, entry: dict) -> list:
    vram = ctx.vram
    if vram["context"] is None or vram["context"] < entry["min_gib"] or not ctx.section["prompts"] or not vram["context_tokens"]:
        return []
    longest = max(found["max"] for found in ctx.section["prompts"].values())
    fill = longest / vram["context_tokens"]
    idle = 1 - fill
    if idle <= entry["min"]:
        return []
    return [{"value": idle, "fields": {"context": gib(vram["context"]), "context_tokens": vram["context_tokens"], "prompt": longest, "fill": percent(fill), "idle": percent(idle)}}]


def _rule_card_kernels(ctx: NemochonkReader, entry: dict) -> list:
    if ctx.section["kernels"] is None or not ctx.vram_gbps:
        return []
    hits = []
    for found in _kernel_groups(ctx):
        group, ms, bytes_ = found["entry"], found["ms"], found["bytes"]
        if bytes_ is None:
            continue
        gbps = bytes_ / (ms / 1000) / 1e9
        share = gbps / ctx.vram_gbps
        if share >= entry["min"]:
            continue
        floor = bytes_ / (ctx.vram_gbps * 1e9) * 1000
        hits.append({"value": share, "part": group["part"], "fields": {"what": group["what"], "gbps": rounded(gbps, 0), "vram": rounded(ctx.vram_gbps, 0), "ms": rounded(ms, 2),
                                                                           "bytes_mb": rounded(bytes_ / 1e6, 0), "share": percent(share), "room": rounded(ms - floor, 2),
                                                                           "kernels": _listed(found["kernels"]), "min_share": percent(entry["min"])}})
    return hits


def _rule_card_other(ctx: NemochonkReader, entry: dict) -> list:
    """The part `card other kernels` when it takes `min` of a step. No bytes give those kernels a floor and no other finding speaks of them, so this one names the largest, each with its launches and what one takes: on the
    rounds 3 and 4 of 2026-12-21 they were a quarter of a step, the first of them the router's, 48 us a launch for products of 6 MB and the choice of the experts."""
    if ctx.section["kernels"] is None or ctx.section["gaps"] is None:
        return []
    named = _kernel_groups(ctx)
    names, step = {name for each in named for name in each["kernels"]}, ctx.card["step_ms"]
    ms = ctx.card["kernel_ms"] - sum(each["ms"] for each in named)
    others = [each for each in ctx.section["kernels"] if each["name"] not in names and each["launches"]]
    if ms / step < entry["min"] or not others:
        return []
    listed = ", ".join("%s %.2f ms (%.0f launches of %.0f us)" % (each["name"], each["ms"], each["launches"], each["ms"] / each["launches"] * 1000) for each in others[:OTHER_SHOWN])
    return [{"value": ms / step, "fields": {"share": percent(ms / step), "ms": rounded(ms, 2), "step": rounded(step), "kernels": listed}}]


def _rule_card_launches(ctx: NemochonkReader, entry: dict) -> list:
    if ctx.section["gaps"] is None or ctx.card is None:
        return []
    ms = ctx.section["gaps"]["under_10us"]["ms"]
    share = ms / ctx.card["step_ms"]
    if share < entry["min"]:
        return []
    top = ctx.section["kernels"][0]
    return [{"value": share, "fields": {"count": rounded(ctx.section["gaps"]["under_10us"]["count"], 0), "ms": rounded(ms), "share": percent(share), "kernel": top["name"],
                                        "kernel_launches": rounded(top["launches"], 0)}}]


def _rule_few_accepted(ctx: NemochonkReader, entry: dict) -> list:
    if not ctx.section["mtp"]:
        return []
    hits = []
    for name, step in ctx.section["workloads"].items():
        if step is not None and step["tokens"] < entry["min"]:
            taken = (step["tokens"] - 1) / step["drafts"] if step["drafts"] else 0  # a step yields one token of its own and the drafts that were taken
            hits.append({"value": step["tokens"], "workload": name, "fields": {"tokens": rounded(step["tokens"], 2), "workload": name, "drafts": rounded(step["drafts"], 1), "accepted": percent(taken),
                                                                               "draft_ms": rounded(step["parts"]["draft"], 1)}})
    return hits


def _rule_read_card_arithmetic(ctx: NemochonkReader, entry: dict) -> list:
    figures = _read_figures(ctx)
    if figures is None or figures["ref"] is None:
        return []
    parts = {each["part"]: each for each in _read_parts(ctx)}
    hits = []
    for group in figures["groups"]:
        if not group["flops_max"] or not group["ms"] or group["ms"] / figures["chunk_ms"] < entry["min_chunk"]:
            continue
        rate = group["flops_max"] / (group["ms"] / 1000) / 1e12
        share = rate / figures["ref"]
        if share >= entry["min"]:
            continue
        part = parts[group["entry"]["part"]]
        hits.append({"value": share, "part": group["entry"]["part"], "fields": {
            "what": group["entry"]["what"], "kernels": " and ".join(group["kernels"]), "flops_g": rounded(group["flops_max"] / 1e9, 0), "ms": rounded(group["ms"], 1), "chunk": figures["chunk"],
            "chunk_share": percent(group["ms"] / figures["chunk_ms"]), "tflops": rounded(rate, 1), "share": percent(share), "ref": rounded(figures["ref"], 1), "ref_who": figures["ref_who"],
            "ref_verb": figures["ref_verb"], "room": rounded(part["room_ms"], 1) if part["room_ms"] is not None else "-"}})
    return hits


def _rule_read_rows(ctx: NemochonkReader, entry: dict) -> list:
    """The tokens of a full chunk that a routed expert gets on average, when they are under `min`, the group that the table's `kernel` computes with one read of the expert's weights, and the experts take `min_chunk` of a
    chunk. The least of the part is the weights once a chunk and the products of its tokens; what the reading of the weights in small groups costs over that falls with a larger chunk. On the rounds 3 and 4 of 2026-12-21 the
    kernels took 76.4 ms of a chunk of 1,024 tokens and 100.3 of one of 2,048 (195 and 191 experts a layer on the card): by the two, 52 ms of a chunk whatever its length."""
    figures, groups = _read_figures(ctx), ctx.groups
    group = next((each for each in figures["groups"] if entry["kernel"] in each["kernels"]), None) if figures else None
    if group is None or group["ms"] / figures["chunk_ms"] < entry["min_chunk"]:
        return []
    rows = figures["chunk"] * groups["experts_used"] / groups["experts"]
    if rows >= entry["min"]:
        return []
    return [{"value": rows, "fields": {"rows": rounded(rows, 0), "chunk": figures["chunk"], "group": entry["min"], "kernel": entry["kernel"], "ms": rounded(group["ms"], 1),
                                       "chunk_share": percent(group["ms"] / figures["chunk_ms"])}}]


def _rule_read_cpu(ctx: NemochonkReader, entry: dict) -> list:
    figures = _read_figures(ctx)
    if figures is None:
        return []
    wait = ctx.read_card["gaps"]["over_1ms"]["ms"]
    share = wait / figures["chunk_ms"]
    if share < entry["min"]:
        return []
    return [{"value": share, "fields": {"share": percent(share), "ms": rounded(wait, 0), "chunk_ms": rounded(figures["chunk_ms"], 0), "chunk": figures["chunk"], "isa_narrow": bool(ctx.isa_state()[2])}}]


def _rule_read_chunk(ctx: NemochonkReader, entry: dict) -> list:
    figures = _read_figures(ctx)
    if figures is None:
        return []
    gaps = ctx.read_card["gaps"]
    dequant = sum(group["ms"] for group in figures["groups"] if group["entry"].get("fixed"))
    between = sum(each["ms"] for each in gaps.values())
    share = (dequant + between) / figures["chunk_ms"]
    if share < entry["min"]:
        return []
    return [{"value": share, "fields": {"fixed_ms": rounded(dequant + between, 0), "share": percent(share), "chunk": figures["chunk"], "dequant_ms": rounded(dequant, 0), "gaps_ms": rounded(between, 0),
                                        "launches": rounded(sum(each["count"] for each in gaps.values()), 0), "waits_ms": rounded(gaps["over_1ms"]["ms"], 0)}}]


# The names of rocBLAS's products of 32-bit floats (Tensile writes the data type after the layout: `Cijk_Ailk_Bljk_SB_...`). The reading of 2026-12-21 (improve-r1-profile) spent 72 ms of a chunk
# in them; `Cijk_Alik_Bljk_BSS_BH_`, 17 ms more, has inputs of bf16 and is not one.
SINGLE_PRECISION = "_SB_"


def _rule_read_other(ctx: NemochonkReader, entry: dict) -> list:
    """The part `read other kernels` (`_read_figures`: the kernels that no group of the table names, the card's own copies and fills, and the kernels past the profile's rows; not the copies
    between the host and the card), when it takes `min` of a chunk: those kernels have no floor and no finding of their own, so this is the one that names the largest of them. Its figure is the
    part's, which the goal of a code job quotes beside it. On the reading of 2026-12-21 (improve-r1-profile, its `read_card` made again from its records with `rest`) they were 215 of the 786 ms
    of a chunk, the recurrent mixer's chunked products in 32-bit floats among them, and no rule said so."""
    figures = _read_figures(ctx)
    if figures is None:
        return []
    others, ms = figures["others"], figures["other_ms"]
    share = ms / figures["chunk_ms"]
    if share < entry["min"] or not others:
        return []
    single = sum(each["ms"] for each in others if SINGLE_PRECISION in each["name"])
    listed = ", ".join("%s %.1f ms" % (each["name"], each["ms"]) for each in others[:OTHER_SHOWN])
    return [{"value": share, "fields": {"share": percent(share), "ms": rounded(ms, 0), "chunk": figures["chunk"], "kernels": listed,
                                        "single": (" %.0f ms of them are the library's products of 32-bit floats (names with `%s`)" % (single, SINGLE_PRECISION)) if single else "",
                                        "single_ms": rounded(single, 0)}}]


NemochonkReader.RULES = {"cpu_isa": _rule_cpu_isa, "cpu_experts": _rule_cpu_experts, "draft_head": _rule_draft_head, "idle_vram": _rule_idle_vram, "card_kernels": _rule_card_kernels,
                         "card_other": _rule_card_other, "card_launches": _rule_card_launches, "few_accepted": _rule_few_accepted, "read_card_arithmetic": _rule_read_card_arithmetic, "read_rows": _rule_read_rows, "read_cpu": _rule_read_cpu,
                         "read_chunk": _rule_read_chunk, "read_other": _rule_read_other, "unused_switch": rule_unused_switch}
