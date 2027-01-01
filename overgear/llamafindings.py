"""`llamafindings`: the reader of a llama.cpp profile for `overgear.findings`: the parts of a decode step and of the reading of a prompt, their floors, and the rules of the table
`overgear/findings/llama-vulkan.json`. The section is `PROFILE.json["llama"]` (`overgear.profile`): the decode graph by the Vulkan backend's own logger, the start, the drafts, the reading and the memory.

**The time is the logger's.** It runs the graph one node at a time with a barrier after each and gives each node the time between two timestamps of the card: a step is longer than without it, so the shares are
what is read, and a rate (bytes over a node's time) is that of a kernel that runs alone, its barrier included. The card's bandwidth is what a small program of this repository reads at, which a kernel may beat by a
little: the table's `error_share` is wider than strata-nemochonk's for it. One that beats it by more says that the program is wrong (`fastest_product`, the clue `machine-figure`). **A step that the card runs in splits** (experts in RAM) is another matter: the first nodes of a split have the card's wait for the CPU's
part in their time, so no rate and no share of an operation is judged there (a note says so), and only `off the card` is.

The parts of a decode step (`view` `graph`), by the operations that the table's `op_groups` name:

- `matrix products`: the products of the weights that are no experts and the output head. Every pass reads those weights once, whatever the rows of the pass, so the header gives the bytes: the trunk's tensors that are not experts and the
  head (the embedding, when the file has none of its own). With layers that are not on the card (`gpu_layers`) it has no floor;
- `expert products`: the experts of the layers that the card holds, the used ones of each: what one token reads, which is the least of a pass that verifies several;
- `attention`, and `small operations` (every other node): no bytes of the header, no floor;
- `drafts`: the drafter's graphs of a step. The least that they read is, for an MTP head, its block (with the used experts, when it has some) and the rows of the LM head that the draft vocabulary lists, for each draft; for a drafter
  of its own file the layers of that file and an output head, once: its own when the file has one, else the model's, which it shares (DFlash2). A step that the card runs in splits has the drafter's graphs in its own (`profile.round_graphs`), and no such part: the bytes of the drafter's products are then in the part that has their time,
  the MTP block's experts in `expert products` and the rest in `matrix products`;
- `off the card`: with experts in RAM, the wall time of a step less the card's. It is the CPU's work, the copies between the two and the logger's own waits, not told apart; its floor is the used experts of the layers in RAM over the RAM's
  bandwidth. With an expert cache nothing says which side read an expert, and neither part of the experts has a floor.

`read prompt` (`view` `read`) is a micro-batch of the reading of a prompt, by the client's clock; `top` are the three costliest entries of its graph by the logger's (`profile.read_graph`), `[]` when no prompt filled its
micro-batches or the card runs a token in splits. Its floor is the flops of the trunk's matrices for its tokens (and of the routed experts, when all are on
the card) over the rate of the matrix units, or the bytes of the trunk once. When the profile has that graph (`read_graph`), its time is in three parts more, by the logger's clock and as shares of the graph's own time: `read matrix products`, with the
floor of the tokens that the graph read (`chunk`: the micro-batch, or a larger step of `LLAMA_UBATCH_SHORT`), `read attention` and `read small operations`, with none. `cut_by` of `read prompt` names them: whoever looks for room that nothing explains looks at those.

The rules:

- `products`: an `op_group` with bytes whose rate is under `min` of the card's bandwidth and that takes at least `min_step` of a step. With `min_room` a group whose rate keeps the bound is named too when at least that share of a step is over its floor and the memory does not bind it (`_named_by`): the figure is that share then, and the direction `over`. The experts of a pass that verifies drafts are not judged: how many different experts its tokens use is not
  known, so a low rate proves nothing (a note says so);
- `product_entry`: the products by the matrices of one shape and type, an entry of the decode graph, read under `min` of the card's bandwidth, and what they take over their floor is at least `min_room` of a step. The rate of all the
  products together does not say which of them is slow; a kernel is asked for here only when `products` does not name the group (`alone`), else `products` asks for it;
- `small_operations`: the nodes that are no product and no attention take at least `min` of the decode graph's time (the figure of the family that fuses them);
- `draft_head`: the MTP head drafts by the whole LM head, though the model could draft among a draft vocabulary: the rows of the head are more than `min` of what a draft reads, and to read them takes at least
  `min_step` of a step at the card's bandwidth. What is missing is the list, or a patch that teaches the graph of the architecture to read it (`section["drafters"]`, `profile._drafters`); nothing is said of a build that does
  not say which architectures it reads a list for;
- `no_drafter`: the model has an MTP head or the launcher finds a DFlash2 drafter for it, and the start drafts with nothing;
- `few_accepted` and `short_drafts`, for each workload that drafts: under `min` of the drafts were taken, and at least `min` of them were (then the number of drafts is what limits the tokens of a step). The first says
  what one draft more costs when the arms of the campaign say it (`Reader.drafting`), and has the floors on a draft's probability that are worth a try for it (`_floors`);
- `off_card`: at least `min` of a step is off the card;
- `cpu_kernel`, for each type of the experts in RAM: the processor's kernel of the type reads it under `min` of what the RAM gives at the engine's threads (`overgear.cpukernels`, which measures both; a note when nobody
  has). Its room is the bytes that a token reads of the type at the two rates;
- `empty_vram`: experts are in RAM and at least `min` GiB of the card were free when the engine was ready (its buffers are all made by then);
- `read_products`: the products of a prompt's micro-batch do under `min` of the rate of the card's matrix units;
- `read_attention`: the attention takes at least `min` of a prompt's micro-batch;
- `read_trial`: a prompt was read cold. It says the speed, the micro-batch and the three costliest operations of the reading (`ops`, their names), which are a place and no cause: its cures are a try;
- `unused_switch`: `overgear.findbase.rule_unused_switch`.
"""

from __future__ import annotations

import re

from firemine import dflash2, gguf
from overgear import profile as profiles
from overgear.counters import DRAFTS_FLAG
from overgear.findbase import GIB, FindingsError, Reader, part, percent, rounded, rule_unused_switch, tensor_groups

# The knob of the number of drafts ends here: a drafter that writes a block of more goes on from it by the block (`block_deeper`).
KNOB_DRAFTS = 5
# llama.cpp's floor: it drafts on while the token that it drafts has at least this probability. Over `HIGHEST_FLOOR` nearly every draft is cut, and the drafter still runs for each step.
FLOOR_FLAG, HIGHEST_FLOOR = "--spec-draft-p-min", 0.90
LISTED = 5  # the operations and the entries that a sentence names
COSTLIEST = 3  # the entries of a reading that its finding names
# A product by a matrix of weights as the logger names it: its type, its rows and its columns (`n` is the tokens).
PRODUCT = re.compile(r"\bMUL_MAT(?:_VEC)? (\w+) m=(\d+) n=\d+ k=(\d+)")
K_QUANT = re.compile(r"q[3-6]_k", re.IGNORECASE)  # the types of patch 0043
GEOMETRY = {name.lower(): (elements, bytes_) for name, elements, bytes_ in gguf.GGML_TYPES.values() if bytes_}  # a type of weights: (the elements of its block, their bytes)
# A product that says what the card's memory gives: its matrix is larger than the card's cache (96 MB on the RX 7900 XTX), and it ran often enough for a mean.
WHOLE_BYTES, WHOLE_RUNS = 128_000_000, 50


def product_bytes(name: str) -> float | None:
    """The bytes of the matrix of weights that the logger's product `name` reads once, whatever its tokens. None for an entry that is no such product and for a type that gguf does not know."""
    found = PRODUCT.search(name)
    elements, block = GEOMETRY.get(found.group(1).lower(), (None, None)) if found else (None, None)
    return None if elements is None else int(found.group(2)) * int(found.group(3)) / elements * block


def fastest_product(path: str) -> dict | None:
    """The product that read its matrix the fastest in the serial Vulkan log at `path`, among those of `WHOLE_BYTES` or more that ran `WHOLE_RUNS` times or more: `{"name", "runs", "bytes", "gbps"}`, the rate by the
    mean of all its runs, with the barrier after each. None for a log that has none or is not there. The whole log is read, a line at a time: it is tens of megabytes."""
    sizes: dict = {}
    ran: dict = {}  # {name: [the runs, their microseconds]}
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            for line in stream:
                entry = profiles._vk_entry(line) if "MUL_MAT" in line else None
                if entry is None:
                    continue
                name = entry["name"]
                if name not in sizes:
                    sizes[name] = product_bytes(name)
                if (sizes[name] or 0) >= WHOLE_BYTES:
                    runs = ran.setdefault(name, [0, 0.0])
                    runs[0] += entry["count"]
                    runs[1] += entry["total_us"]
    except OSError:
        return None
    rates = [(sizes[name] * count / us / 1000, name, count) for name, (count, us) in ran.items() if count >= WHOLE_RUNS and us]
    if not rates:
        return None
    gbps, name, count = max(rates)
    return {"name": name, "runs": count, "bytes": int(sizes[name]), "gbps": rounded(gbps)}


class LlamaReader(Reader):
    """The section `llama` of PROFILE.json, with the numbers that its rules read."""

    TABLE_KEYS = ("op_groups",)
    CLASSED = True

    def __init__(self, profile: dict, machine_facts: dict, intake: dict, groups: dict, table: dict, flags: dict | None = None):
        super().__init__(profile, machine_facts, intake, groups, table, flags)
        section = self.section
        if "start" not in section:
            raise FindingsError("this PROFILE.json was written before a llama.cpp profile kept its start (the section has no `start`): `scripts/overgear profile-report <slug>` writes it again")
        if section.get("read_graph") and "chunk" not in section["read_graph"]:
            raise FindingsError("this PROFILE.json was written before the entries of its decode graph were those of its time and the graph of a reading had its tokens: `scripts/overgear profile-report <slug>` writes it again")
        if section["start"] is None:
            raise FindingsError("the profile does not say how its engine was started (the companion left no arm.json): make the profile again")
        self.start = section["start"]
        options = self.start["options"]
        self.decode, self.off, self.split = section["decode"], section.get("off_gpu"), "splits" in section
        self.cpu_layers, self.cache = options.get("cpu_moe_layers") or 0, options.get("moe_cache_mib") or 0
        self.spec = options.get("spec") or 0
        self.drafter = (options.get("drafter") or "mtp") if self.spec else None
        self.graph_ms = self.draft_ms = self.step_ms = None
        if self.decode is None:
            self.notes.append("the profile has no steady decode graph (its logs held none): the parts of a step and the findings that read them are not judged")
        else:
            self.graph_ms = self.decode["total_us"] / 1000
            self.draft_ms = sum(each["total_us"] * each["per_step"] for each in section["graphs"] or [] if each["nodes"] != self.decode["nodes"]) / 1000
            self.step_ms = self.off["step_ms"] if self.off else self.graph_ms + self.draft_ms
        self.read_machine(self.threads())

    def threads(self) -> int:
        """The server's CPU threads: those its log said, else as many as the machine's RAM was measured with at most (llama.cpp takes every core)."""
        return self.start["threads"] or max(map(int, self.machine.get("ram_read_gbps") or {"1": None}))

    # ------------------------------------------------------------------ the bytes of a step

    def expert_bytes(self, on_card: bool) -> float:
        """The used experts of the MoE layers that the card holds, or of those in RAM: what one token reads of them."""
        groups = self.groups
        layers = sum(bytes_ for block, bytes_ in groups["expert_layers"] if (block >= self.cpu_layers) is on_card)
        return layers * groups["experts_used"] / groups["experts"] if groups["experts"] else 0.0

    def draft_bytes(self) -> dict | None:
        """The least that the drafter reads in a step, `{"dense", "experts"}`: its matrices and the rows of the head, and the used experts of an MTP block or of a drafter file that has some. None when its file or its drafts are not known."""
        if self.drafter in dflash2.KINDS:
            path = self.start["flags"].get("-md")
            if not isinstance(path, str):
                return None
            try:
                own = tensor_groups(path, self.table)
            except FindingsError as error:
                self.notes.append("the drafter's bytes are not known (%s): the drafts have no floor" % error)
                return None
            experts = sum(size for _, size in own["expert_layers"]) * own["experts_used"] / own["experts"] if own["experts"] else 0.0
            return {"dense": own["fixed_bytes"] + (own["head_bytes"] or self.groups["head_bytes"]), "experts": experts}
        drafts, groups = self.drafts_a_step(), self.groups
        if drafts is None:
            return None
        return {"dense": drafts * (groups["mtp_dense_bytes"] + self._listed_rows() * groups["head_row_bytes"]),
                "experts": drafts * groups["experts_used"] * groups["expert_bytes"] if groups["mtp_moe_layers"] else 0.0}

    def drafts_a_step(self) -> float | None:
        """The drafts of a step, over the steps of every workload; None when no request of the profile said its steps."""
        steps = [each for each in self.section["workloads"].values() if each is not None]
        return sum(each["steps"] * each["drafts"] for each in steps) / sum(each["steps"] for each in steps) if steps else None

    def _listed_rows(self) -> int:
        """The rows of the LM head that a draft of the MTP head reads: the ids of the draft vocabulary, all of them without one, and 0 for a list that cannot be read (the least)."""
        path = self.start["options"].get("draft_vocab")
        if not path:
            return self.groups["vocab"]
        try:
            with open(path, encoding="utf-8") as stream:
                return sum(1 for line in stream if line.strip())
        except (OSError, UnicodeDecodeError):
            return 0

    def group_bytes(self, kind: str | None) -> float | None:
        """The bytes that an `op_group` reads in a step: `dense` or `experts`; None where they are not known. The graph of a step in splits holds the drafter's products too, and each kind of them is in the time of its own
        group: the MTP block's experts are with the experts (on the card, unless the layers in RAM go past the trunk)."""
        if self.start["options"].get("gpu_layers") is not None or kind not in ("dense", "experts") or kind == "experts" and self.cache:
            return None
        own = self.groups["fixed_bytes"] + self.groups["head_bytes"] if kind == "dense" else self.expert_bytes(True)
        if self.split and self.spec and (kind == "dense" or self.cpu_layers <= self.groups["trunk_layers"]):
            drafts = self.draft_bytes()
            if drafts is None:
                return None
            own += drafts[kind]
        return own or None

    def op_groups(self) -> list:
        """`[(the table's group, its ms in a step)]`, the groups that the decode graph has."""
        by_op = self.decode["by_op"]
        found = [(group, sum(by_op.get(op, 0.0) for op in group["ops"]) * self.graph_ms) for group in self.table["op_groups"]]
        return [(group, ms) for group, ms in found if ms]

    def products(self, id_: str) -> tuple:
        """(the table's `op_group` with this `id`, its ms in a step, the bytes that it reads), `(None, 0.0, None)` when the decode graph has none of its operations."""
        return next(((group, ms, self.group_bytes(group.get("bytes"))) for group, ms in self.op_groups() if group["id"] == id_), (None, 0.0, None))

    def small_ops(self) -> list:
        """`[(operation, its share of the graph)]` of every operation that no group names, the largest first."""
        named = {op for group in self.table["op_groups"] for op in group["ops"]}
        return sorted(((op, share) for op, share in self.decode["by_op"].items() if op not in named), key=lambda each: -each[1])

    def clock_is_the_kernels(self) -> bool:
        """Whether the time of a node of the decode graph is its kernel's alone. In a step that the card runs in splits it is not: the first node after the CPU's part has the card's wait for it."""
        if self.decode is None:
            return False
        if self.split:
            note = ("the rates and the shares of the operations are not judged: the step is %d graphs of the card with the CPU's part between them, and the time of a graph's first nodes holds the card's waits for "
                    "the CPU's part" % self.section["splits"])
            if note not in self.notes:
                self.notes.append(note)
        return not self.split

    def costliest(self) -> list:
        """`[{"name", "share"}]` of the entries that take the most time of a prompt's micro-batch, [] when the profile does not say."""
        return [{"name": each["name"], "share": each["share"]} for each in (self.section.get("read_graph") or {"top": []})["top"][:COSTLIEST]]

    # ------------------------------------------------------------------ the parts

    def parts(self) -> list:
        found = self._parts()
        for each in found:
            if each["room_ms"] is not None and each["room_ms"] < 0:  # a kernel that beats the machine's program by a little: at the memory's speed, with nothing left
                each.update(room_ms=0.0, room_share=0.0)
        return found

    def _parts(self) -> list:
        thresholds, found = self.table["thresholds"], []
        if self.decode is not None:
            for group, ms in self.op_groups():
                found.append(part(group["part"], ms, self.group_bytes(group.get("bytes")), self.vram_gbps, "vram", "graph", thresholds, self.step_ms))
            small = sum(share for _, share in self.small_ops()) * self.graph_ms
            found.append(part("small operations", small, None, None, None, "graph", thresholds, self.step_ms))
            if self.draft_ms:
                drafts = self.draft_bytes()
                found.append(part("drafts", self.draft_ms, sum(drafts.values()) if drafts else None, self.vram_gbps, "vram", "graph", thresholds, self.step_ms))
            if self.off is not None and self.off["off_gpu_ms"] > 0:
                bytes_ = None if self.cache else self.expert_bytes(False) or None
                found.append(part("off the card", self.off["off_gpu_ms"], bytes_, self.ram_gbps, "ram", "graph", thresholds, self.step_ms))
        read = self.section["read"]
        if read is not None:
            graph, flops, cut = self.section.get("read_graph"), self.read_flops(read["chunk"]), []
            floor = (self.groups["fixed_bytes"], self.vram_gbps, "vram", "read", thresholds)
            if graph:
                products, attention = self.read_ms("matrix", "experts"), self.read_ms("attention")
                done = self.read_flops(graph["chunk"])
                cut = [part("read matrix products", products, *floor, graph["ms"], done, done, self.matrix_tflops)]
                cut += [part(name, ms, None, None, None, "read", thresholds, graph["ms"]) for name, ms in (("read attention", attention), ("read small operations", graph["ms"] - products - attention))]
            found.append({**part("read prompt", read["chunk_ms"], *floor, read["chunk_ms"], flops, flops, self.matrix_tflops), "top": self.costliest(), "cut_by": [each["part"] for each in cut]})
            found += cut
        return found

    def read_flops(self, tokens: int) -> float:
        """The flops of `tokens` of a prompt in the matrices of the trunk, and in the routed experts when all are on the card."""
        groups = self.groups
        experts = 0 if self.cpu_layers else groups["experts_used"] * groups["moe_layers"] * groups["expert_pair_flops"]
        return tokens * (groups["trunk_flops"] + experts)

    def read_ms(self, *ids: str) -> float:
        """The milliseconds of a prompt's micro-batch in the operations of the table's `op_groups` of these `ids`, by the logger's clock."""
        graph = self.section["read_graph"]
        return sum(graph["by_op"].get(op, 0.0) for group in self.table["op_groups"] if group["id"] in ids for op in group["ops"]) * graph["ms"]


# ------------------------------------------------------------------ the rules

def _named_by(ctx: LlamaReader, entry: dict) -> str | None:
    """What the rule `products` names the group of its `entry` for: `rate` (under `min` of the card's bandwidth), `room` (over that, and `min_room` of a step or more is over its floor), or None. A group that is bound by the
    memory, as `parts` says it, has no room to name: a faster kernel does not make the memory faster."""
    _, ms, bytes_ = ctx.products(entry["group"])
    if not bytes_ or ms / ctx.step_ms < entry["min_step"]:
        return None
    floor = bytes_ / (ctx.vram_gbps * 1e9) * 1000
    if floor / ms < entry["min"]:
        return "rate"
    bound = ms <= floor * (1 + ctx.table["thresholds"]["bound_share"])
    return "room" if "min_room" in entry and not bound and (ms - floor) / ctx.step_ms >= entry["min_room"] else None


def _rule_products(ctx: LlamaReader, entry: dict) -> list:
    if not ctx.clock_is_the_kernels() or not ctx.vram_gbps:
        return []
    group, ms, bytes_ = ctx.products(entry["group"])
    if not bytes_ or ms / ctx.step_ms < entry["min_step"]:
        return []
    if entry["group"] == "experts" and ctx.spec:
        ctx.notes.append("the products of the experts are not judged by the card's bandwidth: a pass verifies up to %d tokens, and how many different experts they use is not known" % (ctx.spec + 1))
        return []
    by = _named_by(ctx, entry)
    if by is None:
        return []
    gbps = bytes_ / (ms / 1000) / 1e9
    share = gbps / ctx.vram_gbps
    room = ms - bytes_ / (ctx.vram_gbps * 1e9) * 1000
    largest = [each["name"] for each in ctx.decode["top"] if any(op in each["name"].split() for op in group["ops"])][:LISTED]
    fields = {"what": group["what"], "gbps": rounded(gbps, 0), "vram": rounded(ctx.vram_gbps, 0), "ms": rounded(ms, 2), "bytes_mb": rounded(bytes_ / 1e6, 0), "share": percent(share),
              "room": rounded(room, 2), "room_share": percent(room / ctx.step_ms), "step_share": percent(ms / ctx.step_ms), "entries": "; ".join(largest) or "none of the largest entries",
              "min_share": percent(entry["min"])}
    if "min_room" in entry:
        fields["min_room"] = percent(entry["min_room"])
    return [{"value": share, "fields": fields} if by == "rate" else {"value": room / ctx.step_ms, "direction": "over", "min": entry["min_room"], "fields": fields}]


def _rule_product_entry(ctx: LlamaReader, entry: dict) -> list:
    if not ctx.clock_is_the_kernels() or not ctx.vram_gbps:
        return []
    # The kernel is asked for once: by `products` when it names all of them, here when it does not.
    alone = _named_by(ctx, next(each for each in ctx.table["findings"] if each["rule"] == "products" and each["group"] == "matrix")) is None
    hits = []
    for each in ctx.decode["top"]:
        matrix, ms = product_bytes(each["name"]), each["total_us"] / 1000
        if matrix is None:
            continue
        bytes_ = each["count"] * matrix
        gbps, room = bytes_ / (ms / 1000) / 1e9, ms - bytes_ / (ctx.vram_gbps * 1e9) * 1000
        share = gbps / ctx.vram_gbps
        if share < entry["min"] and room / ctx.step_ms >= entry["min_room"]:
            hits.append({"value": share, "own_floor": True, "fields": {"entry": each["name"], "count": rounded(each["count"], 0), "gbps": rounded(gbps, 0), "vram": rounded(ctx.vram_gbps, 0), "ms": rounded(ms, 2), "bytes_mb": rounded(bytes_ / 1e6, 0),
                                                    "share": percent(share), "room": rounded(room, 2), "step_share": percent(ms / ctx.step_ms), "min_share": percent(entry["min"]),
                                                    "q6_k": PRODUCT.search(each["name"]).group(1).lower() == "q6_k", "alone": alone}})
    return hits


def attention_floor_ms(name: str, kind: str, vram_gbps: float | None, matrix_tflops: float | None) -> float | None:
    """The least that one node of attention takes, from its name in the logger: the larger of the reading of its K/V, in the type `kind`, at the card's bandwidth and of its two products (every head of every token by every
    cell, with K and with V) at the rate of the card's matrix units. None for a name that is none, for a type that is not known and without the card's figures."""
    found, block = profiles.ATTENTION.search(name), GEOMETRY.get(kind.lower())
    if not found or not block or not vram_gbps or not matrix_tflops:
        return None
    head, tokens, heads, _, cells, kv_heads = map(int, found.groups())
    return max(2 * cells * kv_heads * head / block[0] * block[1] / (vram_gbps * 1e9), 4 * tokens * heads * cells * head / (matrix_tflops * 1e12)) * 1000


def deep_attention(section: dict, facts: dict) -> dict | None:
    """The attention of a step at the longest text of the profile, against its floor: `{"cells", "ms", "step_ms", "share", "room_ms", "room", "kv"}`, `room` the part of the step at that length that is over the floor. None
    when the profile holds none, or the floor of one of its nodes is not known."""
    read = (section["decode"] or {}).get("attention")
    if not read or "splits" in section or not section.get("start"):
        return None
    kv = section["start"]["flags"].get("-ctk", "f16")
    floors = [attention_floor_ms(each["name"], kv, facts.get("vram_read_gbps"), facts.get("matrix_tflops")) for each in read["entries"]]
    if None in floors:
        return None
    ms, step_ms = read["us"] / 1000, read["total_us"] / 1000
    room = ms - sum(floor * each["count"] for floor, each in zip(floors, read["entries"]))
    return {"cells": read["cells"], "ms": ms, "step_ms": step_ms, "share": ms / step_ms, "room_ms": room, "room": room / step_ms, "kv": kv}


def _rule_deep_attention(ctx: LlamaReader, entry: dict) -> list:
    """The attention grows with the text, and the parts of a step are read at the length that most requests of the profile have: this is the step at the longest one."""
    found = deep_attention(ctx.section, {"vram_read_gbps": ctx.vram_gbps, "matrix_tflops": ctx.matrix_tflops})
    if not found or found["room"] < entry["min"]:
        return []
    return [{"value": found["room"], "own_floor": True, "fields": {"cells": found["cells"], "ms": rounded(found["ms"], 2), "step_ms": rounded(found["step_ms"], 1), "share": percent(found["share"]), "room": rounded(found["room_ms"], 2),
                                                                   "short": percent(sum(ctx.decode["by_op"].get(op, 0.0) for op in ("FLASH_ATTN_EXT",))), "kv": found["kv"], "q4_0": found["kv"] == "q4_0"}}]


def _rule_small_operations(ctx: LlamaReader, entry: dict) -> list:
    if not ctx.clock_is_the_kernels():
        return []
    small = ctx.small_ops()
    share = sum(each for _, each in small)
    if share < entry["min"]:
        return []
    barriers = ctx.section["barrier_intervals"]
    return [{"value": share, "fields": {"share": percent(share), "ms": rounded(share * ctx.graph_ms, 2), "nodes": ctx.decode["nodes"], "barriers": "%s barrier intervals" % ("no count of" if barriers is None else barriers),
                                        "ops": ", ".join("%s %s" % (op, percent(each)) for op, each in small[:LISTED])}}]


def _drafters(ctx: LlamaReader) -> dict:
    """The fields of what the model could draft with besides what the start uses."""
    there, block = ctx.section["drafters"], (ctx.section["drafters"]["dflash2"] or {}).get("block_size") or 0
    return {"mtp": there["mtp"] and ctx.drafter != "mtp", "dflash2": there["dflash2"] is not None and ctx.drafter != "dflash2",
            "block_deeper": ctx.drafter == "dflash2" and KNOB_DRAFTS <= ctx.spec < block - 1, "spec": ctx.spec}


def draft_head(ctx: LlamaReader) -> dict | None:
    """What the drafts of the MTP head read of the LM head, and why they read all of it: `{"head", "total" (bytes: the head's, and all that a draft reads), "drafts" (of a step), "ms" (what the head of those takes at the
    card's bandwidth), "step_share" (of a step), "arch", "reads" (the build drafts among a list for `arch`), "patched", "list" (the one of the model's tokenizer, or None)}`. None for a start that drafts with something
    else or among a list already, for one whose list was made since the profile, and where the profile does not say enough: a build that does not list its architectures, no steps, no bandwidth."""
    there, drafts = ctx.section["drafters"], ctx.drafts_a_step()
    reads = there.get("reads_list")  # absent in a profile from before the builds said it
    if ctx.drafter != "mtp" or ctx.start["options"].get("draft_vocab") or reads is None or reads and there["list"] or not drafts or not ctx.step_ms or not ctx.vram_gbps:
        return None
    head = ctx.groups["vocab"] * ctx.groups["head_row_bytes"]
    ms = drafts * head / ctx.vram_gbps / 1e6
    return {"head": head, "total": sum(ctx.draft_bytes().values()) / drafts, "drafts": drafts, "ms": ms, "step_share": ms / ctx.step_ms, "arch": there["arch"], "reads": reads, "patched": there["patched"],
            "list": there["list"]}


def _rule_draft_head(ctx: LlamaReader, entry: dict) -> list:
    found = draft_head(ctx)
    if found is None or found["head"] / found["total"] <= entry["min"] or found["step_share"] < entry["min_step"]:
        return []
    arch, share, port = found["arch"], found["head"] / found["total"], found["patched"] and not found["reads"] and found["list"] is not None
    why = ["The build drafts among a list of rows for %s" % arch if found["reads"] else "no patch of the build makes the head of %s draft among a list of rows" % arch if found["patched"] else
           "the build has none of firemine's patches, so it reads no list of rows"] + ([] if found["list"] else ["there is no list for the model's tokenizer"])
    said = ", and ".join(why)
    return [{"value": share, "fields": {"arch": arch, "share": percent(share), "head_mb": rounded(found["head"] / 1e6, 0), "draft_mb": rounded(found["total"] / 1e6, 0), "drafts": rounded(found["drafts"], 1),
                                        "ms": rounded(found["ms"], 2), "step_share": percent(found["step_share"]), "why": said[0].upper() + said[1:], "no_list": found["reads"], "no_patch": port,
                                        "by_hand": not found["reads"] and not port}}]


def _rule_no_drafter(ctx: LlamaReader, entry: dict) -> list:
    fields, there = _drafters(ctx), ctx.section["drafters"]
    if ctx.spec or not (fields["mtp"] or fields["dflash2"]):
        return []
    has = (["its file holds an MTP head"] if fields["mtp"] else []) + (["the launcher finds a DFlash2 drafter for it (%s)" % there["dflash2"]["path"]] if fields["dflash2"] else [])
    return [{"value": 0, "fields": {**fields, "has": " and ".join(has)}}]


def _drafting(ctx: LlamaReader) -> list:
    """`[(workload, its steps)]` of the workloads whose requests drafted."""
    return [(name, each) for name, each in ctx.section["workloads"].items() if each is not None and each["accepted"] is not None] if ctx.spec else []


def _draft_fields(ctx: LlamaReader, name: str, each: dict) -> dict:
    return {**_drafters(ctx), "workload": name, "accepted": percent(each["accepted"]), "tokens": rounded(each["tokens"], 2), "drafts": rounded(each["drafts"], 1)}


def _floors(ctx: LlamaReader) -> dict:
    """The fields of what one draft more costs (`Reader.drafting`): `cost`, the sentence of it, empty when it is not known, and the floors on a draft's probability to try: `cutoff`, under which a draft costs more than it
    gives, and `cutoff_twice`, texts of two decimals (the second twice the first, and none over `HIGHEST_FLOOR`). There are none for a start that has a floor, without a cost, and when the first reads 0.00, the
    engine's own default, or 1.00 and more, which cuts every draft: a note says which."""
    found, has = ctx.drafting, ctx.start["flags"].get(FLOOR_FLAG)
    cutoff = "%.2f" % found["cutoff"] if found else ""
    fields = {"cost": " A draft more takes %.2f ms of a step and a token %.2f ms on %s: a draft that is taken less than %s of the times costs more than it gives." % (
        found["draft_ms"], found["token_ms"], found["workload"], cutoff) if found else ""}
    if has is not None:
        ctx.notes.append("no floor on the probability of a draft is offered: the start has one (%s %s)" % (FLOOR_FLAG, has))
    elif not found:
        ctx.notes.append("the cost of a draft is not known: it takes two arms that differ in %s alone, one of them with the start's number, and steps that take longer with more drafts" % DRAFTS_FLAG)
    elif not 0 < float(cutoff) < 1:
        ctx.notes.append("no floor on the probability of a draft is offered: the one that was measured reads %s, and only one between 0 and 1 cuts some of the drafts" % cutoff)
    else:
        twice = "%.2f" % (2 * float(cutoff))
        fields.update({"cutoff": cutoff}, **({"cutoff_twice": twice} if float(twice) <= HIGHEST_FLOOR else {}))
    return fields


def _rule_few_accepted(ctx: LlamaReader, entry: dict) -> list:
    few = [(name, each) for name, each in _drafting(ctx) if each["accepted"] < entry["min"]]
    floors = _floors(ctx) if few else {}
    return [{"value": each["accepted"], "workload": name, "fields": {**_draft_fields(ctx, name, each), **floors}} for name, each in few]


def _rule_short_drafts(ctx: LlamaReader, entry: dict) -> list:
    return [{"value": each["accepted"], "workload": name, "fields": _draft_fields(ctx, name, each)} for name, each in _drafting(ctx) if each["accepted"] >= entry["min"]]


def _rule_off_card(ctx: LlamaReader, entry: dict) -> list:
    if ctx.off is None or ctx.off["share"] < entry["min"]:
        return []
    bytes_ = ctx.expert_bytes(False)
    floor = " The experts that a token reads there are %d MB: %s ms at the RAM's %s GB/s." % (round(bytes_ / 1e6), rounded(bytes_ / (ctx.ram_gbps * 1e9) * 1000), rounded(ctx.ram_gbps)) if bytes_ and ctx.ram_gbps and not ctx.cache else ""
    return [{"value": ctx.off["share"], "fields": {"share": percent(ctx.off["share"]), "ms": rounded(ctx.off["off_gpu_ms"]), "step": rounded(ctx.off["step_ms"]), "layers": ctx.cpu_layers, "floor": floor,
                                                   "cache": bool(ctx.cache), "cached": ", with a cache of %d MiB of them on the card" % ctx.cache if ctx.cache else ""}}]


def _rule_cpu_kernel(ctx: LlamaReader, entry: dict) -> list:
    if not ctx.cpu_layers:
        return []
    found = ctx.machine.get("cpu_kernels")
    if found is None or found.get("error"):
        ctx.notes.append("whether the processor's kernels keep up with the RAM is not judged: %s" % (found["error"] if found else "nobody measured them for this start (`scripts/overgear improve` does)"))
        return []
    ctx.notes.extend("the processor's kernel of %s was not measured: %s" % each for each in sorted(found["why"].items()))
    hits, used = [], ctx.groups["experts_used"] / ctx.groups["experts"] if ctx.groups["experts"] else 0.0
    for name, kind in found["kinds"].items():
        rate = found["types"].get(name)
        if rate and rate < entry["min"] * found["read"]:
            bytes_ = kind["bytes"] * used
            room = " A token reads %d MB of them: %s ms at the kernel's speed, %s ms at the RAM's." % (round(bytes_ / 1e6), rounded(bytes_ / rate / 1e6), rounded(bytes_ / found["read"] / 1e6)) if bytes_ and not ctx.cache else ""
            hits.append({"value": rate / found["read"], "fields": {"type": name, "gbps": rounded(rate), "ram": rounded(found["read"]), "threads": found["threads"], "room": room}})
    return sorted(hits, key=lambda hit: hit["value"])


def _rule_empty_vram(ctx: LlamaReader, entry: dict) -> list:
    total, ready = (ctx.intake.get("sizes") or {}).get("vram_bytes"), (ctx.section["memory"] or {}).get("vram_ready")
    if not ctx.cpu_layers or not total or not ready:
        return []
    free = (total - ready) / GIB
    if free < entry["min"]:
        return []
    return [{"value": rounded(free, 2), "fields": {"free": rounded(free, 1), "total": rounded(total / GIB, 1), "layers": ctx.cpu_layers, "cache": bool(ctx.cache), "no_cache": not ctx.cache}}]


def _rule_read_products(ctx: LlamaReader, entry: dict) -> list:
    graph = ctx.section.get("read_graph")
    ms = ctx.read_ms("matrix", "experts") if ctx.section["read"] is not None and graph else 0.0
    if not ms or not ctx.matrix_tflops:
        return []
    entries = [each for each in graph["top"] if PRODUCT.search(each["name"])]
    rate = ctx.read_flops(graph["chunk"]) / (ms / 1000) / 1e12
    share = rate / ctx.matrix_tflops
    if share >= entry["min"]:
        return []
    return [{"value": share, "fields": {"ms": rounded(ms, 1), "graph_ms": rounded(graph["ms"], 1), "chunk": graph["chunk"], "tflops": rounded(rate, 1), "ref": rounded(ctx.matrix_tflops, 1),
                                        "share": percent(share), "room": rounded(ms * (1 - share), 1),
                                        "entries": "; ".join("%s (%s)" % (each["name"], percent(each["share"])) for each in entries) or "none of the largest entries",
                                        "k_quant": any(K_QUANT.fullmatch(PRODUCT.search(each["name"]).group(1)) for each in entries)}}]


def _rule_read_attention(ctx: LlamaReader, entry: dict) -> list:
    if ctx.section["read"] is None or not ctx.section.get("read_graph"):
        return []
    graph, ms = ctx.section["read_graph"], ctx.read_ms("attention")
    if ms / graph["ms"] < entry["min"]:
        return []
    kv = ctx.start["flags"].get("-ctk", "f16")
    return [{"value": ms / graph["ms"], "fields": {"ms": rounded(ms, 1), "graph_ms": rounded(graph["ms"], 1), "share": percent(ms / graph["ms"]), "chunk": graph["chunk"], "kv": kv, "q4_0": kv == "q4_0"}}]


def _rule_read_trial(ctx: LlamaReader, entry: dict) -> list:
    read = ctx.section["read"]
    if read is None:
        return []
    top = ctx.costliest()
    named = ["%s (%s)" % (each["name"], percent(each["share"])) for each in top]
    where = ("By the logger's clock its costliest operations are %s: that is the place and no cause, so another micro-batch is a try." % " and ".join([", ".join(named[:-1]), named[-1]] if named[1:] else named) if named else
             "The logger is of the decode and nothing in the profile says where the time of a reading goes: another micro-batch is a try, not the cure of a cause that was seen.")
    return [{"value": read["tok_s"], "fields": {"ops": ",".join(dict.fromkeys(profiles.split_name(each["name"])[1] for each in top)), "where": where, "tok_s": rounded(read["tok_s"], 0), "source": read["from"], "logged": ", with the logger on, which slows it" if read["logger"] else "", "chunk": read["chunk"],
                                                "chunk_ms": rounded(read["chunk_ms"], 1), "cpu": bool(ctx.cpu_layers) and not ctx.cache, "cache": bool(ctx.cache)}}]


LlamaReader.RULES = {"products": _rule_products, "product_entry": _rule_product_entry, "deep_attention": _rule_deep_attention, "small_operations": _rule_small_operations, "draft_head": _rule_draft_head, "no_drafter": _rule_no_drafter, "few_accepted": _rule_few_accepted, "short_drafts": _rule_short_drafts,
                     "off_card": _rule_off_card, "cpu_kernel": _rule_cpu_kernel, "empty_vram": _rule_empty_vram, "read_products": _rule_read_products, "read_attention": _rule_read_attention, "read_trial": _rule_read_trial, "unused_switch": rule_unused_switch}
