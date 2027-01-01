"""The memory of a model that this machine never started, measured with real starts: the command `memfit`.

The launcher's matrix knows what a token of context costs by a formula for each kind of header (`firemine.matrix._llama_bytes_per_token`). A new architecture has none: its tokens cost 0 bytes there, and its context
is taken as asked. And a formula can be far from what the card pays (14,976 bytes a token against 4,768: docs/multi-engine.md, "llama.cpp: memory per context token"). So `measure` starts the engine and reads the card:

- two starts at short contexts (`FIRST_CONTEXTS`) differ by their tokens alone, and a start repeats to the byte: the difference is what a token costs, and the rest what the engine holds beside the weights,
  whatever the context;
- a third at the longest context that these two say fits proves it (`_Fit._prove`).

A start holds when it answers, leaves the card the constant `llama_measured_margin_mib` and has nothing of the card's in the PC's memory. One that found the card full shows less than it needs, and the cost of a token would
come out too small; and it may say nothing of it (`hardware.ELSEWHERE_BYTES`). So this is asked of the first two as well.

The figures of the shortest and the longest start that held go into the launcher's registry (`Registry.set_measured`), once, after the last start. From then on the launcher's rows of the model on that engine are made
with them, and so are the arms and the clues of its campaign. They are of an architecture with one K/V type, one micro-batch and one drafter, not of a quantization nor of a build.

Nothing here lists architectures: `needed` asks the registry what was started on this machine, and the starts say the rest. An engine that does not load the file is found here too, in one start (`loads` false).

`<lab>/memory/m<N>/` (`paths.lab_root()`) holds `MEMFIT.json`, written when the starts are over and before the registry has the figures, and beside it each start as an arm (`arms.run_arm`). A run that was killed, or that
ended with an error, has given the registry nothing and is made again from the beginning: three starts are about ten minutes."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import fcntl
import math
import os
import re
import time
from collections.abc import Callable
from datetime import datetime

from firemine import classify, cli as firemine_cli, config as firemine_config, hardware, llama_arch, matrix, registry as firemine_registry
from overgear import arms, choose, cli, clues, fsio, gate, handoff, jobs, launcher, paths, phases, rules, series, trees, workloads
from overgear.campaign import refuse_under_executor

SCHEMA = 1
DIRECTORY, FILE = "memory", "MEMFIT.json"
MIB = 1 << 20
# What the rows of the first two starts count a token at (32 KiB, over that of every model met here, so that a MoE keeps enough layers of experts in the RAM). They count nothing beside the weights: the fixed part of
# such a row is the weights that the start puts on the card.
GUESS_BYTES_PER_TOKEN = 32768.0
FIRST_CONTEXTS, LEAST_CONTEXT = (65536, 131072), 16384  # the first two starts, and the shortest context that they are made again at when the card has no room for them
STEP = 1024  # a context is a whole multiple of it, as those that the matrix finds are
TRIES = 3  # of the third start: each at a sixteenth less context than the one before
# What a start reads: the beginning of a long text, enough for full micro-batches, and as many bytes as surely fit its context (a token is a byte at least).
PROMPT_FILE, PROMPT_BYTES, ANSWER_TOKENS = "long64k.txt", 54000, 32
NO_MEMORY = re.compile(r"(?i)out of (device )?memory|failed to allocate|unable to allocate")
REASON = re.compile(r"error loading model|GGML_ASSERT|what\(\):")  # the lines with which llama.cpp says why it ends: the last of its log says only that it does (`exiting due to model loading error`)
# How long the card may take to be let go of by an engine that has ended, and how much more than before that engine it may still hold
RELEASE_WAIT_S, RELEASE_POLL_S, RELEASE_SLACK_BYTES = 10.0, 0.5, 64 * MIB

_RUN_ID = re.compile(r"m[0-9]+")
_PREFIX = re.compile(r"^\d+\.\d\d\.\d{3}\.\d{3} [A-Z] ")  # the time and the level before a line of llama.cpp's log


class MemfitError(ValueError):
    pass


class _Nothing(Exception):
    """Nothing can be measured: why, and whether the engine loads the file."""

    def __init__(self, why: str, loads: bool = True):
        super().__init__(why)
        self.loads = loads


ERRORS = phases.ERRORS + (clues.CluesError, MemfitError)


@dataclasses.dataclass(frozen=True)
class _Start:
    """A start that was made. `context` is the one that its engine served, `layers` how many layers of experts it kept in the RAM, `room` the bytes of the card that no other program had when it began, `weights` those that
    its weights take and `held` the most that it held (None: it was never ready). `why` says what kept it from holding (None: it held), `full` whether that was the room on the card, `ended` whether the engine ended by itself
    before it was ready."""
    arm: str
    context: int
    layers: int
    build: str | None
    ready: bool
    room: int
    weights: int
    held: int | None
    spilled: bool
    why: str | None
    full: bool
    ended: bool

    @property
    def beside(self) -> int:
        return self.held - self.weights

    def document(self) -> dict:
        return {"context": self.context, "arm": self.arm, "ready": self.ready, "held_bytes": self.held, "weights_bytes": self.weights, "spilled": self.spilled, "why": self.why}


def _same_architecture(one: dict, other: dict) -> bool:
    if one.get("arch") != other["arch"] or not llama_arch.written(other["arch"]):
        return one.get("arch") == other["arch"]
    names = [str((descriptor.get("metadata") or {}).get("general.basename") or "").lower() for descriptor in (one, other)]
    return names[0] == names[1] != ""


def needed(entries: list, descriptor: dict, engine: str) -> str | None:
    """Why the memory of the model `descriptor` has to be measured on `engine` before its context is trusted, None when it has not. `entries` are the models of the launcher's registry (`Registry.list`).

    Only llama.cpp's engines are measured, and no image or video model, nor a model with an indexer: its formula was measured here, and its micro-batch is a choice of the plan. The others need it until the registry holds
    their figures, or a model of their architecture that was adopted on this engine: what a formula said of that one, a campaign has measured. An architecture that overgear wrote is one name for models that
    differ as two architectures do (`cookbook.key_of`): there the other model must have the base name of this one too, and one whose file does not say it is measured."""
    if engine not in trees.LLAMA_ENGINES or descriptor.get("media") or matrix._has_indexer(descriptor):
        return None
    for entry in entries:
        started = ((entry.get("options") or {}).get("start") or {}).get("engine")
        if started == engine and _same_architecture(entry.get("descriptor") or {}, descriptor):
            return None
        if entry["id"] == descriptor["id"] and engine in (entry.get("measured_memory") or {}):
            return None
    return "no start of %s was ever measured on %s here" % (descriptor["arch"], engine)


def measure(model_id: str, engine: str, contexts: list, config: dict, root: str = "/", note: Callable[[str], None] = print, runner: Callable | None = None) -> dict:
    """Measure what the registered model `model_id` holds of the card on `engine`, for the longest of `contexts` that fits; keep the figures in the registry and return the document of `MEMFIT.json`.

    One hold of the card for all the starts. `config` is the launcher's configuration (`firemine.config.load`), `root` the root of the sysfs and procfs that are read, `runner(spec, out_dir, session, measured)` what
    makes a start and returns its `arm.json` (None: `arms.run_arm`). Nothing measured is an outcome of its own, with its `why` in the document. What is refused before the card is asked for is an error of `ERRORS`:
    an engine or a model that is not for this, and an arm that the launcher would refuse for another reason than the memory. So is a card that another program does not let go of, or of which it takes a part as a start is
    planned."""
    fit = _Fit(model_id, engine, contexts, config, root, note, runner)
    if fit.not_whole:  # known before the card is asked for: an engine that is running there is not stopped for nothing
        fit.directory = _make_dir()
        return fit.write(None, fit.not_whole)
    with series.hold_gpu(config, "overgear memfit %s on %s" % (model_id, engine), note) as fit.rid:
        fit.directory = _make_dir()
        try:
            figures = fit.run()
        except _Nothing as nothing:
            return fit.write(None, str(nothing), nothing.loads)
        document = fit.write(figures)  # before the registry: what is killed between the two is measured again, and the launcher never counts with figures that no file explains
        fit.app.registry.set_measured(model_id, engine, figures)
        return document


def _make_dir() -> str:
    """A new `<lab>/memory/m<N>` (the next number after the highest), made under a lock so that two calls never get the same one."""
    root = os.path.join(paths.lab_root(), DIRECTORY)
    os.makedirs(root, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        numbers = [int(name[1:]) for name in os.listdir(root) if _RUN_ID.fullmatch(name)]
        directory = os.path.join(root, "m%d" % (max(numbers, default=0) + 1))
        os.mkdir(directory)
        return directory
    finally:
        os.close(fd)


def _whole(context: int) -> int:
    return context // STEP * STEP


def _line(held: tuple, other: tuple) -> tuple:
    """(bytes that a token costs, bytes that no context changes) of the line from `held` through `other`, two points (context, bytes beside the weights). At `held` it says what was held there and never a byte more, because
    the launcher compares with no margin and would refuse the start that has held: nothing is rounded up. A token costs a byte at the least, or the context would be left without a size; what no context changes is never
    under 0: where the line says less, a token costs what was held at `held` divided by its context, in whole bytes."""
    per = max((other[1] - held[1]) / (other[0] - held[0]), 1.0)
    beside = math.floor(held[1] - per * held[0])
    return (per, beside) if beside >= 0 else (max(held[1] // held[0], 1) * 1.0, 0)


def _check_engine(engine: str) -> None:
    if engine not in trees.LLAMA_ENGINES:
        raise MemfitError("%s is no engine of llama.cpp, and only their memory is measured; the engines are %s" % (engine, ", ".join(trees.LLAMA_ENGINES)))


def _check_contexts(contexts: list, costs: dict) -> None:
    if min(contexts, default=0) < costs["min_context_tokens"]:
        raise MemfitError("a context is at least %d tokens" % costs["min_context_tokens"])


def _prompt(context: int) -> str:
    """What a start at `context` tokens reads: it leaves STEP of them for the answer and the model's template."""
    with open(os.path.join(workloads.PROMPT_DIR, PROMPT_FILE), "rb") as stream:
        return stream.read(min(PROMPT_BYTES, context - STEP)).decode("utf-8", errors="ignore")


def _said(log: str) -> list:
    """The lines of the engine's log at `log`, without what llama.cpp writes before each and without the empty ones; [] for a log that cannot be read."""
    try:
        with open(log, encoding="utf-8", errors="replace") as stream:
            lines = [" ".join(_PREFIX.sub("", line).split())[:clues.MAX_LINE] for line in stream.read(clues.MAX_LOG_BYTES).splitlines()]
    except OSError:
        return []
    return [line for line in lines if line]


class _Fit:
    """The starts of one `measure`. Making it checks everything that can be said before the card is asked for; `run` makes the starts, with `directory` and `rid` (the hold of the card) set, and returns the figures; `write`
    keeps what came of them."""

    def __init__(self, model_id: str, engine: str, contexts: list, config: dict, root: str, note: Callable[[str], None], runner: Callable | None):
        _check_engine(engine)
        self.model_id, self.engine, self.config, self.root, self.note = model_id, engine, config, root, note
        self.runner = runner or self._run_arm
        self.app, self.costs = firemine_cli.local_app(config), matrix.constants(config.get("cost"))
        self.directory = self.rid = None  # set by `measure`, once the card is held
        self.starts: list = []
        self.least, self.margin_mib, entry = int(self.costs["min_context_tokens"]), int(self.costs["llama_measured_margin_mib"]), self.app.registry.get(model_id)
        if entry is None or entry.get("error"):
            raise MemfitError("no usable registered model %r: %s" % (model_id, entry["error"]["message"] if entry else "no model has this id"))
        descriptor = entry["descriptor"]
        if matrix._has_indexer(descriptor):
            raise MemfitError("%s has an indexer: its formula was measured here, and its micro-batch is a choice of the launcher's plan, so there is nothing to measure" % model_id)
        handoff.refuse_own_driver_files([entry["path"]], config, os.environ)
        self.trained = descriptor["params"].get("max_position_embeddings") or choose.CONTEXT_FLOOR  # what a header does not say is taken as `choose.contexts` takes it
        if self.trained < self.least:
            raise MemfitError("%s is trained for %d tokens: a context under %d gives no measure" % (model_id, self.trained, self.least))
        _check_contexts(contexts, self.costs)
        self.contexts = sorted({min(context, self.trained) for context in contexts}, reverse=True)
        gate.card(root)  # GateError for a card whose use cannot be read
        self.total_mib = (hardware.select_gpu(self._reading(), config["gpu"]) or {}).get("vram_total_mib")
        if self.total_mib is None:
            raise MemfitError("the size of the card cannot be read")
        self.planned = phases._planning_machine(config, root)[0]  # the machine with the launcher's own engine stopped; `run` reads it again
        default = self._row(self.least, self.planned, {})["config"]
        self.guess = {**matrix.llama_measured_with(descriptor, self.costs, self.app.adapters[engine].kv_bytes_for(descriptor), default["drafter"]),
                      "context_bytes_per_token": GUESS_BYTES_PER_TOKEN, "beside_weights_bytes": 0, "holds": {"context": 0, "vram_bytes": 0}}
        self.layers = descriptor["params"].get("layers")
        others = (hardware.select_gpu(self.planned, config["gpu"]) or {}).get("vram_used_mib")
        free = others is not None and others * MIB < gate.FREE_VRAM_BYTES
        self.not_whole = self._leaves_layers() if free else None  # beside another program's memory it says nothing of the model: the starts wait for a free card

    def write(self, figures: dict | None, why: str | None = None, loads: bool = True) -> dict:
        """Write `MEMFIT.json` and return it."""
        document = {"schema": SCHEMA, "id": os.path.basename(self.directory), "model": self.model_id, "engine": self.engine, "contexts": self.contexts, "starts": [start.document() for start in self.starts],
                    "figures": figures, "loads": loads, "why": why}
        fsio.write_json(os.path.join(self.directory, FILE), document)
        return document

    # ---------------------------------------------------------------- one start

    def _reading(self) -> dict:
        return hardware.probe(self.root, rocm_path=self.config["rocm_path"])

    def _free_card(self) -> dict:
        """The machine, read when no other program holds the card; GateError when one does not let go of it."""
        arms._wait_for_card(self.root, self.note)
        return self._reading()

    def _spec(self, name: str, context: int, **options) -> arms.ArmSpec:
        """The start that the launcher makes by itself, at `context`, and without the expert cache: that takes whatever room is left on the card."""
        if self.app.adapters[self.engine].moe_cache:
            options["moe_cache_mib"] = 0
        return arms.ArmSpec(name=name, model_id=self.model_id, engine=self.engine, options={"max_context": context, **options}, extra_argv=[], env={}, workloads=[])

    def _row(self, context: int, reading: dict, figures: dict, **options) -> dict:
        """The launcher's row of that start on the machine of `reading`, with the memory counted by `figures`. What it says of the memory refuses nothing."""
        return arms.check_arm(self.app, self._spec("row", context, **options), reading, memory=False, measured={self.engine: figures} if figures else {})[3]

    def _not_whole(self, gpu_layers: int | None) -> str | None:
        """Why a dense model that leaves layers in the RAM is not measured, None for a start with every layer on the card: the figures would be of a part of it."""
        return None if gpu_layers is None else "%d of its %d layers stay in the RAM: only a model whose weights fit the card is measured" % (self.layers - gpu_layers, self.layers)

    def _leaves_layers(self) -> str | None:
        """`_not_whole` of the model on the card of `planned`, whatever the context: a dense model's layers are placed by its weights alone."""
        return self._not_whole(self._row(self.least, self.planned, self.guess)["config"]["gpu_layers"])

    def _run_arm(self, spec: arms.ArmSpec, out_dir: str, session: Callable, measured: dict) -> dict:
        """The start as an arm. Beside what `arm.json` has, two readings of the moment when the engine has answered: what the card holds (`vram_after`: the guard of an arm looks every few seconds, and a short start ends
        between two looks) and what the engine asked of it and has elsewhere (`vram_elsewhere`)."""
        pids, seen = [], {}

        def answered(ask):
            session(ask)
            seen.update(vram_after=gate.card(self.root)["vram_used"], vram_elsewhere=sum((gate.engine_memory(pid, self.root) or {"short": 0})["short"] for pid in pids))

        return {**arms.run_arm(spec, out_dir, copy.deepcopy(rules.DEFAULTS), self.config, root=self.root, note=self.note, on_start=lambda pgid, ticks: pids.append(pgid), session=answered, memory=False,
                               measured=measured), **seen}

    def _start(self, context: int, figures: dict) -> _Start:
        """Make the start at `context`, whose launch counts the memory by `figures`, and read what it showed. It holds when it answers, leaves the card the margin of a measured start and has nothing of the card's in the
        PC's memory. MemfitError when another program took a part of the card just before the launch was planned: a dense model, which is whole on a free card (`run`), then had layers in the RAM."""
        launcher.check_held(self.rid)
        arms._wait_for_card(self.root, self.note)  # the arm waits for it too, but plans its launch before: with another program's memory counted, layers would stay in the RAM
        name = "s%d-%d" % (len(self.starts) + 1, context)
        jobs.set_status("start %s" % name)
        record = self.runner(self._spec(name, context), self.directory, lambda ask: ask(_prompt(context), ANSWER_TOKENS), {self.engine: figures})
        self._let_go(record["vram_before"])
        log, options, failed, ready = os.path.join(self.directory, name, "engine.log"), record["options"], record["failed"], record["ready_s"] is not None
        part = self._not_whole(options.get("gpu_layers"))
        if part:
            raise MemfitError("another program took a part of the card while %s was planned (%s): the same command again when it has ended" % (name, part))
        room = (self.total_mib - round(record["vram_before"] / MIB)) * MIB  # as the launcher counts it, which reads what others hold in whole MiB
        held = None if record["vram_ready"] is None else max(record["vram_ready"], record["vram_peak"] or 0, record.get("vram_after", 0)) - record["vram_before"]
        layers, spilled = options.get("cpu_moe_layers") or 0, clues.spilled(log) or record.get("vram_elsewhere", 0) > hardware.ELSEWHERE_BYTES
        # with the guess, the fixed part of the row is the weights on the card: here with as many layers of experts in the RAM as the start had
        weights = self._row(context, self.planned, self.guess, cpu_moe_layers=layers)["engine_vram"]["fixed_bytes"]
        why, full = None, False
        if spilled:
            why, full = "the card was full, and a part went to the PC's memory", True
        elif failed:
            said = _said(log)
            lack = next((line for line in said if NO_MEMORY.search(line)), None)
            line = lack or next((line for line in said if REASON.search(line)), None) or next(reversed(said), None)
            why, full = failed + (": " + line if line and (lack or failed.startswith("engine exited")) else ""), lack is not None
        elif room - held < self.margin_mib * MIB:
            why, full = "left %d MiB of the card free, and %d are wanted" % ((room - held) // MIB, self.margin_mib), True
        start = _Start(name, (record["engine_context"] or {}).get("served") or context, layers, record["binary_sha256"], ready, room, weights, held, spilled, why, full,
                       ended=not ready and bool(failed) and failed.startswith("engine exited"))
        self.starts.append(start)
        self.note("memfit: %s: %s" % (name, why or "held %.2f GiB of the card, %.2f beside the weights" % (held / 2**30, start.beside / 2**30)))
        return start

    def _let_go(self, before: int) -> None:
        """Wait, RELEASE_WAIT_S at the most, until the card holds what it did before the start that ended: the kernel may take a moment to free it, and the next row would count it as what other programs hold."""
        deadline = time.monotonic() + RELEASE_WAIT_S
        while gate.card(self.root)["vram_used"] > before + RELEASE_SLACK_BYTES and time.monotonic() < deadline:
            time.sleep(RELEASE_POLL_S)

    # ---------------------------------------------------------------- the starts

    def run(self) -> dict:
        self.planned = self._free_card()
        why = self._leaves_layers()
        if why:
            raise _Nothing(why)
        held = self._first_two()
        return self._figures(held, self._prove(held))

    def _first_two(self) -> list:
        """The two starts that give the cost of a token. When the card has no room for one of them, it is made again with more layers of experts in the RAM, and when there are none left to put there both are made at half the
        context. One that held is not made again, wherever its experts were: what it held beside its weights is what counts."""
        pair, made, guess = [_whole(min(FIRST_CONTEXTS[0], self.trained // 2)), _whole(min(FIRST_CONTEXTS[1], self.trained))], {}, self.guess
        while True:
            for context in pair:
                if context not in made:
                    made[context] = self._start(context, guess)
                start = made[context]
                if start.full:
                    break
                if start.why:
                    raise _Nothing(start.why, loads=not start.ended or any(other.ready for other in self.starts))
            else:
                return [made[context] for context in pair]
            roomier = self._roomier(context, guess, start.weights)
            if roomier:
                guess = roomier
                del made[context]
            elif _whole(pair[0] // 2) < LEAST_CONTEXT:
                raise _Nothing("does not hold %d tokens" % context)
            else:
                pair, guess = [_whole(context // 2) for context in pair], self._twice(guess)  # as much room as before: the experts stay in the RAM

    @staticmethod
    def _twice(guess: dict) -> dict:
        return {**guess, "context_bytes_per_token": 2 * guess["context_bytes_per_token"]}

    def _roomier(self, context: int, guess: dict, weights: int) -> dict | None:
        """`guess` with so many more bytes a token that a start at `context` has under `weights` bytes of the weights on the card, the others being experts in the RAM. None when no guess does that: a dense model, and a MoE with
        the experts of every layer there."""
        while True:
            guess = self._twice(guess)
            row = self._row(context, self.planned, guess)
            if row["engine_vram"]["fixed_bytes"] < weights:
                return guess
            if row["config"]["max_context"] < context or guess["context_bytes_per_token"] * context > self.total_mib * MIB:
                return None  # the row has no room for it, whatever goes to the RAM; or its context alone is more than the card, which a row of 4,096 tokens or fewer does not say

    def _prove(self, held: list) -> _Start | None:
        """Make the third start and add it to `held`: at the longest context that is wanted, when the figures of `held` say that it fits, else at the longest that does. The room of its row is the whole card but for what others
        hold and the margin. One that finds no room is made again at a sixteenth less context, TRIES times in all, and the last of them is returned when none held. One that ends for another reason says nothing of the room,
        one that a start of `held` proves already is not made, nor is one of a dense model that is not whole beside what others have of a free card by now: the figures stand as they are."""
        figures, context, failed = self._figures(held), self.contexts[0], None
        figures["holds"] = {"context": context, "vram_bytes": self.total_mib * MIB}
        for _ in range(TRIES):
            planned = self._row(context, self._free_card(), figures)["config"]
            part = self._not_whole(planned["gpu_layers"])
            if part:
                self.note("memfit: no longer context is tried: %s" % part)
                break
            context = planned["max_context"]
            if any(start.context >= context and start.layers == (planned["cpu_moe_layers"] or 0) for start in held):
                break
            start = self._start(context, figures)
            if not start.why:
                held.append(start)
                return None
            if not start.full:
                break
            failed, context = start, max(_whole(context * 15 // 16), self.least)
        return failed

    def _figures(self, held: list, failed: _Start | None = None) -> dict:
        """The figures of the starts that held: the line from the longest of them through the shortest, and of two at one context the one that held more, with fewer layers of experts in the RAM: the third start, which is the
        launcher's own. `holds` has the longest context, and the most that a start held, whatever its context; where the line counts more for a start than it held, that much, or the launcher would not plan it as it was.
        With `failed`, a later start that found no room, they count for it the room that it had at the least, so that the launcher does not plan it again: a token costs more when it was longer than all that held, as far as
        `_line` lets it, for what has held is never refused; and more is held beside the weights when it was not (a MoE with fewer layers of experts in the RAM: the same context is then planned with more of them there)."""
        near, far = min(held, key=lambda start: (start.context, -start.held)), max(held, key=lambda start: (start.context, start.held))
        if far.beside <= 0:
            raise _Nothing("%s held no more of the card than its weights" % far.arm)
        per, beside = _line((far.context, far.beside), (near.context, near.beside))
        most = max([far.held, *(max(start.held, start.weights + beside + math.ceil(per * start.context)) for start in held if start is not far)])
        if failed:
            least = max(failed.held or 0, failed.room - self.margin_mib * MIB) - failed.weights
            if failed.context > far.context:
                per, beside = _line((far.context, far.beside), (failed.context, least))
            else:
                beside = max(beside, math.ceil(least - per * failed.context))
        return {**{key: self.guess[key] for key in ("kv_bytes", "ubatch", "draft_ubatch", "drafter")}, "context_bytes_per_token": per, "beside_weights_bytes": beside,
                "holds": {"context": far.context, "vram_bytes": most}, "of": self.model_id, "build": far.build, "at": datetime.now().astimezone().isoformat(timespec="seconds")}


# ------------------------------------------------------------------ the command

def _entry(registry, model: str) -> dict:
    """The registry's entry of `model`, an id or the path of a file; a file that is not registered is, as the intake of a campaign does."""
    entry = registry.get(model) or phases._registered(registry, model)
    if entry is not None:
        return entry
    if not os.path.exists(model):
        raise MemfitError("no registered model %r, and no such file: give the id of a registered model, or the path of its GGUF" % model)
    try:
        return registry.add(registry.describe(model))
    except (classify.Rejection, firemine_registry.RegistryError) as error:
        raise MemfitError(error.message) from None


def _cmd_memfit(args) -> int:
    refuse_under_executor("memfit")
    config = firemine_config.load()
    _check_engine(args.engine)  # what the words of the command say is judged before a file is registered
    if args.context:
        _check_contexts(args.context, matrix.constants(config.get("cost")))
    entry = _entry(firemine_registry.Registry(config["data_dir"]), args.model)
    contexts = args.context or choose.contexts(entry["descriptor"]["params"].get("max_position_embeddings"), None)
    with jobs.sigterm_unwinds():  # a kill stops the engine and gives the card back
        document = measure(entry["id"], args.engine, contexts, config, root=args.root, note=lambda text: print(text, flush=True))
    figures = document["figures"]
    if figures:
        drafter = "drafter %s at -ub %d" % (figures["drafter"], figures["draft_ubatch"]) if figures["drafter"] else "no drafter"
        print("%s on %s: %s bytes a token of context and %d MiB beside the weights (K/V of %s bytes a value, -ub %d, %s)"
              % (entry["id"], args.engine, format(figures["context_bytes_per_token"], ",.1f"), figures["beside_weights_bytes"] // MIB, figures["kv_bytes"], figures["ubatch"], drafter))
        print("%d tokens held, and %.2f GiB is the most that a start took of the card" % (figures["holds"]["context"], figures["holds"]["vram_bytes"] / 2**30))
    else:
        print("nothing was measured: %s" % document["why"])
    print("file: %s" % os.path.join(paths.lab_root(), DIRECTORY, document["id"], FILE))
    return 0 if figures else 5


def register(subparsers) -> None:
    memfit = cli.add_command(subparsers, "memfit", "measure what a model holds of the card with real starts, and size its context by them", cli.guarded(_cmd_memfit, ERRORS))
    memfit.add_argument("model", help="the id of a registered model, or the path of a GGUF (registered when it is not)")
    memfit.add_argument("--engine", required=True, help="the llama.cpp engine to measure it on: %s" % ", ".join(trees.LLAMA_ENGINES))
    memfit.add_argument("--context", type=int, action="append", metavar="TOKENS", help="a context that is wanted, the longest is tried (repeatable; default: the longest that the model was trained for)")
    memfit.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests
