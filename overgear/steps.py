"""In how large steps a prompt can be read while the context in use is short: the command `steps`.

llama.cpp reserves its compute buffers for a step of `-ub` tokens at the whole context, and what they need grows with the tokens of a step and with the cells in use. A prompt that finds few cells in use can be read in
larger steps inside the same buffers (`LLAMA_UBATCH_SHORT`, patch 0048 of `scripts/llama-patches`, the start option `short_ubatch`). Up to how many cells a step fits differs from model to model and grows neither evenly nor
always (DeepSeek V4.1 Flash: 3,762 MiB for 1,024 tokens at 262,144 cells, 3,360 at 327,680 and 4,048 at 393,216), so it is asked of the engine and never worked out.

Before it loads a model, llama-server lays out its buffers without allocating them, to see whether they fit the card, and writes how large they are (`common_memory_breakdown_print`, at `-lv 4`). `measure` starts it for a
number of tokens and of cells, reads that line and stops it: nothing is loaded, and no memory of the card is taken. The start is the one that the launcher makes for the model at `context`, with its layers of experts in the
RAM, and only the two numbers change. A step is kept up to the last multiple of the grid (a `GRID`-th of the context) up to which it always needed less than what the start reserves.

What it found goes into the launcher's registry (`Registry.set_steps`). The launcher's row of a start that keeps experts in the RAM has the steps from then on: each expert that a step uses is copied to the card once a step,
whatever its tokens. That changes the start, so they are measured before anything else of it is: before the baseline of a new installation (`overgear.settle`), and before the round of a loop on an adopted one
(`overgear.improve`). For any other start they are an arm that the screen of an installation and the loop try, the knob `short_ubatch`: both measure them first when `needed` says so.

`<lab>/memory/m<N>/` (`paths.lab_root()`) holds `STEPS.json`, and the log of the last start."""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
import subprocess
import time
from collections.abc import Callable
from datetime import datetime

from firemine import cli as firemine_cli, config as firemine_config, matrix
from firemine.engines import base
from firemine.supervisor import free_port
from overgear import arms, cli, fsio, handoff, jobs, launcher, memfit, paths, phases, series, trees
from overgear.campaign import refuse_under_executor

SCHEMA = 1
FILE, LOG = "STEPS.json", "engine.log"
NO_DRAFTS = "none"  # what `--drafter` says for a start that drafts with nothing
GRID, LEAST_CELLS = 64, 2048  # the cells are asked for in steps of this share of the context, and never of fewer than this many
# What the K/V cache may grow by for the larger steps (a sliding window has the cells of one step beside its own): it is not counted in the launcher's row, and the margins of a start are four times as large.
ADDS_MIB = 64
TIMEOUT_S, POLL_S, GRACE_S = 120.0, 0.05, 5.0
_FITS = re.compile(r"memory_breakdown_print: \|\s*- \w+ .*= *\d+ \+ \( *\d+ = +\d+ \+ +(\d+) \+ +(\d+)\)")  # of a device, the MiB of its K/V cache and of its compute buffers


class StepsError(ValueError):
    pass


ERRORS = phases.ERRORS + (StepsError,)


@dataclasses.dataclass(frozen=True)
class Reading:
    """What the engine would reserve on the card, in whole MiB."""
    context_mib: int
    compute_mib: int


def drafter_asked(options: dict) -> str | None:
    """What the start options say of the drafts, as `measure` and `--drafter` take it: a drafter, `NO_DRAFTS`, or None when they leave it to the launcher."""
    return NO_DRAFTS if options.get("spec") == 0 else options.get("drafter")


def needed(app, spec: arms.ArmSpec) -> bool:
    """Whether the larger steps of the start `spec` are to be measured: a start of a build with firemine's patches, at the launcher's own micro-batch and K/V type, for which this build has not said them yet at this context
    and with what it drafts with."""
    adapter = app.adapters.get(spec.engine)
    if spec.engine not in trees.LLAMA_ENGINES or not adapter.patched or spec.variant or spec.config_patch or "ubatch" in spec.options or not spec.options.get("max_context"):
        return False
    known = {(figures["context"], figures["build"], figures.get("drafter")) for figures in app.registry.steps(spec.model_id).get(spec.engine, [])}
    entry = app.registry.get(spec.model_id)
    return (spec.options.get("max_context"), arms._binary_sha256(adapter), adapter.drafter_of(entry["descriptor"], spec.options) if entry else None) not in known


def read_log(path: str) -> Reading | None:
    """What the engine's log at `path` says that it would reserve on the card, the one device that the launcher gives it, by its first such line: before it changes anything of what it was asked for. None when it does not
    say it."""
    with open(path, encoding="utf-8", errors="replace") as stream:
        found = next(filter(None, map(_FITS.search, stream)), None)
    return found and Reading(int(found[1]), int(found[2]))


def _ask(launch, log: str) -> Reading:
    """Start the llama-server of `launch` (what the launcher's adapter made, with its variables), wait for the line, and stop it. StepsError when the engine ends, or TIMEOUT_S pass, without it."""
    with open(log, "wb") as stream:
        proc = subprocess.Popen([*launch.argv, "-lv", "4"], env=launch.env, cwd=launch.cwd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + TIMEOUT_S
    try:
        while True:
            ended = proc.poll() is not None or time.monotonic() >= deadline  # before the log is read: what it wrote last counts
            found = read_log(log)
            if found or ended:
                break
            time.sleep(POLL_S)
    finally:
        arms.stop_group(proc, GRACE_S)
    if found is None:
        raise StepsError("the engine did not say what it would reserve on the card: %s" % next(reversed(memfit._said(log)), "its log is empty"))
    return found


def measure(model_id: str, engine: str, context: int, config: dict, root: str = "/", note: Callable[[str], None] = print, ask: Callable | None = None, drafter: str | None = None) -> dict:
    """Measure the larger steps of the start that the launcher makes of the registered model `model_id` on `engine` at `context`, with its own drafter or with `drafter` (`drafter_asked`); keep them in the registry and return
    the document of `STEPS.json`.

    One hold of the card for all the starts, which are planned once nobody else has it: beside another program a mixture of experts keeps more of them in the RAM, and what is measured of such a start would be kept for the
    build in the place of the real one's. GateError when the card does not become free. `config` is the launcher's configuration, `root` the root of the sysfs and procfs that are read, `ask(launch, log)` what makes a start and returns its `Reading` (None: `_ask`)."""
    app = firemine_cli.local_app(config)
    if engine not in trees.LLAMA_ENGINES or engine not in app.adapters or not app.adapters[engine].patched:
        raise StepsError("%s is no build of llama.cpp with firemine's patches, and larger steps are one of them" % engine)
    spec = arms.ArmSpec(name="steps", model_id=model_id, engine=engine, options={"max_context": context, **({"spec": 0} if drafter == NO_DRAFTS else {"drafter": drafter} if drafter else {})}, extra_argv=[], env={}, workloads=[])

    def plan() -> tuple:
        return arms._choose(app, spec, phases._planning_machine(config, root)[0], memory=False)[:3]

    entry, adapter, chosen = plan()  # what cannot run is refused before the card is asked for
    handoff.refuse_own_driver_files([entry["path"]], config, os.environ)
    directory, readings = memfit._make_dir(), []

    def read(cells: int, step: int | None, short: str = "") -> Reading:
        launcher.check_held(rid)
        options = {**chosen, "max_context": cells, "short_ubatch": short, **({"ubatch": step} if step else {})}
        found = (ask or _ask)(adapter.build_launch(entry, options, free_port(adapter.port_base)), os.path.join(directory, LOG))
        readings.append({"step": matrix._llama_ubatch(step or chosen.get("ubatch")), "cells": cells, "short_ubatch": short, **dataclasses.asdict(found)})
        return found

    with series.hold_gpu(config, "overgear steps %s on %s" % (model_id, engine), note) as rid:
        arms._wait_for_card(root, note)
        chosen = plan()[2]
        reserved, grid = read(context, None), max(context // GRID // 1024 * 1024, LEAST_CELLS)
        steps, step = [], 2 * readings[0]["step"]
        while step <= matrix.LLAMA_BATCH:
            jobs.set_status("steps of %d tokens" % step)
            most = 0
            for cells in range(grid, context + 1, grid):
                if read(cells, step).compute_mib >= reserved.compute_mib:  # whole MiB, cut: of two alike either may be the larger
                    break
                most = cells
            note("steps: %d tokens a step %s" % (step, "fit while at most %d cells are in use" % most if most else "do not fit"))
            if not most:
                break
            steps.append([step, most])
            step *= 2
        adds = 0
        while steps:  # the start as the launcher makes it with them
            whole = read(context, None, ",".join("%d:%d" % tuple(step) for step in steps))
            adds = whole.context_mib + whole.compute_mib - reserved.context_mib - reserved.compute_mib
            if adds <= ADDS_MIB:
                break
            note("steps: %d tokens a step are left out: the K/V cache would take %d MiB more" % (steps.pop()[0], adds))
            adds = 0
    figures = {**matrix.llama_steps_with(adapter.kv_bytes_for(entry["descriptor"]), chosen), "context": context, "steps": steps, "reserved_mib": reserved.compute_mib, "adds_mib": adds,
               "build": arms._binary_sha256(adapter), "at": datetime.now().astimezone().isoformat(timespec="seconds")}
    document = {"schema": SCHEMA, "id": os.path.basename(directory), "model": model_id, "engine": engine, "figures": figures, "readings": readings}
    fsio.write_json(os.path.join(directory, FILE), document)  # before the registry: the launcher never has steps that no file explains
    app.registry.set_steps(model_id, engine, figures)
    return document


def _cmd_steps(args) -> int:
    refuse_under_executor("steps")
    config = firemine_config.load()
    with jobs.sigterm_unwinds():  # a kill stops the engine and gives the card back
        document = measure(args.model, args.engine, args.context, config, root=args.root, note=lambda text: print(text, flush=True), drafter=args.drafter)
    figures = document["figures"]
    print("%s on %s at %d tokens: %s (%d MiB reserved, %d starts)" % (args.model, args.engine, args.context, matrix.llama_steps([figures], figures["kv_bytes"], {
        "max_context": args.context, "ubatch": figures["ubatch"], "cpu_moe_layers": figures["experts_on_host"], "drafter": figures["drafter"]}) or "no larger step fits", figures["reserved_mib"], len(document["readings"])))
    print("file: %s" % os.path.join(paths.lab_root(), memfit.DIRECTORY, document["id"], FILE))
    return 0


def register(subparsers) -> None:
    steps = cli.add_command(subparsers, "steps", "measure in how large steps a prompt can be read while the context in use is short", cli.guarded(_cmd_steps, ERRORS))
    steps.add_argument("model", help="the id of a registered model")
    steps.add_argument("--engine", required=True, help="the llama.cpp engine to measure it on, one with firemine's patches")
    steps.add_argument("--context", type=int, required=True, metavar="TOKENS", help="the context of the start")
    steps.add_argument("--drafter", choices=(*base.DRAFTERS, NO_DRAFTS), help="what the start drafts with, when it is not the launcher's own choice")
    steps.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests
