"""`firemine report`: what this PC measured, as a short block of Markdown for a public issue (docs/multi-engine.md, "A report to paste").

`bench` and `calibrate` both end in bench.json, because a calibration runs a suite of bench.py on each engine. A start alone measures nothing when one engine can run the model, as on a PC with
the Vulkan engine and no other: its owner runs one of the two commands. calibration.json has only the engines that did not run.

The block is public and a record is not: that has the command line, the paths, the variables and the error texts of this PC. So no text of a record is copied. What comes out of one is a
number, a word that is in a list of this program (an engine, a workload), or what a strict pattern finds at the start of a text (a version, a commit, how an engine ended). The names of the card, the processor
and the distribution are those of the system's own files. One text is the user's: the name of the model's file, without its folder. `firemine report` tells them to read it.
"""
from __future__ import annotations

import os
import re

from . import bench, calibrate, hardware
from .engines.llama import NO_DRIVER
from .matrix import ENGINES
from .modelname import quant_word

WORKLOADS = {workload.name for suite in bench.SUITES.values() for workload in suite["workloads"]}
# What a run of a suite that failed is called (`bench.BenchRunner._attempt`), and what is said of its error: the text after the name may be an engine's whole answer
RUN = re.compile(r"(warm-up \d+|(?P<workload>[\w-]+) run \d+): (?P<error>.*)", re.DOTALL)
RUN_ERRORS = (("the stream ended before its [DONE]", "the answer was cut"), ("the stream carried no tokens", "an empty answer"), ("the engine's answer failed", "the engine reported an error"),
              ("timed out", "no answer in time"))
# How an engine that a calibration could not measure ended (`supervisor.exit_reason`, its start timeout, `BenchRunner._check`): the part of the text that is this program's own
ENGINE_ERRORS = (re.compile(r"[a-z0-9-]+ exited with code \d+ while loading; (%s)" % NO_DRIVER), re.compile(r"[a-z0-9-]+ ((?:exited with code \d+|was killed by SIG[A-Z]+) while (?:loading|serving)(?:: out of memory)?)"), re.compile(r"(not ready after \d+ s)"),
                 re.compile(r"(\d+ of the \d+ runs of (?:%s) succeeded)" % "|".join(sorted(WORKLOADS))))


def make(app, model_id=None) -> tuple:
    """(the block, whether it has something measured) for the registered model `model_id`, by default the one that was measured last. Only what was measured on a card that is in the PC now
    counts, as for the matrix."""
    reading = app.hardware_fn()
    cards = {hardware.hardware_key(reading, gpu["index"]): gpu for gpu in reading["gpus"]}
    entries = {entry["id"]: entry for entry in app.registry.list() if model_id in (None, entry["id"])}
    of_the_model = calibrate.ModelRecords(app.benchdb, app.registry).own
    records = [record for record in app.benchdb.records() if record.get("model_id") in entries and record.get("hardware_key") in cards and record.get("engine") in ENGINES and of_the_model(record)]
    if records:
        model_id, key = records[0]["model_id"], records[0]["hardware_key"]
        failures = app.calibrator.failed(model_id, key)
    else:  # no speed, and perhaps why: the newest model that a calibration could not measure
        tried = [(each, key, app.calibrator.failed(each, key)) for each in reversed(entries) for key in cards]
        model_id, key, failures = next((found for found in tried if found[2]), (model_id, None, {}))
    card = cards[key] if key else hardware.select_gpu(reading, app.config["gpu"])
    software = _software(records[0]["toolchain"] if records else app.toolchain(None, reading))
    shown, measured_at = {}, {}
    for record in records:
        if (record["model_id"], record["hardware_key"]) == (model_id, key):
            measured_at.setdefault(record["engine"], record["created_at"])
            if _software(record["toolchain"]) == software:  # the newest of each engine and suite, as long as the lines above the figures hold for it
                shown.setdefault((record["engine"], record["suite"]), record)
    shown = list(shown.values())
    # an engine that ran since is no failure; one that failed since is, for its figures of before stay where they are
    failures = {engine: failure["error"] for engine, failure in failures.items() if engine in ENGINES and failure["at"] > measured_at.get(engine, 0)}
    lines = _machine(app, reading, card, software) + ([_model(entries[model_id])] if model_id else [])
    if shown:
        lines += ["", "| Engine | Context | Workload | Runs | Writing, tok/s: median | worst | First token, ms: median | worst |", "|---|---|---|---|---|---|---|---|"]
        lines += [row for record in shown for row in _figures(record)]
    lines += _list("Runs that failed:", [line for record in shown for line in _failed_runs(record)])
    figures = {record["engine"] for record in shown}
    lines += _list("Engines that did not run:", ["%s: %s%s" % (engine, _engine_error(error), ", after the figures above were taken" if engine in figures else "") for engine, error in failures.items()])
    if not shown and not failures:
        lines += ["", "Nothing measured yet."]
    return "\n".join(lines), bool(shown or failures)


# ------------------------------------------------------------ the machine

def _machine(app, reading: dict, card, software: dict) -> list:
    name = _cell(card and (hardware.product_name(card, app.root) or card["name"]))
    return ["### firemine on %s" % name, "", "| Part | Value |", "|---|---|",
            "| Card | %s, %s, %s |" % (name, _cell(card and card["gfx"]), _gib(card and card["vram_total_mib"])),
            "| Processor | %s |" % _cell(reading["cpu"]["model"]),
            "| RAM | %s that Linux can use |" % _gib(reading["ram_total_mib"]),
            "| System | %s, Linux %s |" % (_cell(hardware.distribution(app.root)), software["kernel"]),
            "| Mesa | %s |" % software["mesa"],
            "| ROCm | %s |" % software["rocm"],
            "| firemine | commit %s |" % software["commit"]]


def _software(toolchain: dict) -> dict:
    """What the block says of the software that a record was made with (`App.toolchain`). Of each version only the numbers: what follows them is the builder's own text."""
    commit = toolchain.get("firemine_commit")  # none for a copy that is no clone, and on a PC without git: then nobody knows of changes either
    known = isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)
    return {"kernel": _version(toolchain.get("kernel")) or "unknown", "mesa": _version(toolchain.get("mesa_version")) or "unknown", "rocm": _version(toolchain.get("rocm_version")) or "none",
            "commit": "%s, %s" % (commit[:12], "changed" if toolchain.get("firemine_dirty") else "not changed") if known else "unknown"}


def _version(text) -> str | None:
    found = re.match(r"\d+(?:\.\d+)+(?:-rc\d+)?(?:-\d+(?!\w))?", text) if isinstance(text, str) else None
    return found and found.group(0)


def _gib(mib) -> str:
    return "unknown" if mib is None else "%d GiB" % round(mib / 1024)


def _cell(text) -> str:
    """A name in one cell of a table: one line, without what Markdown would read as the end of the cell or of a code word."""
    return re.sub(r"[\s|`]+", " ", text).strip() if text else "unknown"


# ------------------------------------------------------------ the model and its figures

def _model(entry: dict) -> str:
    descriptor = entry["descriptor"]
    name, formats = os.path.basename(descriptor["path"]), descriptor["quant"]["formats"]
    return "| Model | `%s`, %.1f GB, %s |" % (_cell(name), descriptor["bytes"]["files"] / 1e9, quant_word(name) or "mostly %s" % max(formats, key=formats.get))


def _figures(record: dict) -> list:
    """The row of each workload of a record. The worst run is the slowest one: the least tokens a second, the longest wait for the first."""
    context = ((record.get("launch") or {}).get("options") or {}).get("max_context")
    rows = []
    for workload in record["workloads"]:
        if workload["name"] in WORKLOADS:
            writing, first = (found if isinstance(found, dict) else {} for found in (workload["summary"].get(metric) for metric in ("decode_tok_s", "ttft_ms")))
            rows.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                record["engine"], _number(context, "{:,d}", "unknown"), workload["name"], _number(writing.get("n"), "{:d}", "0"), _number(writing.get("median"), "{:.1f}"),
                _number(writing.get("min"), "{:.1f}"), _number(first.get("median"), "{:.0f}"), _number(first.get("max"), "{:.0f}")))
    return rows


def _number(value, form: str, without: str = "-") -> str:
    return form.format(value) if isinstance(value, (int, float)) else without


# ------------------------------------------------------------ what went wrong

def _failed_runs(record: dict) -> list:
    """`<engine>, <run>: <kind of error>` for each run of a record that failed."""
    lines = []
    for text in record["exceptions"]:
        found = RUN.match(text)
        if found and found["workload"] in WORKLOADS | {None}:
            kind = next((said for known, said in RUN_ERRORS if found["error"].startswith(known)), "the request failed")
            lines.append("%s, %s: %s" % (record["engine"], found[1], kind))
    return lines


def _engine_error(text: str) -> str:
    return next((found.group(1) for found in (pattern.match(text) for pattern in ENGINE_ERRORS) if found), "another error")


def _list(title: str, lines: list) -> list:
    return ["", title, ""] + ["- %s" % line for line in lines] if lines else []
