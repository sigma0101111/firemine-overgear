"""The first phases of a campaign as commands: intake (phase 1), baseline (phase 5) and confirm (phase 8).

- `intake <slug>` classifies the campaign's model file by its header, registers it in the launcher's registry if it is not there,
  asks the matrix what every engine of language models can do with it at the campaign's context, and writes `intake.json` in the
  dossier: the model, the sizes against the VRAM and the RAM, and one row per engine (eligible, runnable, the configuration the
  matrix chooses, warnings, and why an engine cannot run it). It also hashes every file of the model once (`hash_files`) and
  records path, size, mtime and sha256 in `stato.json` (`Campaign.record_files`): every arm checks size and mtime against that
  record before it starts (`arms.check_invariants`). The phase starts after all that can fail has succeeded, so a model that cannot
  be read leaves it pending. A summary goes to DIARIO.md and the phase is running: the driver closes it with `decide`. The campaign's quantization must be what the file's weights
  are (`check_quantization`: the header's reading alone is refused when the weights are mostly of another kind), and each engine's row says what the engine serves in another type
  than the file holds (`requantized`: strata-q4 serves the BF16 matrices of the dense part as Q8_0, and nothing measures the difference).
- `baseline <slug>` makes the series `baseline` (a sweep, nothing is judged: the numbers to beat) with one arm per engine that
  can run the model, each started with the matrix's own configuration for the campaign's context, and submits `series run` of it
  as a job. `--sampled-too` adds a sampled arm of each engine.
- `confirm <slug> <sid> --old A.json --new B.json --workloads ...` makes an A-B-B-A series of two arms and submits its run.
- `campaign_for_model` makes a campaign for a registered model without the intake (an exam run measures the models its exams name).

A job is detached (jobs.py): the command prints the job id and the `wait` command, and returns at once. The phase of baseline and
of confirm is started by the command, so it refuses to start while an earlier phase has no decision (campaign.py). Both refuse
first, in the command and not in the log of the job, when the model that drives them is the campaign's own
(`handoff.refuse_own_driver`: its engine is what the job's reservation would stop).

`baseline` and `check_arms` plan the launch of each arm (`check_launch`: `arms.plan_launch`, nothing started or written) against what the campaign promised, so that an arm that
would break its model, quantization, context or recorded files is refused here and not inside the GPU hold.

The matrix decides on the machine as it is now, as `firemine classify` does. While the launcher's own engine (the local model
that drives the work) holds the card and its RAM, the rows that depend on the memory left are pessimistic, and each arm decides
again when it starts, after the GPU was reserved and that engine stopped. `intake` reads the machine as it is and records the two
lists apart (`problems` and `memory_problems`, and the card). `baseline`, `check_arms` (so `profile`, `screen`, `confirm` and `numerics`)
plan on what the machine will be after the hand-over (`_planning_machine`): the RAM that the launcher's engine holds is added back to
MemAvailable (`hardware.with_engine_ram`, as the launcher's own `decision_hardware` does), so a problem that depends on the memory left
(`arms.row_findings`) is a refusal like any other when the card is free (nothing else holds the memory) and when the card is in use by
that engine, and only a warning, the arm deciding again when it starts, when the card is in use by something else, is unreadable, or the
engine's RAM cannot be read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from datetime import datetime

from firemine import classify, cli as firemine_cli, config as firemine_config, gguf, hardware, matrix, registry as firemine_registry
from overgear import arms, cli, fsio, gate, handoff, jobs, launcher, logs, paths, quantword, series, stats, workloads
from overgear.campaign import Campaign
from overgear.common import say as _say

GIB = 1 << 30
BASELINE_SID = "baseline"


class PhaseError(ValueError):
    pass


ERRORS = series.ERRORS + (PhaseError,)


# ------------------------------------------------------------------ what the commands share

def _registered(registry, path: str) -> dict | None:
    """The registry entry of the model file `path` (by the file, not by the name), else None. An entry the registry cannot read
    (its file changed into something that is not a model) is an error: it has no descriptor to decide with."""
    wanted = os.path.realpath(path)
    for entry in registry.list():
        if os.path.realpath(entry["path"]) == wanted:
            if entry.get("error") or not entry.get("descriptor"):
                raise PhaseError("the registry holds %s as %s but cannot read it: %s"
                                 % (path, entry["id"], (entry.get("error") or {}).get("message", "no descriptor")))
            return entry
    return None


def _language_rows(decision: dict) -> dict:
    """The matrix rows of the engines that run language models (the ones `arms` can measure: llama-* and strata*)."""
    rows = {}
    for name, row in decision["engines"].items():
        try:
            logs.family(name)
        except ValueError:
            continue
        rows[name] = row
    return rows


def _machine(config: dict, root: str) -> dict:
    return hardware.probe(root, rocm_path=config["rocm_path"])


def _planning_machine(config: dict, root: str) -> tuple:
    """(the machine's readings, whether what depends on the memory left now refuses an arm) for the plan of a series.

    The readings are the launcher's own (`hardware.with_engine_ram`, as `httpd.App.decision_hardware` makes them): the RAM that
    the launcher's running engine holds is added back to MemAvailable, because the hold stops that engine before an arm starts, so an
    arm that does not fit on that reading is refused here and not inside the hold. The engine is a real process: its RAM is read
    from the machine's /proc, not from the `root` of the gates. What other programs hold of the card counts as the launcher and the arm count it (`hardware.with_movable`). Such a problem refuses (`_judges_memory`) when the card is free or
    when the engine that holds it was counted; otherwise it is a warning. The card is free when it was so before the reading too: an engine that ends between the two is in the reading and not on the card
    any more (on 2026-12-29 a cure of Muse Glimmer 1.5 was refused for a context that the same start had held a minute before)."""
    free = _judges_memory(root)
    reading = _machine(config, root)
    engine = launcher.engine_pid(launcher.launcher_url(config), config.get("api_key"))
    counted = hardware.with_holders(hardware.with_engine_ram(reading, engine), config["gpu"], root, (engine,))
    counted = hardware.with_movable(counted, config["gpu"], root, (engine,))
    engine_counted = counted["ram_available_mib"] != reading["ram_available_mib"]
    return counted, (free or engine_counted) and _judges_memory(root, engine_counted)


def _mib(value) -> int | None:
    return None if value is None else value << 20


def _gib(value) -> str:
    return "?" if value is None else "%.1f" % (value / GIB)


# ------------------------------------------------------------------ what the file says it is, and what an engine serves

QUANT_MAJORITY = 0.5

_FAMILY = re.compile(r"[A-Z]+[0-9]+")


def _family(type_name: str) -> str | None:
    """The kind of a tensor type or of a file type: its letters and its bit width (`Q8_0` and `Q8_K` are `Q8`, `IQ1_S` and `IQ1_M` are `IQ1`, `BF16`, `F16`), None for a name
    that has none (`type#40`, `file type 40`)."""
    found = _FAMILY.match(type_name)
    return found.group(0) if found else None


def header_share(file_type: str | None, formats: dict) -> tuple | None:
    """(the share of the weights' bytes that are of the header's kind, whether that kind holds more bytes than any other) for the `general.file_type` name `file_type` and
    the bytes of the model's tensors by type (`descriptor["quant"]["formats"]`), None when there is nothing to compare (no header type, a kind that has no name, no weights).
    Unsloth's dynamic files say the quantization of a few tensors in their header (`DeepSeek-V4.1-Flash-1214-UD-IQ1_S`: Q8_0, which is 0.2 % of its bytes)."""
    kind = _family(file_type) if file_type else None
    by_kind = {}
    for name, size in formats.items():
        by_kind[_family(name) or name] = by_kind.get(_family(name) or name, 0) + size
    total = sum(by_kind.values())
    if kind is None or not total:
        return None
    mine = by_kind.get(kind, 0)
    return mine / total, mine >= max(by_kind.values())


def _by_share(formats: dict) -> str:
    """The types of the weights by their share of the bytes, largest first: `IQ1_S 62.0 %, IQ2_XXS 31.0 %`, the types under 0.05 % left out."""
    total = sum(formats.values()) or 1
    return ", ".join("%s %.1f %%" % (name, 100.0 * size / total) for name, size in sorted(formats.items(), key=lambda item: -item[1]) if size / total >= 0.0005)


def check_quantization(wanted: str, file_type: str | None, word: str | None, formats: dict, path: str) -> None:
    """Refuse (PhaseError) a campaign quantization that is only the header's reading of a file whose weights are not mostly of that kind. `quant_matches` accepts the
    header's `general.file_type` and the quantization word of the file's name alike, and the first shard of a split file, which holds only metadata, may carry a header
    that names one of the few tensors it describes: the campaign `--quant Q8_0` of the file `...-UD-IQ1_S-00001-of-00005.gguf` (Q8_0 is 0.2 % of its bytes) went into the
    record of an adoption as `Quantization Q8_0`. The name's word is the user's own way to say it and is accepted whatever the header says (`arms.quant_matches` asks
    the same); the header's reading is accepted when its kind holds at least half of the weights' bytes or more than any other kind (a `Q2_K` file is mostly Q2_K, a
    `UD-Q8_K_XL` file is 92 % Q8_0, and neither is a surprise). A quantization that is neither reading is not refused here: the intake reports it (`ok` false)."""
    if not arms.quant_matches(wanted, file_type, word) or (word is not None and arms.normal_quant(wanted) == arms.normal_quant(word)):
        return
    share = header_share(file_type, formats)
    if share is None or share[0] >= QUANT_MAJORITY or share[1]:
        return
    raise PhaseError("the quantization %s is only what the header of %s says (general.file_type %s), and only %.1f %% of its weights are of that kind: they are %s%s; "
                     "make the campaign again with the quantization the weights have (`scripts/overgear new <model> --quant <it> --context <n> --slug <another name>`)"
                     % (wanted, os.path.basename(path), file_type, 100.0 * share[0], _by_share(formats), "; the name of the file says %s" % word if word else ""))


# What strata-q4 serves in another type than the file holds. The engine's loader (`core/native_dense.cpp`, `bf16_as_q8_0`, the issue #4741 of the pinned checkout v0.2.31) makes a
# BF16 matrix of the dense part into Q8_0 at the load, because no native kernel reads BF16 ("Its siblings are Q8_0"): it logs one `native dense: <tensor> is BF16 in the file: served as
# Q8_0 like its siblings` line for each. The names are the suffixes of `eligible()` of that file (the dense projections: attention, the shared experts, the state-space output, the
# dense feed-forward), and a matrix is a 2-dimensional tensor whose first dimension is a multiple of 32.
SERVED_AS_Q8_0_SUFFIXES = (".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight", ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
                           ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight", ".attn_q_a.weight", ".attn_q_b.weight", ".attn_kv_a_mqa.weight",
                           ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight", ".ffn_routed_down.weight", ".ffn_routed_up.weight", ".hc_attn_fn.weight",
                           ".hc_ffn_fn.weight", ".indexer.attn_q_b.weight", ".indexer.attn_k.weight", ".indexer.proj.weight", ".indexer_compressor_gate.weight",
                           ".indexer_compressor_value.weight", ".engram_kv.weight", ".nextn.eh_proj.weight")
SERVED_AS_Q8_0_RULE = "core/native_dense.cpp bf16_as_q8_0 (#4741) of the pinned checkout"


def requantized(engine: str, descriptor: dict) -> dict | None:
    """What `engine` serves in another type than the file holds, or None when it serves every tensor as the file has it (as far as the intake can tell from the header): for
    strata-q4, `{"tensors": N, "from": "BF16", "to": "Q8_0", "bytes": the file's bytes of them, "rule": where the engine says so, "measured": false}`. Nothing measures the
    difference: numerics scores strata-q4 against strata-q4's own base, the duels score the file on the CPU with llama.cpp, so the figures of this engine are the
    file's only as far as Q8_0 rounding of BF16 is nothing, and whether that is acceptable is the user's decision. The arm's own count is the `served as` lines of its engine log."""
    if engine != "strata-q4" or not descriptor["quant"]["dense_formats"].get("BF16"):
        return None  # the second condition is cheap: a file with no dense BF16 has no tensor to look at, and the header is not read again
    found = [tensor for tensor in gguf.open_model(descriptor["path"]).tensors.values()
             if tensor.type_name == "BF16" and tensor.name.startswith("blk.") and len(tensor.dims) == 2 and tensor.dims[0] % 32 == 0
             and tensor.name != "blk.1.ple_key.weight" and tensor.name.endswith(SERVED_AS_Q8_0_SUFFIXES)]
    if not found:
        return None
    return {"tensors": len(found), "from": "BF16", "to": "Q8_0", "bytes": sum(tensor.stored_bytes for tensor in found), "rule": SERVED_AS_Q8_0_RULE, "measured": False}


# ------------------------------------------------------------------ intake

def _architecture_gate(row: dict) -> dict | None:
    """`{"ok", "message", "read_by"}` of the row's architecture gate (`firemine.matrix`: what the engine's build reads of `general.architecture`; `read_by` the engines of the
    launcher that read it when this one does not, for a llama.cpp build), None for an engine whose row has none (a llama.cpp build with no list of architectures has none)."""
    for each in row["gates"]:
        if each["code"] in matrix.ARCHITECTURE_GATES:
            return {"ok": each["ok"], "message": each["message"], "read_by": list(each.get("params", {}).get("read_by") or [])}
    return None


def _row_document(row: dict, context: int) -> dict:
    findings = arms.row_findings(row, context)
    return {"eligible": row["eligible"], "supported": row["supported"], "runnable": row["runnable"], "usable": not findings,
            "problems": [message for message, on_memory in findings if not on_memory],
            "memory_problems": [message for message, on_memory in findings if on_memory],
            "architecture": _architecture_gate(row),
            "config": {key: value for key, value in row["config"].items() if value is not None},
            "warnings": [{"code": w["code"], "message": w["message"]} for w in row["warnings"]],
            "estimate": row["estimate"]}


def _sizes(descriptor: dict, reading: dict, gpu_index: int) -> dict:
    sizes = descriptor["bytes"]
    gpu = hardware.select_gpu(reading, gpu_index) or {}
    vram, available = _mib(gpu.get("vram_total_mib")), _mib(reading.get("ram_available_mib"))
    return {"files_bytes": sizes["files"], "weights_bytes": sizes["weights"], "experts_bytes": sizes["experts"],
            "vram_bytes": vram, "ram_total_bytes": _mib(reading.get("ram_total_mib")), "ram_available_bytes": available,
            "weights_fit_vram": None if vram is None else sizes["weights"] <= vram,
            "weights_fit_vram_and_ram": None if vram is None or available is None else sizes["weights"] <= vram + available}


def _card(root: str) -> dict | None:
    try:
        used = gate.card(root)["vram_used"]
    except gate.GateError:
        return None
    return {"free": used < gate.FREE_VRAM_BYTES, "vram_used_bytes": used}


def _judges_memory(root: str, engine_counted: bool = False) -> bool:
    """Whether a problem that depends on the memory left now (`arms.row_findings`) refuses an arm. It does when the card is free: then
    no engine of the launcher holds the VRAM, and the RAM it would hold, so the reading is the machine's own. It does when the card is
    in use by the launcher's engine whose RAM was added back (`engine_counted`, `_planning_machine`): the reading is the machine's after the
    hand-over. With the card in use by anything else, or unreadable, it is only a warning: the arm decides again when it starts, after the
    GPU was reserved."""
    card = _card(root)
    return card is not None and (card["free"] or engine_counted)


def memory_warning(text: str) -> str:
    return "warning: %s (judged on the memory left now, and the card is not free or cannot be read: the arm decides again when it starts, " \
           "after the GPU was reserved)" % text


def summary(doc: dict) -> list:
    """The lines of intake.json that the command prints and DIARIO.md keeps."""
    model, sizes = doc["model"], doc["sizes"]
    lines = ["model %s: %s (%s, %s, %d file%s)" % (model["id"], model["path"], model["arch"], model["file_type"] or "no file type",
                                                  model["files"], "" if model["files"] == 1 else "s"),
             "sizes: weights %s GiB, VRAM %s GiB, RAM %s GiB (%s GiB available): %s"
             % (_gib(sizes["weights_bytes"]), _gib(sizes["vram_bytes"]), _gib(sizes["ram_total_bytes"]), _gib(sizes["ram_available_bytes"]),
                {True: "fit the VRAM", False: "do not fit the VRAM alone", None: "VRAM unknown"}[sizes["weights_fit_vram"]]),
             "engines at context %d (the launcher would choose %s):" % (doc["context"], doc["choice"] or "none")]
    for name, row in doc["engines"].items():
        if row["usable"]:
            lines.append("  %s: usable, config %s" % (name, json.dumps(row["config"], sort_keys=True)))
        elif row["supported"]:  # the model suits the engine; what is left is the build, the pack and the memory left now
            lines.append("  %s: eligible, cannot run here: %s" % (name, "; ".join(row["problems"] + row["memory_problems"])))
        else:
            lines.append("  %s: not eligible: %s" % (name, "; ".join(row["problems"])))
        lines += ["    [warn] %s: %s" % (w["code"], w["message"]) for w in row["warnings"]]
        served = row.get("requantized")
        if served:
            lines.append("    [served as another type] %d %s tensors (%s GiB of the file) are served as %s (%s): the engine does not run the file's own numbers, and nothing "
                         "measures the difference; whether that is acceptable is the user's decision"
                         % (served["tensors"], served["from"], _gib(served["bytes"]), served["to"], served["rule"]))
    quant = doc["invariants"]["quant"]
    if not quant["ok"]:
        lines.append("WARNING quantization: the file has %s, the campaign's is %s: every arm would be refused"
                     % (arms.quant_readings(quant["file"], quant["name"]), quant["campaign"]))
    if doc["card"] and not doc["card"]["free"]:
        lines.append("WARNING the card is not free (%.1f GB of VRAM in use): the rows are judged on the memory left now; baseline "
                     "keeps an engine whose only problem is the memory, and an arm decides again when it starts, after the GPU "
                     "was reserved" % (doc["card"]["vram_used_bytes"] / 1e9))
    return lines


def hash_files(paths: list[str], note=print) -> list[dict]:
    """The record of the files of a model, as `Campaign.record_files` keeps it: for each of `paths`, in the order given, a dict with
    its absolute `path`, `size`, `mtime_ns` and `sha256`. Each file is read once, as a stream; `note` gets `hashing <name> (<GB>)`
    before it (a model of tens of gigabytes takes minutes of the disk). The page cache of the files is dropped afterwards
    (`gate.drop_model_cache`): the read must not leave a model in the memory the engines are about to need. Raises PhaseError
    for a file that cannot be read and for one that changes while it is read."""
    paths = [os.path.abspath(path) for path in paths]
    found = []
    try:
        for path in paths:
            try:
                before = os.stat(path)
            except OSError as error:
                raise PhaseError("cannot hash %s: %s" % (path, error.strerror or error)) from None
            note("hashing %s (%.1f GB)" % (os.path.basename(path), before.st_size / 1e9))  # outside the try: a broken stdout is no unreadable file
            try:
                with open(path, "rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    after = os.fstat(handle.fileno())
            except OSError as error:
                raise PhaseError("cannot hash %s: %s" % (path, error.strerror or error)) from None
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise PhaseError("%s changed while it was hashed (size %d -> %d): is a download or a copy still writing it?"
                                 % (path, before.st_size, after.st_size))
            found.append({"path": path, "size": before.st_size, "mtime_ns": before.st_mtime_ns, "sha256": digest})
    finally:
        gate.drop_model_cache(paths)
    return found


def campaign_for_model(config: dict, model_id: str, context: int, slug: str, note=print) -> Campaign:
    """A campaign named `slug` for the registered model `model_id` at `context`, ready for a series without an `intake`: the quantization is the
    one in the file's header, and the model's files are hashed once and recorded (`Campaign.record_files`), as the intake records them. An exam
    run makes one per model it measures. `config` is the launcher's configuration (`firemine.config.load`: `data_dir` is the registry's), `note`
    gets the progress of the hash. Raises PhaseError for a model that is not registered, has no usable entry or a file that cannot be read, and
    CampaignError for a slug that exists or a context that is not a positive integer; a campaign that was made is removed when its hash fails.
    The campaign is made before the hash, which takes minutes, so that a slug that exists is refused first."""
    entry = firemine_registry.Registry(config["data_dir"]).get(model_id)
    if entry is None or not entry.get("descriptor") or entry.get("error"):
        raise PhaseError("no registered model %r that the registry can read: register it first (the launcher's model list)" % (model_id,))
    descriptor = entry["descriptor"]
    quant = arms.file_type_name(descriptor["metadata"].get("general.file_type"))
    if quant is None:
        raise PhaseError("the header of %s has no general.file_type: the campaign's quantization cannot be named" % entry["path"])
    campaign = Campaign.create(paths.campaign_root(), entry["path"], quant, context, slug)
    try:
        campaign.record_files(hash_files(descriptor["files"], note))
    except BaseException:
        shutil.rmtree(campaign.dir, ignore_errors=True)
        raise
    return campaign


def _stat_record(path: str) -> dict:
    """`path`, `size` and `mtime_ns` of a file of the model as it is now, the part of `hash_files`' record that costs no read. PhaseError for a file that cannot be read."""
    path = os.path.abspath(path)
    try:
        found = os.stat(path)
    except OSError as error:
        raise PhaseError("cannot read %s: %s" % (path, error.strerror or error)) from None
    return {"path": path, "size": found.st_size, "mtime_ns": found.st_mtime_ns}


def _require_recorded_files(recorded: list, found: list, keys: tuple, campaign: Campaign) -> None:
    """PhaseError when the files of the model that `found` lists are not the ones that the campaign recorded (`invariants["files"]`) in one of `keys`, with what differs. An intake that
    `reopen` set back to running runs against a campaign whose every later phase measured the recorded bytes, and replacing the record would leave those measurements about another
    file (every arm checks the files against the record before it starts): the file is put back, or the model is another campaign."""
    problems = []
    now = {item["path"]: item for item in found}
    for item in recorded or []:
        other = now.pop(item["path"], None)
        if other is None:
            problems.append("%s is not a file of the model now" % item["path"])
            continue
        differing = [key for key in keys if other[key] != item[key]]
        if differing:
            problems.append("%s: %s" % (item["path"], ", ".join(differing)))
    problems += ["%s is a file of the model that the campaign did not record" % path for path in now]
    if problems:
        raise PhaseError("the intake was reopened and the model's files are not the ones that campaign %s recorded (%s): every later phase measured those bytes, so the record is not "
                         "replaced; put the file back as it was, or start another campaign for this one" % (campaign.state["slug"], "; ".join(problems)))


def intake(campaign: Campaign, config: dict, root: str = "/", note=print) -> dict:
    """Phase 1. Classify the campaign's model, register it if it is not registered, hash its files, write `intake.json` and return
    its content.

    `config` is the launcher's configuration (`firemine.config.load`), `root` the root of the sysfs and procfs the hardware is
    read from, `note` where the progress of the hash goes. The phase is started after everything that can fail is done (the
    header read, the hash, the registration): a file that is not a model, or one that cannot be hashed, leaves it pending and
    nothing is recorded, so `intake` can be run again; a phase that is closed refuses before anything is hashed. The files that are
    hashed are the ones the classifier read (every shard of a split model, in shard order); a second run of the phase, while it is
    running, hashes them again and replaces the record, unless the phase was `reopen`ed (a done intake that is made again: every later phase measured the recorded bytes): then the
    files must be the recorded ones, in size and time before anything is hashed and in sha256 after (`_require_recorded_files`), the quantization and the context are the campaign's,
    and the report written, the mark that `reopen` left is taken off (`Campaign.report_made`). Raises PhaseError for a file the classifier rejects, for one that cannot
    be hashed and for a reopened intake over other files, and CampaignError when the phase is done or an earlier one is open."""
    invariants = campaign.state["invariants"]
    app = firemine_cli.local_app(config)
    entry = _registered(app.registry, invariants["model"])
    if entry is not None:
        descriptor = entry["descriptor"]
    else:
        try:
            descriptor = app.registry.describe(invariants["model"])
        except classify.Rejection as rejection:
            raise PhaseError(rejection.message) from None
    reading = _machine(config, root)
    decision = app.decide(descriptor, reading, invariants["context"], None)
    file_type = arms.file_type_name(descriptor["metadata"].get("general.file_type"))
    word = quantword.quant_of(descriptor["path"])
    check_quantization(invariants["quant"], file_type, word, descriptor["quant"]["formats"], descriptor["path"])
    params = descriptor["params"]
    doc = {
        "slug": campaign.state["slug"], "written": datetime.now().astimezone().isoformat(timespec="seconds"),
        "context": invariants["context"],
        "model": {"id": descriptor["id"], "name": descriptor["name"], "path": descriptor["path"], "arch": descriptor["arch"], "basename": descriptor["metadata"].get("general.basename"),
                  "moe": descriptor["moe"], "mtp": descriptor["mtp"], "layers": params.get("layers"), "num_experts": params.get("num_experts"),
                  "trained_context": params.get("max_position_embeddings"), "quant": descriptor["quant"], "file_type": file_type,
                  "files": len(descriptor["files"]), "registered_now": entry is None},
        "invariants": {"quant": {"campaign": invariants["quant"], "file": file_type, "name": word, "ok": arms.quant_matches(invariants["quant"], file_type, word)}},
        "hardware_key": decision["hardware_key"], "card": _card(root), "sizes": _sizes(descriptor, reading, config["gpu"]),
        "choice": decision["choice"], "basis": decision["basis"],
        "engines": {name: {**_row_document(row, invariants["context"]), "requantized": requantized(name, descriptor)}
                    for name, row in _language_rows(decision).items()},
    }
    campaign.require_startable("intake")  # before the hash, which takes minutes: a closed phase refuses at once
    reopened = campaign.state["phases"]["intake"].get("reopened") is not None  # `reopen` set a done intake back: every later phase measured the bytes it recorded
    if reopened:
        _require_recorded_files(invariants["files"], [_stat_record(path) for path in descriptor["files"]], ("size", "mtime_ns"), campaign)
    files = hash_files(descriptor["files"], note)
    if reopened:
        _require_recorded_files(invariants["files"], files, ("size", "mtime_ns", "sha256"), campaign)
    if entry is None:
        try:
            app.registry.add(descriptor)
        except firemine_registry.RegistryError as error:
            raise PhaseError(error.message) from None
    campaign.start_phase("intake")  # last: what can fail has failed, so a refusal leaves the phase pending and `intake` can be run again
    campaign.record_files(files)
    path = os.path.join(campaign.dir, "intake.json")
    fsio.write_json(path, doc)
    campaign.report_made("intake")  # a reopened intake has its report again: `decide` may close it
    campaign.journal("intake", "\n".join(summary(doc) + ["file: %s" % path]))
    return doc


# ------------------------------------------------------------------ baseline

def _engines(rows: dict, asked: list | None, model_id: str, context: int, judge_memory: bool) -> tuple:
    """(engines of the baseline, {engine: why it is left out}, {engine: what the memory left now says against it}).

    Without `asked`: every engine that can run the model at the context; left out, and said, are the engines whose file gates pass
    (`supported`) that cannot run it here (not built, no pack, no room for the context). With `asked`: those engines, each of which
    must be able to; nothing is left out. What depends on the memory left now refuses only when `judge_memory` (`_judges_memory`);
    otherwise it is returned as a warning of the engine that stays. No engine at all is an error."""
    refused, warned = {}, {}
    for name, row in rows.items():
        found = arms.row_findings(row, context)
        refused[name] = [message for message, on_memory in found if judge_memory or not on_memory]
        warned[name] = [message for message, on_memory in found if on_memory and not judge_memory]
    if asked is not None:
        for name in asked:
            if name not in rows:
                raise PhaseError("unknown engine %r (the engines of language models are %s)" % (name, ", ".join(rows)))
            if asked.count(name) > 1:
                raise PhaseError("engine %r is named twice in --engines" % name)
            if refused[name]:
                raise PhaseError("%s cannot run %s at context %d: %s" % (name, model_id, context, "; ".join(refused[name])))
        return list(asked), {}, {name: warned[name] for name in asked if warned[name]}
    usable = [name for name in rows if not refused[name]]
    if not usable:
        raise PhaseError("no engine can run %s at context %d: %s" % (
            model_id, context, "; ".join("%s (%s)" % (name, "; ".join(why)) for name, why in refused.items())))
    return (usable, {name: refused[name] for name in rows if refused[name] and rows[name]["supported"]},
            {name: warned[name] for name in usable if warned[name]})


def resolve_workloads(asked: list | None, context: int) -> list:
    if asked is None:
        return [name for name, spec in workloads.WORKLOADS.items()
                if spec.kind not in (workloads.PROBE, workloads.MESSAGES) and (name != "w4" or context >= workloads.W4_MIN_CONTEXT)]
        # the probe judges answers, not speed; the brain's workload is the lab's own bodies, frozen on purpose (`workload freeze`) and asked for by name
    if not asked:
        raise PhaseError("--workloads names no workload (the workloads are %s)" % ", ".join(workloads.WORKLOADS))
    for name in asked:
        if name not in workloads.WORKLOADS:
            raise PhaseError("unknown workload %r (the workloads are %s)" % (name, ", ".join(workloads.WORKLOADS)))
    return list(asked)


def baseline(campaign: Campaign, config: dict, engines: list | None = None, workload_names: list | None = None,
             sampled_too: bool = False, root: str = "/", rule_overrides: dict | None = None) -> dict:
    """Phase 5. Make the series `baseline` and submit its run; return {"sid", "job", "arms", "workloads", "left_out", "warnings"}.

    One arm per engine of language models that can run the model at the campaign's context (`engines` names them by hand), each
    with the options `{"max_context": context}`: the arm takes the rest from the matrix's row, as the launcher does. `workload_names`
    default to all of them (w4 only for a context that holds its prompt). `sampled_too` adds an arm of each engine that sends no
    temperature. `rule_overrides` are the rules of the series that differ from the defaults (`rules.parse_overrides`; checked before the
    phase starts). `warnings` maps an engine that stays to what the memory left now says against it, when the card is in use by something other
    than the launcher's engine (see the module's text). Everything is checked before the phase starts, the series too (`series.check`); a series that exists
    already (`baseline` ran) is refused. The model that drives the command is checked first (`handoff.refuse_own_driver`): its own
    model cannot be measured by it, and the refusal comes here, at once, and not in the log of the job."""
    handoff.refuse_own_driver(campaign, config, os.environ)
    invariants = campaign.state["invariants"]
    context = invariants["context"]
    app = firemine_cli.local_app(config)
    entry = _registered(app.registry, invariants["model"])
    if entry is None:
        raise PhaseError("%s is not registered: run `scripts/overgear intake %s` (or `firemine add`)" % (invariants["model"], campaign.state["slug"]))
    reading, judge_memory = _planning_machine(config, root)
    rows = _language_rows(app.decide(entry["descriptor"], reading, context, None))
    chosen, left_out, warned = _engines(rows, engines, entry["id"], context, judge_memory)
    wanted = resolve_workloads(workload_names, context)
    specs = [arms.ArmSpec(name=engine + ("-sampled" if sampled else ""), model_id=entry["id"], engine=engine,
                          options={"max_context": context}, extra_argv=[], env={}, workloads=list(wanted), sampled=sampled)
             for engine in chosen for sampled in ((False, True) if sampled_too else (False,))]
    series.check(campaign, BASELINE_SID, "sweep", specs, [], rule_overrides)
    check_launch(campaign, config, specs, root)
    campaign.start_phase("baseline")
    sid = series.create(campaign, BASELINE_SID, "sweep", specs, [], rule_overrides or {})
    job = jobs.submit(campaign, ["series", "run", campaign.state["slug"], sid])
    return {"sid": sid, "job": job, "arms": [spec.name for spec in specs], "workloads": wanted, "left_out": left_out,
            "warnings": warned}


# ------------------------------------------------------------------ confirm

def check_arms(config: dict, specs: list, root: str, campaign: Campaign) -> dict:
    """Refuse, with a PhaseError, an arm that the first hold would refuse (`arms.check_arm`) for what does not depend on the memory
    left now; with the card in use by something other than the launcher's engine (or that engine's RAM unknown), return {arm name: what the
    memory left now says against it} for the arms that stay (see the module's text: the launcher's engine's RAM is counted back).

    What the arm adds to the launch is checked with the K/V type that its engine gives its model (`arms.kv_type_of`, with the arm's own
    `config_patch` laid over the configuration), so that a draft K/V flag on a target that is not f16 is refused here, when the series is planned,
    and not when the arm starts. So is what the `campaign` promised (`check_launch`): the model, the quantization, the context and the recorded files of the arm's planned
    launch, which would otherwise stop the series inside the hold, after the launcher's engine was stopped. Every caller has a campaign and gives it.

    An engine that an update of the system broke is no fault of the arm and no PhaseError: `arms.EngineBroken` goes on to the caller."""
    reading, judge_memory = _planning_machine(config, root)
    warned = {}
    for spec in specs:
        try:
            app = arms.arm_app(config, spec)  # the configuration of this arm: its `config_patch` over the launcher's
            entry, adapter = arms.check_arm(app, spec, reading, judge_memory)[:2]
            arms.check_additions(spec, {}, arms.kv_type_of(adapter, entry["descriptor"]))  # the type is read for llama.cpp only
        except arms.ArmError as error:
            raise PhaseError(str(error)) from None
        if not judge_memory:
            try:
                arms.check_arm(app, spec, reading)
            except arms.ArmError as error:
                warned[spec.name] = str(error)
    check_launch(campaign, config, specs, root)
    return warned


def check_launch(campaign: Campaign, config: dict, specs: list, root: str) -> None:
    """Refuse, with a PhaseError, an arm whose planned launch (`arms.plan_launch`, as the hold plans it; nothing is started or written, and the memory left now is not
    judged: the caller did) breaks what the campaign promised (`arms.check_invariants`: the model file, its quantization, the context and the files the intake
    recorded). `check_arms` and `baseline` call it, so that none of them makes a series whose first arm the hold would stop. `arms.EngineBroken` as from `check_arms`."""
    for spec in specs:
        try:
            arms.plan_launch(spec, os.path.join(campaign.dir, "check", spec.name), config, root, campaign.state["invariants"], memory=False)
        except arms.ArmError as error:  # InvariantError is one
            raise PhaseError(str(error)) from None


def confirm(campaign: Campaign, config: dict, sid: str, old_file: str, new_file: str, workload_names: list, targets: dict,
            root: str = "/", rule_overrides: dict | None = None, without_primary: str | None = None) -> dict:
    """Phase 8. Make the A-B-B-A series `sid` of the arm in `old_file` against the arm in `new_file` (JSON objects with the fields
    of an `ArmSpec`, not their workloads) on `workload_names`, judged against `targets` ({workload: tok/s}) and the rules that
    `rule_overrides` set (`rules.parse_overrides`), and submit its run. Returns {"sid", "job", "arms", "warnings"}: `warnings` maps an arm to what the memory left now says against it when the card
    is not free (see the module's text).

    The series is checked (`series.check`) and so is each arm, against the registry and the matrix as the first hold will check it
    (`arms.check_arm`), before the phase starts: a model that is not registered or an engine that is not built leaves the phase
    pending, instead of failing after the launcher's engine was stopped. The model that drives the command is checked first
    (`handoff.refuse_own_driver`), as in `baseline`.

    The workloads are the ones that the decision rule of the campaign keeps a change for (`stats.PRIMARY_WORKLOADS`, `u2` and `u5`): a set without one of them is refused, because a series
    that judged prose only, which the template once printed, kept 3 losses and dropped 4 gains of the real series. `without_primary` is the written reason for a series that cannot have one
    (a drafter that only code shows is compared on `u5`): it goes to the campaign's journal."""
    handoff.refuse_own_driver(campaign, config, os.environ)
    old, new = (series.spec_file(path, workload_names) for path in (old_file, new_file))
    compare = [{"old": [old.name], "new": [new.name], "workloads": workload_names, "targets": targets}]
    series.check(campaign, sid, "abba", [old, new], compare, rule_overrides)
    warned = check_arms(config, [old, new], root, campaign)
    missing = [name for name in stats.PRIMARY_WORKLOADS if name not in workload_names]
    reason = (without_primary or "").strip()
    if missing and not reason:
        raise PhaseError("confirm judges the workloads that the decision rule of the campaign keeps a change for, `u2` and `u5` (overgear/docs/procedure/08-confirm.md): %s not in --workloads %s; `scripts/overgear next %s` "
                         "prints the list (%s); a series that cannot have one of them, a drafter that only code shows, is made with --without-primary \"<why>\", which the journal keeps"
                         % (" and ".join(missing) + (" is" if len(missing) == 1 else " are"), ",".join(workload_names), campaign.state["slug"],
                            ",".join(workloads.confirm_set(campaign.state["invariants"]["context"]))))
    campaign.start_phase("confirm")
    sid = series.create(campaign, sid, "abba", [old, new], compare, rule_overrides or {})
    if missing:
        campaign.journal("confirm", "series %s judged %s without %s: %s" % (sid, ", ".join(workload_names), " and ".join(missing), reason))
    job = jobs.submit(campaign, ["series", "run", campaign.state["slug"], sid])
    return {"sid": sid, "job": job, "arms": series.load(campaign, sid)["order"], "warnings": warned}


# ------------------------------------------------------------------ commands

def words(text: str | None) -> list | None:
    """The names of a comma-separated option, None when the option was not given."""
    return None if text is None else [name for name in text.split(",") if name]


def _cmd_intake(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    doc = intake(campaign, firemine_config.load(), root=args.root, note=_say)  # flushed: the hash of a large model takes minutes
    for line in summary(doc):
        print(line)
    print("file: %s" % os.path.join(campaign.dir, "intake.json"))
    print("next: %s" % campaign.next_step())
    return 0


def created(campaign: Campaign, sid: str) -> None:
    data = series.load(campaign, sid)
    print("created series %s: %s, order %s" % (sid, data["kind"], " ".join(data["order"])))
    print("file: %s" % series.series_file(campaign, sid))


def _cmd_baseline(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    result = baseline(campaign, firemine_config.load(), words(args.engines), words(args.workloads), args.sampled_too, root=args.root,
                      rule_overrides=series.rule_overrides(args))
    created(campaign, result["sid"])
    print("workloads: %s" % " ".join(result["workloads"]))
    for engine, why in result["left_out"].items():
        print("left out: %s (%s)" % (engine, "; ".join(why)))
    for engine, why in result["warnings"].items():
        print(memory_warning("%s: %s" % (engine, "; ".join(why))))
    jobs.announce(campaign, result["job"])
    return 0


def _cmd_confirm(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    result = confirm(campaign, firemine_config.load(), args.sid, args.old, args.new, words(args.workloads) or [],
                     series.parse_targets(args.target), root=args.root, rule_overrides=series.rule_overrides(args), without_primary=args.without_primary)
    created(campaign, result["sid"])
    for arm, why in result["warnings"].items():
        print(memory_warning("arm %s: %s" % (arm, why)))
    jobs.announce(campaign, result["job"])
    return 0


def register(subparsers) -> None:
    intake_ = cli.add_command(subparsers, "intake", "phase 1: classify the model, register it, and record what each engine can do",
                              cli.guarded(_cmd_intake, ERRORS))
    intake_.add_argument("slug")
    intake_.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests

    baseline_ = cli.add_command(subparsers, "baseline", "phase 5: measure every engine that can run the model, as a job",
                                cli.guarded(_cmd_baseline, ERRORS))
    baseline_.add_argument("slug")
    baseline_.add_argument("--engines", help="comma-separated engines to measure (default: every engine that can run the model)")
    baseline_.add_argument("--workloads", help="comma-separated workloads (default: all but the probe x3, w4 only for a context that holds its prompt)")
    baseline_.add_argument("--sampled-too", action="store_true", help="also measure each engine with the model card's sampling")
    series.add_rule_option(baseline_)
    baseline_.add_argument("--root", default="/", help=argparse.SUPPRESS)

    confirm_ = cli.add_command(subparsers, "confirm", "phase 8: an A-B-B-A series of an old and a new arm, as a job",
                               cli.guarded(_cmd_confirm, ERRORS))
    confirm_.add_argument("slug")
    confirm_.add_argument("sid", help="the name of the series")
    confirm_.add_argument("--old", required=True, metavar="A.json", help="the arm to beat, a JSON object with the fields of an ArmSpec (not its workloads)")
    confirm_.add_argument("--new", required=True, metavar="B.json", help="the arm that is tried, in the same form")
    confirm_.add_argument("--workloads", required=True, help="comma-separated workloads both arms run and the series judges (w1,w2,w4,w5,u2,u5): u2 and u5, the ones that the decision rule "
                                                           "keeps a change for, must be in it, or --without-primary says why not")
    confirm_.add_argument("--without-primary", metavar="WHY", help="the reason, in words, for a series that judges without u2 or u5 (a drafter that only code shows is compared on u5); the journal keeps it")
    confirm_.add_argument("--target", action="append", default=[], metavar="w=value", help="tok/s the new arms should reach on a workload")
    series.add_rule_option(confirm_)
    confirm_.add_argument("--root", default="/", help=argparse.SUPPRESS)
