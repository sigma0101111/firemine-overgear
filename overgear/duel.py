"""`duel`: a published quant scored against a reference file, with the teacher-forced KL20 of `numerics`.

A duel answers the user's question "is this file as good as the original, and is our 8-bit better?" It is a study, not a phase of a campaign: its directory is
`<campaign root>/duels/<name>/`. Every file is scored on the CPU against the reference, so no GPU kernel adds to a number.

- `duel <name> --reference <gguf> --candidate <label>=<gguf> [--candidate ...] [--engine <a llama.cpp engine of `trees.LLAMA_ENGINES`>] [--rule k=v]...` checks everything, writes `PLAN.json` and
  submits `duel-run <name>` as a job. A split GGUF is named by its first part and every part must exist beside it. It refuses a missing file or part, a candidate
  whose architecture, block count or tokenizer (the sha256 of `tokenizer.ggml.tokens`, the BOS id and the EOS id) is not the reference's (teacher forcing needs
  one tokenizer), a file that drives the command (`handoff.refuse_own_driver_files`), and a `ref_tool` that is missing or older than what it is built from.
  It then hashes every part of every file once (`phases.hash_files`, the helper of `intake`: a line `hashing <name> (<GB>)` for each, a minute or so for 16 GB) and
  records each part's `size`, `mtime_ns` and `sha256` in `PLAN.json`: the plan names the bytes it scored, a re-upload of the same size is told apart, and `DUEL.md` shows the
  hashes.
- `duel-run <name>` is the job. Every step writes one file and is skipped when the file exists, so a run that was killed or failed is run again to continue:
  1. `ids.jsonl`, 2. `ref-gen.tsv`, 3. `ref.tsv`: the reference's ids, greedy continuations and distributions (`numerics.reference_steps`, the steps `numerics-run`
     makes for its model); 4. `cand-<label>.tsv`: each candidate scored on the reference's text (`ref_tool --dev cpu --mode score`); 5. `DUEL.json` and `DUEL.md`,
     made again from the files at every run. The steps that another duel of the same reference has made are not made again: their files are copied, before the hold when they are
     all that this duel needs, else as the first act inside it (`take_steps`; `REFERENCE-FROM.json` and the report say which duel).
  Every process has every GPU hidden (`numerics.CPU_ONLY_ENV`) and is watched by the memory guard of the rules. The run takes the GPU hold (`series.gpu_hold`) once,
  around every step that is missing, and not at all when none is: the hold is taken for the RAM (it stops the launcher's model, whose memory a reference of 60 GB on the
  CPU competes with), not for the card. `ref_tool` reads a model through mmap (`--dev cpu` loads in `load_mode = mmap`): the pages are page cache, which the kernel
  evicts and reads again and which never goes to swap, so a model larger than the RAM costs disk reads, not memory, and the run never refuses one for its size. Inside
  the hold, before the first step, it says in one line the largest model of the steps still to make, MemAvailable and MemTotal (and that the model is read through mmap,
  slower and not unsafe, when it exceeds MemAvailable) and records the three numbers; the memory guard of the rules is what stops a step.

A duel has no campaign, but the dossier object `Duel` has what `jobs` and `series.gpu_hold` ask of one, so the same job and hold machinery serves it. Its
`duel-wait` is the `wait` of its jobs. Exit code 0 when `duel-run` finished and wrote `DUEL.md`, 1 on an error.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re

from firemine import config as firemine_config, gguf
from firemine.engines.base import LOOPBACK, executable
from overgear import cli, fsio, gate, handoff, jobs, kl, launcher, numerics, paths, phases, rules, series, thinking, trees
from overgear.common import markdown_table, now as _now, say as _say

DUELS_DIR = "duels"
PLAN_FILE, DUEL_FILE, REPORT_FILE, JOURNAL_FILE = "PLAN.json", "DUEL.json", "DUEL.md", "DIARIO.md"
TOKENS_KEY = "tokenizer.ggml.tokens"
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# The two groups of the prompts that the report shows beside the totals: the user's language and code (every group is in DUEL.json).
SHOWN_GROUPS = ("italiano", "code")

# What the run says inside the hold about the memory (one line): the path of the first part of the largest model of the steps still to make, its size and the number
# of its files, MemAvailable and MemTotal; and, when the model is larger than MemAvailable, why that is not a refusal.
MEMORY_LINE = ("duel: the largest model to run is %s (%.1f GiB in %s); MemAvailable is %.1f GiB, MemTotal %.1f GiB, with the launcher's model stopped")
MMAP_NOTE = "read through mmap: the pages beyond the RAM are read again from the disk, which is slower, not unsafe; the memory guard watches MemAvailable and the swap-ins"
# The facts of the last run that made a step (like numerics' PLACEMENT.json), which DUEL.json repeats.
MEMORY_FILE = "MEMORY.json"
MEMORY_KEYS = ("largest_set_bytes", "mem_available_bytes", "mem_total_bytes")
# What is said of a duel that took the steps of another one (`take_steps`), whose name it takes.
TAKEN_LINE = "the reference's files, and the rows of each candidate that it had scored, are those of duel %s: the same model, prompts and tool"

# The engine whose llama-server makes the ids and whose `ref_tool` scores, when `--engine` is not given.
DEFAULT_ENGINE = "llama-vulkan"
EXIT_CODES = ("exit code 0: finished, DUEL.md is written. 1: an error (a message on stderr); `scripts/overgear duel-run <name>` again continues from the files.")


class DuelError(ValueError):
    pass


ERRORS = series.ERRORS + (DuelError, numerics.NumericsError, kl.KLError, gguf.GgufError, phases.PhaseError)


# ------------------------------------------------------------------ the dossier

def duel_root() -> str:
    """Where the duels are: `duels/` under the campaign root."""
    return os.path.join(paths.campaign_root(), DUELS_DIR)


def _check_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise DuelError("bad duel name %r: use lowercase letters and digits separated by single '-'" % (name,))
    return name


def _read_plan(directory: str, name: str) -> dict:
    path = os.path.join(directory, PLAN_FILE)
    try:
        with open(path, encoding="utf-8") as stream:
            doc = json.load(stream)
    except FileNotFoundError:
        raise DuelError("no duel %s: `scripts/overgear duel %s --reference <gguf> --candidate <label>=<gguf>` makes it" % (name, name)) from None
    except (OSError, ValueError) as error:
        raise DuelError("cannot read %s: %s" % (path, getattr(error, "strerror", None) or error)) from None
    return doc


class Duel:
    """The dossier of a duel, with what `jobs.submit`, `jobs.wait` and `series.gpu_hold` ask of a campaign: `dir` (its jobs are in `jobs/`), `state["slug"]` (its
    name), `state["invariants"]["model"]` (the file the hold refuses to stop when it drives: the reference; `duel` and `duel-run` check every file of the duel
    themselves), `add_job` and `journal`."""

    def __init__(self, directory: str, name: str, reference: str):
        self.dir = directory
        self.state = {"slug": name, "invariants": {"model": reference}}

    @classmethod
    def open(cls, name: str) -> Duel:
        """The duel `name`: DuelError when it has no `PLAN.json`."""
        directory = os.path.join(duel_root(), _check_name(name))
        try:
            return cls(directory, name, _read_plan(directory, name)["reference"]["path"])
        except (KeyError, TypeError):
            raise DuelError("%s is not the plan of a duel: it has no reference" % os.path.join(directory, PLAN_FILE)) from None

    def add_job(self, job_id: str) -> None:
        """A campaign lists its jobs in `stato.json`; a duel's are the files of `jobs/`, so there is nothing to list."""

    def journal(self, kind: str, text: str) -> None:
        """Append `## <ISO time> <kind>` and `text` to `DIARIO.md`, as a campaign's journal does."""
        with open(os.path.join(self.dir, JOURNAL_FILE), "a", encoding="utf-8") as stream:
            stream.write("## %s %s\n%s\n" % (_now(), kind, text.rstrip("\n")))


def report_files(dossier: Duel) -> tuple:
    """(DUEL.json, DUEL.md) of the duel."""
    return os.path.join(dossier.dir, DUEL_FILE), os.path.join(dossier.dir, REPORT_FILE)


# ------------------------------------------------------------------ the files

def _model(label: str, path: str) -> dict:
    """What the plan and the checks need of one model: `path` (absolute: the first part), `parts` (every part's path, the first part alone for a file that is not
    split), `size` (the sum of the parts' sizes), `bits_per_weight` (the bits the tensors of every part hold for each element, 8.5 for Q8_0: what the name of a file
    does not say) and from the first part's header the `arch`, the block count (`blocks`) and the `tokenizer` (the sha256 of
    `tokenizer.ggml.tokens`, the BOS id and the EOS id). DuelError, with the file's `label`, for what is not a file, a part that is missing or is not the first, a
    header that cannot be read and a header with no vocabulary."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise DuelError("%s: %s is not a file" % (label, path))
    try:
        parts = gguf.split_paths(path)
        if parts[0] != path:
            raise DuelError("%s: %s is part %d of %d: name the first part, %s" % (label, path, parts.index(path) + 1, len(parts), parts[0]))
        shards = [gguf.read_file(part) for part in parts]
        header = shards[0].metadata
        digest = gguf.value_digest(path, TOKENS_KEY)
        size = sum(os.path.getsize(part) for part in parts)
        elements = sum(tensor.elements for shard in shards for tensor in shard.tensors)
        stored = sum(tensor.stored_bytes for shard in shards for tensor in shard.tensors)
    except gguf.GgufError as error:
        raise DuelError("%s: %s" % (label, error)) from None
    except OSError as error:
        raise DuelError("%s: cannot read %s: %s" % (label, path, error.strerror or error)) from None
    if digest is None:
        raise DuelError("%s: the header has no %s: teacher forcing needs the model's tokenizer" % (label, TOKENS_KEY))
    arch = header.get("general.architecture")
    return {"path": path, "parts": parts, "size": size, "bits_per_weight": round(8 * stored / elements, 2) if elements else None, "arch": arch,
            "blocks": header.get("%s.block_count" % arch),
            "tokenizer": (digest, header.get("tokenizer.ggml.bos_token_id"), header.get("tokenizer.ggml.eos_token_id"))}


def _same_model(label: str, candidate: dict, reference: dict) -> None:
    """DuelError unless the candidate is the reference's architecture, block count and tokenizer: only then is the reference's text the candidate's input."""
    if candidate["arch"] != reference["arch"]:
        raise DuelError("%s: architecture %s differs from the reference's %s" % (label, candidate["arch"], reference["arch"]))
    if candidate["blocks"] != reference["blocks"]:
        raise DuelError("%s: block count %s differs from the reference's %s" % (label, candidate["blocks"], reference["blocks"]))
    if candidate["tokenizer"] != reference["tokenizer"]:
        raise DuelError("%s: tokenizer differs from the reference: teacher forcing needs one tokenizer" % label)


def _entry(model: dict, hashed: dict) -> dict:
    """The plan's record of one model: the first part's `path`, `size` (the sum of the parts' sizes), `bits_per_weight` (`_model`) and `parts`, each `{"path", "size",
    "mtime_ns", "sha256"}` as `phases.hash_files` made it (`hashed` maps a part's path to its record)."""
    parts = [hashed[part] for part in model["parts"]]
    return {"path": model["path"], "size": sum(part["size"] for part in parts), "bits_per_weight": model["bits_per_weight"], "parts": parts}


# A candidate that holds more than this many times the reference's bits per weight is said so at the plan: a reference is the file with the most precision at hand, and a file
# named `Q8_0` that is 4.6 bits a weight (Q8_0 is 8.5) is no yardstick. Said, not refused: how far a candidate may be above its reference is the user's call.
BITS_SLACK = 1.02


def _precision_notes(models: dict) -> list:
    """The lines the plan says about the precision of the files: the bits per weight of the reference and of each candidate, and a `warning:` for each candidate with more than
    `BITS_SLACK` times the reference's."""
    reference = models["reference"]["bits_per_weight"]
    lines = ["duel: bits per weight: %s" % ", ".join("%s %s" % (label, model["bits_per_weight"]) for label, model in models.items())]
    for label, model in models.items():
        if label != "reference" and reference and model["bits_per_weight"] and model["bits_per_weight"] > reference * BITS_SLACK:
            lines.append("warning: %s holds %s bits per weight, more than the reference's %s: the reference is meant to be the file with the most precision, so the distance of "
                         "%s from it measures a file that is not the one the others are judged against" % (label, model["bits_per_weight"], reference, label))
    return lines


def _check_files(label: str, entry: dict) -> None:
    """Every part of a file of the plan must be there with the size and the modification time (`st_mtime_ns`) the plan recorded: the run may start days after the plan,
    and a file that was uploaded again with the same size has another time. The sha256 is not computed again: it would cost minutes of the disk before every run."""
    for part in entry["parts"]:
        try:
            status = os.stat(part["path"])
        except OSError as error:
            raise DuelError("%s: %s cannot be read, it was in the plan: %s" % (label, part["path"], error.strerror or error)) from None
        if (status.st_size, status.st_mtime_ns) != (part["size"], part["mtime_ns"]):
            raise DuelError("%s: %s changed since the plan was made (size %d -> %d, mtime_ns %d -> %d)"
                            % (label, part["path"], part["size"], status.st_size, part["mtime_ns"], status.st_mtime_ns))


def _cand_file(label: str) -> str:
    return "cand-%s.tsv" % label


# ------------------------------------------------------------------ the engine

def architectures_of(config: dict, engine: str) -> frozenset | None:
    """The GGUF architectures the llama.cpp build of `engine` reads: the `architectures.txt` its build script wrote beside its `bin/`, as the launcher's llama adapter reads it.
    None when that is not known (the build has no such file, or it names nothing, or the configuration has no such engine): then nothing is said against the engine."""
    try:
        bin_dir = os.path.dirname(config["llama"][engine]["server_bin"])
        with open(os.path.join(os.path.dirname(bin_dir), "architectures.txt"), encoding="utf-8") as stream:
            return frozenset(line.strip() for line in stream if line.strip()) or None
    except (KeyError, TypeError, OSError, UnicodeDecodeError):
        return None


def engine_option(config: dict, arch: str | None) -> str:
    """The words to add to a `duel` command line for a file of GGUF architecture `arch`: ` --engine <name>` for the first llama.cpp engine (in the order of `trees.LLAMA_ENGINES`)
    whose build lists the architecture when the default engine's build does not, else nothing: the default reads it, an architecture is not known, or no engine lists it (the
    plan then refuses, and says so). A file that only the second llama.cpp reads, as Mistral 5 Nano's, needs it: the first cannot load it even on the CPU."""
    if not arch or architectures_of(config, DEFAULT_ENGINE) is None or arch in architectures_of(config, DEFAULT_ENGINE):
        return ""
    reading = next((engine for engine in trees.LLAMA_ENGINES if arch in (architectures_of(config, engine) or ())), None)
    return "" if reading is None else " --engine %s" % reading


def check_engine_reads(config: dict, engine: str, arch: str) -> None:
    """DuelError when the build of `engine` lists its architectures and `arch` is not one of them, naming the engines that read it: the ids server and `ref_tool` would fail at
    their start, after the hash of the files (minutes) and the GPU hold."""
    listed = architectures_of(config, engine)
    if listed is None or arch in listed:
        return
    readers = [other for other in trees.LLAMA_ENGINES if other != engine and arch in (architectures_of(config, other) or ())]
    raise DuelError("%s's build does not read the architecture %s (it lists %d architectures)%s" % (
        engine, arch, len(listed), ": %s reads it, run the duel with `--engine %s`" % (readers[0], readers[0]) if readers else "; no llama.cpp engine of this machine lists it"))


# ------------------------------------------------------------------ the plan

def thinking_of(reference: str) -> dict:
    """What the chat template in the header of the reference file says about thinking (`thinking.analyze`), before any CPU hour is spent: `{"mode", "off", "open", "close",
    "text"}`. `text` is the sentence the plan prints. A model whose template has no switch for thinking (`forced`) writes up to `numerics.THOUGHT_TOKENS_MAX` tokens of thought
    on the CPU before each answer, so the reference takes many times the tokens of a model that does not think, and the report has two groups for each prompt group."""
    analysis = thinking.analyze(thinking.header_template(reference))
    mode = thinking.decide(analysis)
    text = thinking.headline({**analysis, "mode": mode})
    if mode == thinking.FORCED:
        text += (": the reference writes up to %d tokens of thought before the answer of each prompt, on the CPU, and the report scores the thought and the answer as two groups "
                 "(`thinking.describe`)" % numerics.THOUGHT_TOKENS_MAX)
    return {"mode": mode, "off": analysis["off"], "open": analysis["open"], "close": analysis["close"], "text": text}


def plan(name: str, reference: str, candidates: dict, config: dict, engine: str = DEFAULT_ENGINE, rule_overrides: dict | None = None, note=print) -> dict:
    """Write `PLAN.json` of the duel `name` and submit `duel-run`: `{"job", "reference", "candidates" (the labels), "directory", "thinking" (`thinking_of` the reference)}`. `reference` is the path of the
    reference, `candidates` `{label: path}` (the order is the order of the report), `config` the launcher's configuration (the llama-server of `engine` is
    the one that makes the ids and the `ref_tool` of its family scores: a file that only another llama.cpp reads is run with an engine of that one, Mistral 5 Nano with `llama-next-vulkan`
    or `llama-next-hip`, because the first cannot load it even on the CPU), `note` where the progress of the hash goes. Everything is checked before anything is written, so a refusal leaves nothing: the name
    and labels, the rules, the model that drives the command (`handoff.refuse_own_driver_files`), a plan that exists (a duel is planned once), every file
    (`_model`), each candidate against the reference (`_same_model`), the architecture against the engine's build (`check_engine_reads`), the tool (`numerics.check_tool`), the server and the frozen prompts; the hash of every part
    (`phases.hash_files`, which raises PhaseError for a file it cannot read) is made last, because it is the one check that takes minutes."""
    _check_name(name)
    if engine not in trees.LLAMA_ENGINES:
        raise DuelError("the engine is one of %s, got %r" % (", ".join(trees.LLAMA_ENGINES), engine))
    if not candidates:
        raise DuelError("a duel needs at least one candidate: --candidate <label>=<gguf>")
    for label in candidates:
        if not isinstance(label, str) or not _LABEL.fullmatch(label):
            raise DuelError("bad candidate label %r: letters, digits, '.', '_' and '-', not first a punctuation mark (the label names a file and a pair)" % (label,))
    frozen = rules.resolve(rule_overrides or {})
    handoff.refuse_own_driver_files([reference, *candidates.values()], config, os.environ)
    directory = os.path.join(duel_root(), name)
    if os.path.exists(os.path.join(directory, PLAN_FILE)):
        raise DuelError("%s exists: a duel is planned once; `scripts/overgear duel-run %s` continues it from its files (it takes an hour or more: run it in the "
                        "background of your shell tool)" % (os.path.join(directory, PLAN_FILE), name))
    models = {"reference": _model("reference", reference), **{label: _model(label, path) for label, path in candidates.items()}}
    for label in candidates:
        _same_model(label, models[label], models["reference"])
    check_engine_reads(config, engine, models["reference"]["arch"])
    for line in _precision_notes(models):
        note(line)
    template = thinking_of(models["reference"]["path"])
    note("duel: " + template["text"])
    numerics.check_tool(engine)
    server = config["llama"][engine]["server_bin"]
    if not executable(server):
        family, flavour = trees.LLAMA_ENGINES[engine]
        raise DuelError("%s's server %s is missing: scripts/build-%s.sh --backend %s builds llama.cpp" % (engine, server, family, flavour))
    prompts = numerics.prompt_record()
    hashed = {record["path"]: record for record in phases.hash_files(list(dict.fromkeys(part for model in models.values() for part in model["parts"])), note)}
    doc = {"engine": engine, "reference": _entry(models["reference"], hashed),
           "candidates": [{"label": label, **_entry(models[label], hashed)} for label in candidates], "prompts": prompts, "rules": frozen}
    os.makedirs(directory, exist_ok=True)
    fsio.write_json(os.path.join(directory, PLAN_FILE), doc)
    dossier = Duel(directory, name, doc["reference"]["path"])
    dossier.journal("plan", "reference %s, candidates %s\nrules: %s" % (doc["reference"]["path"], ", ".join(candidates), rules.describe(rules.differences(frozen))))
    job = jobs.submit(dossier, ["duel-run", name])
    return {"job": job, "reference": doc["reference"]["path"], "candidates": list(candidates), "directory": directory, "thinking": template}


# ------------------------------------------------------------------ the run

def server_argv(config: dict, engine: str, model: str) -> list:
    """The command line of the llama-server that makes the ids: the engine's own binary on `model`, the way the launcher starts it (`--host`, `--offline`, `-np 1`,
    `--jinja`), on a free port from the engine's `port_base`, with `numerics.cpu_server_argv` putting it on the CPU only (`--device none -ngl 0 --no-repack --no-warmup
    -c 8192`) and with no prompt cache (`-cram 0`)."""
    entry = config["llama"][engine]
    return numerics.cpu_server_argv([entry["server_bin"], "--model", model, "--host", LOOPBACK, "--port", str(entry["port_base"]), "--offline", "-np", "1",
                                     "--jinja"])


def _files_word(count: int) -> str:
    return "1 file" if count == 1 else "%d files" % count


def _measure_memory(dossier: Duel, root: str, to_run: list, note) -> None:
    """Say, in one line, the largest model of `to_run` (the plan's entries of the models the steps still to make load: they read one at a time), MemAvailable and
    MemTotal now, measured inside the hold with the launcher's model stopped, and write them to `MEMORY.json`. A model larger than MemAvailable is not refused: `ref_tool`
    maps it, so what does not fit is read again from the disk (`MMAP_NOTE`); the memory guard of the rules stops a step that really starves the machine."""
    biggest = max(to_run, key=lambda entry: entry["size"])
    found = gate.meminfo(root)
    line = MEMORY_LINE % (biggest["path"], biggest["size"] / gate.GIB, _files_word(len(biggest["parts"])), found["mem_available"] / gate.GIB, found["mem_total"] / gate.GIB)
    note(line + "; " + MMAP_NOTE if biggest["size"] > found["mem_available"] else line)
    fsio.write_json(os.path.join(dossier.dir, MEMORY_FILE), dict(zip(MEMORY_KEYS, (biggest["size"], found["mem_available"], found["mem_total"]))))


def _read_memory(dossier: Duel) -> dict:
    """The three numbers `_measure_memory` wrote in the last run that made a step; None for each when no run did."""
    try:
        with open(os.path.join(dossier.dir, MEMORY_FILE), encoding="utf-8") as stream:
            found = json.load(stream)
        return {key: found[key] for key in MEMORY_KEYS}
    except (OSError, ValueError, KeyError, TypeError):
        return dict.fromkeys(MEMORY_KEYS)


def _made_from(doc: dict) -> tuple:
    """What decides the files of the reference, from the plan `doc` of a duel: the model file (`numerics.sha256s`), the engine (its llama-server makes the ids and its `ref_tool` the rest), the prompts and
    the length of the continuation."""
    return numerics.sha256s(doc["reference"]["parts"]), doc["engine"], doc["prompts"], doc["rules"]["kl"]["continuation_tokens"]


def take_steps(dossier: Duel, doc: dict, tool: str, note, whole: bool = False) -> None:
    """Take the steps that another duel of the same reference (`_made_from`) has made, hours of the CPU for large files: the files of the reference, and the rows of each candidate that it scored too, found by
    the sha256 of the parts and copied under the label that the file has here. All of them are newer than `tool`, the `ref_tool` of now (`numerics.newer_than_tool`). Of several duels the one that scored the
    most of the candidates is taken, and of equal ones the first by name; one that cannot be read, or whose reference is not whole, is passed over. With `whole`, what `run` asks before its hold, only a duel
    that has every step is taken: the others may be scoring a candidate of this one now, and are looked at again when the hold is had.

    A duel that has its `ref.tsv` takes nothing: it is copied last, so that a copy that a kill cut short is made again. Which duel it was is written before the first copy (`numerics.record_taken`), because the
    report is made again at every run, and is forgotten when the text (every file of the reference but the distributions) is not whole here: it is made here. While rows that were scored here are there nothing
    is taken: a reference that was deleted is made again on the text that they were scored on. Once steps are taken nothing that is here was made here: the `MEMORY.json` of a try that was stopped goes too."""
    def path(file: str) -> str:
        return os.path.join(dossier.dir, file)

    *text, distributions = numerics.REFERENCE_FILES[""]
    wanted, found = _made_from(doc), []
    here = [(_cand_file(entry["label"]), tuple(numerics.sha256s(entry["parts"]))) for entry in doc["candidates"]]
    scored = any(os.path.exists(path(file)) and os.path.exists(path(file + ".log")) for file, _ in here)  # a step leaves its log beside its rows, and rows that were taken have none
    for name in () if scored or os.path.exists(path(distributions)) else sorted(os.listdir(duel_root())):
        directory = os.path.join(duel_root(), name)
        try:
            other = _read_plan(directory, name)
            theirs = {tuple(numerics.sha256s(entry["parts"])): _cand_file(entry["label"]) for entry in other["candidates"]}
            rows = {file: theirs[parts] for file, parts in here if parts in theirs and os.path.exists(os.path.join(directory, theirs[parts]))}
            files = {**{file: file for file in text}, **rows, distributions: distributions}  # the file here: the file there, in the order they are copied
            if _made_from(other) == wanted and numerics.newer_than_tool([os.path.join(directory, file) for file in files.values()], tool) and (len(rows) == len(here) or not whole):
                found.append((name, files))
        except (OSError, ValueError, KeyError, TypeError):  # DuelError is a ValueError; a reference that is not whole, as this duel's own, has a file that is not there
            continue
    if found:
        name, files = max(found, key=lambda entry: len(entry[1]))
        numerics.record_taken(dossier.dir, {"reference": name})
        note("duel: " + TAKEN_LINE % name)
        numerics._remove(path(MEMORY_FILE))
        for file, _ in here:  # rows that a copy cut short left may be those of another duel
            numerics._remove(path(file))
        for file, source in files.items():
            numerics.copy_whole(os.path.join(duel_root(), name, source), path(file))
    elif not all(os.path.exists(path(file)) for file in text):
        numerics.record_taken(dossier.dir, {})


def run(dossier: Duel, config: dict, root: str = "/", note=print) -> dict:
    """The job: make what is missing of the files of the plan, then the report. Returns the document of `DUEL.json`.

    The model that drives the job is refused first (`handoff.refuse_own_driver_files`: the reference and every candidate), then the rules of the plan are
    validated and the files, the tool and the prompts are checked as the plan recorded them. What another duel of the same reference has made is taken (`take_steps`), and what is
    missing then is made. The steps are `numerics.reference_steps` for the reference and one `ref_tool --dev cpu --mode score` for each candidate; all of them have every GPU
    hidden and the memory guard of the rules. They run in one GPU hold, taken only when a step is left that no duel has made yet. The hold begins with another look at what the other duels have made (the one
    that had the GPU while this one waited may have made it), and then the memory line (`_measure_memory`) of the steps that are left; the report needs no hold and is made again at every run. Between its steps the run
    asks the launcher whether it still holds the reservation (`launcher.check_held`): the hold is there for the RAM, and a model that the launcher loaded after it dropped
    the reservation takes that RAM back, so the run stops there (`launcher.LauncherError`, `reservation_lost`) with the files of the steps made kept."""
    name = dossier.state["slug"]
    doc = _read_plan(dossier.dir, name)
    files = [("reference", doc["reference"])] + [(entry["label"], entry) for entry in doc["candidates"]]
    handoff.refuse_own_driver_files([entry["path"] for _, entry in files], config, os.environ)
    frozen = rules.fill(doc["rules"])  # a plan made before a key of the rules existed has its default, as a series frozen before it does
    for label, entry in files:
        _check_files(label, entry)
    tool = numerics.check_tool(doc["engine"])
    prompts = numerics.load_prompts(doc["prompts"])
    guard = numerics.memory_guard(frozen["guard"], root, note)
    reference = doc["reference"]

    def path(file: str) -> str:
        return os.path.join(dossier.dir, file)

    def steps(rid=None) -> list:
        rows = numerics.reference_steps("duel", tool, reference["path"], server_argv(config, doc["engine"], reference["path"]), prompts, dossier.dir,
                                        frozen["kl"]["continuation_tokens"], guard, note, between=lambda: launcher.check_held(rid))
        for candidate in doc["candidates"]:
            out = path(_cand_file(candidate["label"]))
            if os.path.exists(out):
                continue
            launcher.check_held(rid)
            jobs.set_status("duel: candidate %s" % candidate["label"])
            note("duel: candidate %s, scored on the CPU" % candidate["label"])
            numerics.run_ref_tool(tool, ["--model", candidate["path"], "--dev", "cpu", "--mode", "score", "--in", path(numerics.SCORE_IN)],
                                  numerics.CPU_ONLY_ENV, out, guard=guard)
        return rows

    def left() -> list:
        """The plan's entries of the models that the steps still to make load."""
        made = all(os.path.exists(path(file)) for file in (numerics.IDS_FILE, numerics.GEN_FILE, numerics.REF_FILE))
        return ([] if made else [reference]) + [entry for entry in doc["candidates"] if not os.path.exists(path(_cand_file(entry["label"])))]

    take_steps(dossier, doc, tool, note, whole=True)
    if left():
        with series.gpu_hold(dossier, config, "duel %s" % name, note) as rid:
            take_steps(dossier, doc, tool, note)
            to_run = left()
            if to_run:
                _measure_memory(dossier, root, to_run, note)
                note("duel: no step uses the GPU: every one runs on the CPU with every GPU hidden, and the hold is taken for the RAM it frees (the launcher's model is "
                     "stopped), not for the card")
            rows = steps(rid)
    else:
        rows = steps()
    jobs.set_status("duel: the report")
    return _report(dossier, doc, rows, frozen)


# ------------------------------------------------------------------ the report

def _group(prompt: str) -> str:
    """The group of a prompt: its name up to the first `_` (`u2_01` is `u2`, `italiano` is itself)."""
    return prompt.split("_", 1)[0]


def _groups(points: list) -> dict:
    """`{group: kl.summary}` of the groups of the prompts of `points`, in the order the prompts come. A group with no continuation position (only the first token of a
    prompt, which is never judged) has no summary and is not listed."""
    found: dict[str, list] = {}
    for point in points:
        found.setdefault(_group(point["name"]), []).append(point)
    return {group: kl.summary(members) for group, members in found.items() if any(not point["first"] for point in members)}


def part_name(group: str, part: str) -> str:
    """The name of a group of a model that thinks whatever the request says: `italiano (thought)` and `italiano (answer)`."""
    return "%s (%s)" % (group, part)


def _split_groups(points: list, lengths: dict, closes: dict) -> dict:
    """`{group (part): kl.summary}` of a model whose reference thinks: each group of the prompts cut at the closing marker of the thought (`kl.by_part`), the thought and the
    answer of a group beside each other, in the order the prompts come. A model that does not think has one group, `_groups`."""
    parts = kl.by_part(points, lengths, closes)
    summaries = {part: _groups(found) for part, found in parts.items()}
    return {part_name(group, part): summaries[part][group] for group in _groups(points) for part in ("thought", "answer") if group in summaries[part]}


def _answer_part(points: list, lengths: dict, closes: dict, kl_rules: dict) -> dict | None:
    """The numbers of the answers alone of a model whose reference thinks: `kl.summary` of the points after the closing marker of each thought, with `mean_interval` (the bootstrap
    over prompts, as for the whole run). None when no prompt has an answer position scored (the model ended each of them before it wrote an answer)."""
    answer = [point for point in kl.by_part(points, lengths, closes)["answer"] if not point["first"]]
    if not answer:
        return None
    return {**kl.summary(answer), "mean_interval": list(kl.bootstrap(answer, kl.mean_of, kl_rules["bootstrap"], kl_rules["seed"]))}


def _report(dossier: Duel, doc: dict, rows: list, frozen: dict) -> dict:
    """Make `DUEL.json` and `DUEL.md` from the files of the run: `{"reference": {"path", "size", "parts"}, "reference_from" (the duel whose steps were taken, `take_steps`; None for
    none), "largest_set_bytes", "mem_available_bytes", "mem_total_bytes" (what `_measure_memory` saw in the last run that made a step), "candidates": {label: {"size", "parts", "all", "mean_interval", "groups"}}, "pairs": {"<a> vs <b>": paired}}`.
    `parts` are the plan's records of the file's parts (`path`, `size`, `mtime_ns`, `sha256`). `all` and each group are `kl.summary` of the candidate's points (the continuation; `first` is the first-token points,
    reported and never judged). `thinking` is what the chat template says and what was scored (`numerics.thinking_report`: the mode, the text of the report, the markers, how many
    prompts start with a thought, which of them never closed it, whose `ref_tool` closed, which ended right after the marker, and how many positions are thought and how many answer).
    For a model whose reference thinks (`thinking.closes` names
    prompts), each group of `groups` is two, `<group> (thought)` and `<group> (answer)` (`part_name`), and a candidate has `answer`, the `kl.summary` of its answer positions alone with
    its `mean_interval`; for a model that does not, `groups` are the groups of the prompts and `answer` is None, `mean_interval` the 95 % bootstrap interval of its mean KL20 over prompts and each pair `kl.paired` of the first candidate's
    continuation points against the second's (`mean`, `low`, `high`: the first minus the second; negative is closer to the reference). The bootstrap size and seed
    and the ids KL20 looks at are the rules'."""
    kl_rules = frozen["kl"]
    lengths = {row["name"]: len(row["ids"]) for row in rows}
    record = numerics.read_thinking(dossier.dir)  # NumericsError, naming the files to delete, for a duel whose ids were made before the numerics recorded it
    closes = thinking.closes(rows, record)
    ref = numerics.reference_rows(os.path.join(dossier.dir, numerics.REF_FILE), rows, record)
    points = {entry["label"]: kl.positions(ref, kl.read_rows(os.path.join(dossier.dir, _cand_file(entry["label"]))), lengths, kl_rules["flip_margin_nats"],
                                           kl_rules["topk"])
              for entry in doc["candidates"]}
    continuation = {label: [point for point in found if not point["first"]] for label, found in points.items()}
    first_parts = numerics.parts_summaries(points[doc["candidates"][0]["label"]], lengths, closes)
    found = {"reference": {key: doc["reference"][key] for key in ("path", "size", "parts")}, "reference_from": numerics.taken_from(dossier.dir).get("reference"), **_read_memory(dossier),
             "thinking": numerics.thinking_report(record, rows, closes, kl_rules["continuation_tokens"], first_parts), "candidates": {}, "pairs": {}}
    for entry in doc["candidates"]:
        label = entry["label"]
        interval = kl.bootstrap(continuation[label], kl.mean_of, kl_rules["bootstrap"], kl_rules["seed"])
        found["candidates"][label] = {"size": entry["size"], "parts": entry["parts"], "all": kl.summary(points[label]), "mean_interval": list(interval),
                                      "groups": _split_groups(points[label], lengths, closes) if closes else _groups(points[label]),
                                      "answer": _answer_part(points[label], lengths, closes, kl_rules) if closes else None}
    for first, second in itertools.combinations(points, 2):
        found["pairs"]["%s vs %s" % (first, second)] = kl.paired(continuation[first], continuation[second], kl_rules["bootstrap"], kl_rules["seed"])
    try:
        json.dumps(found, allow_nan=False)  # a file never holds Infinity or NaN
    except ValueError:
        raise DuelError("the numbers of the report are not all finite: a run printed a distribution with no finite logprob") from None
    json_path, markdown_path = report_files(dossier)
    fsio.write_json(json_path, found)
    with open(markdown_path, "w", encoding="utf-8") as stream:
        stream.write(markdown(dossier.state["slug"], found, frozen, len(rows)))
    dossier.journal("report", "\n".join(summary_lines(found) + ["file: %s" % json_path]))
    return found


def _reading(first: str, second: str, found: dict) -> str:
    if found["high"] < 0:
        return "%s is closer to the reference" % first
    if found["low"] > 0:
        return "%s is closer to the reference" % second
    return "not measured"


def summary_lines(found: dict) -> list:
    """The few lines of a report that the journal keeps."""
    lines = [TAKEN_LINE % found["reference_from"]] if found["reference_from"] else []
    for label, entry in found["candidates"].items():
        low, high = entry["mean_interval"]
        lines.append("%s: mean KL20 %s (%s to %s), p95 %s, top-1 %s %%, %d confident flips"
                     % (label, numerics.fixed(entry["all"]["mean"], 5), numerics.fixed(low, 5), numerics.fixed(high, 5), numerics.fixed(entry["all"]["p95"], 5),
                        numerics.fixed(entry["all"]["top1"], 2), entry["all"]["flips"]))
        if entry["answer"]:
            lines.append("%s, the answers alone: mean KL20 %s (%s to %s), top-1 %s %%, %d confident flips"
                         % (label, numerics.fixed(entry["answer"]["mean"], 5), numerics.fixed(entry["answer"]["mean_interval"][0], 5),
                            numerics.fixed(entry["answer"]["mean_interval"][1], 5), numerics.fixed(entry["answer"]["top1"], 2), entry["answer"]["flips"]))
    if closed := numerics.closed_text(found["thinking"]):
        lines.append(closed)
    if found["thinking"]["unfinished"]:
        lines.append("%d prompts never closed their thought, so their answer is not scored: %s" % (len(found["thinking"]["unfinished"]), ", ".join(found["thinking"]["unfinished"])))
    if found["thinking"]["unanswered"]:
        lines.append(thinking.unanswered_text(found["thinking"]["unanswered"]))
    for pair, entry in found["pairs"].items():
        first, _, second = pair.partition(" vs ")
        lines.append("%s: %s" % (pair, _reading(first, second, entry)))
    return lines


def _signed(value: float) -> str:
    return "%+.5f" % value


def markdown(name: str, found: dict, frozen: dict, prompts: int) -> str:
    """DUEL.md: the report in words and tables. `found` is the document of DUEL.json, `prompts` how many prompts were scored."""
    kl_rules = frozen["kl"]
    positions = next(iter(found["candidates"].values()))["all"]["n"]
    differing = rules.differences(frozen)
    lines = ["# Duel %s" % name, "",
             "Reference: `%s` (%.1f GB). Each candidate is scored teacher-forced against it, on the CPU, so that no GPU kernel adds to a number: it is given the "
             "reference's text (%d prompts, %d continuation positions: the prompt and the reference's own greedy continuation of it) and prints the distribution "
             "it gives the next token at each position. KL20 is how far that distribution is from the reference's, over the reference's %d most likely tokens "
             "(natural log; 0 is the same distribution). Top-1 is the share of positions where the candidate's most likely token is the reference's; a confident "
             "flip is a position where it is not and the reference prefers its own by more than %g nat. The intervals are 95 %% bootstrap intervals over prompts "
             "(%d resamples, seed %d)." % (found["reference"]["path"], found["reference"]["size"] / 1e9, prompts, positions, kl_rules["topk"],
                                           kl_rules["flip_margin_nats"], kl_rules["bootstrap"], kl_rules["seed"]), "",
             "Rules that differ from the defaults: %s." % rules.describe(differing) if differing else "Rules: the defaults.", ""]
    if found["reference_from"]:
        lines += ["- %s." % (TAKEN_LINE % found["reference_from"]), ""]
    if found["largest_set_bytes"] is not None:
        lines += ["The largest model the run read was %.1f GiB, with MemAvailable %.1f GiB of MemTotal %.1f GiB inside the hold%s." % (
            found["largest_set_bytes"] / gate.GIB, found["mem_available_bytes"] / gate.GIB, found["mem_total_bytes"] / gate.GIB,
            ": " + MMAP_NOTE if found["largest_set_bytes"] > found["mem_available_bytes"] else ""), ""]
    scored = found["thinking"]
    lines += ["## What was scored", "", scored["text"], "", "The chat template: %s." % scored["source"], ""]
    if scored["thought_prompts"]:
        closed = numerics.closed_text(scored)
        lines += ["%d of the prompts start with `%s`; the positions scored are %d of thought and %d of answer (the first token of a prompt, `%s` for the prompts that think, is never judged)%s. "
                  "The pairs below are over all the positions." % (scored["thought_prompts"], scored["open"], scored["positions"].get("thought", 0), scored["positions"].get("answer", 0), scored["open"],
                                                                   "; " + closed if closed else ""), ""]
        if scored["unfinished"]:
            lines += ["**%d prompts never closed their thought, so their answer is not scored:** %s." % (len(scored["unfinished"]), ", ".join(scored["unfinished"])), ""]
        if scored["unanswered"]:
            lines += ["**%s.**" % thinking.unanswered_text(scored["unanswered"]), ""]
    lines += ["## Candidates", ""]
    candidates = []
    for label, entry in found["candidates"].items():
        low, high = entry["mean_interval"]
        candidates.append((label, "%.1f" % (entry["size"] / 1e9), "%s (%s to %s)" % (numerics.fixed(entry["all"]["mean"], 5), numerics.fixed(low, 5),
                                                                                       numerics.fixed(high, 5)),
                           numerics.fixed(entry["all"]["p95"], 5), numerics.fixed(entry["all"]["top1"], 2), entry["all"]["flips"]))
    lines += markdown_table(["candidate", "size (GB)", "mean KL20 (95 % interval)", "p95", "top-1 %", "confident flips"], candidates)
    if scored["thought_prompts"]:  # the table above is over thought and answer together: what the answers alone are is the number that matters
        answers = [(label, entry["answer"]["n"], "%s (%s to %s)" % (numerics.fixed(entry["answer"]["mean"], 5), numerics.fixed(entry["answer"]["mean_interval"][0], 5),
                                                                   numerics.fixed(entry["answer"]["mean_interval"][1], 5)),
                    numerics.fixed(entry["answer"]["p95"], 5), numerics.fixed(entry["answer"]["top1"], 2), entry["answer"]["flips"])
                   for label, entry in found["candidates"].items() if entry["answer"]]
        lines += ["", "The answers alone, the positions after the closing marker of each thought:", ""]
        lines += markdown_table(["candidate", "positions", "mean KL20 (95 % interval)", "p95", "top-1 %", "confident flips"], answers) if answers else [
            "No answer was scored: in every prompt the model ended before it wrote one."]
    split = bool(scored["thought_prompts"])
    shown = [(label, name, numerics.fixed(entry["groups"][name]["mean"], 5), numerics.fixed(entry["groups"][name]["p95"], 5),
              numerics.fixed(entry["groups"][name]["top1"], 2), entry["groups"][name]["flips"])
             for label, entry in found["candidates"].items() for group in SHOWN_GROUPS
             for name in ([part_name(group, part) for part in ("thought", "answer")] if split else [group]) if name in entry["groups"]]
    lines += ["", "## Italian and code", "",
              "`italiano` is the Italian prose prompt and `code` the code prompt of the frozen set; `quick`, `math`, `u2` and `u5` (ten unseen prompts of prose and ten of "
              "code) are in `DUEL.json`, under `groups`.%s" % (" The reference of this model thinks, so each group is two: `<group> (thought)` and `<group> (answer)`, which are never "
                                                            "mixed under one name." if split else ""), ""]
    lines += markdown_table(["candidate", "group", "mean KL20", "p95", "top-1 %", "confident flips"], shown)
    lines += ["", "## Pairs", ""]
    if found["pairs"]:
        lines += ["Each pair is the mean of the first candidate's KL20 minus the second's over the same positions, with its 95 % interval over prompts: negative "
                  "means the first is closer to the reference. Read it so: a difference whose interval contains 0 is not measured.", ""]
        pairs = []
        for pair, entry in found["pairs"].items():
            first, _, second = pair.partition(" vs ")
            pairs.append((pair, "%s (%s to %s)" % (_signed(entry["mean"]), _signed(entry["low"]), _signed(entry["high"])), _reading(first, second, entry)))
        lines += markdown_table(["pair", "mean difference of KL20 (95 % interval)", "reading"], pairs)
    else:
        lines += ["None: a pair needs two candidates."]
    files = [("reference", part) for part in found["reference"]["parts"]] + [(label, part) for label, entry in found["candidates"].items() for part in entry["parts"]]
    lines += ["", "## Files", "",
              "The sha256 of every part was computed when the duel was planned, and the run checked each part's size and modification time against the plan before it "
              "started: these are the bytes that were scored.", ""]
    lines += markdown_table(["file", "part", "size (bytes)", "sha256"], [(label, "`%s`" % part["path"], part["size"], part["sha256"]) for label, part in files])
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ commands

def _parse_candidates(words: list) -> dict:
    found = {}
    for word in words:
        label, separator, path = word.partition("=")
        if not separator or not label or not path:
            raise DuelError("--candidate takes label=path, got %r" % word)
        if label in found:
            raise DuelError("candidate label %r is given twice" % label)
        found[label] = path
    return found


def _cmd_duel(args) -> int:
    candidates = _parse_candidates(args.candidate)
    result = plan(args.name, args.reference, candidates, firemine_config.load(), args.engine, series.rule_overrides(args), note=_say)  # flushed: the hash takes minutes
    print("planned duel %s: reference %s, candidates %s" % (args.name, os.path.basename(result["reference"]), " ".join(result["candidates"])))
    print("file: %s" % os.path.join(result["directory"], PLAN_FILE))
    jobs.announce(Duel.open(args.name), result["job"], command="duel-wait")
    return 0


def _cmd_run(args) -> int:
    dossier = Duel.open(args.name)
    with jobs.sigterm_unwinds():  # a kill stops the tool and the ids server like Ctrl-C
        run(dossier, firemine_config.load(), root=args.root, note=_say)
    json_path, markdown_path = report_files(dossier)
    with open(markdown_path, encoding="utf-8") as stream:
        print(stream.read())
    for file in (json_path, markdown_path):
        print("file: %s" % file)
    return 0


def _cmd_wait(args) -> int:
    return jobs.wait(Duel.open(args.name), args.job, args.max_minutes, command="duel-wait")


def register(subparsers) -> None:
    duel_ = cli.add_command(subparsers, "duel", "score a published quant against a reference file with the teacher-forced KL20, on the CPU, as a job",
                            cli.guarded(_cmd_duel, ERRORS))
    duel_.add_argument("name", help="the duel's name: its directory under duels/")
    duel_.add_argument("--reference", required=True, metavar="gguf", help="the file the candidates are scored against (a split file: its first part)")
    duel_.add_argument("--candidate", action="append", required=True, metavar="label=gguf", help="a file to score, with the label it has in the report; repeatable")
    duel_.add_argument("--engine", choices=list(trees.LLAMA_ENGINES), default=DEFAULT_ENGINE,
                       help="the llama.cpp engine whose llama-server makes the ids and whose ref_tool scores: a file that the default does not read needs one that does (default %(default)s)")
    series.add_rule_option(duel_)

    run_ = cli.add_command(subparsers, "duel-run", "the job of `duel`: the reference's ids, continuations and distributions, each candidate, then the report",
                           cli.guarded(_cmd_run, ERRORS))
    run_.epilog, run_.formatter_class = EXIT_CODES, argparse.RawDescriptionHelpFormatter
    run_.add_argument("name")
    run_.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake procfs tree, for the tests

    wait_ = cli.add_command(subparsers, "duel-wait", "print the log of a job of a duel as it arrives and return its exit code (124: still running)",
                            cli.guarded(_cmd_wait, ERRORS))
    wait_.add_argument("name")
    wait_.add_argument("job")
    wait_.add_argument("--max-minutes", type=float, default=jobs.DEFAULT_MAX_MINUTES,
                       help="give up after this long and return 124, the job keeps running (default %(default)g)")
