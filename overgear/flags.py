"""`flags`: the switches of an engine that nothing in firemine uses.

What gave Mistral 5 Nano its speed was found by hand: the expert cache of llama.cpp (`--moe-cache-mib`, `-lm`, `--moe-cache-cpu-share`) was in the engine's own `--help` for weeks while the
launcher never passed it. Nothing in overgear read what an engine can be told and compared it with what the launcher tells it. This module does: it runs the engine's `--help` (no model,
every GPU hidden, 20 seconds at most), takes every option it prints, and leaves out the options that something already covers. What is left is listed with the engine's own words, the ones
whose text has a word of `WORDS` (what matters on this machine) first. It judges nothing: turning a switch into a knob needs its exactness class and its numerics sentence, which the
driver writes (`overgear/knobs`).

An option is in the first of these four sets that holds a flag of it, and in no other:

- `used`: a flag the adapter writes, for a start with every option of the adapter set (`written_flags`: the argument vector of each start that the adapter can make, over the options its
  own `check_options` accepts, with the configuration's `extra_args` as the launcher passes them), and, for llama.cpp, the flags of `arms.OPTION_FLAGS` whose start option the adapter
  accepts (`-tb` follows `-t`);
- `refused`: a flag that an arm may not add (`arms.REFUSED_LLAMA_FLAGS`, `arms.REFUSED_STRATA_FLAGS`, and for strata-nemochonk the adapter's own `REFUSED_FLAGS`), with the table's reason;
- `by_knob`: a flag that a value of a knob of the catalog writes in its `extra_argv` or in the `extra_args` of its `config_patch`, with the knob's id;
- `unused`: every other option, with `words`, the words of `WORDS` that its flags or its help text have.

`help_text` is the only place a program is started, and `parse_help` reads the two layouts of the engines that firemine runs: llama.cpp's (an option at the first column, its help at the
fortieth, the rest of a long option on the next lines) and Strata's (an option two columns in, its help at the twenty-sixth). `write` makes `FLAGS.json` and `FLAGS.md` of one engine in a
directory of the lab or of a campaign; `scripts/overgear flags <engine>` is the command, the `engines` phase makes the campaign's files for each engine that can run the model, and
`screen-report` names the count and the file.
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import tempfile

from firemine import config as firemine_config, engines as firemine_engines
from firemine.engines import base, inkling, llama, strata_q4
from overgear import arms, cli, enginetable, fsio, knobs, logs, paths
from overgear.campaign import Campaign, CampaignError

FLAGS_FILE, FLAGS_MD_FILE = "FLAGS.json", "FLAGS.md"
# The words of what matters on this machine: an option whose flags or help text have one comes first in the list. A word matches as a whole word of the text, with the endings
# that the word takes in the engines' help texts (`expert`: `experts`; `load`: `loading`, `loaded`; `spec`: `speculative`; `batch`: `ubatch`).
_PATTERNS = {"cache": r"cach(?:e|es|ed|ing)", "expert": r"experts?", "moe": r"moe", "thread": r"threads?", "batch": r"u?batch(?:es)?", "chunk": r"chunk(?:s|ed|ing)?",
             "pin": r"pin(?:s|ned|ning)?", "mmap": r"mmap(?:s|ped|ping)?", "load": r"load(?:s|ed|ing)?", "kv": r"kv", "spec": r"spec|specs|speculative|speculation",
             "draft": r"drafts?|drafting|drafted"}
WORDS = tuple(_PATTERNS)
_WORD_RES = {word: re.compile(r"(?<![a-z0-9])(?:%s)(?![a-z0-9])" % pattern) for word, pattern in _PATTERNS.items()}
HELP_TIMEOUT_S = 20
# What hides every GPU from the program that reads the help: HIP, the ROCm runtime and the Vulkan build of ggml (an empty list shows no device).
HIDDEN_GPUS = {"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1", "GGML_VK_VISIBLE_DEVICES": ""}
# The classes of an option, in the order that decides which one holds it.
USED, REFUSED, BY_KNOB, UNUSED = "used", "refused", "by_knob", "unused"
_FLAG = r"-{1,2}[A-Za-z][^\s,]*"  # `-fa`, `--cpu-mask`; not `-----` of a section header and not a number
_OPTION = re.compile(r"[ ]{0,4}(%s(?:,[ ]+%s)*)(.*)$" % (_FLAG, _FLAG))
_CONTINUATION_INDENT = 8  # a line indented this far or more continues the help of the option above it; an option begins at the margin or two columns in


class FlagsError(ValueError):
    """The switches of an engine cannot be listed: the configuration has no such engine, its program does not run, or it prints no option."""


ERRORS = (FlagsError, firemine_config.ConfigError, CampaignError, OSError)


# ------------------------------------------------------------------ the help text

def parse_help(text: str) -> list[dict]:
    """The options of a help text, in its order: `{"flags": ["-lm", "--load-mode"], "argument": "MODE" or None, "help": the text, the lines that continue it joined by one space}`.

    An option is a line that begins (at the margin, or up to four spaces in) with a flag, then its aliases after a comma, then, after one space, its argument, then, after two spaces or
    more, its help. The argument is the text up to the first run of two spaces (`<0|1>`, `[on|off|auto]`, `FNAME SCALE`, `<tensor name pattern>=<buffer type>,...`); a line
    whose flags are followed by two spaces or more has no argument, and one whose argument runs to the end of the line has its help on the lines below. A line indented eight columns or more
    continues the option above it, and a blank line, a header (`----- common params -----`) or a usage line ends it."""
    found: list[dict] = []
    current = None
    for line in text.splitlines():
        line = line.rstrip()
        match = _OPTION.match(line)
        if match:
            rest = match.group(2)
            argument, help_ = None, rest.strip()
            if rest.startswith(" ") and not rest.startswith("  "):  # one space: the argument follows
                argument, _, help_ = rest[1:].partition("  ")
                argument, help_ = argument.strip() or None, help_.strip()
            current = {"flags": [word.strip() for word in match.group(1).split(",")], "argument": argument, "help": help_}
            found.append(current)
        elif current is not None and line.strip() and len(line) - len(line.lstrip()) >= _CONTINUATION_INDENT:
            current["help"] = (current["help"] + " " + line.strip()).strip()
        else:
            current = None
    return found


def help_text(binary: str) -> str:
    """What `<binary> --help` prints, its standard output and then its standard error (llama-server writes the text to the first, strata-nemochonk to the second): the program is started
    with every GPU hidden (`HIDDEN_GPUS`), no input and `HELP_TIMEOUT_S` seconds. FlagsError for a program that does not start (also for a library that the loader does not find), that does not end, or that
    prints nothing."""
    try:
        done = subprocess.run([binary, "--help"], capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=HELP_TIMEOUT_S, env={**os.environ, **HIDDEN_GPUS})
    except subprocess.TimeoutExpired:
        raise FlagsError("%s --help did not end within %d seconds" % (binary, HELP_TIMEOUT_S)) from None
    except OSError as error:
        raise FlagsError("cannot run %s --help: %s" % (binary, error.strerror or error)) from None
    text = done.stdout + done.stderr
    if not text.strip():
        raise FlagsError("%s --help printed nothing (exit code %d)" % (binary, done.returncode))
    if done.returncode == 127:  # the loader's, whose sentence this is
        raise FlagsError("cannot run %s --help: %s" % (binary, text.strip()))
    return text


# ------------------------------------------------------------------ what covers an option

# The value that a start option is given to find the flag the adapter writes for it, whatever its type (`_samples`); an option that is not here gets 1, or true.
_SAMPLES = {"max_context": 4096, "ubatch": 256, "gpu_layers": 20, "cpu_moe_layers": 4, "spec": 3, "draft_vocab": "/stand-in/vocabulary.txt", "moe_cache_mib": 1024,
            "moe_cache_cpu_share": 0.5, "load_mode": "none", "threads": 4, "draft_ubatch": 128, "prompt_cache_mib": 0, "cpu_threads": 4, "chunk": 512, "expert_profile": "off",
            "kv": "q4_0", "kv_resident": 1024, "vram_reserve_mib": 512, "expert_cache": "auto", "prefill": "auto", "gpu": 0}


def _samples(adapter) -> tuple:
    """(the options, the notes): a start option for each key of the adapter's `OPTIONS` that its `check_options` accepts alone (a start the adapter refuses writes no flag: the pinned
    llama.cpp has the expert cache's flags and no `moe_cache`, so the launcher never passes them), and a sentence for each refused one that has flags of its own."""
    accepted, notes = {}, []
    for key, kind in adapter.OPTIONS.items():
        if key == "drafter":  # each kind of start gives it, below
            continue
        value = _SAMPLES.get(key, True if kind is bool else 1)
        try:
            adapter.check_options({key: value})
        except ValueError as error:
            flags = sorted(flag for flag, option in arms.OPTION_FLAGS.items() if option == key) if logs.family(adapter.name) == "llama" else []
            if flags:
                notes.append("the adapter of %s refuses the start option %s (%s), so the launcher never writes %s: they are listed as they are" % (adapter.name, key, error, ", ".join(flags)))
            continue
        accepted[key] = value
    return accepted, notes


def _llama_argv(adapter, options: dict) -> list:
    """The command lines of a llama.cpp adapter for the starts that it can make, without the program: the target at the K/V type f16 and at the configured one (a quantized cache
    adds `-fa`, `-ctk`, `-ctv` and, with drafts, `-ctkd`, `-ctvd`), and each drafter (the MTP head's start and those of the two kinds of drafter file, which add `-md`, `-ngld`)."""
    found = []
    model = {"id": "model", "path": "/stand-in/model.gguf", "descriptor": {}}
    for kv_type in dict.fromkeys(("f16", adapter.kv_type)):
        stand_in = copy.copy(adapter)
        stand_in.kv_type = kv_type
        stand_in.draft_model = lambda descriptor, kind: ({"path": "/stand-in/drafter.gguf"}, None)  # the flags do not depend on the file
        for drafter in base.DRAFTERS:
            choice = {key: value for key, value in options.items() if not (key == "draft_vocab" and drafter != "mtp")}
            choice["drafter"] = drafter
            found.append(stand_in.build_launch(model, choice, stand_in.port_base).argv[1:])
    return found


def _nemochonk_argv(adapter, options: dict) -> list:
    """The engine arguments of strata-nemochonk's adapter for a start with every option set, and with no drafts (`--mtp 0`)."""
    model = {"id": "model", "descriptor": {"path": "/stand-in/model.gguf"}}
    row = {**options, **enginetable.ENGINES["strata-nemochonk"].row_options}
    return [adapter.engine_args(model, row), adapter.engine_args(model, {**row, "spec": 0})]


def _q4_argv(adapter, options: dict) -> list:
    """The engine arguments of strata-q4's adapter for a start with every option set, in the mode that keeps the experts in the VRAM cache and in the resident one, with a model that
    is not the engine's own (the adapter then looks for no prepared file) and, for the DFlash2 drafter, a directory that holds the pack the adapter looks for."""
    found = []
    with tempfile.TemporaryDirectory() as directory:
        descriptor = {"path": os.path.join(directory, "model.gguf"), "ple_file": os.path.join(directory, "ple.gguf"), "arch": "stand-in"}
        pack = strata_q4.prepared_paths(descriptor)["dflash2"]
        os.makedirs(os.path.dirname(pack), exist_ok=True)
        with open(pack, "wb") as handle:
            handle.write(b"pack")
        for resident in (False, True):
            for drafter in strata_q4.DRAFTERS:
                row = {**options, **enginetable.ENGINES["strata-q4"].row_options, "drafter": drafter}
                if not resident:
                    row.pop("resident_experts"), row.pop("conversation_cache_mib")
                found.append(adapter.engine_args(descriptor, row))
    return found


def _inkling_argv(adapter, options: dict) -> list:
    """The engine arguments of strata-inkling's adapter for a start with the DFlash 2 drafter and for one with none, over a directory that holds the drafter's file."""
    found = []
    with tempfile.TemporaryDirectory() as directory:
        descriptor = {"path": os.path.join(directory, "model.gguf"), "arch": inkling.ARCHES[0]}
        with open(os.path.join(directory, inkling.DRAFTER_FILE), "wb") as handle:
            handle.write(b"weights")
        for drafter in inkling.DRAFTERS:
            found.append(adapter.engine_args(descriptor, {**options, "drafter": drafter}))
    return found


_ARGV = {"strata-nemochonk": _nemochonk_argv, "strata-q4": _q4_argv, "strata-inkling": _inkling_argv}


def written_flags(engine: str, adapter) -> tuple:
    """(the flags the adapter writes, the notes): every word that begins with a dash in the command line of each start the adapter can make (`_samples`, then the argument vector of its
    kind: the configuration's `extra_args` are part of it), and, for llama.cpp, the flags of `arms.OPTION_FLAGS` whose start option the adapter accepts. A `--flag=value` is the flag."""
    options, notes = _samples(adapter)
    argvs = _llama_argv(adapter, options) if logs.family(engine) == "llama" else _ARGV[engine](adapter, options)
    found = {word.partition("=")[0] for argv in argvs for word in argv if re.fullmatch(_FLAG, word.partition("=")[0])}
    if logs.family(engine) == "llama":
        found |= {flag for flag, option in arms.OPTION_FLAGS.items() if option in options}
    return found, notes


def refusals(engine: str, flag: str) -> str | None:
    """Why an arm may not add `flag` to the engine's command line (the tables of `overgear.arms`, and for strata-nemochonk the adapter's own), None when it may. The flags that a
    start option of the adapter sets (`arms.OPTION_FLAGS`) are refused in the table because the option says it, and are not refusals here: an adapter without the option has no way to write
    them, and that is what this module is there to say."""
    if logs.family(engine) == "llama":
        if arms._spelling(flag) in arms.OPTION_FLAGS:  # the table sends it to a start option: the flag is used when the adapter has the option, and unused when it has not
            return None
        return arms._refusal(flag, arms.REFUSED_LLAMA_FLAGS, llama_spelling=True)
    return arms.refused_strata_flag(engine, flag)


def _patch_words(node, found: list) -> None:
    """The words of every `extra_args` list under `node` of a `config_patch`."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "extra_args" and isinstance(value, list):
                found.extend(word for word in value if isinstance(word, str))
            else:
                _patch_words(value, found)


def knob_flags(engine: str) -> dict:
    """The flags that the values of the catalog's knobs of `engine` write, `{flag: [the ids of the knobs]}`: the words of a value's `extra_argv` and of the `extra_args` of its
    `config_patch` that begin with a dash (a `--flag=value` is the flag; a value after a flag does not)."""
    found: dict[str, list] = {}
    for knob in knobs.load(engine):
        for value in knob["values"]:
            words = list(value["change"].get("extra_argv") or [])
            _patch_words(value["change"].get("config_patch"), words)
            for word in words:
                flag = word.partition("=")[0]
                if re.fullmatch(_FLAG, flag) and knob["id"] not in found.setdefault(flag, []):
                    found[flag].append(knob["id"])
    return found


# ------------------------------------------------------------------ the engine

def adapter_of(engine: str, config: dict):
    """The adapter that the launcher's configuration `config` gives `engine`. FlagsError for an engine whose switches this module does not list (it needs a catalog of knobs and an
    adapter that overgear can ask for a command line) and for a configuration that has no section for it or cannot make the adapters."""
    if engine not in knobs.ENGINES:
        raise FlagsError("overgear lists the switches of %s only (the engines of the knob catalog), not of %r" % (", ".join(knobs.ENGINES), engine))
    try:
        adapters = firemine_engines.from_config(config)
    except (KeyError, TypeError, ValueError) as error:
        raise FlagsError("the launcher's configuration cannot make the engines' adapters: %s" % repr(error)) from None
    if engine not in adapters:
        raise FlagsError("the launcher's configuration has no section for %s (%s)" % (engine, ".".join(arms.config_path(engine))))
    return adapters[engine]


def binary_of(adapter) -> str:
    """The program whose `--help` lists the engine's options: llama-server of a llama.cpp build, else the engine's own program."""
    return adapter.server_bin if isinstance(adapter, llama.LlamaAdapter) else adapter.exe


def words_of(flags: list, text: str) -> list:
    """The words of `WORDS` that the flags (their dashes read as spaces) or the help text of an option have, in the order of `WORDS`."""
    haystack = (" ".join(flags).replace("-", " ").replace("_", " ") + " " + text).lower()
    return [word for word in WORDS if _WORD_RES[word].search(haystack)]


def unused(engine: str, config: dict, text: str | None = None) -> dict:
    """What the engine can be told that nothing uses: `{"engine", "binary", "options": the number of options of the help text, "used", "refused", "by_knob", "unused", "notes"}`. Each
    of the first three is a list of `{"flags", "argument", "why"}` (the flags of the option, its argument, who covers it: the start that writes it, the table's reason, the knob ids), and
    `unused` of `{"flags", "argument", "help", "words"}`, every one in the order of the help text. `text` is the help text, which this function reads from the engine's program
    (`help_text`, with every GPU hidden) when it is not given. `notes` says what could not be known: an option the adapter refuses, which is therefore not counted as written.
    FlagsError for an engine that is not configured, a program that does not run and a help text with no option."""
    adapter = adapter_of(engine, config)
    binary = binary_of(adapter)
    options = parse_help(help_text(binary) if text is None else text)
    if not options:
        raise FlagsError("%s --help lists no option that this module reads" % binary)
    try:
        written, notes = written_flags(engine, adapter)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise FlagsError("the adapter of %s cannot give the command line of a start: %s" % (engine, error)) from None
    by_knob = knob_flags(engine)
    found = {USED: [], REFUSED: [], BY_KNOB: [], UNUSED: []}
    for option in options:
        flags = option["flags"]
        covering = [flag for flag in flags if flag in written]
        refused = [(flag, refusals(engine, flag)) for flag in flags]
        refused = [(flag, why) for flag, why in refused if why]
        knobbed = [flag for flag in flags if flag in by_knob]
        base = {"flags": flags, "argument": option["argument"]}
        if covering:
            found[USED].append({**base, "why": "the adapter writes %s" % ", ".join(covering)})
        elif refused:
            found[REFUSED].append({**base, "why": refused[0][1]})
        elif knobbed:
            found[BY_KNOB].append({**base, "why": "knob %s" % ", ".join(dict.fromkeys(knob for flag in knobbed for knob in by_knob[flag]))})
        else:
            found[UNUSED].append({**base, "help": option["help"], "words": words_of(flags, option["help"])})
    return {"engine": engine, "binary": binary, "options": len(options), **found, "notes": notes}


# ------------------------------------------------------------------ the files

def directory_of(engine: str, campaign: Campaign | None = None) -> str:
    """Where the files of `engine` are: `flags/<engine>/` of the lab, or `engines/flags/<engine>/` of the campaign's dossier."""
    return os.path.join(campaign.dir, "engines", "flags", engine) if campaign else os.path.join(paths.lab_root(), "flags", engine)


def files_of(engine: str, campaign: Campaign | None = None) -> tuple:
    """(FLAGS.json, FLAGS.md) of `engine`."""
    directory = directory_of(engine, campaign)
    return os.path.join(directory, FLAGS_FILE), os.path.join(directory, FLAGS_MD_FILE)


def ranked(found: dict) -> list:
    """The unused options with a word of `WORDS` first, the ones with most words before the ones with fewer, each group in the help text's order."""
    return sorted(found[UNUSED], key=lambda option: -len(option["words"]))


def _cell(text) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ")


def _table(header: list, rows: list) -> list:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows]


def markdown(found: dict) -> str:
    """FLAGS.md: the options that no start option, no knob and no table of refused flags covers, with a word of `WORDS` first, then what covers the others."""
    ranked_ = ranked(found)
    with_words = [option for option in ranked_ if option["words"]]
    lines = ["# Switches of %s that nothing uses" % found["engine"], "",
             "`%s --help` lists %d options, and each is in the first of these sets that holds one of its flags:" % (found["binary"], found["options"]), "",
             "- `used`, %d: the adapter writes a flag of it in the start of an engine (or the configuration's `extra_args` do);" % len(found[USED]),
             "- `refused`, %d: an arm may not add it (the tables of refused flags);" % len(found[REFUSED]),
             "- `by_knob`, %d: a value of a knob of the catalog writes it;" % len(found[BY_KNOB]),
             "- `unused`, %d: none of these, and %d of them have a word of what matters on this machine (%s) in their flags or their help; those come first." % (
                 len(found[UNUSED]), len(with_words), ", ".join(WORDS)), "",
             "An unused switch is no verdict: turning one into a knob needs its exactness class and its numerics sentence (`overgear/knobs`), which the driver writes.", ""]
    lines += ["## Unused", ""]
    lines += _table(["flags", "argument", "words", "help"], [(", ".join("`%s`" % flag for flag in option["flags"]), option["argument"], ", ".join(option["words"]), option["help"])
                                                           for option in ranked_]) if ranked_ else ["None."]
    for title, key, header in (("Refused to an arm", REFUSED, "why"), ("Written by a knob", BY_KNOB, "knob"), ("Used", USED, "who writes it")):
        lines += ["", "## %s" % title, ""]
        lines += _table(["flags", "argument", header], [(", ".join("`%s`" % flag for flag in option["flags"]), option["argument"], option["why"]) for option in found[key]]) if found[key] else ["None."]
    if found["notes"]:
        lines += ["", "## Notes", ""] + ["- " + note for note in found["notes"]]
    return "\n".join(lines) + "\n"


def write(engine: str, config: dict, campaign: Campaign | None = None, text: str | None = None) -> dict:
    """List the switches of `engine` (`unused`) and write `FLAGS.json` and `FLAGS.md` of it (`files_of`): the lab's, or the campaign's. Return the document of `FLAGS.json`."""
    found = unused(engine, config, text)
    json_path, markdown_path = files_of(engine, campaign)
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    fsio.write_json(json_path, found)
    fsio.write_text(markdown_path, markdown(found))
    return found


def for_campaign(campaign: Campaign, engine: str, config: dict) -> dict:
    """What the `engines` phase keeps of an engine's list, `{"file", "options", "unused", "words", "error"}`: the path of `FLAGS.md`, the number of options, of unused ones and of those
    with a word of `WORDS`, and `error` null; or, for an engine whose list could not be made (its program is not built, the configuration has no such engine), the file and the numbers
    null and the sentence in `error`. The phase goes on either way."""
    try:
        found = write(engine, config, campaign)
    except FlagsError as error:
        return {"file": None, "options": None, "unused": None, "words": None, "error": str(error)}
    return {"file": files_of(engine, campaign)[1], "options": found["options"], "unused": len(found[UNUSED]), "words": sum(1 for option in found[UNUSED] if option["words"]), "error": None}


def of_campaign(campaign: Campaign, engine: str) -> dict:
    """The same record, `{"file", "options", "unused", "words", "error"}`, for the list that the campaign's dossier already holds for `engine` (`for_campaign` wrote it): the numbers of
    its `FLAGS.json`; `error` says that there is none (the command that makes it) or that the file cannot be read."""
    json_path, markdown_path = files_of(engine, campaign)
    command = "scripts/overgear flags %s --campaign %s" % (engine, campaign.state["slug"])
    try:
        with open(json_path, encoding="utf-8") as stream:
            found = json.load(stream)
        return {"file": markdown_path, "options": found["options"], "unused": len(found[UNUSED]), "words": sum(1 for option in found[UNUSED] if option["words"]), "error": None}
    except FileNotFoundError:
        return {"file": None, "options": None, "unused": None, "words": None, "error": "no list was made (`%s` makes it)" % command}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"file": None, "options": None, "unused": None, "words": None, "error": "%s cannot be read (%s): `%s` makes it again" % (json_path, error, command)}


def sentence(engine: str, record: dict) -> str:
    """The sentence of a report for the record of `engine` that `for_campaign` or `of_campaign` made: the count and the file, or why there is none."""
    if record["error"]:
        return "%s: the options of its --help that nothing uses were not listed: %s" % (engine, record["error"])
    return ("%s: %d of the %d options of its --help are written by no start option, no knob and no table of refused flags, %d of them with a word of what matters on this machine: see %s"
            % (engine, record["unused"], record["options"], record["words"], record["file"]))


# ------------------------------------------------------------------ the command

def _cmd_flags(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.campaign) if args.campaign else None
    found = write(args.engine, firemine_config.load(), campaign)
    print("engine %s: %d options in `%s --help`; %d written by the adapter, %d refused to an arm, %d written by a knob, %d unused (%d with a word of %s)"
          % (found["engine"], found["options"], found["binary"], len(found[USED]), len(found[REFUSED]), len(found[BY_KNOB]), len(found[UNUSED]),
             sum(1 for option in found[UNUSED] if option["words"]), ", ".join(WORDS)))
    for option in ranked(found)[:10]:
        if option["words"]:
            print("  %s %s: %s (%s)" % (", ".join(option["flags"]), option["argument"] or "", option["help"][:100], ", ".join(option["words"])))
    for note in found["notes"]:
        print("note: " + note)
    for path in files_of(args.engine, campaign):
        print("file: %s" % path)
    return 0


def register(subparsers) -> None:
    flags_ = cli.add_command(subparsers, "flags", "list the switches of an engine that no start option, no knob and no table of refused flags covers, from the engine's own --help "
                                                  "(no model, no GPU)", cli.guarded(_cmd_flags, ERRORS))
    flags_.add_argument("engine", help="an engine of the knob catalog: %s" % ", ".join(knobs.ENGINES))
    flags_.add_argument("--campaign", metavar="SLUG", help="write the files in this campaign's dossier (engines/flags/<engine>/) and not in the lab's (flags/<engine>/)")
