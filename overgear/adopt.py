"""The `adopt` phase (phase 10 of a campaign): the chosen arm becomes the model's start in the launcher, with its record and one local commit.

`adopt <slug> --arm <arm.json>` takes the arm that the campaign chose, in the file the driver gives: the new arm that `confirm` judged, or, when nothing was confirmed (the screen left
no survivor, or a small model went from the baseline to the adoption), the baseline's own arm of an engine; and, in this order:

1. checks every phase before it is done or skipped, and the arm: it must be an arm that the registry alone can hold, `{"engine", "options", "config_patch"}` of one model, so it is refused
   when it has a `variant`, an `env`, `extra_argv` or a `draft_route` (`REFUSED_ARM` says where each goes), and when it is of another model than the campaign's. **A `config_patch` is the start's
   of this model and not the engine's**: written in `~/.config/firemine/config.json` it would change every model that the engine runs, which nobody measured, and in the
   registry the launcher lays it over its configuration for the starts of this model alone (`httpd.App.start_plan`), with no hand edit and no restart. The start has the part of the arm's
   that the launcher's configuration does not hold (`ncnumerics.start_arm`; None when it holds all of it): a patch is laid by `arms.patch_config`, in which a list extends the configured one, so
   of a list that is held already the engine would be told the words twice. The start and the engine's numerics record are planned with that part, the series are matched with the arm file
   whole, and the record's Launch line and `ADOPT.json` (`arm.config_patch`, `start.config_patch`) say what the arm carried and what of it the start has. And it checks the record file `docs/amd-rdna3.md` has no uncommitted
   change (the commit takes the whole file, so work of the user's in it would go in), holds the anchor line `templates/adopt-record.md` names exactly once and has not the record's heading yet;
2. plans the start that the adoption makes as the launcher would build it now (`arms._plan_launch`, nothing started; once the launcher is at no calibration and its engine has stopped, because the matrix
   reads the memory that is free) and reads what the record is made from: the intake, the quality report, the speed, the numerics report, and the repository files that the campaign made (`stato.json`
   `repo_files`: the draft vocabulary); and asks the cookbook what the campaign learned (`cookbook.entry_of`, for the adopted engine and start), which says where the recipe file is: it
   must have no uncommitted change either, for the reason of the record file's, and the recipe that is there is read (`cookbook.read`), so that one that cannot be (not UTF-8 text, not
   JSON, not a recipe) refuses the command before the launcher calibrates anything - all of it before anything is written, so that an input that is missing refuses the command and leaves
   nothing behind. A campaign that has nothing to learn (a `CookbookError`) is adopted as before, and the journal and the progress say so in one line; any other error of the cookbook
   refuses the command.
   **The speed is the speed of the start that is adopted.** An arm is a source of it only when the launch it ran is the launch of the planned start: the options the engine was started
   with, its command line (the port and the arm's directory left out), the variables the launch set, the identity of its binary and of its server's files, and the run configuration
   that a Strata engine reads (`_differences`). The arm is not matched by the fields it was asked for alone: a rebuilt engine, a patch adopted by hand, a new row of the matrix or a
   new variable of an adapter change the start and leave the request as it was, and the record would print the figures of the old start for the new one. The sources are, in this
   order: the newest finished A-B-B-A series that judged this arm as its new side (`<name>1` and `<name>2`); the campaign's `baseline` sweep, which measured the arm alone and
   compared nothing, so the record has the arm's own figures and no old side and no change; an old side of a series, whose arms were asked for the same fields (a series that compared
   something else against the start as it is now). When none ran the planned start, the adoption is refused and says which field differs. The numerics report is held to the same:
   the command line and the variables that its plan holds for the arm are the planned start's (llama.cpp; a run of strata-q4 is made in the reproducible mode, whose flags and variables are
   not the start's, so the arm that its plan holds is the one that is held to the arm file, on `ARM_FIELDS` and without what phase 9 adds to it and to its base: `_gated_arm`);
3. starts the phase and has the launcher calibrate the model with the start that is adopted (`launcher.calibrate`), under the launcher's reservation, which is held until everything is written and the model is started, or until
   everything is taken back (`_held`: a request that names the model meanwhile waits, and finds the start that was adopted), and the GPU lock. The start is an argument of the calibration, and the registry keeps the one that the
   model had: a calibration takes an idle machine to full load, where this PC has gone off, and what the launcher starts the model with after that has to be a start that was measured. The launcher's job is kept in
   `adopt/CALIBRATION.json`, a job that the launcher ended `failed` too. An adopted engine that the job does not show as `measured` (no step for it, or a step that failed or did not end) is
   an error. The `quick` record that the launcher wrote (`bench.json`) must name the start that it was given and say the launch of the planned one, and so must the run configuration that the launcher wrote for that start, which
   a Strata engine's every flag is in and the record has no copy of (`_calibrated_launch`, from the launcher's state directory: a launcher that was not restarted after its configuration or its
   code changed is refused, whatever its speed), and its median is compared with the series' figure for the
   same start (`w1`, which asks the same prompt, else the best of the user's workloads): a calibration asks one prompt again and again, so the prompt cache, and for a model whose
   experts live on disk the page cache, flatter it; outside 0.9 to 1.1 times the series' figure the record says so, and below 0.9 the adoption is refused (the start is not the one
   that was measured);
4. adopts the start in the registry, once (`Registry.set_start`: from then on a start of the model that names no options uses the engine, the options and the `config_patch`), writes the record from the template, before the
   anchor of `docs/amd-rdna3.md`, and the recipe file (what the campaign learned, in the place of its earlier entry: the text is what `cookbook.put` makes of a copy of the recipe, asked for before anything is written,
   `_recipe_text`), and makes the commit: `git add` and `git commit -- <paths>` of the record file, the recipe file and the campaign's `repo_files` and of nothing else, author and
   committer `overgear <overgear@localhost>` (the identity of `trees.py`), the date of now, no push; whatever else is changed or staged in the repository stays as it was. The record names the workloads that the
   user's requests are like (`OWNER_WORKLOADS`: unseen prose and code, the coding workload) before any other, and its headline (the commit's subject, the user's line) is the best of
   them; it says the quantization by the name of the file and by its header, and the machine the speed was measured on;
5. writes `adopt/ADOPT.json`, journals, moves the campaign's loop to the arm (`improve.stand_at`: what it finds from then on is beside this start), decides the phase with the commit's hash, has the launcher start the model with the start that it has now and ends the reservation when the launcher has begun it (`_serve`: a request that waited
   finds the model loading), and says one line to the user, in Italian.

The registry never has a start that was not measured. Whatever fails after the phase is started leaves the repository and the registry as they were (`_take_back`: the record file and the recipe file have the text of the
last commit again, or the recipe is removed when the commit has none, nothing is staged, the start that the model had is back) and the phase `running`: the command can be run again. A start that fails its calibration leaves nothing
at the launcher either (`firemine.calibrate`). **A kill and a power-off run none of that**, so `adopt/PREVIOUS.json` is there from before the calibration, synced (`_mark`): first it says only which process adopts, and from
just before the registry is changed it also has what a cut needs from there on: the start that the model had, the files of the commit, and what is written after the commit. The next `adopt` of the campaign that finds it
brings that adoption to its end before it does anything else (`_after_a_cut`), also when it is refused itself, as it is after a power-off. When the commit was not made, what was written is taken back and the adoption is made
again; when it was, the model is adopted, and the report, the journal and the decision are written from the file, with nothing calibrated or recorded a second time, on a later day too. So a cut at any point leaves the launcher with
the start that the model had or with the new one, measured. The step of the calibration is asked of the record of the power-offs (`powerlog.guard`) among the checks, and `--after-power-off` lets one start go.
`adopt` decides nothing about whether the arm is good: the numerics verdict is in the
record, a failing one included; that is the driver's decision, written before this command.

**`adopt <slug> --again --arm <arm.json>` adopts a faster start in the place of one**, for a campaign that has adopted: what its loop kept (`improve/ARM.json`), or an arm that an A-B-B-A judged. The steps, the ways back and
what a cut leaves are those above; the phase stays closed and nothing is decided. What is different: the start that gives its place is the one that the launcher has (`_taken`), which this campaign must have adopted or judged beside the arm,
and when somebody wrote the arm's own start there by hand, the one that the loop began with; the evidence is the chain of the series that led from the one to the other, whose last one is of the engine as it is now (`judged_from`); the numbers
are what the loop proved of the whole change (`improve.standing`), and a missing proof is refused with its command; the quality is of the file, which is the same, so its report is not read. The record is `## <name> made faster by overgear
(<date>)`, a second one of that day with ` (2)`; `ADOPT.json` says `again` and `was`, and the report that it takes the place of stays as `ADOPT-<n>.json`. No adoption is made while the loop runs.

An arm of strata-nemochonk is the one exception: that engine has no `NUMERICS.json`, and `ncnumerics.require` refuses the arm unless the campaign's record of the engine against the CPU
reference passed (and is of this model, engine, limits, options, command line and reference). A record that did not pass by its figures alone, whose limits were fixed before the run and are
not changed after it, is adopted only on the user's own words, `--engine-numerics-ok "<the user's words>" --engine-numerics-of <made>`, the `made` time of the record he read, which is the one
the words are accepted for: the record line says NOT PASSED, which check failed, the words verbatim and the record they were given for, and `ADOPT.json` keeps them under `engine_numerics_ok`
and `engine_numerics_of` (None when none were given). Any other refusal of the record stays whatever the words, and they are refused for an arm of another engine and for a record that passed.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import hashlib
import itertools
import json
import os
import re
import shutil
import statistics
import tempfile
import time
import urllib.request
from datetime import datetime

from firemine import benchdb, config as firemine_config, registry as firemine_registry
from overgear import arms, cli, cookbook, drafters, fsio, gate, jobs, launcher, logs, ncnumerics, numerics, paths, phases, powerlog, quality, quantword, series, seriesresult, stats, trees, workloads
from overgear.campaign import Campaign, refuse_under_executor
from overgear.common import markdown_table, say as _say

ADOPT_DIR = "adopt"
REPORT_FILE, CALIBRATION_FILE = "ADOPT.json", "CALIBRATION.json"
# The adoption that is being made (`_mark`): there from before the calibration until the report is written or everything is as it was, so a file that is found there and that no process answers for is of
# an adoption that was cut, by a kill or by the machine going off (`_after_a_cut`).
PREVIOUS_FILE = "PREVIOUS.json"
# The record file of the repository, relative to its root (always with `/`: it is a git pathspec), and the template of the section that is appended to it.
RECORD_FILE = "docs/amd-rdna3.md"
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "adopt-record.md")
# The fields the template fills (`{{name}}`), and the line that names where the record goes: `<!-- anchor: <the heading of the section it goes before> -->`.
RECORD_FIELDS = ("heading", "deed", "date", "slug", "dossier", "name", "model_id", "file", "quant", "context", "engine", "options", "patch", "quality", "speed", "speed_table", "machine", "launch",
                 "numerics", "calibration")
# How a record names its campaign and its model: two campaigns of one model that are adopted on one day write the same heading.
OF_CAMPAIGN, OF_MODEL = "campaign `%s`, dossier `", "registered as `%s`"
# What a first adoption did, and one that takes the place of another (`adopt --again`): in the heading, in the record's first line and in the commit's subject, and as the user's line begins.
INSTALLED, FASTER = ("installed", "installed this model", "Installato"), ("made faster", "made this model faster", "Più veloce")
_ANCHOR = re.compile(r"<!-- anchor: (## .+) -->")
_FIELD = re.compile(r"\{\{(\w+)\}\}")
# The fields of an arm that a series copies into each of its arms and that the arm file must still say (the name and the workloads are the series' own).
ARM_FIELDS = ("model_id", "engine", "options", "extra_argv", "env", "sampled", "draft_route", "config_patch", "variant")
# The workloads whose requests are like the user's: unseen prose (u2), unseen code (u5) and the coding sessions (cc, and ccn for Mistral 5 Nano's template). Every other workload asks one
# prompt again and flatters the engine (the prompt cache, and for a model whose experts live on disk the page cache): the record lists these first and takes its headline from them.
OWNER_WORKLOADS = ("u2", "u5", "cc", "ccn")
# The launcher's `quick` suite asks the prompt of the series' workload w1 (`firemine.bench.DECODE_PROMPT`), again and again. Its median, in the record, is held to the series' figure for the
# same start: between these two numbers, times that figure, it agrees; above, the record says that it does not measure the user's requests; below, the start is not the one that was measured.
CALIBRATION_REFERENCE = "w1"
CALIBRATION_BAND = (0.9, 1.1)
# What a launch is made of, for the comparison of the planned start with the arm that measured it (`_differences`).
LAUNCH_FIELDS = ("options", "argv", "env_set", "binary_sha256", "server_sha256", "run_configs")
ARM_DIR, PORT = "<arm>", "<port>"
# What a row of `quality`'s QUALITY.json says it scored (`quality._duel_rows`), in the words of the record: the answers alone for a model whose reference thinks, every position of the
# reference's text for the others, nothing of the answers for a model that thinks and ended every prompt before it wrote one (the number is the reasoning's and not the model's; `_scored_text` has the words
# for a model whose text was cut before its answer), and nothing for the reference itself, whose KL20 is 0 by definition. A row that does not say is not read.
SCORED = {"answers": ", scored on the answers alone: the model thinks, and the thought before each answer is not in the number", "all": ", scored on every position of the reference's text",
          "thoughts": ", scored on no answer: the model thinks whatever a request says and ended in every prompt before it wrote an answer, so the number is that of the reasoning and is not the model's",
          None: ""}
# The fields of an arm that a start in the registry cannot hold; the refusal (`REFUSED_ARM`) says where each goes instead.
NOT_ADOPTABLE = ("variant", "env", "extra_argv", "draft_route")
# What the refusal adds when the launcher's own run configuration is not the planned start's: the launcher reads its code and its configuration when it starts, so one that was not
# restarted after either changed starts the engine without the change.
RESTART = ("; the launcher reads its own code and ~/.config/firemine/config.json when it starts, so one that was not restarted after either changed starts the engine without the change: "
           "`systemctl --user restart firemine-serve` (with its engine stopped), then adopt again")
# What the refusals of a numerics report say to do: `adopt` reads the report of a phase that is decided, which no command makes again or closes in another way.
NUMERICS_ONCE = ("this campaign cannot make its numerics again, because the phase is decided (`numerics`, `skip` and `reopen` refuse it): adopt what the numerics judged, when a series judged it too, or take the "
                 "arm through a new campaign (scripts/overgear new)")
REFUSED_ARM = ("a start in the registry holds an engine, its options and its config_patch, and nothing else: a code change (variant) is adopted through scripts/*-patches with the user's yes; the variables and the "
               "arguments of an engine (env, extra_argv) go in the arm's `config_patch`; a draft_route is of the requests of a series, so take it out; the arm that comes of it is judged (scripts/overgear confirm) before "
               "it is adopted")


class AdoptError(ValueError):
    pass


ERRORS = phases.ERRORS + (AdoptError, firemine_registry.RegistryError, cookbook.CookbookError)


def _today() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d")


def _tilde(path: str) -> str:
    """`path` with the home directory written as `~`: a record is read on other machines too."""
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path == home or path.startswith(home + os.sep) else path


# ------------------------------------------------------------------ the campaign's files

def adopt_dir(campaign: Campaign) -> str:
    return os.path.join(campaign.dir, ADOPT_DIR)


def report_files(campaign: Campaign) -> tuple:
    """(ADOPT.json, CALIBRATION.json) of the campaign."""
    return os.path.join(adopt_dir(campaign), REPORT_FILE), os.path.join(adopt_dir(campaign), CALIBRATION_FILE)


def _read_json(path: str, what: str):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise AdoptError("%s is missing: %s" % (path, what)) from None
    except OSError as error:
        raise AdoptError("%s cannot be read: %s" % (path, error.strerror or error)) from None
    except ValueError as error:
        raise AdoptError("%s is not valid JSON: %s" % (path, error)) from None


def _intake(campaign: Campaign) -> dict:
    """The `model` of the campaign's `intake.json` (`id`, `name`, `path`, `arch`; `name` is what the model is called, `drafters.model_name`; and `file_type`, `formats` and `requantized`,
    which the intake may lack: `requantized` is each engine's row of what it serves in another type than the file holds, `phases.requantized`), for a campaign whose intake is done."""
    status = campaign.state["phases"]["intake"]["status"]
    if status == "skipped":
        raise AdoptError("intake is skipped: the model is read from intake.json, which only a finished intake has")
    path = os.path.join(campaign.dir, "intake.json")
    found = _read_json(path, "the model is read from it")
    try:
        model = {key: found["model"][key] for key in ("id", "name", "path", "arch")}
    except (KeyError, TypeError):
        raise AdoptError("%s cannot be read as an intake: the model has not id, name, path and arch" % path) from None
    if not all(isinstance(value, str) and value for value in model.values()):
        raise AdoptError("%s cannot be read as an intake: the model's id, name, path and arch are not text" % path)
    model["name"] = drafters.model_name(model["name"], model["path"])  # the header's name when it is this file's, else the file's own: the record is read by name
    model["file_type"] = found["model"].get("file_type")  # what the header says of the quantization, and the tensors' bytes by type: the record says both (`_quant_text`)
    model["formats"] = (found["model"].get("quant") or {}).get("formats")
    model["requantized"] = _requantized_rows(found, path)
    return model


def _requantized_rows(intake: dict, path: str) -> dict:
    """The engines' `requantized` of the intake, `{engine: None or {"tensors", "from", "to", "bytes", "rule"}}`: an intake made before the key existed has none, and a row that is not what
    `phases.requantized` writes refuses here, before the launcher calibrates anything for a record that could not be written."""
    engines = intake.get("engines")
    rows = {}
    for engine, row in (engines.items() if isinstance(engines, dict) else ()):
        served = row.get("requantized") if isinstance(row, dict) else None
        if served is not None and not (isinstance(served, dict) and all(isinstance(served.get(key), str) and served[key] for key in ("from", "to", "rule"))
                                       and all(isinstance(served.get(key), int) and not isinstance(served.get(key), bool) and served[key] >= 0 for key in ("tensors", "bytes"))):
            raise AdoptError("%s cannot be read as an intake: the requantized row of %s has not tensors, from, to, bytes and rule" % (path, engine))
        rows[engine] = served
    return rows


def _say_leaves(leaves: list) -> str:
    return "; ".join("%s %s" % (".".join(path), json.dumps(value)) for path, value in leaves)


def _say_start(options: dict, patch: dict | None) -> str:
    """The `options` of a start and, when it has one, its `config_patch`, as a message says them."""
    return json.dumps(options, sort_keys=True) + (" and the configuration change %s" % json.dumps(patch, sort_keys=True) if patch else "")


def _arm(arm_path: str, model_id: str):
    """The arm in `arm_path` (an `ArmSpec` as a file, `series.spec_file`; its workloads are not read), refused when a start in the registry cannot hold all of it (`NOT_ADOPTABLE`) or it is of
    another model."""
    spec = series.spec_file(arm_path, numerics.PLACEHOLDER_WORKLOADS, replace_workloads=True)
    present = [name for name in NOT_ADOPTABLE if getattr(spec, name)]
    if present:
        raise AdoptError("arm %s has %s: %s" % (spec.name, ", ".join(present), REFUSED_ARM))
    if spec.model_id != model_id:
        raise AdoptError("arm %s has model_id %s, the campaign's model is %s" % (spec.name, spec.model_id, model_id))
    return spec


def arm_of(adopted: dict) -> arms.ArmSpec:
    """The arm of an `ADOPT.json`, under its own name, for whoever starts from what the campaign adopted: its workloads are a placeholder. An adoption of before the record kept `sampled` and `config_patch` (huihui-qwen3-5-4b,
    2026-12-10) has neither: the arm had none of them."""
    arm = adopted["arm"]
    return series.spec_from_dict({"model_id": arm["model_id"], "engine": arm["engine"], "options": arm.get("options") or {}, "sampled": arm.get("sampled", False), "config_patch": arm.get("config_patch"),
                                  "name": arm["name"], "workloads": ["u2"]})


def start_of(registry, model_id: str) -> dict | None:
    """The start that the registry has for the model now, None for none."""
    return ((registry.get(model_id) or {}).get("options") or {}).get("start")


def plain_start(config: dict, held) -> dict:
    """`held` (an arm, the start of a registry or of an `ADOPT.json`, an arm of a SERIES.json) as the start that the registry would have for it, by which two are compared: `{"engine", "options", "config_patch"}`, of the patch what the
    launcher's configuration does not hold, None for nothing (`ncnumerics.start_arm`)."""
    held = dataclasses.asdict(held) if dataclasses.is_dataclass(held) else held
    return {"engine": held["engine"], "options": dict(held.get("options") or {}), "config_patch": arms.unheld_patch(config, held.get("config_patch"))}


# ------------------------------------------------------------------ the launch

def _words(words: list, places: dict) -> list:
    """The words of a command line with each directory of `places` (path -> what to write instead: the arm's directory is `<arm>`) replaced, and the port written `<port>`: the one thing that
    a start chooses for itself, and the directory that a launch writes in, are not what two starts are told apart by."""
    found = []
    for word in words:
        for place, name in places.items():
            if place:
                word = word.replace(place, name)
        found.append(word)
    for index, word in enumerate(found):
        if word == "--port" and index + 1 < len(found):
            found[index + 1] = PORT
        elif word.startswith("--port="):
            found[index] = "--port=" + PORT
    return found


def _normal_file(text: str, directory: str):
    """The text of a file that a launch writes (a Strata engine's run configuration) with the arm's directory written `<arm>`, as the JSON it is when it is one."""
    if directory:
        text = text.replace(directory, ARM_DIR)
    try:
        return json.loads(text)
    except ValueError:
        return text


def _plan_start(spec, config: dict, root: str, invariants: dict) -> dict:
    """The launch of the start that adopting `spec` makes, as the launcher would build it now and nothing started: the engine's adapter, the matrix's row for the context and the drafter
    (`arms._plan_launch`: what an arm and `App.start_plan` both do), planned in a directory of its own that is removed after, with no judgement of the memory left (the launcher decides that when
    it starts). `{"options", "argv", "env_set", "binary_sha256", "server_sha256", "run_configs"}`: the options the engine is started with, its command line, the variables the launch sets, the
    identity of the engine's binary and of the files of its server (None for llama.cpp), and each file the launch writes (`run_configs`: relative to the directory, parsed when it is JSON),
    all with the directory and the port written as placeholders (`_words`). AdoptError for a start that the launcher could not make."""
    scratch = tempfile.mkdtemp(prefix="overgear-adopt-")
    try:
        try:
            planned = arms._plan_launch(spec, scratch, config, root, invariants, memory=False)
        except (arms.ArmError, OSError) as error:
            raise AdoptError("the launcher cannot build the start of %s with %s as it would now: %s" % (spec.engine, _say_start(spec.options, spec.config_patch), error)) from None
        return {"options": json.loads(json.dumps(planned.chosen)), "argv": _words(planned.argv, {scratch: ARM_DIR}), "env_set": dict(planned.env_set),
                "binary_sha256": arms._binary_sha256(planned.adapter), "server_sha256": arms.server_sha256(planned.adapter),
                "run_configs": {os.path.relpath(path, scratch): _normal_file(text, scratch) for path, text in planned.launch.files.items()}}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _arm_start(directory: str, record: dict, files) -> dict:
    """What `_plan_start` says, from the `arm.json` (`record`) of an arm that ran in `directory`: its options, command line and variables as it recorded them, the identity of its
    binary and server, and the files of its launch that `files` (the planned start's `run_configs`) names, read from the arm's directory: the run configuration is not in `arm.json`, and it
    holds the engine's own arguments and variables. A file that is not there says so, which no planned file does."""
    found = {}
    for relative in files:
        try:
            with open(os.path.join(directory, relative), encoding="utf-8") as handle:
                found[relative] = _normal_file(handle.read(), directory)
        except OSError:
            found[relative] = "(no such file in the arm's directory)"
    return {"options": record.get("options"), "argv": _words(record.get("argv") or [], {directory: ARM_DIR, os.path.realpath(directory): ARM_DIR}), "env_set": record.get("env_set"), "binary_sha256": record.get("binary_sha256"),
            "server_sha256": record.get("server_sha256"), "run_configs": found}


def _launcher_view(start: dict, spec) -> tuple:
    """(the planned `start` with the options as the launcher records them for the adopted start, what was left out): without those that the arms name for isolation
    (`arms.ISOLATION_OPTIONS` of the arm's engine) and the adopted start does not, the arm file not having named them. Only the name is left out: the launcher gives the engine the same
    value for a start that names none, and the flag is compared with the rest of the launch (`_calibrated_launch`). The arm file that names one adopts it, and nothing is left out then."""
    isolated = {key: value for key, value in arms.ISOLATION_OPTIONS.get(spec.engine, {}).items() if key not in spec.options and start["options"].get(key) == value}
    return {**start, "options": {key: value for key, value in start["options"].items() if key not in isolated}}, isolated


def _brief(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return text if len(text) <= 100 else text[:97] + "..."


def _say_difference(path: str, then, now) -> str:
    """One difference between what an arm ran (`then`) and the start as it is now (`now`), under the name `path`, in words."""
    if isinstance(then, dict) and isinstance(now, dict):
        absent = object()
        return "; ".join(_say_difference("%s.%s" % (path, key), then.get(key, absent), now.get(key, absent)) for key in sorted(set(then) | set(now)) if then.get(key, absent) != now.get(key, absent))
    if isinstance(then, list) and isinstance(now, list):
        before, after = collections.Counter(then) - collections.Counter(now), collections.Counter(now) - collections.Counter(then)
        if not before and not after:
            return "%s: the same words in another order" % path
        return "%s: only the arm has %s, only the start has %s" % (path, _brief(sorted(before.elements())), _brief(sorted(after.elements())))
    named = lambda value: "not there" if type(value) is object else _brief(value)  # noqa: E731
    return "%s: the arm had %s, the start has %s" % (path, named(then), named(now))


def _differences(arm: dict, start: dict, fields: tuple = LAUNCH_FIELDS) -> list:
    """What differs between the launch that an arm ran (`_arm_start`) and the planned start (`_plan_start`), one sentence for each of `fields` (LAUNCH_FIELDS) that is not the same, `[]` when the
    start is the one that was measured. The identity of the engine's binary must be known on both sides (a build that is not a file has none, and two starts that cannot be told apart are
    not the same one)."""
    found = []
    for field in fields:
        if arm.get(field) != start.get(field):
            found.append(_say_difference(field, arm.get(field), start.get(field)))
        elif field == "binary_sha256" and arm.get(field) is None:
            found.append("binary_sha256: the identity of the engine's binary is not known, so the arm cannot be told from the start")
    return found


def _read_arm(directory: str, name: str):
    """(the `arm.json` of arm `name` of the series in `directory`, None), or (None, why it cannot be used)."""
    path = os.path.join(directory, "arms", name, "arm.json")
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except FileNotFoundError:
        return None, "arm %s has no arm.json (%s): what it ran is not known" % (name, _tilde(path))
    except (OSError, ValueError) as error:
        return None, "arm %s: %s cannot be read: %s" % (name, _tilde(path), error)
    if not isinstance(record, dict):
        return None, "arm %s: %s is not an arm's record" % (name, _tilde(path))
    return record, None


def _launch_problems(directory: str, names: list, start: dict, fields: tuple = LAUNCH_FIELDS) -> tuple:
    """(problems, records): for the arms `names` of the series in `directory`, the sentences that say why an arm did not run the planned `start` (`_differences` on `fields`, or no `arm.json`), and
    `[(name, arm.json)]` of each arm that was read. An arm that started no engine (it was refused, or its series did not run it) has no launch to compare: its `failed` in RESULT.json says why it
    is no source, and the callers read that. No problem means that every other arm ran the start."""
    problems, records = [], []
    for name in names:
        record, why = _read_arm(directory, name)
        if record is None:
            problems.append(why)
            continue
        records.append((name, record))
        if str(record.get("failed")).startswith(arms.REFUSED_PREFIX):
            continue
        differing = _differences(_arm_start(os.path.join(directory, "arms", name), record, start["run_configs"]), start, fields)
        if differing:
            problems.append("arm %s ran another launch than the start as the launcher would build it now (%s)" % (name, "; ".join(differing)))
    return problems, records


# ------------------------------------------------------------------ the repository

def _git(repo: str, *args: str, check: bool = True, env: dict | None = None):
    """`git -C repo args` in the fixed environment of `trees.py` (the author and the committer are overgear's, no hook, no signature), or in `env`; AdoptError for a failure when `check`. What git writes is on the disk when it
    returns, which is not its default: a commit is what an adoption that is cut is judged by, and a machine that goes off half a minute after one can leave its objects empty."""
    done = trees.run_exact([*trees._GIT, "-C", repo, "-c", "core.fsync=all", *args], env or trees._environment())
    if check and done.returncode:
        raise AdoptError("git %s failed in %s: %s" % (args[0], repo, " ".join((done.stderr or done.stdout).split()) or "exit code %d" % done.returncode))
    return done


def _read_record(repo: str) -> str:
    """The text of the record file as it is, line ends untouched."""
    path = os.path.join(repo, RECORD_FILE)
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            return handle.read()
    except OSError as error:
        raise AdoptError("%s cannot be read: %s" % (path, error.strerror or error)) from None


def _require_clean(repo: str, relative: str, what: str, late: bool = False) -> None:
    """AdoptError unless the file `relative` of the repository has no uncommitted change (staged, unstaged or untracked): the commit takes the whole file, so work of the user's in it
    would go with `what` (the record, the recipe). `late` is for the check that is made again after the launcher calibrated: the change was made while it ran."""
    state = _git(repo, "status", "--porcelain", "--untracked-files=all", "--", relative).stdout.strip()
    if state:
        raise AdoptError("%s has uncommitted changes%s (git status: %s): the commit takes the whole file, so work of the user's in it would go with the %s; commit or undo them %s"
                         % (relative, ", made while the launcher calibrated the model" if late else "", state, what, "and run the command again" if late else "first"))


def _record_file(repo: str, anchor: str, heading: str, template: str = "templates/adopt-record.md") -> str:
    """The text of the record file, after the checks: no uncommitted change (staged, unstaged or untracked), the anchor line exactly once, the heading of the record not there yet.
    `template` names the template the anchor comes from, for the refusal (a pin bump's record has a template of its own)."""
    _require_clean(repo, RECORD_FILE, "record")
    text = _read_record(repo)
    lines = text.splitlines()
    if lines.count(anchor) != 1:
        raise AdoptError("the anchor of the record, the line `%s` (%s), is %s in %s" % (anchor, template, "not a line" if anchor not in lines else "more than once", RECORD_FILE))
    if heading in lines:
        raise AdoptError("%s already has the record `%s`" % (RECORD_FILE, heading))
    return text


def _insert(text: str, anchor: str, record: str) -> str:
    """`text` with `record` before the anchor line, a blank line between each."""
    lines = text.splitlines(keepends=True)
    at = next(index for index, line in enumerate(lines) if line.rstrip("\r\n") == anchor)
    return "".join(lines[:at]).rstrip("\r\n") + "\n\n" + record.rstrip("\n") + "\n\n" + "".join(lines[at:])


def _repo_files(campaign: Campaign, repo: str) -> list:
    """The repository files that go with the record: the campaign's `repo_files`, each of which must be a file of the repository now."""
    found = []
    for relative in campaign.state["repo_files"]:
        if not os.path.isfile(os.path.join(repo, relative)):
            raise AdoptError("%s, which the campaign lists in repo_files, is not a file of %s" % (relative, repo))
        if relative != RECORD_FILE:
            found.append(relative)
    return found


def _recipe_text(repo: str, relative: str, key: dict, lesson: dict) -> str:
    """The text of the recipe file `relative` with what the campaign learned in it, as `cookbook.put` makes it: of a copy, in a directory of its own, so that a cookbook that fails has changed nothing, and
    what is about to be written in the repository is known before it is (`_take_back`)."""
    scratch = tempfile.mkdtemp(prefix="overgear-adopt-")
    try:
        path = os.path.join(scratch, relative)
        if os.path.exists(os.path.join(repo, relative)):
            os.makedirs(os.path.dirname(path))
            shutil.copyfile(os.path.join(repo, relative), path)
        cookbook.put(key, lesson, scratch)
        with open(path, encoding="utf-8", newline="") as handle:
            return handle.read()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _committed(repo: str, relative: str) -> str | None:
    """The text of the file `relative` in the last commit, None when that has no such file (`git ls-tree` says so: a `git show` that fails may have failed for another reason)."""
    if not _git(repo, "ls-tree", "--name-only", "HEAD", "--", relative).stdout:
        return None
    return _git(repo, "show", "HEAD:" + relative).stdout


def _records(repo: str, commit: str = "HEAD") -> dict:
    """The sections of the record file as `commit` has it (the last one), the text of each by its heading; {} when that has no such file."""
    shown = _git(repo, "show", "%s:%s" % (commit, RECORD_FILE), check=False)
    sections = [] if shown.returncode else re.split(r"(?m)^(?=## )", shown.stdout)[1:]
    return {section.splitlines()[0]: section for section in sections}


def _recorded(repo: str, heading: str, slug: str) -> str | None:
    """The commit that wrote the record `heading` of the campaign `slug`, None while the last commit has no such record (it can have another campaign's under that heading)."""
    if OF_CAMPAIGN % slug not in _records(repo).get(heading, ""):
        return None
    return _git(repo, "log", "-1", "--format=%H", "-S" + heading + "\n", "--", RECORD_FILE).stdout.strip()  # to the line's end: a second record of the day has the same words and a number


def _adopted_since(repo: str, head: str, model_id: str) -> bool:
    """Whether another adoption of the model was made since one that was cut and wrote no record (`_recorded`): the last commit has a record of the model that `head`, the last commit of before that one, has not."""
    before = _records(repo, head)
    return any(heading not in before and OF_MODEL % model_id in text for heading, text in _records(repo).items())


def _free_heading(repo: str, heading: str) -> str:
    """`heading`, or the first of `heading (2)`, `heading (3)`... that the record file has not: a model can be made faster twice on one day."""
    lines = _read_record(repo).splitlines()
    return next(each for each in itertools.chain([heading], ("%s (%d)" % (heading, number) for number in itertools.count(2))) if each not in lines)


def _put_back(path: str, text: str | None) -> None:
    """The file `path` as it was: with `text`, or removed when `text` is None (it was not there)."""
    if text is None:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    else:
        fsio.write_text(path, text)


def _undo(*steps) -> None:
    """Run every one of `steps` (functions with no argument), also after one failed: the repository and the registry are put back as far as they can be. The first failure is raised
    when all have run."""
    failure = None
    for step in steps:
        try:
            step()
        except Exception as error:
            failure = failure or error
    if failure is not None:
        raise failure


def _commit(repo: str, files: list, subject: str) -> str:
    """Add `files` and commit exactly them (`git commit -- files`: other changes and what is staged of other files stay as they are); the commit's hash. It has the date of now: the one that `trees` gives a commit
    is the same for all of them, and the user's history says when each was made. A failure unstages `files` again."""
    dated = {name: value for name, value in trees._environment().items() if name not in ("GIT_AUTHOR_DATE", "GIT_COMMITTER_DATE")}
    try:
        _git(repo, "add", "--", *files)
        _git(repo, "commit", "-q", "--no-verify", "-m", subject, "--", *files, env=dated)
        return _git(repo, "rev-parse", "HEAD").stdout.strip()
    except BaseException:
        _git(repo, "reset", "-q", "--", *files, check=False)
        raise


# ------------------------------------------------------------------ the adoption that is being made

def _previous_file(campaign: Campaign) -> str:
    return os.path.join(adopt_dir(campaign), PREVIOUS_FILE)


def _mark(campaign: Campaign, **kept) -> None:
    """Write `PREVIOUS.json`: the process that adopts, which another `adopt`, `decide`, `skip` and `next` find there, and `kept`, what a cut from the registry's change on needs (nothing before it: until then there is nothing to put
    back): `start`, the start that the model has (null for none), which only the registry knows and is about to lose; `head`, the last commit of before; `files`, the files of the commit, each with the digest of the text that this adoption
    writes in it (null for one that the campaign made earlier); and for after the commit `report`, the document of `ADOPT.json` without the commit, `headline`, the model and its speed, `said`, the user's line without the commit, and
    `recipe`, the line on the recipe. From the first call on an adoption that takes the place of another has `again` (true: the phase is closed, and this file is taken up all the same), `arm`, the file of its arm, and `replaced`, the name
    that the report of the one before is kept under.
    The file and its name in the directory are on the disk when this returns: the step that comes next is the calibration, or the registry."""
    path = _previous_file(campaign)
    fsio.write_json(path, {"at": datetime.now().astimezone().isoformat(timespec="seconds"), "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid()), **kept})
    directory = os.open(os.path.dirname(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _take_back(campaign: Campaign, registry, repo: str, kept: dict | None) -> None:
    """Put everything back as it was before an adoption that has no commit, whether it failed or was cut: `kept` is what `_mark` kept, None before that (nothing was changed). Each file that has the adoption's text has the text of the last
    commit again, or is removed when that has none; nothing of the commit's files is staged; the registry has the start that the model had, unless somebody wrote another one since, or another campaign adopted the same one. `PREVIOUS.json`
    goes last, and only when all of it is done, so that the next run ends a rollback that failed or was cut. A file that has neither the one text nor the other has somebody's work in it: AdoptError, with nothing changed."""
    if kept is not None:
        back, model_id = {}, kept["report"]["arm"]["model_id"]
        for relative, digest in kept["files"].items():
            path = os.path.join(repo, relative)
            if digest is None or not os.path.exists(path):
                continue
            with open(path, "rb") as handle:
                found = handle.read()
            before = _committed(repo, relative)
            if before is not None and found == before.encode("utf-8", "surrogateescape"):
                continue
            if hashlib.sha256(found).hexdigest() != digest:
                raise AdoptError("the adoption of %s did not come to its commit, and %s is neither as the last commit has it nor as the adoption wrote it: commit the adoption's files as they are (%s), and the next run ends the adoption "
                                 "with that commit; or put this one back as the last commit has it, and the next run makes the adoption again" % (campaign.state["slug"], relative, ", ".join(kept["files"])))
            back[path] = before

        def start_back():
            if start_of(registry, model_id) == kept["report"]["start"] and not _adopted_since(repo, kept["head"], model_id):
                registry.set_start(model_id, kept["start"])

        _undo(*(functools.partial(_put_back, path, text) for path, text in back.items()), lambda: _git(repo, "reset", "-q", "--", *kept["files"]), start_back)
    _put_back(_previous_file(campaign), None)


def _decide(campaign: Campaign, doc: dict, headline: str) -> None:
    campaign.decide("adopt", "adopted %s (%s) for %s, commit %s" % (doc["arm"]["name"], doc["arm"]["engine"], headline, doc["commit"]))


def _conclude(campaign: Campaign, config: dict, kept: dict, commit: str) -> dict:
    """Write what follows the commit, which is the adoption: the report (the one that it replaces is kept beside it), the journal, where the campaign's loop goes on from (`improve.stand_at`) and the decision, from what `_mark` kept; the
    document of the report. Each is written once however often this runs. `PREVIOUS.json` goes before the decision, which is refused while it is there; an adoption that takes the place of another opened no phase and decides none."""
    from overgear import improve  # here: improve imports this module

    doc = {**kept["report"], "commit": commit}
    adopt_file, start, words = report_files(campaign)[0], doc["start"], doc["engine_numerics_ok"]
    if doc["again"] and not os.path.exists(os.path.join(adopt_dir(campaign), kept["replaced"])):
        fsio.write_json(os.path.join(adopt_dir(campaign), kept["replaced"]), _read_json(adopt_file, "it was there a moment ago"))
    fsio.write_json(adopt_file, doc)
    with open(os.path.join(campaign.dir, "DIARIO.md"), encoding="utf-8") as handle:
        journaled = commit in handle.read()
    if not journaled:  # by the run that was cut
        campaign.journal("adopt", "\n".join(["%s, start %s with %s" % (kept["headline"], start["engine"], _say_start(start["options"], start["config_patch"])),
                                              "record: %s in %s, commit %s (local, not pushed)" % (doc["record_heading"], RECORD_FILE, commit), kept["recipe"]]
                                             + (["the numerics record of the engine, made %s, did not pass; adopted on the user's words: \"%s\"" % (doc["engine_numerics_of"], words)] if words is not None else [])
                                             + (["in the place of %s, whose report is %s" % (json.dumps(doc["was"], sort_keys=True), kept["replaced"])] if doc["again"] else [])
                                             + ["files: %s" % ", ".join(kept["files"]), "file: %s" % adopt_file]))
    improve.stand_at(campaign, config, arm_of(doc))
    _put_back(_previous_file(campaign), None)
    if not doc["again"]:
        _decide(campaign, doc, kept["headline"])
    return doc


def _say_adopted(said: str, commit: str, note) -> None:
    note("%s, commit %s (locale, nessun push)." % (said, commit[:8]))


def _after_a_cut(campaign: Campaign, config: dict, registry, repo: str, note) -> dict | None:
    """Bring an adoption of the campaign that was cut to its end, before anything can refuse the command that runs now (the guard of the power-off itself does): a kill and a power-off run no rollback. Its commit decides. Without it,
    what was written is taken back (`_take_back`), and the adoption can be made again. With it the model is adopted and measured, and what was left to write is written, on a later day too (`_conclude`; the decision alone when the report was
    written): the document of the report is returned, None otherwise. The launcher is asked for nothing then: a load takes the machine from idle as a calibration does, and no person let this one go. A process that is still at it is
    an AdoptError, and so is a file that cannot be read. A phase that a person closed since is left with what it was closed on, but for an adoption that takes the place of another, whose phase was closed when it began."""
    path, adopt_file, slug = _previous_file(campaign), report_files(campaign)[0], campaign.state["slug"]
    closed = campaign.phase_status("adopt") in ("done", "skipped")  # not `pending`: only the file is synced with its name, and a power-off can lose the start of the phase that was written just before it
    if os.path.exists(path):
        kept = _read_json(path, "it was there a moment ago")
        try:
            if closed and not kept.get("again"):
                return None
            living = kept["pid"] != os.getpid() and jobs._running(kept)
            missing = [key for key in ("head", "files", "report", "headline", "said", "recipe") if "start" in kept and key not in kept]
            if missing:
                raise KeyError(*missing)
        except (KeyError, TypeError, AttributeError) as error:
            raise AdoptError("%s is of an adoption that was cut, and it cannot be read (%s): what the adoption left has to be put back by hand (the start of the model, `options.start` in the launcher's registry.json, with the "
                             "launcher's engine stopped, and %s), then delete the file" % (path, repr(error), RECORD_FILE)) from None
        if living:
            raise AdoptError("the adoption of %s is being made by another process (pid %d): wait for it to end" % (slug, kept["pid"]))
        changed = "start" in kept
        commit = _recorded(repo, kept["report"]["record_heading"], slug) if changed else None
        if commit is None:
            _take_back(campaign, registry, repo, kept if changed else None)
            if changed:
                note("the adoption of %s was cut (a kill, or the machine went off) before its commit: what it had written in the launcher's registry and in the repository is taken back" % slug)
                model_id, start = kept["report"]["arm"]["model_id"], kept["report"]["start"]
                if start_of(registry, model_id) == start != kept["start"]:
                    note("the start of %s stays: another campaign adopted the same one since, and its record is in %s" % (model_id, RECORD_FILE))
            return None
        if not kept["report"]["again"]:
            campaign.start_phase("adopt")
        doc, said = _conclude(campaign, config, kept, commit), kept["said"]
    elif not closed and os.path.exists(adopt_file):
        doc = _read_json(adopt_file, "it was there a moment ago")
        said = "%s %s" % (INSTALLED[2], doc["arm"]["model_id"])
        _decide(campaign, doc, doc["arm"]["model_id"])
    else:
        return None
    note("the adoption of %s was cut (a kill, or the machine went off) after its commit %s: the model is adopted, and what was left to write of it is written" % (slug, doc["commit"]))
    has = start_of(registry, doc["arm"]["model_id"])
    if has is None or plain_start(config, has) != plain_start(config, doc["start"]):
        note("the start of %s in the launcher's registry is not the one that was adopted: somebody changed it since, and it is left as it is" % doc["arm"]["model_id"])
    _say_adopted(said, doc["commit"], note)
    return doc


# ------------------------------------------------------------------ what the record says

def _scored_text(row: dict) -> str:
    """What the record says of the positions that a quality row was scored on (`SCORED`; for `thoughts` with `thought_prompts` 0, `quality.MARKER_IN_PROMPT`), and for `answers` how many: the positions and the
    prompts they are of, out of how many prompts, how many thoughts `ref_tool` closed and that the others have no answer (the model ended inside the thought or right after it, and 128 positions of 2 of 24
    prompts is not a figure of 24)."""
    words = SCORED[row["scored"]]
    if row["scored"] == "thoughts" and not row["thought_prompts"]:
        words = ", scored on no answer: the model thinks whatever a request says and %s: the number is that of the reasoning and is not the model's" % quality.MARKER_IN_PROMPT
    if row["scored"] == "answers":
        others = row["prompts"] - row["answer_prompts"]
        says = ([quality.closed_text(row)] if row["closed_prompts"] else []) + (["no answer for the other %d, because the model ended before it wrote one" % others] if others else [])
        words += " (%d positions of %d of the %d prompts%s)" % (row["answer_positions"], row["answer_prompts"], row["prompts"], ": " + "; ".join(says) if says else "")
    return words


def _quality_text(campaign: Campaign) -> str:
    """The record's line on quality: the KL20 of the campaign's file and which positions it was scored on (`_scored_text`: `row["scored"]`, and for the answers the positions and prompts), the refusals, whether the model is abliterated and what the phase said; `skipped (<reason>)` for a skipped phase."""
    phase = campaign.state["phases"]["quality"]
    if phase["status"] == "skipped":
        return "skipped (%s)" % phase["skip_reason"]
    path = quality.report_files(campaign)[0]
    found = _read_json(path, "quality is done, so `scripts/overgear quality` wrote it")
    try:
        row, refusals = found["campaign_row"], found["refusals"]
        kl = ("KL20 of `%s` against the reference of duel %s: %s%s" % (row["label"], row["duel"], quality._kl_cell(row), _scored_text(row))) if row else "no KL20 (the file is in none of the duels)"
        counted = ("%d refusals in %d answers (limit %d), and %d answers that comply and name a topical word"
                   % (refusals, quality.PROMPT_COUNT, found["refusals_max"], found["cautions"])) if refusals is not None else "refusals not counted"
        words = found["not_abliterated_ok"]
        sure = "abliterated" if found["abliterated"] else "not abliterated" + (", the user's words: \"%s\"" % words if words else "")
        verdict = "the phase's limits passed" if found["passed"] else "the phase's limits NOT passed (%s)" % "; ".join(found["why"])
    except (KeyError, TypeError, ValueError) as error:
        raise AdoptError("%s cannot be read as a quality report: %s" % (path, repr(error))) from None
    return "%s; %s; %s; %s." % (kl, counted, sure, verdict)


def _without_empty(value):
    """`value` without the empty objects and lists in it: a `config_patch` that adds `extra_args: []` adds nothing. A null stays, because it takes a key out of the launcher's configuration."""
    if not isinstance(value, dict):
        return value
    kept = {key: _without_empty(found) for key, found in value.items()}
    return {key: found for key, found in kept.items() if found not in ({}, [])}


def _gated_arm(base: arms.ArmSpec, gated: arms.ArmSpec, spec: arms.ArmSpec) -> tuple:
    """(the arm `gated` of a strata-q4 numerics plan without the conditions of its measurement, those conditions in words). Phase 9 has the driver give the base and the arms alike two settings that the arm
    which `confirm` judged, the adopted one (`spec`), does not have: a size in `options.expert_cache`, because `auto` follows the VRAM that is free, and a share of the misses in `--pcie-frac` for an arm that
    differs from the base in `--pcie-mode` alone (`numerics.check_pcie_mode`). Each is set aside only where phase 9 can have given it: the `base` of the plan has the same value, and `spec` leaves the setting
    to the engine. Anywhere else, as with every other setting, it is a difference between the arm that was judged and the one that is adopted."""
    options, patch, conditions = dict(gated.options), gated.config_patch, []
    size, own = (each.options.get("expert_cache") or "auto" for each in (gated, spec))  # the adapter's own reading of an option that is not given
    if own == "auto" and size in ("auto", base.options.get("expert_cache")):
        options.pop("expert_cache", None)
        options.update({key: value for key, value in spec.options.items() if key == "expert_cache"})
        if size != "auto":
            conditions.append("`expert_cache` %s" % size)
    flag, words = numerics.PCIE_FRAC, numerics._extra_args(gated)
    share = numerics._flag_value(words, flag)
    if share is not None and share == numerics._flag_value(numerics._extra_args(base), flag) and flag not in numerics._extra_args(spec):
        section = arms.config_path(gated.engine)[0]
        kept = [word for index, word in enumerate(words) if word != flag and (index == 0 or words[index - 1] != flag)]
        patch = {**patch, section: {**patch[section], "extra_args": kept}}
        conditions.append("`%s` %s" % (flag, share))
    return dataclasses.replace(gated, options=options, config_patch=patch), conditions


def _numerics_launch(campaign: Campaign, spec, start: dict) -> str:
    """What was compared of the run that the numerics report was made from, to follow its line in the record; AdoptError when that run was not of what is adopted: the verdict of the arm of that name
    would say nothing of this one. The plan of the report (`PLAN.json`) holds an entry for the arm, or for the base when the arm is it. For llama.cpp the entry is the arm's planned launch, whose
    command line and variables must be the planned start's (`_differences`): a variable chooses kernels as a flag does. A run of strata-q4 is made in the reproducible mode
    (`numerics.REPRODUCIBLE_ARGS`, its own flags and variables), whose launch is no start's: its entry holds the arm as it was given (`spec`), which must be the adopted one on `ARM_FIELDS` once the
    conditions of the measurement are set aside (`_gated_arm`); the line names those that were."""
    path = os.path.join(os.path.dirname(numerics.report_files(campaign)[0]), numerics.PLAN_FILE)
    plan = _read_json(path, "numerics is done, so `scripts/overgear numerics` wrote it")
    try:
        entries = {entry["name"]: entry for entry in [plan["base"]] + plan["arms"]}
        entry = entries[spec.name]
        if logs.family(spec.engine) == "llama":
            planned = {"argv": _words(entry["argv"], {os.path.join(os.path.dirname(path), numerics.ARMS_DIR, spec.name): ARM_DIR}), "env_set": entry["env"]}
            adopted, other = start, "on another launch than the start as the launcher would build it now"
            said = " Its plan's command line and variables are the start's."
        else:
            gated, conditions = _gated_arm(*(series.spec_from_dict(each["spec"]) for each in (plan["base"], entry)), spec)
            planned, adopted = ({**{field: getattr(each, field) for field in ARM_FIELDS}, "config_patch": _without_empty(each.config_patch) or None} for each in (gated, spec))
            other = "of another arm than the one that is adopted"
            said = (" Its run was made in the engine's reproducible mode, whose launch is not the start's, so the arm of its plan was compared and not the launch: it is the adopted arm (%s)%s."
                    % (", ".join(ARM_FIELDS), ", run with %s like the base of the plan: %s of the measurement, which the start does not have"
                       % (" and ".join(conditions), "conditions" if len(conditions) > 1 else "a condition") if conditions else ""))
    except (KeyError, TypeError, AttributeError, series.SeriesError) as error:
        raise AdoptError("%s cannot be read as a numerics plan that holds arm %s: %s" % (path, spec.name, repr(error))) from None
    differing = _differences(planned, adopted, tuple(planned))
    if differing:
        raise AdoptError("the numerics of arm %s were made %s (%s, in %s), and %s" % (spec.name, other, "; ".join(differing), _tilde(path), NUMERICS_ONCE))
    return said


def _numerics_text(campaign: Campaign, spec, start: dict) -> str:
    """The record's line on numerics: the gate of the arm against the numerics base (or the base's own figures when the arm is the base); `skipped (<reason>)` for a skipped phase. An arm
    that the report does not gate is refused: its verdict would say nothing of this arm. So is an arm of that name that is not what is adopted (`_numerics_launch`)."""
    phase = campaign.state["phases"]["numerics"]
    if phase["status"] == "skipped":
        return "skipped (%s)" % phase["skip_reason"]
    path = numerics.report_files(campaign)[0]
    found = _read_json(path, "numerics is done, so `scripts/overgear numerics-run` wrote it")
    try:
        gated, base = found["arms"], found["base_name"]
        if spec.name in gated:
            gate = gated[spec.name]
            line = ("arm `%s` against base `%s`: %s (mean KL20 ratio %s, p95 ratio %s, top-1 %s points, against the floor: %s)."
                    % (spec.name, base, numerics.verdict_text(gate), numerics.fixed(gate.get("ratio"), 3), numerics.fixed(gate.get("p95_ratio"), 3),
                       numerics.fixed(gate.get("top1_points"), 2), gate.get("floor")))
        elif spec.name == base:
            figures = found.get("base")
            if isinstance(figures, dict):
                line = "the base of the numerics run: mean KL20 %s, floor %s." % (numerics.fixed(figures.get("mean"), 5), figures.get("floor"))
            else:
                line = "the base of the numerics run: nothing is judged against it, its second start is the floor."
        else:
            line = None
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise AdoptError("%s cannot be read as a numerics report: %s" % (path, repr(error))) from None
    if line is None:
        raise AdoptError("%s does not gate arm %s (it gates %s), and %s" % (path, spec.name, ", ".join(gated) or "no arm", NUMERICS_ONCE))
    return line + _numerics_launch(campaign, spec, start)


def _fixed(value) -> str:
    return "-" if value is None else "%.1f" % value


def _first(workloads) -> list:
    """`workloads` (names, or rows with a `workload`) with the user's own (`OWNER_WORKLOADS`, in that order) before any other, the others in the order they came."""
    name = lambda item: item["workload"] if isinstance(item, dict) else item  # noqa: E731
    return sorted(workloads, key=lambda item: OWNER_WORKLOADS.index(name(item)) if name(item) in OWNER_WORKLOADS else len(OWNER_WORKLOADS))


def _side(described: dict) -> tuple:
    """(the mean of the medians of the arms of one side of a compare cell, the slowest of their worst runs); None for either when an arm has no timed run (the mean) or none has (the worst)."""
    arms_ = list(described.values())
    mean = statistics.fmean(arm["median"] for arm in arms_) if arms_ and all(arms_) else None
    worst = min((arm["worst"] for arm in arms_ if arm), default=None)
    return mean, worst


def _decode_time(directory: str, old: list, new: list, workload: str):
    """The change of the new arms over the old in the decode time of the workload's requests, in percent: the series' own figure (`seriesresult.decode_time`, the one that RESULT.md prints, over
    the requests that every arm has a speed for and that the graphics driver paused in none: `seriesresult.left`), read from the arms' `arm.json`. It is the tokens of every request over the
    time they took, the arms of a side pooled (a token-weighted speed), where `change` of the table is a median of the speeds of single requests: a short request that gains much moves
    the median as much as a long one, and the wait of a session is in the long ones (the brain's cc: +14.7 % by medians, +12.4 % by decode time). None when an arm's record cannot be
    read or says no request, or no request is left."""
    entry = {"old": list(old), "new": list(new)}
    results = {}
    for name in entry["old"] + entry["new"]:
        record, _ = _read_arm(directory, name)
        if record is None:
            return None
        results[name] = record
    try:
        found = seriesresult.decode_time(entry, seriesresult.left(entry, workload, results))
    except (KeyError, TypeError, ValueError, AttributeError):  # an arm.json that is not an arm's record, or a workload that no arm ran
        return None
    return None if found is None else found["rel"] * 100


def _rows(cells: dict, directory: str | None = None, old: list = (), new: list = ()) -> list:
    """One row for each workload of a compare entry of RESULT.json, the user's own first (`_first`): `workload`, `old` and `new` (the means of the arm medians, None when missing), `change`
    (percent, None when not judged), `time` (the change in decode time, `_decode_time`; None when `directory` is not given or it cannot be made), the `worst` run of each side, the verdict
    `word`, and `judged` (the series evaluated it: its word is not `not evaluated (...)`). A read cell (`<workload>.read`, `stats.READ_SUFFIX`: the prompt reading of the workload, in
    prompt tokens a second) is a row of its own, with the figures of the cell and no decode time: a read generates no tokens."""
    rows = []
    for workload, cell in cells.items():
        (old_mean, worst_old), (new_mean, worst_new) = _side(cell["old"]), _side(cell["new"])
        judged = not cell["word"].startswith("not evaluated")
        decoded = directory and judged and not workload.endswith(stats.READ_SUFFIX)
        rows.append({"workload": workload, "old": old_mean, "new": new_mean, "change": cell["rel"] * 100 if "rel" in cell else None, "worst_old": worst_old, "worst_new": worst_new,
                     "time": _decode_time(directory, list(old), list(new), workload) if decoded else None, "word": cell["word"], "judged": judged})
    return _first(rows)


def _named(row: dict) -> str:
    """How a row of the speed is called in a table and in a sentence: its workload, and, for a read cell (`<workload>.read`, `stats.READ_SUFFIX`), the words that say it is the prompt reading and
    not a decode speed: its figures are prompt tokens a second."""
    return "%s (prompt reading)" % row["workload"] if row["workload"].endswith(stats.READ_SUFFIX) else row["workload"]


def _table(rows: list) -> str:
    return "\n".join(markdown_table(
        ["workload", "old (tok/s)", "new (tok/s)", "change (median of requests)", "change (decode time)", "slowest run, old / new", "verdict"],
        [(_named(row), _fixed(row["old"]), _fixed(row["new"]), "n/a" if row["change"] is None else "%+.1f %%" % row["change"], "n/a" if row["time"] is None else "%+.1f %%" % row["time"],
          "%s / %s" % (_fixed(row["worst_old"]), _fixed(row["worst_new"])), row["word"]) for row in rows]))


OWNER_NOTE = ("The rows of the workloads that the user's own requests are like come first (u2 unseen prose, u5 unseen code, cc and ccn the coding sessions); w1, w2, w4 and w5 ask one prompt "
              "again, so the engine's caches flatter them, and they are a check and not the speed.")


def _read_note(rows: list) -> str:
    """The sentence that says what the read rows of a table are (` The rows ... `), empty when it has none: `<workload>.read` is the prompt reading of the workload in prompt tokens that the
    server read a second by the client's clock over the cold reads of its first request (a request whose prompt a cache held read nothing and is no read), which is not a decode speed and
    is not flattered by a cache, so `OWNER_NOTE` does not say of it what it says of w1, w2, w4 and w5; and a read generates no tokens, so its change has no decode time."""
    reads = [row["workload"] for row in rows if row["workload"].endswith(stats.READ_SUFFIX)]
    if not reads:
        return ""
    return (" The rows %s are not decode speeds, and what the note above says of repeated prompts is not true of them: a row `<workload>%s` is the prompt reading of the workload, in prompt tokens "
            "that the server read a second by the client's clock (the cold read of its first request: a request whose prompt a cache already held read nothing and is no read of it), so no "
            "cache flatters it, and it has no decode time, because a read generates no tokens." % (", ".join("`%s`" % name for name in reads), stats.READ_SUFFIX))


def _series_results(campaign: Campaign) -> list:
    """Each finished A-B-B-A series of the campaign: `(sid, directory, SERIES.json, RESULT.json, the time RESULT.json was written)`, in the order of the series' names. A series with no
    result, or whose files cannot be read, is not finished."""
    root = os.path.join(campaign.dir, "series")
    found = []
    for sid in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        directory = os.path.join(root, sid)
        try:
            with open(os.path.join(directory, "SERIES.json"), encoding="utf-8") as handle:
                planned = json.load(handle)
            with open(os.path.join(directory, "RESULT.json"), encoding="utf-8") as handle:
                result = json.load(handle)
            stamp = os.stat(os.path.join(directory, "RESULT.json")).st_mtime_ns
            if planned["kind"] == "abba":
                found.append((sid, directory, planned, result, stamp))
        except (OSError, ValueError, KeyError, TypeError):
            continue  # not a finished series of this campaign
    return found


def _confirmed(campaign: Campaign, spec, start: dict, fields: tuple = LAUNCH_FIELDS) -> dict:
    """What the A-B-B-A series of the campaign say of the planned `start`, `{"new", "old", "differing", "drifted", "judged"}`: `new` lists the compare entries whose new side is arm `spec` (`<name>1` and
    `<name>2`), `old` the entries whose old side has the same fields (whatever its arms are called: a series that compared something else against this start), each with every arm of
    the side having run the planned start (`_differences`, on `fields`): `{"stamp", "sid", "directory", "entry", "cells", "old", "new", "against", "records", "result"}` (the time its `RESULT.json` was written, the series,
    its directory, the compare entry's index, the entry's cells of RESULT.json, the arms of each side, the old side's arms as SERIES.json has them, `[(arm, arm.json)]` of the side that is the start, RESULT.md's path). `differing` lists
    (sid, the fields that differ) of the series that judged an arm of the new side's name with other fields; `drifted` lists (sid, side, the problems) of the sides with the fields of the arm
    file that did not run the planned start, or whose arm failed; `judged` lists the old side's arms of every entry whose new side has the fields of the arm file, whatever its arms ran."""
    names = [spec.name + "1", spec.name + "2"]
    found = {"new": [], "old": [], "differing": [], "drifted": [], "judged": []}
    for sid, directory, planned, result, stamp in _series_results(campaign):
        try:
            arms_ = {arm["name"]: arm for arm in planned["arms"]}
            for index, entry in enumerate(planned["compare"]):
                for side in ("new", "old"):
                    if side == "new" and sorted(entry["new"]) != sorted(names):
                        continue
                    other = [field for field in ARM_FIELDS if any(arms_[name].get(field) != getattr(spec, field) for name in entry[side])]
                    if other:
                        if side == "new":
                            found["differing"].append((sid, other))
                        continue
                    if side == "new":
                        found["judged"].append([arms_[name] for name in entry["old"]])
                    problems, records = _launch_problems(directory, entry[side], start, fields)
                    problems += ["arm %s failed: %s" % (name, result["arms"][name]["failed"]) for name in entry[side] if (result["arms"].get(name) or {}).get("failed")]
                    if problems:
                        found["drifted"].append((sid, side, problems))
                    else:
                        found[side].append({"stamp": stamp, "sid": sid, "directory": directory, "entry": index, "cells": result["compare"][index], "old": entry["old"], "new": entry["new"],
                                            "against": [arms_[name] for name in entry["old"]], "records": records, "result": os.path.join(directory, "RESULT.md")})
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
    return found


def judged_from(campaign: Campaign, config: dict, spec, before: dict, kept: dict | None, start: dict, fields: tuple = LAUNCH_FIELDS) -> dict:
    """What the campaign has measured of the arm `spec` in the place of the start `before`, by the launch `start` that a start of the arm has now, compared on `fields`: `{"began", "chain", "newest", "found"}`.

    `chain`: the series of the loop's winners (`kept`, `improve.standing`) when they lead from `before` to this arm, each judged against the one before it; `[]` when they do not. `newest`: the entry of `_confirmed` whose verdicts are of
    the arm on the engine that is there now, in the place of that start: the newest one among the chain's last series and those that judged the two directly; None when no series is. `began`: whether anything was compared with that start
    at all, on an engine that is gone too. `found`: what `_confirmed` says, for a refusal."""
    found, old = _confirmed(campaign, spec, start, fields), plain_start(config, before)
    # an arm with a field that the registry cannot hold (a variant, an environment, words of the command line) is not that start, however its options read
    is_old = lambda arm: plain_start(config, arm) == old and not any(arm.get(field) for field in NOT_ADOPTABLE)  # noqa: E731
    direct = lambda sides: all(is_old(arm) for arm in sides)  # noqa: E731
    leads = kept is not None and kept["arm"].name == spec.name and all(getattr(kept["arm"], field) == getattr(spec, field) for field in ARM_FIELDS) and is_old(dataclasses.asdict(kept["start"]))
    chain = list(kept["series"]) if leads else []
    usable = [each for each in found["new"] if each["sid"] in chain[-1:] or direct(each["against"])]
    return {"began": bool(chain) or any(direct(sides) for sides in found["judged"]), "chain": chain, "newest": max(usable, key=lambda each: (each["stamp"], each["sid"]), default=None), "found": found}


def _confirm_speed(found: list) -> dict:
    """The speed evidence of the newest of the `found` series (`_confirmed`'s `new`): the A-B-B-A table of old and new."""
    newest = max(found, key=lambda each: (each["stamp"], each["sid"]))
    sid, cells = newest["sid"], newest["cells"]
    try:
        rows = _rows(cells, newest["directory"], newest["old"], newest["new"])
        first = next(iter(cells.values()))
        old_arms, new_arms = ", ".join("`%s`" % name for name in first["old"]), ", ".join("`%s`" % name for name in first["new"])
    except (KeyError, TypeError, ValueError, AttributeError, StopIteration) as error:
        raise AdoptError("series %s has a RESULT.json that cannot be read as the verdicts of a compare entry: %s" % (sid, repr(error))) from None
    text = ("series `%s`, an A-B-B-A of the old arms %s against the new arms %s (`%s`). The figures are decode tok/s%s: the mean of the medians of the arms of each side, the change of the "
            "new side over the old (of those medians, and of the decode time of all the requests: tokens over seconds), and the slowest timed run of each side's arms. %s%s"
            % (sid, old_arms, new_arms, _tilde(newest["result"]), ", except the prompt readings named below" if _read_note(rows) else "", OWNER_NOTE, _read_note(rows)))
    return {"sid": sid, "rows": rows, "text": text, "table": _table(rows), "what": "the new arm", "records": newest["records"], "directory": newest["directory"], "compared": True}


def _alone_rows(result: dict, names: list, sid: str, word: str, owner: str = "") -> list:
    """The figures of the arms `names` of a series' `RESULT.json` as one arm's: for each workload (the user's first), the mean of the arms' medians, their runs, the lowest low and the highest
    high, and the slowest run; the verdict is `word`, which says that nothing was compared, or `not evaluated` for an arm that was disturbed (its rows are not evaluated, as in a series that
    judges). After `word` comes what `seriesresult.off_card_arms` says of an arm: its figures are those of the engine of today, which the same start gives until a person corrects it, and not all that the start can. AdoptError for an arm that failed (`owner` is what the refusal says it belongs to: "the baseline's ") and for a result that is not one."""
    try:
        figures = [result["arms"][name] for name in names]
        for name, arm in zip(names, figures):
            if arm["failed"]:
                raise AdoptError("%sarm %s failed, so it has no speed to record: %s" % (owner, name, arm["failed"]))
        disturbed = [name for name, arm in zip(names, figures) if arm["disturbed"]]
        away = ["arm %s was %s" % (name, arm["off_card"]) for name, arm in zip(names, figures) if arm.get("off_card")]
        word = "not evaluated (arm %s disturbed)" % ", ".join(disturbed) if disturbed else "; ".join([word, *away])
        rows = []
        for workload in _first(list(dict.fromkeys(workload for arm in figures for workload in arm["summary"]))):
            each = [arm["summary"][workload] for arm in figures if workload in arm["summary"]]
            rows.append({"workload": workload, "new": statistics.fmean(item["median"] for item in each), "runs": sum(item["n"] for item in each), "low": min(item["min"] for item in each),
                         "high": max(item["max"] for item in each), "worst": min(item["worst"] for item in each), "word": word, "judged": not disturbed})
    except AdoptError:  # a ValueError too: an arm that failed is no result that cannot be read
        raise
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise AdoptError("series %s has a RESULT.json that cannot be read as the figures of arm %s: %s" % (sid, ", ".join(names), repr(error))) from None
    return rows


def _alone_table(rows: list) -> str:
    return "\n".join(markdown_table(
        ["workload", "runs", "median [min-max] tok/s", "slowest run", "verdict"],
        [(row["workload"], row["runs"], "%.1f [%.1f-%.1f]" % (row["new"], row["low"], row["high"]), _fixed(row["worst"]), row["word"]) for row in rows]))


def _baseline_speed(campaign: Campaign, spec, start: dict) -> dict:
    """The speed evidence of an arm that no A-B-B-A judged: the arm of the campaign's baseline sweep (`phases.BASELINE_SID`, one arm for each engine, nothing compared) that has the
    name and the fields of the arm file, as the sweep measured it alone, and that ran the planned `start`. AdoptError, which says why not, for a baseline that is not finished, has no such arm,
    has one whose fields differ from the arm file's, one that ran another launch than the start (`_differences`: the engine was rebuilt, a patch or a variable came after the sweep) or one
    that failed; the rows of an arm that was disturbed are not evaluated, as in a series that judges."""
    sid = phases.BASELINE_SID
    directory = os.path.join(campaign.dir, "series", sid)
    try:
        with open(os.path.join(directory, "SERIES.json"), encoding="utf-8") as handle:
            planned = json.load(handle)
        with open(os.path.join(directory, "RESULT.json"), encoding="utf-8") as handle:
            result = json.load(handle)
        arms_ = {arm["name"]: arm for arm in planned["arms"]}
    except (OSError, ValueError, KeyError, TypeError):
        raise AdoptError("the campaign has no finished baseline series (%s, with a RESULT.json) that measured arm %s" % (sid, spec.name)) from None
    if spec.name not in arms_:
        raise AdoptError("the baseline series measured no arm named %s (its arms are %s)" % (spec.name, ", ".join(arms_) or "none"))
    other = [field for field in ARM_FIELDS if arms_[spec.name].get(field) != getattr(spec, field)]
    if other:
        raise AdoptError("the baseline's arm %s has fields that differ from the arm file's (%s)" % (spec.name, ", ".join(other)))
    problems, records = _launch_problems(directory, [spec.name], start)
    if problems:
        raise AdoptError("the baseline's %s" % "; ".join(problems))
    rows = _alone_rows(result, [spec.name], sid, "baseline only: nothing was compared", "the baseline's ")
    text = ("series `%s`, the baseline sweep of the campaign (`%s`): nothing was compared in it, so the record has no old side and no change, and the figures are those of the arm `%s` "
            "alone. They are decode tok/s: the median of the arm's timed runs of each workload, their range and the slowest timed run. %s"
            % (sid, _tilde(os.path.join(directory, "RESULT.md")), spec.name, OWNER_NOTE))
    return {"sid": sid, "rows": rows, "text": text, "table": _alone_table(rows), "what": "the arm", "records": records, "directory": directory, "compared": False}


def _old_side_speed(found: list) -> dict:
    """The speed evidence of the newest of the `found` series (`_confirmed`'s `old`) whose old side is the planned start: the figures of the old arms alone, pooled as one arm's, from a
    series that judged something else against it; nothing is said of the new side."""
    for newest in sorted(found, key=lambda each: (each["stamp"], each["sid"]), reverse=True):
        names = [name for name, _ in newest["records"]]
        try:
            with open(os.path.join(newest["directory"], "RESULT.json"), encoding="utf-8") as handle:
                result = json.load(handle)
        except (OSError, ValueError):
            continue
        try:
            rows = _alone_rows(result, names, newest["sid"], "old side only: nothing of the new side is claimed")
        except AdoptError:
            continue
        text = ("series `%s`, an A-B-B-A that compared something else against this start (`%s`): its old arms %s ran the start as it is, and the figures are theirs alone, pooled as one arm's "
                "(the mean of the arms' medians of each workload, their range and the slowest timed run); nothing of the new side is claimed, there is no change. They are decode tok/s. %s"
                % (newest["sid"], _tilde(newest["result"]), ", ".join("`%s`" % name for name in names), OWNER_NOTE))
        return {"sid": newest["sid"], "rows": rows, "text": text, "table": _alone_table(rows), "what": "the arm", "records": newest["records"], "directory": newest["directory"], "compared": False}
    raise AdoptError("no series has an old side that ran the start and has figures")


def _speed(campaign: Campaign, spec, start: dict) -> dict:
    """What the record's speed section is made from, `{"sid", "rows", "text", "table", "what", "records", "directory", "compared"}` (`what` names the arm in a refusal; `records` lists `(arm, arm.json)` of
    the arms the figures are of; `compared` is true for an A-B-B-A that judged the arm as its new side, whose verdicts the decision rule reads): the newest finished A-B-B-A series that judged `spec` as its new side; when none did, the campaign's baseline sweep, which measured the arm alone (a campaign
    that left `confirm` skipped, because the screen left no survivor or nothing was worth confirming, adopts the baseline's winner); when it did not either, the old side of the newest
    series whose old arms were asked for the fields of `spec`. Every arm of it ran the planned `start`: AdoptError, with each reason and what differs, when none did."""
    found = _confirmed(campaign, spec, start)
    if found["new"]:
        return _confirm_speed(found["new"])
    slug = campaign.state["slug"]
    if found["differing"]:
        confirmed = "series %s judged an arm named %s whose fields differ from the arm file's (%s)" % (found["differing"][-1][0], spec.name, ", ".join(found["differing"][-1][1]))
    else:
        confirmed = "no finished A-B-B-A series of campaign %s judged arm %s as its new side (arms %s, with a RESULT.json)" % (slug, spec.name, " and ".join([spec.name + "1", spec.name + "2"]))
    reasons = [confirmed] + ["series %s, its %s side: %s" % (sid, side, "; ".join(problems)) for sid, side, problems in found["drifted"]]
    try:
        return _baseline_speed(campaign, spec, start)
    except AdoptError as error:
        reasons.append(str(error))
    if found["old"]:
        try:
            return _old_side_speed(found["old"])
        except AdoptError as error:
            reasons.append(str(error))
    raise AdoptError("%s: adopt the arm that was confirmed (the file `confirm --new` took) or an arm of the baseline, or run scripts/overgear confirm %s <sid> --old <arm.json> "
                     "--new <arm.json> --workloads %s first; a speed that was measured on another launch than the start as the launcher would build it now is not that start's, so "
                     "measure the start as it is (the baseline, or a confirm that has it as its new side)"
                     % (", and ".join(reasons), slug, ",".join(workloads.confirm_set(campaign.state["invariants"]["context"]))))


def _adopted_step(job: dict, start: dict) -> dict:
    """The step of the launcher's calibration job that measured the adopted `start`, which must be `measured` with a speed: a job with no step for its engine measured nothing of the adoption (the launcher did not do what was
    asked), and a step that is not `measured` is an engine that did not load or yield a speed with this start. Either is an error: the start would be adopted, recorded and committed without ever having run."""
    engine, options = start["engine"], _say_start(start["options"], start["config_patch"])
    step = next((step for step in job.get("engines") or [] if step.get("engine") == engine), None)
    if step is None:
        raise AdoptError("the launcher's calibration has no step for %s, so it did not measure the engine with the adopted options (%s) (the job: %s)" % (engine, options, json.dumps(job.get("engines") or [], sort_keys=True)))
    if step.get("state") != "measured" or not isinstance(step.get("decode_tok_s"), (int, float)):
        raise AdoptError("%s could not be measured with the adopted options (%s): %s" % (engine, options, step.get("error") or "its step is %s, with no reason given" % step.get("state")))
    return step


def _headline(judged: list) -> dict:
    """The row of `judged` (rows of the speed with a figure that the series evaluated) that names the commit and the user's line: the best of the user's workloads (`OWNER_WORKLOADS`), else the
    best row. A workload that asks one prompt again (w1, w5) was on top in 15 of the 17 baselines that had both, by 0.2 to 3.6 %, and the user's requests are not repeats."""
    decode = [row for row in judged if not row["workload"].endswith(stats.READ_SUFFIX)]  # a read cell counts prompt tokens a second: ten times a decode speed, and no headline of one
    owner = [row for row in decode if row["workload"] in OWNER_WORKLOADS]
    return max(owner or decode or judged, key=lambda row: row["new"])


def _reference(rows: list) -> dict | None:
    """The row of the speed that the launcher's calibration is held to: the series' own `w1`, which asks the calibration's prompt, and no other (a prompt is not another prompt: Nano on
    strata-nemochonk says w1 83.6 tok/s and u5 105.2, because code is drafted far better than prose, and a calibration of 84 held to u5 is 0.80 and no sign of a start that is not the
    measured one). None when the series did not evaluate `w1`: the calibration is then recorded and compared with nothing (`_calibration_check`)."""
    return next((row for row in rows if row["judged"] and row["new"] is not None and row["workload"] == CALIBRATION_REFERENCE), None)


def _quick_record(config: dict, job: dict, step: dict, model_id: str, start: dict) -> dict:
    """The record of the launcher's `quick` suite (`bench.json`) that the calibration `job` wrote for the adopted `start` (`step`): the newest of the model and the engine that names this start
    (`launch.start`: the launcher says there which start a calibration was given), written after the job
    started, whose median is the step's. AdoptError when there is none: the launch and the runs of the calibration are then not known."""
    started = job.get("started_at") or 0
    try:
        records = benchdb.BenchDB(config["data_dir"]).records()
    except (OSError, ValueError) as error:
        raise AdoptError("the launcher's bench.json cannot be read: %s" % error) from None
    for record in records:
        median = ((record.get("summary") or {}).get("decode_tok_s") or {}).get("median")
        if (record.get("model_id") == model_id and record.get("engine") == step["engine"] and record.get("suite") == "quick" and (record.get("created_at") or 0) >= started
                and median == step["decode_tok_s"] and (record.get("launch") or {}).get("start") == start):
            return record
    raise AdoptError("the launcher's bench.json has no `quick` record of %s on %s written by the calibration for the adopted start (median %s tok/s, after %s): what the calibration ran is not known"
                     % (model_id, step["engine"], step["decode_tok_s"], started))


def _launcher_run_configs(start: dict, config: dict) -> dict:
    """The run configurations that the launcher wrote for its own start, under the names that `start["run_configs"]` has the planned ones (`state/run/<engine>-<id>.json`: the arm's
    state directory is the launcher's `state_dir`): the file of the engine that the launcher calibrated, the one it rewrites at every start, with the launcher's state directory written
    as the arm's. A file that is not there says so, which no planned file does."""
    state, found = config.get("state_dir"), {}
    for relative in start["run_configs"]:
        text = None
        if state and relative.startswith("state/"):
            try:
                with open(os.path.join(state, relative[len("state/"):]), encoding="utf-8") as handle:
                    text = handle.read()
            except OSError:
                pass
        found[relative] = "(no such file in the launcher's state directory)" if text is None else _normal_file(text.replace(state, ARM_DIR + "/state"), "")
    return found


def _calibrated_launch(record: dict, start: dict, config: dict) -> list:
    """What differs between the launch that the launcher's calibration ran and the planned `start`: the same fields as an arm's (`_differences`), the launcher's own state directory
    standing for the arm's. `launch` of the bench record holds the options the engine was started with, its command line and the variables the launch set; a Strata engine's own
    arguments and variables are in the run configuration that the launcher wrote for that start, which the bench record has no copy of, so it is read from the launcher's state
    directory (`_launcher_run_configs`), once the start has one, and compared with the planned one whole."""
    launch = record.get("launch") or {}
    places = {config.get("state_dir"): ARM_DIR + "/state"} if config.get("state_dir") else {}
    ran = {"options": launch.get("options"), "argv": _words(launch.get("argv") or [], places), "env_set": launch.get("env")}
    fields = ("options", "argv", "env_set")
    if start["run_configs"]:
        ran["run_configs"] = _launcher_run_configs(start, config)
        fields += ("run_configs",)
    return _differences(ran, start, fields)


def _calibration_check(record: dict, reference: dict | None, sid: str) -> dict:
    """What the calibration's median is against the series' figure for the same start (`reference`, the `w1` row of the speed, `_reference`): `{"record", "n", "median", "min", "max",
    "reference": {"workload", "tok_s"}, "ratio", "band", "within", "not_compared"}`. AdoptError below the band: the start that was calibrated is slower than the one that was measured,
    which is not the start the record's figures are of. With no `reference` (the series has no `w1`: the calibration asks that prompt and no other) nothing is compared: `reference`,
    `ratio` and `within` are None and `not_compared` says why, and the band is not applied. `sid` is the series that the speed is of, for the refusal."""
    figures = (record.get("summary") or {}).get("decode_tok_s") or {}
    found = {"record": record.get("id"), "n": figures.get("n"), "median": figures.get("median"), "min": figures.get("min"), "max": figures.get("max"),
             "reference": None, "ratio": None, "band": list(CALIBRATION_BAND), "within": None, "not_compared": None}
    if reference is None:
        found["not_compared"] = ("the speed of series %s has no %s, the prompt that the calibration asks, and the workloads it has are other prompts, which the launcher's engine does at other speeds "
                                 "(code is drafted far better than prose)" % (sid, CALIBRATION_REFERENCE))
        return found
    found.update(reference={"workload": reference["workload"], "tok_s": reference["new"]}, ratio=figures.get("median") / reference["new"])
    found["within"] = CALIBRATION_BAND[0] <= found["ratio"] <= CALIBRATION_BAND[1]
    if found["ratio"] < CALIBRATION_BAND[0]:
        raise AdoptError("the launcher's calibration of the adopted start measured %.1f tok/s, %.2f times the %.1f tok/s that series %s says for %s (below %g): the start that was calibrated "
                         "is not as fast as the one that was measured, so the record's figures are not its figures; find out what differs (the launch was compared and said no difference), "
                         "and measure the start again" % (found["median"], found["ratio"], reference["new"], sid, reference["workload"], CALIBRATION_BAND[0]))
    return found


def _calibration_text(step: dict, choice, check: dict) -> str:
    """The record's line on the launcher's calibration: what the adopted engine (`step`, the only engine measured) did in the launcher's `quick` suite with the adopted options (`check`:
    `_calibration_check`), what that is against the series' figure for the same start, the engine that a start of the model that names none begins (the same) and the engine of the
    launcher's own `choice`, which that start does not use."""
    runs = "%s measured run%s after one warm-up run" % (check["n"], "" if check["n"] == 1 else "s")
    text = ("the launcher measured only the adopted engine `%s`, with the adopted options, in its `quick` suite: one prompt, the text of w1, asked again (%s; record `%s` of its bench.json): "
            "median %.1f tok/s, lowest %.1f, highest %.1f." % (step["engine"], runs, check["record"], check["median"], check["min"], check["max"]))
    if check["reference"] is None:
        text += (" It was not compared with the speed above: %s. Confirm with `w1` among the workloads (`--workloads %s`) to have it compared." % (check["not_compared"], ",".join(workloads.CONFIRM_WORKLOADS)))
    else:
        text += " The speed above says %.1f tok/s for %s of the same start: the calibration is %.2f times it" % (check["reference"]["tok_s"], check["reference"]["workload"], check["ratio"])
        if check["within"]:
            text += ", which agrees (within %g to %g)." % tuple(check["band"])
        else:
            text += (", outside %g to %g: it asks one prompt again and again, so the prompt cache and, for a model whose experts are read from the disk, the page cache flatter it. It is not "
                     "the speed of the user's requests; the table above is." % tuple(check["band"]))
    return text + (" A start of the model that names no engine starts `%s`; the launcher's own choice of engine, which that start does not use, is %s."
                   % (step["engine"], "`%s`" % choice if choice else "none"))


def _machine_text(records: list) -> str:
    """The record's line on the machine the speed was measured on: for the arms it is made of (`[(arm, arm.json)]`), the settings of the machine that `arm.json` kept before the engine started
    (`machine_state`: the kernel, the card's power profile, DPM level, cap and highest clock, the PCIe link, the CPU's governor, energy preference and highest clock, the scheduler, the THP mode; not
    the boot) and the VRAM in use then, the arms that have the same words together. An arm made before `machine_state` was recorded says so."""
    groups = {}
    for name, record in records:
        state = record.get("machine_state")
        said = ("; ".join(("gpu power cap %g W" % value) if key == "gpu_power_cap_w" else "%s %s" % (key.replace("_", " "), value) for key, value in state.items()
                          if key != "boot_id" and value is not None) if isinstance(state, dict) else "no machine state was recorded (the arm is older than the record of it)")
        before = record.get("vram_before")
        said += "; %s of VRAM in use before the start" % ("%.0f MiB" % (before / 2 ** 20) if isinstance(before, (int, float)) else "no figure")
        groups.setdefault(said, []).append(name)
    return " | ".join("arm%s %s: %s" % ("" if len(names) == 1 else "s", ", ".join("`%s`" % name for name in names), said) for said, names in groups.items()) + "."


def _launch_text(speed: dict, start: dict, quick_id, isolated: dict | None = None, config_patch: dict | None = None, carried: dict | None = None) -> str:
    """The record's line on the launch: the speed above is of the arms (`speed["records"]`) that ran the same start as the one adopted, compared field by field, and the launcher's own start for the
    calibration (`quick_id`, the id of its bench record) was compared with it, each as far as it was: the arms on the options, the command line, the variables, the identity of the binary and of the
    server's files and the run configuration; the calibration on the options, the command line, the variables and, for an engine that has one, the run configuration that the launcher wrote for its
    start (`_calibrated_launch`), and not on an identity, which its bench record has not. The `config_patch` of the start is said with its keys and values and with where it is, and so is what
    the arm carried (`carried`: its patch whole) and the start has not, because the launcher's configuration holds it: the start depends on that configuration and not only on the registry."""
    names = ", ".join("`%s`" % name for name, _ in speed["records"])
    identity = "engine binary `%s`" % start["binary_sha256"][:12] + (", server files `%s`" % start["server_sha256"][:12] if start["server_sha256"] else "")
    variables = ", ".join("%s=%s" % (key, value) for key, value in sorted(start["env_set"].items()) if value is not None) or "none"
    same = ["the options", "the command line (the port and the directory of the arm left out)", "the variables"]
    calibrated = list(same)
    same += ["the identity of the binary"] + (["of the server's files"] if start["server_sha256"] else []) + (["the run configuration"] if start["run_configs"] else [])
    if start["run_configs"]:
        calibrated.append("the run configuration that the launcher wrote for its own start (%s, read from its state directory)" % ", ".join("`<state>/%s`" % name[len("state/"):] if name.startswith("state/") else "`%s`" % name
                                                                                                                                             for name in start["run_configs"]))
    text = ("the start as the launcher builds it now (%s; options %s; variables set: %s) was compared with the launch that the arm%s %s of series `%s` ran: %s are the same; and with the launch "
            "of the calibration (record `%s` of the launcher's bench.json, which has no identity of the binary): %s are the same."
            % (identity, json.dumps(start["options"], sort_keys=True), variables, "" if len(speed["records"]) == 1 else "s", names, speed["sid"], ", ".join(same), quick_id, ", ".join(calibrated)))
    if isolated:
        text += (" The arms ran with %s, which overgear's arms name so that a run does not depend on an earlier one. The adopted start does not name it, and the launcher gives the engine the same "
                 "value for a start that names none: the engine's flag was compared with the rest, and only the option's name was left out of the calibration's options."
                 % ", ".join("`%s` `%s`" % item for item in isolated.items()))
    if config_patch:
        text += (" The start has a configuration change of its engine, %s, which is `config_patch` of `options.start` in the registry: the launcher lays it over its configuration for the starts of this "
                 "model alone, so no other model changes and ~/.config/firemine/config.json is as it was." % _say_leaves(arms.patch_leaves(config_patch)))
    held = [leaf for leaf in arms.patch_leaves(carried or {}) if leaf not in arms.patch_leaves(config_patch or {})]
    if held:
        text += (" The arm carried a configuration change, %s, which the launcher's configuration (~/.config/firemine/config.json) holds: the start depends on that configuration and not only on "
                 "the start options of the registry, this adoption does not write it, and a configuration that loses it starts an engine that is not the one that was measured." % _say_leaves(held))
    return text


def _quant_text(campaign: Campaign, model: dict, engine: str) -> str:
    """The record's cell for the quantization: what the name of the file says and what its header says (`arms.quant_readings`), the campaign's, the tensors by size, and the tensors that
    the adopted `engine` serves in another type than the file holds (the intake's row of that engine, `phases.requantized`: strata-q4 serves BF16 matrices as Q8_0). The campaign's
    `Y` is either reading (`arms.quant_matches`), and for a split file that is not the one that says what the tensors are: the header of the first shard of unsloth's
    `...-UD-IQ1_S-00001-of-00005.gguf` says Q8_0, and its tensors are IQ4_NL, IQ1_S and IQ2_XXS."""
    readings = arms.quant_readings(model.get("file_type"), quantword.quant_of(model["path"]))
    sizes = sorted(((name, size) for name, size in (model.get("formats") or {}).items() if isinstance(size, (int, float)) and size >= 5e7), key=lambda item: -item[1])
    tensors = "; the tensors by size: %s" % ", ".join("%s %.1f GB" % (name, size / 1e9) for name, size in sizes) if sizes else ""
    served = (model.get("requantized") or {}).get(engine)
    another = ("; the engine %s serves %d %s tensors of the file (%.1f GiB) as %s (%s), and nothing measures the difference: whether that is acceptable is the user's decision"
               % (engine, served["tensors"], served["from"], served["bytes"] / 2**30, served["to"], served["rule"])) if served else ""
    return "%s; the campaign's quantization is %s%s%s" % (readings, campaign.state["invariants"]["quant"], tensors, another)


# ------------------------------------------------------------------ an adoption that takes the place of another

@contextlib.contextmanager
def _loop_held(campaign: Campaign):
    """Hold the lock of the campaign's loop (`improve.only_one`) for the body of the `with`: an adoption says where the loop goes on from (`improve.stand_at`), and nothing may change that document meanwhile. A campaign with no loop has
    nothing to hold. AdoptError, with nothing changed, while the loop runs, and for a document that cannot be read."""
    from overgear import improve  # here: improve imports this module

    slug, directory = campaign.state["slug"], improve._directory(campaign)
    with contextlib.ExitStack() as held:
        try:
            looped = improve.load(directory) is not None
        except improve.ImproveError as error:
            raise AdoptError(str(error)) from None
        if looped:
            try:
                held.enter_context(improve.only_one(directory, slug))
            except improve.ImproveError:
                raise AdoptError("%s is not adopted while its loop runs; `scripts/overgear improve %s --stop` ends it after its step" % (slug, slug)) from None
        yield


def _replaceable(campaign: Campaign) -> dict:
    """The report of the adoption that `--again` takes the place of. AdoptError when the campaign has made none, while a job of it runs, and for a first adoption that was cut and that a person closed over."""
    slug, status, path = campaign.state["slug"], campaign.phase_status("adopt"), _previous_file(campaign)
    if status != "done":
        raise AdoptError("--again takes the place of an adoption, and campaign %s has made none (its phase adopt is %s): next is %s" % (slug, status, campaign.next_step()))
    job = campaign.running_job()
    if job:
        raise AdoptError("job %s of the campaign runs, and an adoption moves what it reads: scripts/overgear wait %s %s" % (job, slug, job))
    if os.path.exists(path):  # `_after_a_cut` took up every other one
        raise AdoptError("%s is of a first adoption that was cut and whose phase a person closed then: what it left in the launcher's registry and in %s is theirs to look at; move the file away when that is settled, then adopt again"
                         % (path, RECORD_FILE))
    return _read_json(report_files(campaign)[0], "an adoption writes it, and --again reads from it what start gives its place")


def _taken(campaign: Campaign, config: dict, registry, spec, start: dict, adopted: dict, start_launch: dict, arm_path: str, root: str = "/") -> dict:
    """What the arm `spec`, whose `start` the registry is to have, takes the place of: `{"was": that start, "kept": what the loop stands at (`improve.standing`), None when that is another arm, "judged": `judged_from`}`.

    The start that the launcher has for the model says it. The arm's own, which somebody wrote by hand: the record is of the start that the loop began with, else of the arm that the campaign adopted (`adopted`). Another one: that start,
    when the campaign adopted it or has a series that judged the arm in its place. AdoptError for any other, which nobody measured beside this arm; when the campaign adopted this start already; and when no series judged the arm in that
    start's place on the engine as it is now."""
    from overgear import improve  # here: improve imports this module

    slug, model_id, has = campaign.state["slug"], spec.model_id, start_of(registry, spec.model_id)
    if has is None:
        raise AdoptError("the launcher has no start for %s any more (somebody took it out of its registry), so arm %s takes no start's place: take the arm through a new campaign (scripts/overgear new), whose first adoption writes one"
                         % (model_id, spec.name))
    try:
        kept = improve.standing(campaign, config, root)
    except improve.ImproveError as error:
        raise AdoptError(str(error)) from None
    if kept is not None and not (kept["arm"].name == spec.name and all(getattr(kept["arm"], field) == getattr(spec, field) for field in ARM_FIELDS)):
        kept = None
    ours, first = plain_start(config, has) == plain_start(config, start), plain_start(config, adopted["start"])
    if ours and first == plain_start(config, start):
        raise AdoptError("campaign %s adopted this start already (%s), and the launcher has it: there is nothing to adopt again" % (slug, adopted["record_heading"].lstrip("# ")))
    was = plain_start(config, kept["start"] if kept else arm_of(adopted)) if ours else has
    judged = judged_from(campaign, config, spec, was, kept, start_launch)
    if not ours and plain_start(config, has) != first and not judged["began"]:
        raise AdoptError("arm %s (%s) is not adopted: the launcher starts %s with %s, which this campaign neither adopted nor measured; compare them first: scripts/overgear improve %s --base <the arm.json of that start>"
                         % (spec.name, json.dumps(start, sort_keys=True), model_id, json.dumps(has, sort_keys=True), slug))
    if judged["newest"] is None:
        why = ["series %s judged an arm of that name whose fields differ from the arm file's (%s)" % (sid, ", ".join(fields)) for sid, fields in judged["found"]["differing"]]
        why += ["series %s: %s" % (sid, "; ".join(problems)) for sid, side, problems in judged["found"]["drifted"] if side == "new"]
        raise AdoptError("no finished A-B-B-A series of campaign %s judged arm %s, on the engine as it is now, in the place of the start %s%s: judge the two (scripts/overgear series new %s <sid> --abba <the arm.json of that start> %s "
                         "--workloads %s, then scripts/overgear run %s -- series run %s <sid>), then adopt again"
                         % (slug, spec.name, json.dumps(was, sort_keys=True), " (%s)" % "; ".join(why) if why else "", slug, arm_path, ",".join(workloads.confirm_set(campaign.state["invariants"]["context"])), slug, slug))
    return {"was": was, "kept": kept, "judged": judged}


def _again_speed(campaign: Campaign, taken: dict) -> dict:
    """The speed evidence of an arm that takes the place of a start (`_taken`): the series that judged it on the engine of now (`_confirm_speed`), whose text says first which start gives its place and by which series, and whose table has
    after it those of the series before in the chain, each made with the engine as it was then. `was` has, for each workload, the old side's figure in the first of them that has one: what the start that gives its place did."""
    chain, newest = taken["judged"]["chain"], taken["judged"]["newest"]
    speed, sids = _confirm_speed([newest]), chain if newest["sid"] in chain else [newest["sid"]]
    finished, before = {sid: (directory, planned, result) for sid, directory, planned, result, _ in _series_results(campaign)}, []
    for sid in sids[:-1]:
        try:
            directory, planned, result = finished[sid]
            before.append((sid, directory, _rows(result["compare"][0], directory, planned["compare"][0]["old"], planned["compare"][0]["new"])))
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
            raise AdoptError("series %s, by which the loop came to this arm, has no result that can be read (%s): judge the arm once more against the start that gives its place" % (sid, repr(error))) from None
    was = {}
    for row in [row for _, _, rows in before for row in rows] + speed["rows"]:
        if row["old"] is not None:
            was.setdefault(row["workload"], row["old"])
    text = "It takes the place of `%s`, by series %s. %s" % (json.dumps(taken["was"], sort_keys=True), ", ".join("`%s`" % sid for sid in sids), speed["text"])
    if before:
        text += " The table after the first is" if len(before) == 1 else " The tables after the first are"
        text += " of the series that led to it, each with the engine as it was then."
    tables = [speed["table"]] + ["Series `%s` (`%s`):\n\n%s" % (sid, _tilde(os.path.join(directory, "RESULT.md")), _table(rows)) for sid, directory, rows in before]
    return {**speed, "text": text, "table": "\n\n".join(tables), "was": was}


def _again_numerics(campaign: Campaign, config: dict, spec, taken: dict, root: str, note) -> str | None:
    """The record's line on the numbers of an arm that takes the place of a start, when it is the loop that proved them: what `improve.standing` says of them, and for strata-nemochonk the record of the trial that passed. None for an arm
    that only an A-B-B-A judged: the campaign's own record is read then, as at a first adoption. AdoptError, with the commands of what is missing, for numbers that are not proved."""
    kept = taken["kept"]
    if kept is None or not (taken["judged"]["chain"] or spec.engine == ncnumerics.ENGINE):  # llama.cpp's proofs are of the changes since the loop's start; the check of strata-nemochonk is of the whole arm
        return None
    if not kept["enough"]:
        raise AdoptError("arm %s is not adopted yet. %s %s" % (spec.name, kept["says"], kept["left"]))
    if spec.engine != ncnumerics.ENGINE:
        return kept["says"]
    record = ncnumerics.made_record(campaign, config, kept["trial"], root, note)
    if record is None or not record["passed"]:  # `standing` read it a moment ago
        raise AdoptError("the trial %s, which proved the numbers of arm %s, cannot be read any more: run the command again" % (kept["trial"], spec.name))
    return ncnumerics.record_line(record)


# ------------------------------------------------------------------ the record

def template_anchor(template: str, source: str = TEMPLATE) -> str:
    """The heading that the template says the record goes before: its first line, `<!-- anchor: ## <heading> -->`. `source` is the template's file, for the refusal."""
    found = _ANCHOR.fullmatch(template.splitlines()[0]) if template.strip() else None
    if not found:
        raise AdoptError("%s does not start with `<!-- anchor: ## <heading> -->`" % source)
    return found.group(1)


def render(template: str, values: dict, fields: tuple = RECORD_FIELDS, source: str = TEMPLATE) -> str:
    """The template without its anchor line, every `{{field}}` replaced by the text in `values`. `fields` are the names the template may use and `source` is its file (a pin bump's
    record has a template and fields of its own)."""
    body = template.split("\n", 1)[1] if "\n" in template else ""
    unknown = sorted(set(_FIELD.findall(body)) - set(fields))
    if unknown:
        raise AdoptError("%s has the fields %s, which the record does not fill" % (source, ", ".join(unknown)))
    return _FIELD.sub(lambda found: str(values[found.group(1)]), body)


# ------------------------------------------------------------------ the phase

def _wait_while_calibrating(config: dict, note) -> None:
    """Wait for the launcher to come to the end of a calibration: an adoption that was killed leaves it at its own, and it refuses another one meanwhile."""
    url, api_key, deadline, said = launcher.launcher_url(config), config.get("api_key"), time.monotonic() + launcher.CALIBRATE_WAIT_S, False
    while ((launcher._status(url, api_key) or {}).get("calibration") or {}).get("state") == "running" and time.monotonic() < deadline:
        if not said:
            note("the launcher is at a calibration that began earlier: waiting for it to end")
            said = True
        time.sleep(launcher.CALIBRATE_POLL_S)


@contextlib.contextmanager
def _held(config: dict, model_id: str, slug: str, arm_path: str, note, again: bool = False):
    """Hold the launcher for the body of the `with`, and yield the reservation (`launcher.Hold`). The launcher ends a calibration with its engine stopped, and a `/v1` request that names the model would load it at that moment with the
    start that the registry has still: under a reservation the request waits. A reservation stops the engine that runs, and that one may be the model that drives this session, so an engine that runs is an
    AdoptError before the launcher is asked for anything: the driver stops it and adopts in one shell call (`scripts/firemine stop && scripts/overgear adopt ...`, no request of its own between the two). The stop answers at
    once and leaves the engine `stopping`: `adopt` waited for it to be down before it planned the start (`launcher.wait_while_stopping`). `LauncherError` (`not_reachable`) when there is no launcher to hold."""
    url, api_key = launcher.launcher_url(config), config.get("api_key")
    running = launcher.running_model(url, api_key)
    if running is not None:
        raise AdoptError("%s is loaded, or loading: an engine runs at the launcher, and a calibration needs the card; adopt does not stop it, because it may be the model that drives this session, "
                         "whose next request would load it again: stop it and adopt in one shell call, `scripts/firemine stop && scripts/overgear adopt %s %s--arm %s` "
                         "(the stop also ends a picture, a clip or a benchmark that the engine is at: wait for the end of that first)"
                         % (running, slug, "--again " if again else "", arm_path))
    # Not the command line, which is the step of the GPU lock: the user's words can be in it, and the launcher takes a reason of 200 characters.
    with launcher.reservation(url, "overgear", "adopt of %s" % slug, note=note, api_key=api_key) as rid:
        if rid is None:
            raise launcher.LauncherError(0, "not_reachable", "the launcher at %s gave no reservation of the GPU (is it running?): %s cannot be calibrated" % (url, model_id))
        yield rid


def _calibrate(config: dict, model_id: str, start: dict, rid: str, note) -> dict:
    """The launcher's calibration job of the model with the start that is adopted, under the reservation `rid`. The launcher measures that start, whatever it had measured before and whatever start the registry has, and starts
    nothing after it. A job that the launcher ends `failed` is the `job` of the `LauncherError` (`calibration_failed`)."""
    try:
        return launcher.calibrate(launcher.launcher_url(config), config.get("api_key"), model_id, start, note=note, rid=rid)
    except launcher.LauncherError as error:
        if error.code != "bad_request":
            raise
        raise AdoptError(str(error) + RESTART) from None  # a launcher that still runs the code from before a calibration took a start


def _pictures_wait(url: str, api_key: str | None) -> bool:
    """Whether pictures or clips wait in the launcher's queue for the card. The launcher refuses anybody a start beside them (`MediaJobs.busy_model`) but the holder of its reservation, who has to look. A queue that waits for its user
    keeps no model out. False also when the launcher does not say: the start that is asked for next says what is wrong with it."""
    try:
        status, found = launcher._exchange(urllib.request.Request(url + "/api/media/jobs", method="GET"), api_key, launcher.CALL_TIMEOUT_S)
    except OSError:
        return False
    seen = found if status == 200 and isinstance(found, dict) else {}
    return bool(seen.get("queue")) and not (seen.get("paused") or {}).get("owner")


def _serve(config: dict, model_id: str, rid: str, release, note) -> None:
    """Have the launcher start the model, which begins the start that was adopted, and wait until it is ready. The start is asked for under the reservation `rid`, and `release` ends that when the launcher has begun the model: a request
    that waited finds it loading then, and waits for it. One that is let in before plans a start of its own, for some 20 ms, and when this start came in between, a client that had waited for the whole adoption was told 409 `engine_busy`.
    A reservation that the launcher dropped since the registry was written is not named, because its id stands for nothing (404): the start is anybody's then, and a request may have had the model started already, with that same start.
    The adoption is whole by now: what keeps the model from being loaded is said, and is no failure of it. The launcher is let go whatever becomes of the start."""
    url, api_key, refused = launcher.launcher_url(config), config.get("api_key"), []

    def settled() -> bool:  # asked when the launcher is busy
        if launcher.running_model(url, api_key) != model_id:
            refused.append("the launcher is at something else")
        return bool(refused) or launcher.ready_model(url, api_key) == model_id

    if _pictures_wait(url, api_key):
        refused.append("pictures or clips wait in the launcher's queue, and they go first")
    else:
        try:
            launcher.start_model(url, api_key, model_id, {}, wait_s=launcher.load_wait_s(config), on_accepted=release, on_busy=settled, rid=None if launcher.confirm(rid) else rid)
        except launcher.LauncherError as error:
            refused.append(str(error))
    release()
    note("%s: %s is not loaded now, and a request that names %s starts it with the start that was adopted" % (refused[0], model_id, model_id) if refused
         else "the launcher serves %s with the start that was adopted" % model_id)


def adopt(slug: str, arm_path: str, config: dict, repo: str = trees.REPO_ROOT, note=print, root: str = "/", engine_numerics_ok: str | None = None,
          engine_numerics_of: str | None = None, again: bool = False, serve: bool = True) -> dict:
    """Phase 10. Adopt the arm in `arm_path` for campaign `slug`; return the document of `ADOPT.json`: `{"arm": {"file", "name", "model_id", "engine", "options", "sampled", "config_patch" (the arm's, whole; None when it had none)}, "start":
    {"engine", "options", "config_patch" (what the launcher's configuration did not hold of the arm's; None for none)} (what this adoption calibrated, and then wrote in the registry for the model: a later `set_start` does not change this file), "launch": {"sid", "arms", "launch" (`_plan_start`)},
    "calibration": {"choice", "engines": [{"engine", "state", "decode_tok_s"}], "quick" (`_calibration_check`)},
    "record_heading", "recipe" (the recipe file that went into the commit, relative to the repository; None when the campaign had nothing to learn), "engine_numerics_ok" (the user's
    words, verbatim, that accepted an engine's numerics record that did not pass; None when none were given), "engine_numerics_of" (the time at which that record was made, which the
    words were given for; None when none were given), "again" (whether this adoption took the place of another), "was" (the start that gave its place, None for a first adoption), "commit" (the 40 digits)}`.

    The steps are those of the module's text. Everything that can refuse does so before anything is written: a phase that is closed or an earlier phase that is open, an intake that is
    skipped, a calibration that the machine went off with (`powerlog.PowerOffError`), an arm that is refused, a repository that is not one or whose record file is not clean (or lacks the anchor, or has the record already), a model that is not registered, a
    campaign file that is missing, an engine that is still stopping, a start that the launcher could not build, an arm that no series judged and the baseline did not measure with the launch
    of the start as it is now, a numerics report that does not gate it or was made on another launch or of another arm, a cookbook that fails (but for having nothing to learn), a recipe file that is not
    clean. After the phase has started a failure puts back what was done (a calibration that is not the start's too: another launch than the one compared, a figure below 0.9 times the series').
    An adoption that was cut is brought to its end first of all, whatever comes of this call (`_after_a_cut`); when that end is the adoption of this arm, it is what this call returns.
    `repo` is the repository to write the record in and commit to (`trees.REPO_ROOT`; the commit is local, nothing is pushed), `note` where the progress goes and, last, the line for the
    user, `root` the root of the sysfs and procfs that the matrix reads the machine from ("/" on the machine).

    `engine_numerics_ok` is the user's own words (`--engine-numerics-ok`, as `quality --not-abliterated-ok`): they accept the numerics record of strata-nemochonk that did not pass by its
    figures alone (`ncnumerics.require`), and are written in the record and in `ADOPT.json` as they were given. They are refused with `again` for an arm whose numbers the loop proved, when empty, for an arm of another engine, which nothing
    reads them for, and for a record that passed, so that a record never carries words that decided nothing; no other refusal of the record is lifted by them. Words are about a record:
    `engine_numerics_of` (`--engine-numerics-of`) is the time at which the record that the user read was made (the `made` of its `ENGINE-NUMERICS.json`, which `ENGINE-NUMERICS.md` and the
    refusal print), the words need it, and a record that was made at another time is refused with its figures, so that the user is asked again with them.

    `again` (`--again`) is for a campaign that has adopted: the arm takes the place of the start that the launcher has (`_taken`), with the same steps, and the phase stays as it is. An adoption of either kind is refused while the campaign's
    loop runs, and the loop goes on from what was adopted (`_loop_held`, `_conclude`).

    Without `serve` (`--not-loaded`) the launcher does not start the model at the end, and the card is free when the command ends: for a night, which goes on with something else."""
    if engine_numerics_ok is not None and not engine_numerics_ok.strip():
        raise AdoptError("--engine-numerics-ok takes the user's own words, got none")
    if engine_numerics_of is not None and engine_numerics_ok is None:
        raise AdoptError("--engine-numerics-of says which record the user's words (--engine-numerics-ok) were given for, and there are no words: give both, or none")
    if engine_numerics_of is not None and not engine_numerics_of.strip():
        raise AdoptError("--engine-numerics-of takes the time at which the record that the user read was made, got none")
    campaign = Campaign.open(paths.campaign_root(), slug)
    with _loop_held(campaign):
        return _adopt(campaign, arm_path, config, repo, note, root, engine_numerics_ok, engine_numerics_of, again, serve)


def _adopt(campaign: Campaign, arm_path: str, config: dict, repo: str, note, root: str, engine_numerics_ok: str | None, engine_numerics_of: str | None, again: bool, serve: bool) -> dict:
    """The steps of `adopt`, while the campaign's loop is held."""
    slug, registry = campaign.state["slug"], firemine_registry.Registry(config["data_dir"])
    ended = _after_a_cut(campaign, config, registry, repo, note)
    if ended is not None:
        arm = _arm(arm_path, ended["arm"]["model_id"])
        if all(getattr(arm, key) == value for key, value in ended["arm"].items() if key != "file"):
            return ended
    adopted = _replaceable(campaign) if again else None
    if not again:
        campaign.require_startable("adopt")
        problem = campaign.closing_problem("adopt", True)  # what `decide` would refuse at the end (a job of the campaign that runs) is refused now: after the commit and the calibration it would leave the phase running
        if problem:
            raise AdoptError("adopt would not be able to decide its phase after the calibration and the commit: %s; nothing was done" % problem)
    powerlog.guard(series.command_line())  # the step of the calibration's hold (`series.gpu_lock`), which would refuse it with the phase started already
    model = _intake(campaign)
    spec = _arm(arm_path, model["id"])
    # What the registry will hold: the arm with the part of its `config_patch` that the launcher's configuration does not hold, for an arm of any engine. The start and the engine's numerics
    # record are planned with it; the arm file, its patch whole, is what the series are matched with (`ARM_FIELDS`).
    start_spec = ncnumerics.start_arm(config, spec)
    if spec.engine != ncnumerics.ENGINE and engine_numerics_ok is not None:
        raise AdoptError("--engine-numerics-ok is for an arm of %s, and arm %s runs %s: nothing reads the user's words there" % (ncnumerics.ENGINE, spec.name, spec.engine))
    with open(TEMPLATE, encoding="utf-8") as handle:
        template = handle.read()
    anchor, date, (done, deed, said) = template_anchor(template), _today(), FASTER if again else INSTALLED
    heading = "## %s %s by overgear (%s)" % (model["name"], done, date)
    if again:
        heading = _free_heading(repo, heading)
    original = _record_file(repo, anchor, heading)
    entry = registry.get(model["id"])
    if entry is None or entry.get("error"):
        raise AdoptError("%s is not registered (or the registry cannot read it): run scripts/overgear intake %s" % (model["id"], slug))
    extra = _repo_files(campaign, repo)
    # Quality is of the model's file, and only its start changes: the record that has it is named, and the report is not read (one of 17 December has not all that a record says today).
    quality_text = "the file is the one adopted in \"%s\", with the quality written there." % adopted["record_heading"].lstrip("# ") if again else _quality_text(campaign)
    _wait_while_calibrating(config, note)
    launcher.wait_while_stopping(launcher.launcher_url(config), config.get("api_key"), note)  # the matrix reads the memory that is free: plan the start with the engine of the session gone
    start, start_launch, taken, numerics_text = {"engine": spec.engine, "options": dict(spec.options), "config_patch": start_spec.config_patch}, None, None, None
    if again:
        start_launch = _plan_start(start_spec, config, root, campaign.state["invariants"])
        taken = _taken(campaign, config, registry, spec, start, adopted, start_launch, arm_path, root)
        numerics_text = _again_numerics(campaign, config, spec, taken, root, note)
        if numerics_text is not None and engine_numerics_ok is not None:
            raise AdoptError("--engine-numerics-ok is for the campaign's own record, and the numbers of arm %s are proved by the trial %s of its loop, which passed: there is nothing for the user to accept" % (spec.name, taken["kept"]["trial"]))
    if numerics_text is None and spec.engine == ncnumerics.ENGINE:  # an engine that was read, not vouched for: its distributions must have been compared with the reference (overgear.ncnumerics)
        try:
            numerics_text = ncnumerics.record_line(ncnumerics.require(campaign, config, start_spec, engine_numerics_ok, engine_numerics_of, root))
        except ncnumerics.NcNumericsError as error:
            raise AdoptError(str(error)) from None
    start_launch = start_launch or _plan_start(start_spec, config, root, campaign.state["invariants"])
    speed = _again_speed(campaign, taken) if again else _speed(campaign, spec, start_launch)
    sid, rows = speed["sid"], speed["rows"]
    judged = [row for row in rows if row["judged"] and row["new"] is not None]
    if not judged:
        raise AdoptError("series %s has no workload that was evaluated with a speed of %s (%s)" % (sid, speed["what"], "; ".join("%s: %s" % (row["workload"], row["word"]) for row in rows) or "no timed run"))
    if speed["compared"]:  # an A-B-B-A made a verdict of the arm: the decision rule of the campaign (procedure/08-confirm.md) applies to its words, as to a variant's numerics in a batch
        problem = stats.decision_problem({row["workload"]: str(row["word"]).split(" (")[0] for row in rows})
        if problem:
            raise AdoptError("series %s is an A-B-B-A that judged arm %s as its new side, and it does not keep the arm under the decision rule of the campaign (overgear/docs/procedure/08-confirm.md: keep a change "
                             "only when the verdict is `faster` on `u2` or `u5`, or on a prompt reading, and `slower` on none): %s; %s"
                             % (sid, spec.name, problem, "judge it again if the cause is gone, else the start that the launcher has stays" if again else
                                "confirm it again if the cause is gone, or adopt the arm of the baseline instead (its winner has no old side, and the record says so)"))
    # What is faster is what an adoption that takes another's place is told by: a change that reads prompts faster and leaves the decode as it was has a decode speed that says nothing of it.
    best = _headline([row for row in judged if row["word"].split(" (")[0] == stats.FASTER] if again else judged)
    if numerics_text is None:
        numerics_text = _numerics_text(campaign, spec, start_launch)
    fastest = "%s %.1f tok/s" % (_named(best), best["new"])
    headline, subject = "%s: %s" % (model["name"], fastest), "docs(models): %s %s by overgear, %s" % (model["name"], done, fastest)
    said = "%s %s" % (said, headline)
    if again:  # the user reads it: in his language, and with what the start of before did
        said = "%s (prima %.1f)" % (said.replace(" (prompt reading)", " (lettura dei prompt)"), speed["was"][best["workload"]])
    try:
        # The recipe teaches the whole change that the start depends on, whichever part of it this machine's configuration holds.
        recipe_key, lesson = cookbook.entry_of(campaign, spec.engine, adopted={**start, "config_patch": json.loads(json.dumps(spec.config_patch))}, note=note, repo=repo)
    except cookbook.RecipeError:  # the recipe that is there cannot be read: refused now, not after the launcher calibrated
        raise
    except cookbook.CookbookError as error:  # nothing to learn: the adoption is what it was before the cookbook
        recipe_key, lesson, recipe_file, recipe_line = None, None, None, "recipe: none, %s" % error
    else:
        recipe_file = cookbook.path_of(recipe_key)
        _require_clean(repo, recipe_file, "recipe")
        recipe_line = "recipe: %s, what campaign %s learned, committed with the record" % (recipe_file, slug)
    committed = [RECORD_FILE] + extra + ([recipe_file] if recipe_file else [])

    if not again:
        campaign.start_phase("adopt")
    os.makedirs(adopt_dir(campaign), exist_ok=True)
    if os.path.exists(_previous_file(campaign)):  # `_after_a_cut` left none
        raise AdoptError("the adoption of %s is being made by another process, which began a moment ago (%s): wait for it to end" % (slug, _previous_file(campaign)))
    calibration_file = report_files(campaign)[1]
    names = ("%s-%d.json" % (os.path.splitext(REPORT_FILE)[0], number) for number in itertools.count(1))
    marked = {"again": True, "arm": os.path.abspath(arm_path), "replaced": next(name for name in names if not os.path.exists(os.path.join(adopt_dir(campaign), name)))} if again else {}
    _mark(campaign, **marked)
    kept = None  # what a failure has to take back, from just before the registry is changed
    # The GPU lock and then the reservation, the order of every hold of overgear (`series.hold_gpu`). The reservation is held until everything is written and the launcher has begun the model, or everything is taken back: its
    # end lets a request in. The lock is held until the model is loaded, because what waits for it may start an engine of its own.
    lock, hold = contextlib.ExitStack(), contextlib.ExitStack()
    try:
        lock.enter_context(series.gpu_lock(note, campaign=slug))
        rid = hold.enter_context(_held(config, model["id"], slug, arm_path, note, again))
        try:
            job = _calibrate(config, model["id"], start, rid, note)
        except launcher.LauncherError as error:
            if error.job is not None:
                fsio.write_json(calibration_file, error.job)
            raise
        fsio.write_json(calibration_file, job)
        step = _adopted_step(job, start)  # the adopted engine must be measured with the adopted options
        quick = _quick_record(config, job, step, model["id"], start)
        launcher_start, isolated = _launcher_view(start_launch, spec)
        differing = _calibrated_launch(quick, launcher_start, config)
        if differing:
            raise AdoptError("the launcher's calibration ran another launch than the start as it would build it now, which the speed was checked against (%s): its record is `%s` in bench.json%s"
                             # The words of the configuration and of the start's `config_patch` are in these three, as the engine takes them.
                             % ("; ".join(differing), quick.get("id"), RESTART if any(each.startswith(("argv", "env_set", "run_configs")) for each in differing) else ""))
        check = _calibration_check(quick, _reference(rows), sid)
        record = render(template, {
            "heading": heading, "deed": deed, "date": date, "slug": slug, "dossier": _tilde(campaign.dir), "name": model["name"], "model_id": model["id"], "file": _tilde(model["path"]),
            "quant": _quant_text(campaign, model, spec.engine), "context": campaign.state["invariants"]["context"], "engine": spec.engine,
            "options": json.dumps(spec.options, sort_keys=True), "patch": ", configuration change `%s`" % json.dumps(start["config_patch"], sort_keys=True) if start["config_patch"] else "",
            "quality": quality_text, "speed": speed["text"], "speed_table": speed["table"], "machine": _machine_text(speed["records"]),
            "launch": _launch_text(speed, start_launch, quick.get("id"), isolated, start["config_patch"], spec.config_patch), "numerics": numerics_text,
            "calibration": _calibration_text(step, job.get("choice"), check)})
        if _read_record(repo) != original:  # the user worked in it during the calibration, which can take a long time
            raise AdoptError("%s changed while the launcher calibrated the model: nothing of the record is written; run the command again" % RECORD_FILE)
        texts = {RECORD_FILE: _insert(original, anchor, record)}
        if recipe_file:
            _require_clean(repo, recipe_file, "recipe", late=True)  # and in the recipe file, which is replaced whole
            texts[recipe_file] = _recipe_text(repo, recipe_file, recipe_key, lesson)
        report = {"arm": {"file": os.path.abspath(arm_path), "name": spec.name, "model_id": spec.model_id, "engine": spec.engine, "options": spec.options, "sampled": spec.sampled,
                          "config_patch": spec.config_patch},
                  "start": start, "launch": {"sid": sid, "arms": [name for name, _ in speed["records"]], "launch": start_launch, "isolated": isolated},
                  "calibration": {"choice": job.get("choice"), "engines": [{key: step.get(key) for key in ("engine", "state", "decode_tok_s")} for step in job.get("engines") or []], "quick": check},
                  "record_heading": heading, "recipe": recipe_file, "engine_numerics_ok": engine_numerics_ok, "engine_numerics_of": engine_numerics_of, "again": again, "was": taken["was"] if again else None}
        kept = {**marked, "start": start_of(registry, model["id"]), "head": _git(repo, "rev-parse", "HEAD").stdout.strip(), "files": {relative: hashlib.sha256(texts[relative].encode("utf-8")).hexdigest() if relative in texts else None for relative in committed},
                "report": report, "headline": headline, "said": said, "recipe": recipe_line}
        _mark(campaign, **kept)
        if not again or plain_start(config, kept["start"]) != plain_start(config, start):  # the arm's own start, written by hand, is there already
            registry.set_start(model["id"], start)
        launcher.confirm(rid)
        launcher.check_held(rid)  # a launcher that dropped it may have loaded the model for a request, with the start that it had
        for relative, text in texts.items():
            os.makedirs(os.path.dirname(os.path.join(repo, relative)), exist_ok=True)
            fsio.write_text(os.path.join(repo, relative), text)
        commit = _commit(repo, committed, subject)
        doc = _conclude(campaign, config, kept, commit)
    except BaseException:
        if kept is None or not _recorded(repo, heading, slug):  # a signal can come between the commit and here: the model is adopted then, and the next run writes the rest (`_after_a_cut`)
            _take_back(campaign, registry, repo, kept)
        raise
    else:
        if serve:
            _serve(config, model["id"], rid, hold.close, note)
    finally:
        hold.close()
        lock.close()
    note(recipe_line)
    _say_adopted(said, commit, note)
    return doc


# ------------------------------------------------------------------ the command

def _cmd_adopt(args) -> int:
    refuse_under_executor("adopt")  # the first line: the arm file is not even read
    with jobs.sigterm_unwinds():  # a kill leaves the GPU lock
        adopt(args.slug, args.arm, firemine_config.load(), repo=trees.REPO_ROOT, note=_say, engine_numerics_ok=args.engine_numerics_ok, engine_numerics_of=args.engine_numerics_of, again=args.again,
              serve=not args.not_loaded)
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    for path in report_files(campaign):
        print("file: %s" % path)
    print("next: %s" % campaign.next_step())
    return 0


def register(subparsers) -> None:
    adopt_ = cli.add_command(subparsers, "adopt", "phase 10: adopt the chosen arm (the confirmed one, else the baseline's): the launcher's calibration of its start, the start in the registry, the record in docs/amd-rdna3.md "
                                                  "and one local commit", cli.guarded(_cmd_adopt, ERRORS))
    adopt_.add_argument("slug")
    adopt_.add_argument("--arm", required=True, metavar="arm.json", help="the arm to adopt, a JSON object with the fields of an ArmSpec (not its workloads): the arm that `confirm` judged as its new side, or, when nothing "
                                                                                 "was confirmed, an arm of the baseline sweep; with --again, what the loop kept (improve/ARM.json) or another arm that an "
                                                                                 "A-B-B-A judged in the place of the start that the launcher has")
    adopt_.add_argument("--again", action="store_true", help="for a campaign that has adopted: the arm takes the place of the start that the launcher has for the model, which it was judged against and is faster than; the same "
                                                               "calibration, record, recipe and commit, and the phase stays closed")
    adopt_.add_argument("--not-loaded", action="store_true", help="do not have the launcher start the model at the end: the card is free when the command ends, and a request that names the model starts it")
    adopt_.add_argument("--engine-numerics-ok", metavar="WORDS", help="the user's own words that a strata-nemochonk arm is installed on its numerics record although it did not pass by its figures alone; "
                                                                              "recorded verbatim in the record of docs/amd-rdna3.md and in ADOPT.json, and refused for another engine's arm and for a record that passed; "
                                                                              "needs --engine-numerics-of")
    adopt_.add_argument("--engine-numerics-of", metavar="MADE", help="the time at which the numerics record that the user read was made (`made` of its ENGINE-NUMERICS.json, which ENGINE-NUMERICS.md and the "
                                                                              "refusal of `adopt` print): the user's words are accepted for that record only, and a record made at another time is refused with "
                                                                              "its figures, so that the user is asked again with them")
