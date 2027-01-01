"""`bumpfinal`: the last batch of a bump, which measures the whole series of patches on each model (`final`, `record_final`), the repair of one that failed (`repair`), and `run`, which takes a bump from its replay
to there.

Once every patch has an answer, the replayed series is measured (`final`): the patches that apply are one change, the concatenation of `patches/*` in name order (none, when every patch is
upstream's: the job is then the bare new commit), and a `port` code job carries it on the bare new commit (it applies clean by construction, so the job needs no driver and is given none: a
build or a check that fails ends it): one for each build of the engine (llama.cpp: `vulkan` and `hip`; a Strata family:
one). The batch runner builds the job and the base, runs the family's checks (the table's, with the `backend-ops` of the HIP build run on its own device) and the adapter check
(`overgear.adaptercheck`: the launcher's adapters still fit the engine at the new commit), and measures each model named: an A-B-B-A of the pinned engine against the job's variant
and the numerics of the variant against the pinned build, which run whatever the series says (`batch.NUMERICS_ALWAYS`), because a pin moves the whole engine. `record_final` puts what
the batch found in `BUMP.json` (`final`: the jobs, the batch, each model's verdict lines and numerics) and in a section of `BUMP.md` for each model.

A final job that failed is repaired (`repair`): a `port` job on the bare new commit with the series as its change, which a driver fixes until it builds and passes, and whose change on
top of the series becomes the next patch, `<NNNN>-repair-<build>.patch` (`repair`); the final that failed is put aside (`finals_failed`), and `run` makes a new final from the whole series."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile

from firemine import config as firemine_config
from overgear import batch, bumpfile, bumpjudge, bumpreplay, campaign, checks, code, drivers, jobs, launcher, paths, phases, scout, trees, variants
from overgear.common import now as _now

# The exit code of a `bump run` whose carry was measured and is given up: a result, as `duel` and `review` have theirs.
NOT_KEPT_CODE = 5
NO_PATCHES_DIR = "no-patches"
ADOPT_LOCK, RUN_LOCK, BUILD_LOG = "ADOPT.lock", "RUN.lock", "adopt-build.log"


# ------------------------------------------------------------------ the final job

def _check_models(models, data: dict, config: dict) -> None:
    """`BumpError` for a list that is not one of registered ids, each once, and for an empty one where a model is needed. A bump is judged by the models that run on the engine and that the pinned version reads
    (`bumpfile.split_models`: the others cannot be measured against it); none has to be named only when there is none, and firemine has no patch in it that a model would have to prove. That is for the families of llama.cpp: the
    adapter check of a Strata engine starts from the run configuration of a model. A bump that has its final batch already is not asked again: that batch says what is measured."""
    if not isinstance(models, list) or not all(isinstance(model, str) and model for model in models) or len(set(models)) != len(models):
        raise bumpfile.BumpError(f"the models of a bump are registered ids, each named once, not {models!r}")
    if models or data["final"] is not None:
        return
    family = data["family"]
    if shared := bumpfile.split_models(config, family, data["pin_from"])[0]:
        raise bumpfile.BumpError(f"a bump of {family} is run for the models that run on it: {' '.join('--model ' + model for model in shared)}")
    if data["patches"]:
        raise bumpfile.BumpError(f"a bump of {family} carries firemine's patches, and a patch is judged by a model: name one with --model")
    if not trees.is_llama(family):
        raise bumpfile.BumpError(f"a bump of {family} is checked with the run configuration of a model: name one with --model")


def model_plan(config: dict, model_id: str, family: str, workloads: list[str]) -> dict:
    """How the series of the final job measure the registered model `model_id`: `{"model", "engine", "flavour", "context", "options", "config_patch"}`. The engine, the options and the patch are
    those the launcher starts the model with (`scout.installed_start`, the one place that reads the start): its adopted start, whole (the context, and the drafter, the batch size, the layers
    on the CPU and every other option that the adoption chose, and the arguments and the variables of its engine) when it has one, else the start the launcher makes of it as it is (the
    matrix's choice and the context of its row, as a model that was registered before overgear adopted anything is started; the options are then the context alone, and there is no patch): a
    bump measures a model as the launcher starts it, and a model that runs with a drafter is not measured without it. `context` is the options' `max_context`. `flavour` is the build of the final job that the engine is (`vulkan` or `hip` for llama.cpp, `None` for a
    Strata family). `BumpError` for a model that runs on an engine of another family than the bump's, or that has no context; `ScoutError` for one that is not registered, whose adopted
    start is not an engine and its options, whose start the launcher would refuse, and for a start that its arm would be refused (`scout.check_speed_arm`)."""
    start = scout.installed_start(config, model_id)
    engine, options, patch, context, where = start["engine"], start["options"], start["config_patch"], start["context"], start["where"]
    found = scout.engine_family(engine)
    if found != family:
        raise bumpfile.BumpError(f"model {model_id} runs on {engine}, an engine of the {found} family, and the bump is of {family}: name a model of that family")
    if isinstance(context, bool) or not isinstance(context, int) or context < 1:
        raise bumpfile.BumpError(f"model {model_id} has no context in {where}, a whole number of tokens, not {context!r}")
    scout.check_speed_arm(model_id, engine, options, patch, workloads)
    flavour = trees.LLAMA_ENGINES[engine][1] if trees.is_llama(family) else None  # the engine is of this family (above), so the table names it
    return {"model": model_id, "engine": engine, "flavour": flavour, "context": context, "options": options, "config_patch": patch}


def _for_hip(check: dict) -> dict:
    """The table's check as the HIP build runs it: the family's table names the Vulkan backend (`backend-ops` runs `test-backend-ops -b Vulkan0`), so the device `Vulkan0` becomes `ROCm0`, in the words the
    output must match too (`expect.stdout_matches`: `Backend Vulkan0: .*OK` is what makes a run that tested no device a failure, and the HIP build's output says `ROCm0`). A check that names no Vulkan device
    is as it was."""
    check = checks.validate(check)
    expect = {key: value.replace("Vulkan0", "ROCm0") if key == "stdout_matches" else value for key, value in check["expect"].items()}
    return {**check, "argv": ["ROCm0" if word == "Vulkan0" else word for word in check["argv"]], "expect": expect}


def adapter_check(family: str) -> dict:
    """The check of a final job that the launcher's adapters fit the engine at the new commit (`overgear.adaptercheck`, a correctness check: it passes on the base too, which is the
    same commit, because it compares the new commit's server and `--help` with the launcher's own files). The check runs in its `{out}` directory, so the
    repository of firemine is put on the module path with `{repo}`."""
    return {"name": "adapter", "argv": ["python3", "-m", "overgear.adaptercheck", family, "{tree}", "{bin}"], "gpu": False, "env": {"PYTHONPATH": "{repo}"}}


# The took-effect check of a final job that carries no patch. `code.new` refuses a job none of whose checks can fail, and a job whose change is empty (every patch is upstream's, or the
# family has none: llama-next) is the bare new commit built against itself, so no check can fail on its base and pass on its variant for a reason that is the change's. The one that is
# true of any two builds, at different paths, stands in: it proves that the variant was built apart from the base and nothing more. The scout's tables do not have it (`reaches-build`
# proves what a change did there), and a final job with a patch does not either.
NO_CHANGE_CHECK = {"name": "differs", "argv": ["sh", "-c", "! diff -rq {bin} {base_bin} >/dev/null"], "took_effect": True}


def final_checks(family: str, flavour: str | None, carries: bool) -> list[dict]:
    """The checks of the final job of a build: the family's table's (`scout.table`; the HIP build's `backend-ops` is run on its own device, `_for_hip`) and the adapter check. `carries`
    is whether the job has a patch to carry. The table's `reaches-build` proves that the change reached the compiled code, which a job with no change cannot do (its variant and its
    base are one commit, and the check says so, correctly): it is left out of such a job, and `NO_CHANGE_CHECK` is put first when no check that can fail is left."""
    found = [check for check in scout.table(family)["checks"] if carries or check["name"] != "reaches-build"]
    if not any(check.get("took_effect") is True for check in found):
        found = [dict(NO_CHANGE_CHECK)] + found
    return [_for_hip(check) if flavour == "hip" else check for check in found] + [adapter_check(family)]


def check_pinned_builds(data: dict, plans: list[dict], config: dict) -> None:
    """`BumpError` unless the pinned build of each engine that the plans (`model_plan`) measure is provably the old pin with its patches: the series of the final job compare the new commit
    with that build (`old_variant` null), and a build that nothing says what it was made from, or that was made from another pin or other patches than the repository holds, is no
    baseline to hold a speed claim to. `variants.pinned_stamp` says why a build is not (no stamp, a file newer than the stamp, another pin or patches) with the command that builds it
    again, and the stamp's pin must also be the bump's `pin_from`. Nothing is built or started."""
    for engine in sorted({plan["engine"] for plan in plans}):
        try:
            executable = bumpfile._built_executable(config, engine)
        except (KeyError, TypeError):
            raise bumpfile.BumpError(f"the launcher's configuration has no build of {engine}, which the series would measure the new commit against") from None
        try:
            stamp = variants.pinned_stamp(engine, executable)
        except variants.VariantError as error:
            raise bumpfile.BumpError(f"the pinned {engine} is the baseline of the series of bump {data['id']}, and it is not provably {data['family']} {data['pin_from'][:12]} with its patches: {error}") from None
        if stamp["pin"] != data["pin_from"]:
            raise bumpfile.BumpError(f"the pinned {engine} was built at {stamp['pin'][:12]} and bump {data['id']} moves {data['pin_from'][:12]}: the pin of the build script was changed after the bump was made; "
                            "make the bump again")


def _read_dossier_patch(bump_id: str, name: str) -> str:
    path = os.path.join(bumpfile.bump_dir(bump_id), bumpfile.PATCHES_DIR, name)
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            return handle.read()
    except OSError as error:
        raise bumpfile.BumpError(f"cannot read the patch {path}: {error.strerror or error}") from None
    except UnicodeDecodeError:
        raise bumpfile.BumpError(f"the patch {path} is not UTF-8 text: a port job takes the change as text") from None


def _campaign_slug(bump_id: str, model: str, generation: int) -> str:
    """The campaign of a final batch for a model: `bump-<id>-<model id>` for the first final of a bump, `bump-<id>-<N>-<model id>` for the N-th (a repair puts the batch of a final that
    failed aside, and the campaign it made, with the series it measured, stays as it is)."""
    return f"bump-{bump_id}-{model}" if generation == 1 else f"bump-{bump_id}-{generation}-{model}"


def final(bump_id: str, models: list[str], budget_minutes: int = batch.DEFAULT_BUDGET_MINUTES, note=print) -> str:
    """Makes the final batch of a replayed bump and returns its id. The change is the patches that apply (`clean`, `ported`, `repair`: the files of `patches/` in name order) concatenated,
    which applies as one change to the bare new commit because each applied to the commit and the patches before it. One `port` code job carries it on that commit
    (`code.new`'s `base`, with no base patch), driverless and with no driver at all (`drivers=[]`): llama.cpp has two, the `vulkan` and the `hip` build, a Strata family one. A final job
    is built as it is and judged as it is, so that what the series and the numerics measure is exactly the change of the patch files that `adopt` installs: a build or a check that
    fails ends the job `failed`, and no session ever edits its tree (`_judge` refuses a job that had a driver's attempt, whatever made it). A bump with no patch left to carry (every
    patch is `upstream`'s, or the family has none) still has its final: the job's change is empty and its tree is the bare new commit (`code.new` allows an empty change for an order with
    no driver), measured against the pinned engine like any other. The checks are `final_checks`. For each model (`model_plan`: the engine and the context the launcher starts it with) a campaign
    (`_campaign_slug`; `phases.campaign_for_model`, which hashes the model's file: minutes) and a speed entry of the job of the model's build, series `bump`: an A-B-B-A of the pinned engine
    (`old_variant` None) against the job's variant on the table's workloads, with the numerics whatever the series says (`batch.NUMERICS_ALWAYS`); the arms run the model with the whole
    of its adopted start (`model_plan`'s `options` and `config_patch`). The pinned engine of each model is checked first (`check_pinned_builds`): a build with no stamp, or one that is not the pin and the
    patches of the repository, is no baseline. A hip job of a model that runs on Vulkan
    has the checks and no series. With no model (`_check_models`: no model runs on the engine) the batch has the jobs with their checks and no speed entry. The batch may ask Claude for no
    attempt (its cap is 0). `BUMP.json["final"]` becomes `{"jobs": {build: code id}, "batch", "series": {}, "cells": {},
    "numerics": {}}` (`record_final` fills the last three when the batch ends). Everything is checked before anything is made (the state, the models, the campaigns' names). The campaigns are made first, because
    the hash is the step that takes minutes and can fail, and a failure then leaves no job; a failure after them removes the campaigns it made (the jobs stay, as `scout make`'s do), so that
    the next try is not refused for a campaign that exists. `BumpError` for a bump that is not `replayed` or that has its final already."""
    data = bumpfile.load(bump_id)
    if data["state"] != "replayed":
        raise bumpfile.BumpError(f"bump {bump_id} is {data['state']}: its final jobs are made when every patch has an answer (replayed)")
    if data["final"] is not None:
        raise bumpfile.BumpError(f"bump {bump_id} has its final batch {data['final']['batch']} already")
    family, config = data["family"], firemine_config.load()
    _check_models(models, data, config)
    batch.check_budget(budget_minutes)
    table = scout.table(family)
    plans = [model_plan(config, model, family, table["workloads"]) for model in models]
    check_pinned_builds(data, plans, config)
    names, carried = [entry["name"] for entry in data["patches"] if entry["status"] in bumpfile.APPLIED], data["carry"]
    generation = len(data["finals_failed"]) + 1
    slugs = {plan["model"]: _campaign_slug(bump_id, plan["model"], generation) for plan in plans}
    for slug in slugs.values():
        campaign._check_slug(slug)
        if os.path.exists(os.path.join(paths.campaign_root(), slug)):
            raise bumpfile.BumpError(f"the campaign {slug} exists (a final that was killed after it made the campaign left it): remove {os.path.join(paths.campaign_root(), slug)}")
    flavours = list(variants.FLAVOURS) if trees.is_llama(family) else [None]
    text = "".join(_read_dossier_patch(bump_id, name) for name in names)
    empty = os.path.join(bumpfile.bump_dir(bump_id), NO_PATCHES_DIR)
    os.makedirs(empty, exist_ok=True)
    base: dict | None = {"pin": data["pin_to"], "source": bumpfile._source(data), "patch_dir": empty}
    today: list[str] = []
    where = f"{family} {data['ref']} ({data['pin_to'][:12]})"
    if carried:  # the base is the engine of today, as its build script makes it, and the change is the one patch more
        base, today = None, [entry["name"] for entry in data["patches"] if not bumpfile._is_carried(data, entry["name"])]
        for entry in data["patches"]:
            bumpreplay._check_original(entry, bumpfile._original(data, entry["name"]))
        text = _read_dossier_patch(bump_id, carried["patch"])
        goal = (f"Build {family} of today ({data['pin_to'][:12]} with firemine's patches) with `{carried['patch']}`, the change of job {carried['job']} that bump {bump_id} carries: run the family's checks and the adapter "
                "check, and measure the series and the numerics against the engine without it. The change applies as it is, and no driver works on it: a build or a check that fails ends the job.")
    elif names:
        goal = (f"Carry firemine's patches ({', '.join(names)}) as replayed by bump {bump_id} on {where}, the bare new commit: build it with them, run "
                "the family's checks and the adapter check, and measure the series and the numerics. The change applies as it is, and no driver works on it: a build or a check that "
                "fails ends the job.")
    else:
        goal = (f"Build {where}, the bare new commit of bump {bump_id}, as it is: no patch of firemine is left to carry on it (every one is upstream's now, or the family has none). Run "
                f"the family's checks and the adapter check, and measure {'the series and the numerics' if models else 'nothing: no model runs on this engine'}. There is no change, and no driver "
                "works on the job: a build or a check that fails ends it.")
    campaigns, made = [], {}
    try:
        for plan in plans:
            campaigns.append(phases.campaign_for_model(config, plan["model"], plan["context"], slugs[plan["model"]], note))
        for flavour in flavours:
            asked = bool(names) and (carried is None or flavour == carried["flavour"])  # the other build of llama.cpp has the patch and need not show an effect of it
            job = code.new(kind="port", family=family, flavour=flavour, patches=today, goal=goal, checks=final_checks(family, flavour, asked), files_hint=bumpreplay._patch_files(text), change=text,
                           label=f"bump-{bump_id}-final" + (f"-{flavour}" if flavour else ""), drivers=[], base=base, carries=_carried_by(data))
            made[flavour] = job["id"]
            note(f"  final job {job['id']}{' (' + flavour + ')' if flavour else ''}: {'driverless' if job['driverless'] else 'NOT driverless'}")
            if not job["driverless"]:
                raise bumpfile.BumpError(f"the patches of bump {bump_id} do not apply as one change to the bare new commit (job {job['id']} has rejected hunks: {code.job_dir(job['id'])}/CONFLICTS.md): "
                                "a patch that is not what the replay wrote was put in patches/ by hand, or the commit is not the one the replay used")
        speed = [batch.speed_entry(made[plan["flavour"]], slugs[plan["model"]], "bump", None, plan["model"], plan["engine"], plan["options"], table["workloads"],
                                   config_patch=plan["config_patch"], numerics=batch.NUMERICS_ALWAYS) for plan in plans]
        batch_id = batch.new(list(made.values()), speed, budget_minutes, claude_attempts=0)
        data["final"] = {"jobs": {(flavour or family): code_id for flavour, code_id in made.items()}, "batch": batch_id, "series": {}, "cells": {}, "numerics": {}}
        bumpfile.save(data)
    except BaseException:
        for found in campaigns:
            shutil.rmtree(found.dir, ignore_errors=True)
        raise
    note(f"bump {bump_id}: the final batch {batch_id} " + (f"measures {', '.join(models)}" if models else f"checks the new commit and measures nothing: no model runs on {family}"))
    return batch_id


def _carried_by(data: dict) -> str | None:
    """The job whose change the final of a carry has: the port that a conflict asked for, else the job that is carried; None for a move."""
    if not data["carry"]:
        return None
    entry = next(entry for entry in data["patches"] if bumpfile._is_carried(data, entry["name"]))
    return entry["job"] if entry["status"] == "ported" else data["carry"]["job"]


def _carry_models(data: dict, config: dict) -> list[str]:
    """The models that judge a carry when none is named: the one that it was measured on, then the brain and the chat's, each once, when they start on the family and their file is there."""
    chat = launcher.ready_model(launcher.launcher_url(config), config.get("api_key"))
    found = []
    for name in dict.fromkeys((data["carry"]["proof"]["model"], firemine_config.brain(config), chat)):
        with contextlib.suppress(scout.ScoutError):  # the launcher would not start it
            if name and drivers.startable(config, name) and scout.engine_family(scout.installed_start(config, name)["engine"]) == data["family"]:
                found.append(name)
    if not found:
        raise bumpfile.BumpError("a patch is judged by a model: name one with --model")
    return found


def _models_of(bump_id: str, models: list[str]) -> list[str]:
    """The models of a run: those that were named, else, for a carry, those of its final batch or, before it has one, `_carry_models`."""
    data = bumpfile.load(bump_id)
    if models or not data["carry"] or data["state"] not in bumpfile.REPLAY_STATES:
        return models
    return bumpfile._final_models(data["final"]) if data["final"] is not None else _carry_models(data, firemine_config.load())


def _cells_record(entry: dict) -> list[dict]:
    """The point estimates behind the verdict lines of a speed entry's series: for each compare entry of its RESULT.json, `{workload: {"word", "rel", "old": {arm: median tok/s},
    "new": {arm: median tok/s}}}`. `[]` for an entry that has no series or whose result cannot be read (`bumpjudge._series_lines` says why in words). The verdict is the series' own; these are the
    numbers `adoptable` holds a `no difference measured` to (`bumpjudge._loss_reasons`) and `summary` prints. An arm that has no figure (a cell that was not evaluated describes an arm that had no
    request left to judge as null) has `None` for its median, and the figures of the other cells are kept."""
    if entry["state"] != "done":
        return []
    path = os.path.join(paths.campaign_root(), entry["campaign"], "series", entry["sid"], "RESULT.json")
    try:
        with open(path, encoding="utf-8") as handle:
            result = json.load(handle)
        found = []
        for compared in result["compare"]:
            found.append({workload: {"word": cell["word"], "rel": cell.get("rel"),
                                     **{side: {arm: figures.get("median") if figures else None for arm, figures in cell[side].items()} for side in ("old", "new")}}
                          for workload, cell in compared.items()})
        return found
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def _numerics_record(entry: dict) -> dict:
    """`{"state", "why"}` of a speed entry's numerics: the runner's record, or `skipped` with the reason when the entry has none (a record is made when the numerics is)."""
    found = entry.get("numerics")
    if isinstance(found, dict):
        return {"state": found["state"], "why": found["why"]}
    return {"state": "skipped", "why": "the numerics was not made: the batch ended before it did" if batch.asks_numerics(entry) else "the entry asked for none"}


def record_final(bump_id: str) -> dict:
    """Puts what the final batch found in `BUMP.json` and `BUMP.md`, and returns `final`: for each model of the batch's speed entries, `series` (the verdict lines of its series,
    `bumpjudge._series_lines`), `cells` (the point estimates behind them, `_cells_record`) and `numerics` (`{"state": passed | failed | skipped, "why"}`). It clears the `why` of a run that was stopped. A batch that is not `done` is a `BumpError`
    with nothing changed: its entries are not what the batch ends with. It can be called again: it makes the same record."""
    data = bumpfile.load(bump_id)
    if data["final"] is None:
        raise bumpfile.BumpError(f"bump {bump_id} has no final batch: `final` makes it")
    found = batch.Batch.open(data["final"]["batch"]).read()
    if found["state"] != "done":
        raise bumpfile.BumpError(f"the final batch {data['final']['batch']} of bump {bump_id} is {found['state']}, not done: there is no result to record")
    data["final"]["series"] = {entry["spec"]["model_id"]: bumpjudge._series_lines(entry) for entry in found["speed"]}
    data["final"]["cells"] = {entry["spec"]["model_id"]: _cells_record(entry) for entry in found["speed"]}
    data["final"]["numerics"] = {entry["spec"]["model_id"]: _numerics_record(entry) for entry in found["speed"]}
    data["why"] = None
    bumpfile.save(data)
    return data["final"]


def _batch_stopped(bump_id: str, batch_id: str, again: str | None = None) -> str:
    """The bump's `why` for the batch `batch_id`, which `batch.run` left before it was done, with the one command that goes on (`again`: `scripts/overgear bump run <id>`, or the
    `bump repair` of a repair's batch). A batch that stopped (the budget, a loaded brain) is gone on with by that command, which runs it again. A batch that was paused is not: its
    `PAUSE` stays until `batch resume` takes it back, and a run now would be paused again at once, so the route is `batch resume`, which runs the batch as a job of its own, and then
    the command, which takes what the batch found (the batch's own `why` names `batch resume` alone)."""
    again = again or f"scripts/overgear bump run {bump_id}"
    found = batch.Batch.open(batch_id).read()
    if found["state"] == "paused":
        return f"batch {batch_id} is paused: `scripts/overgear batch resume {batch_id}` goes on with it, and `{again}` takes its result once the batch is done"
    return f"batch {batch_id} is {found['state']}{': ' + found['why'] if found['why'] else ''}: `{again}` goes on"


def _run_final(bump_id: str, models: list[str], budget_minutes: int, config: dict, note) -> bool:
    """The last step of `run`: makes the final batch when the bump has none (`final`), runs it here (`batch.run`, with `budget_minutes`: the GPU is the batch's, inside its GPU turns)
    unless it is `done`, and records what it found (`record_final`). Returns whether the batch is `done`; a batch that stopped before (the budget, a brain that was loaded)
    leaves its state and `why` as the bump's `why`, and the next `run` goes on with the same batch; a batch that was paused says `batch resume` first (`_batch_stopped`)."""
    if bumpfile.load(bump_id)["final"] is None:
        final(bump_id, models, budget_minutes, note)
    batch_id = bumpfile.load(bump_id)["final"]["batch"]
    if batch.Batch.open(batch_id).read()["state"] != "done":
        jobs.set_status(f"bump {bump_id}: the final batch {batch_id}")
        note(f"bump {bump_id}: batch {batch_id} runs the final jobs")
        batch.run(batch_id, config, note=note)
    if batch.Batch.open(batch_id).read()["state"] != "done":
        data = bumpfile.load(bump_id)
        data["why"] = _batch_stopped(bump_id, batch_id)
        bumpfile.save(data)
        return False
    record_final(bump_id)
    return True


# ------------------------------------------------------------------ run

class _Dossier:
    """The dossier as `jobs.submit` wants a campaign: `dir` (the job's files are in `<dossier>/jobs/`), `state["slug"]` and the two calls it makes, which a bump has
    nothing to record for (the job file says what ran)."""

    def __init__(self, bump_id: str):
        self.dir = bumpfile.bump_dir(bump_id)
        self.state = {"slug": bump_id}

    def add_job(self, job_id: str) -> None:
        pass

    def journal(self, kind: str, text: str) -> None:
        pass


def _check_run(bump_id: str, models, driver: str | None, budget_minutes) -> dict:
    """Everything `run` can be refused for, said before a job is made or a process started; returns the launcher's configuration. The models are registered ones that the
    final job's series can measure (`model_plan`: a mistyped id, or a model that the launcher starts on an engine of another family, would otherwise show after hours of ports), whose pinned
    engine is a build that is provably the old pin with its patches (`check_pinned_builds`: a build with no stamp is refused here, with the command that builds it, not after the ports), and,
    for a bump that has its final batch already, the models that batch measures: `run` takes the result of that batch, and another list would be recorded as if it were the batch's. When none is
    named, no model may run on the family (`_check_models`)."""
    batch.check_budget(budget_minutes)
    drivers.only(driver, 1)
    data = bumpfile.load(bump_id)
    bumpfile._refuse_undone(data)
    if data["state"] not in bumpfile.REPLAY_STATES:
        raise bumpfile.BumpError(f"bump {bump_id} is {data['state']}: only a bump that is replaying, in conflict or replayed is run" + (f" ({data['why']})" if data["why"] else ""))
    config = firemine_config.load()
    _check_models(models, data, config)
    if data["final"] is not None:  # a bump has one final batch at a time, and a run takes its result: another list of models is not what it measured
        measured = bumpfile._final_models(data["final"])
        if sorted(models) != sorted(measured):
            same = (f"so name the same models (`--model {' --model '.join(measured)}`)" if measured else
                    f"so name none, or make the bump again to measure one (scripts/overgear bump new {data['family']})")
            raise bumpfile.BumpError(f"bump {bump_id} has its final batch {data['final']['batch']} already, which measures {', '.join(measured) or 'no model'}, and {', '.join(models) or 'none'} "
                            f"{'are' if len(models) > 1 else 'is'} named: a run takes the result of that batch, {same}")
    workloads = scout.table(data["family"])["workloads"]
    check_pinned_builds(data, [model_plan(config, model, data["family"], workloads) for model in models], config)
    return config


def _port_batch(bump_id: str, job_id: str, driver: str | None, budget_minutes: int, config: dict, note) -> bool:
    """Runs the batch of the port job (made when the patch has none: the batch is recorded as the patch's and as the bump's `batch`, so that a run that was stopped goes on
    with the same one) and returns whether the job has a verdict now. A batch that stopped before it has (the budget, a brain that was loaded) leaves its state and
    `why` as the bump's `why`, and the next `run` goes on; a batch that was paused says `batch resume` first (`_batch_stopped`)."""
    data = bumpfile.load(bump_id)
    entry = bumpreplay._conflict(data)
    batch_id = entry.get("batch")
    if batch_id is None:
        batch_id = batch.new([job_id], [], budget_minutes, claude_attempts=drivers.only(driver, drivers.ATTEMPTS)[1])
        entry["batch"] = data["batch"] = batch_id
        bumpfile.save(data)
    note(f"bump {bump_id}: batch {batch_id} runs the port job {job_id} of {entry['name']}")
    batch.run(batch_id, config, note=note)
    if code.load(job_id)["state"] in batch.FINISHED:
        return True
    data = bumpfile.load(bump_id)
    data["why"] = _batch_stopped(bump_id, batch_id)
    bumpfile.save(data)
    return False


def _run_refusal(bump_id: str) -> str:
    """What a second `run` of a bump that one process is running is told."""
    return (f"bump {bump_id} is being run by another process: wait for its job (`scripts/overgear bump wait {bump_id} <jN>`; its job files are in {os.path.join(bumpfile.bump_dir(bump_id), 'jobs')}) "
            "and run it again if it stopped")


def run(bump_id: str, models: list[str], driver: str | None = None, budget_minutes: int = batch.DEFAULT_BUDGET_MINUTES, note=print) -> str:
    """Takes the bump through its replay and its final batch, and returns its state: `replayed` (every patch has an answer and the final batch is done: `BUMP.json["final"]`
    has what it found), `failed` (a port job ended with no port: `why`), `conflict` (the run stopped at a port job that has no verdict yet) or `stopped` (every patch has an
    answer, and the final batch stopped before it was done); `why` says what stopped the batch. The loop is `replay`; at a conflict, `bumpreplay.port_job` (unless the patch
    has its job), a batch of that one job run here (`batch.run`, with `budget_minutes`: the GPU is the batch's, inside its GPU turns), and `bumpreplay.take_port`; then `replay` again.
    When no patch is left to try, the final batch (`_run_final`). Every step reads the record, so a run that was killed or stopped, and a second `run`, go on where the first
    was: a job that has its verdict is taken without a batch, a job that has none goes on in its own batch. `driver="local"` is the job's whole order and gives Claude no attempt
    in the batch (a night with no Claude); `"claude"` is its whole order, with the attempts a job may make (`drivers.ATTEMPTS`). `models` are the registered models that the series
    of the final job measure (`model_plan`): a model that is not registered, that the launcher starts on an engine of another family than the bump's (or would not start), or that is named twice, is refused, and so is an
    empty list, but for an engine with no patch of firemine's that no model uses (`_check_models`). Refused before anything
    is made, with `BumpError` and the errors of the batch, the driver and the registry: a bump that is `failed`, a driver or a budget that is no good. One `run` at a time on a bump: it holds
    an exclusive `flock` on `<dossier>/RUN.lock` for the whole run, and a second one is refused (`_run_refusal`) before it changes anything, because two would make two port jobs and two
    batches for one patch and write the record over each other.

    A carry whose final is done is judged here (`_judge`): with a reason against it, it is `failed` with the reasons, and is not tried again on this pin. With no model named it is run for those of `_carry_models`."""
    bumpfile.load(bump_id)  # a bump that does not exist is refused by name, before there is a dossier to hold a lock in
    with bumpfile._OneProcess(bump_id, RUN_LOCK, _run_refusal(bump_id)):
        models = _models_of(bump_id, models)
        config = _check_run(bump_id, models, driver, budget_minutes)
        while True:
            state = bumpreplay.replay(bump_id, note)
            if state == "failed":  # a carry that has nothing to add
                return "failed"
            if state == "replayed":
                if not _run_final(bump_id, models, budget_minutes, config, note):
                    return "stopped"
                return _judge_carry(bump_id) if bumpfile.load(bump_id)["carry"] else "replayed"
            entry = bumpreplay._conflict(bumpfile.load(bump_id))
            jobs.set_status(f"bump {bump_id}: porting {entry['name']}")
            job_id = entry.get("job") or bumpreplay.port_job(bump_id, driver)
            if code.load(job_id)["state"] not in batch.FINISHED and not _port_batch(bump_id, job_id, driver, budget_minutes, config, note):
                return "conflict"
            if bumpreplay.take_port(bump_id, job_id, note) == "failed":
                return "failed"


def _judge_carry(bump_id: str) -> str:
    """The end of a carry's run: `replayed` when it can be adopted, else `failed`, with every reason against it as its `why`."""
    data = bumpfile.load(bump_id)
    reasons = bumpjudge._judge(data, None, None)[0]
    if not reasons:
        return "replayed"
    data.update(state="failed", why="; ".join(reasons))
    bumpfile.save(data)
    return "failed"


# ------------------------------------------------------------------ repair

def _repair_build(data: dict, flavour: str | None) -> str:
    """The key in `BUMP.json["final"]["jobs"]` of the build that a repair is for: the flavour of llama.cpp (`vulkan` or `hip`, which has to be named), the family's own name for a
    Strata family, which has one build and no flavour."""
    if trees.is_llama(data["family"]):
        if flavour not in variants.FLAVOURS:
            raise bumpfile.BumpError(f"llama.cpp has {len(variants.FLAVOURS)} builds and a repair is for one of them: name it with --flavour {' or '.join(variants.FLAVOURS)}")
        return flavour
    if flavour is not None:
        raise bumpfile.BumpError(f"{data['family']} has one build and no flavour: leave --flavour out")
    return data["family"]


def _check_repair(bump_id: str, flavour: str | None, driver: str | None, budget_minutes) -> tuple[dict, str]:
    """Everything `repair` can be refused for, said before a job is made or a process started: `(the record, the build's key)`. A repair is for a bump whose final batch is done and whose
    final job of the build failed (a `refused` job is not repaired: the base itself did not build or did not pass, and no change of firemine's is in it), and for a bump that has a
    patch to repair (a final of the bare new commit has none). The driver and the budget are checked as `run` checks them."""
    batch.check_budget(budget_minutes)
    drivers.only(driver, 1)
    data = bumpfile.load(bump_id)
    if data["carry"]:
        raise bumpfile.BumpError("a carried change that does not build is given up: nothing depends on it")
    if data["state"] != "replayed":
        raise bumpfile.BumpError(f"bump {bump_id} is {data['state']}: a final job is repaired when every patch has an answer (replayed) and the final batch has ended")
    final = data["final"]
    if final is None:
        raise bumpfile.BumpError(f"bump {bump_id} has no final batch: `scripts/overgear bump run {bump_id} --model <id>` makes and runs it, and a repair is for a final job that failed")
    build = _repair_build(data, flavour)
    state = batch.Batch.open(final["batch"]).read()["state"]
    if state != "done":
        raise bumpfile.BumpError(f"the final batch {final['batch']} of bump {bump_id} is {state}, not done: `scripts/overgear bump run {bump_id} --model <id>` goes on with it, and a repair is for a final "
                        "job that failed")
    code_id = final["jobs"].get(build)
    if code_id is None:
        raise bumpfile.BumpError(f"the final batch {final['batch']} of bump {bump_id} has no job of the {build} build: its jobs are {', '.join(final['jobs'])}")
    if bumpfile._job_state(code_id) != "failed":
        raise bumpfile.BumpError(f"the final job {code_id} ({build}) is {bumpfile._job_state(code_id)}, not failed: only a final job that failed is repaired")
    if not [entry for entry in data["patches"] if entry["status"] in bumpfile.APPLIED]:
        raise bumpfile.BumpError(f"bump {bump_id} has no patch of firemine's left (every one is upstream's): the final job {code_id} ({build}) failed on the bare new commit, and there is nothing of "
                        "firemine's to repair: tell the user")
    return data, build


def _final_fault(job: dict) -> tuple[str, str, list[str]]:
    """How a final job that failed failed, as `(what, why, logs)`: `what` is `the checks` or `the build`, `why` what the last attempt says (`checks failed: <names>`, or the first line of
    the build's error), and `logs` the paths of the logs that say more (the failed checks' and the build's, from the attempt's `result.json`)."""
    attempts = job["attempts"]
    why = (attempts[-1]["why"] if attempts else None) or job["why"] or "no reason was recorded"
    logs: list[str] = []
    if attempts:
        try:
            with open(os.path.join(code.job_dir(job["id"]), "attempts", str(attempts[-1]["n"]), "result.json"), encoding="utf-8") as handle:
                result = json.load(handle)
            logs = [each["log"] for each in result.get("checks") or [] if not each.get("passed") and each.get("log")] + ([result["build_log"]] if result.get("build_log") else [])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            logs = []
    return ("the checks" if why.startswith("checks failed: ") else "the build"), why, logs


def _repair_goal(data: dict, build: str, failed: dict, names: list[str]) -> str:
    what, why, logs = _final_fault(failed)
    subjects = "; ".join(f"{name} ({bumpreplay._subject(_read_dossier_patch(data['id'], name), name)})" for name in names)
    return (f"The series of firemine's patches at {data['ref']} ({data['pin_to'][:12]}) fails {what} on {build}: {why}. "
            + (f"The log{'s' if len(logs) > 1 else ''} of the failed run: {', '.join(logs)}. " if logs else "")
            + f"The tree is that commit with the whole series on it, in the order of the names ({subjects}), and the series is `CHANGE.patch` of this job. Change the code so that it builds "
            "and passes, keeping what every patch is for: read what each patch does before you change what it touches, and change only what the failure needs.")


def _repair_job(data: dict, build: str, failed_id: str, driver: str | None) -> str:
    """Makes the `port` code job of a repair and returns its id, recorded in `data["jobs"]` (the caller saves). Its base is the bare new commit, the one of the final jobs (so the base
    variant that the final batch built and tried the checks on is the job's too), and its change is the series: the files of `patches/` of the patches that apply, concatenated in name
    order, which applies clean, so the job is driverless and the batch builds and checks it as it is, which gives its first `fix` task the failure to start from. A base that had the series
    in it could not be tried: the batch refuses a job whose base does not build or fails a check that is not a took-effect one (`precheck`), and the series is what fails. Its checks are
    `final_checks` of the build, the goal says where the series fails, and the driver is the job's whole order as for a port job (`None`: the configuration's)."""
    family = data["family"]
    names = [entry["name"] for entry in data["patches"] if entry["status"] in bumpfile.APPLIED]
    text = "".join(_read_dossier_patch(data["id"], name) for name in names)
    empty = os.path.join(bumpfile.bump_dir(data["id"]), NO_PATCHES_DIR)
    os.makedirs(empty, exist_ok=True)
    flavour = build if trees.is_llama(family) else None
    order, _ = drivers.only(driver, 1)
    job = code.new(kind="port", family=family, flavour=flavour, patches=[], goal=_repair_goal(data, build, code.load(failed_id), names), checks=final_checks(family, flavour, bool(names)),
                   files_hint=bumpreplay._patch_files(text), change=text, label=f"bump-{data['id']}-repair-{build}", drivers=order,
                   base={"pin": data["pin_to"], "source": scout.mirror_path(family), "patch_dir": empty})
    if not job["driverless"]:
        raise bumpfile.BumpError(f"the patches of bump {data['id']} do not apply as one change to the bare new commit (job {job['id']} has rejected hunks: {code.job_dir(job['id'])}/CONFLICTS.md): "
                        "a patch that is not what the replay wrote was put in patches/ by hand, or the commit is not the one the replay used")
    data["jobs"].append(job["id"])
    return job["id"]


def _write_repair(data: dict, name: str, build: str, job_id: str, why: str, text: str, note) -> None:
    """The repair `text` (the diff of the repair job's tree against the scratch tree, which holds the series) as `patches/<name>`: an mbox with the author `overgear <overgear@localhost>`,
    the date of now and the subject `Repair the series at <ref> for <build>`, committed on the scratch tree and written as the other patches are (`git format-patch`), so that the tree
    goes on with the repair in it."""
    dossier = bumpfile.bump_dir(data["id"])
    tree = bumpreplay._replay_tree(data, note)
    body = " ".join(why.split())
    header = (f"From {'0' * 40} Mon Sep 17 00:00:00 2001\nFrom: overgear <overgear@localhost>\nDate: {_now()}\nSubject: [PATCH] Repair the series at {data['ref']} for {build}\n\n"
              f"The series of firemine's patches at {data['ref']} ({data['pin_to'][:12]}) failed on the {build} build ({body}). Job {job_id} of bump {data['id']} changed the code so that it\n"
              "builds and passes the checks of the family and the adapter check.\n")
    fd, mbox = tempfile.mkstemp(dir=dossier, prefix=".repair.", suffix=".mbox")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors="surrogateescape", newline="") as handle:
            handle.write(header + "---\n\n" + text)
        bumpreplay._commit_file(tree, mbox, name)
    finally:
        if os.path.exists(mbox):
            os.unlink(mbox)
    bumpreplay._export(tree, "HEAD", os.path.join(dossier, bumpfile.PATCHES_DIR, name))


def _take_repair(bump_id: str, build: str, note) -> str:
    """Takes the verdict of the repair job of the build (`BUMP.json["final"]["repairs"][build]`) and returns `repaired` or `failed`. `passed`: the diff of its tree against the scratch
    tree that holds the series is the repair (`_write_repair`), and it becomes the next numbered patch of the record, `{"name": <NNNN>-repair-<build>.patch, "status": "repair", "job",
    "batch", "why"}`; the final that failed is appended to `finals_failed` and `final` is `None` again, so that `bump run` makes a new final from the whole series, and the state is `replayed`. A job that passed with its tree the
    series itself (the checks passed this time: the failure was not the series') writes no patch and puts the final aside the same way. Any other end of the job, or a repair that cannot
    be taken (its record is marked `untaken`, with the error, so that the next `repair` makes another job), leaves the bump as it is, with its `why`."""
    data = bumpfile.load(bump_id)
    final = data["final"]
    record = final["repairs"][build]
    job = code.load(record["job"])
    if job["state"] != "passed":
        data["why"] = f"the repair job {job['id']} of {build} is {job['state']}: {job['why']}"
        bumpfile.save(data)
        return "failed"
    failed_why = _final_fault(code.load(final["jobs"][build]))[1]
    try:
        tree = bumpreplay._replay_tree(data, note)
        text = trees.diff(job["tree"]["dest"], bumpfile._git(tree, "rev-parse", "HEAD").stdout.strip())
        if text.strip():
            name = f"{bumpreplay._next_number(data):04d}-repair-{build}.patch"
            _write_repair(data, name, build, job["id"], failed_why, text, note)
            data["patches"].append({"name": name, "status": "repair", "job": job["id"], "batch": record["batch"], "why": f"repairs the series at {data['ref']} for {build}: {failed_why}"})
            record["patch"] = name
            note(f"patch {name}: repair (job {job['id']})")
        else:
            note(f"the repair job {job['id']} passed with the series as it is: no patch is written, and the final that failed is put aside")
    except bumpfile.BumpError as error:
        record["untaken"] = str(error)  # the job is not gone on with again: the same job would fail the same way, so the next `repair` makes another one
        data["why"] = f"the repair of {build} (job {job['id']}) passed, and it cannot be taken: {error}"
        bumpfile.save(data)
        return "failed"
    data["finals_failed"].append(final)
    data.update(final=None, state="replayed", why=None)
    bumpfile.save(data)
    return "repaired"


def repair(bump_id: str, flavour: str | None = None, driver: str | None = None, budget_minutes: int = batch.DEFAULT_BUDGET_MINUTES, note=print) -> str:
    """Repairs the final job of a build that failed, and returns `repaired` (a repair patch is in the record, or the series passed as it is; the final that failed is put aside and
    `run` makes a new one from the whole series: `_take_repair`), `failed` (the repair job did not pass, or its change cannot be taken: `why` says which) or `stopped` (its batch stopped
    before the job had a verdict: `why` says the state and the command that goes on). The repair is a `port` code job in a batch of its own (`_repair_job`, run here with
    `budget_minutes`: the GPU is the batch's, inside its GPU turns), recorded in `BUMP.json["final"]["repairs"][<build>]` as it is made, so that a repair that was stopped or killed goes on
    with the same job and batch; a repair whose job ended without a verdict of `passed`, or whose job passed and whose change could not be taken (`_take_repair` marks its record `untaken`), is not gone on with: the next call makes another
    job (another try, with another `driver`). `flavour`
    (`vulkan` or `hip`) is the build of llama.cpp, and none for a Strata family. `driver` is as for `run`. One repair or run at a time on a bump: it holds `<dossier>/RUN.lock`, as `run`
    does. Refused, before anything is made, as `_check_repair` says."""
    bumpfile.load(bump_id)  # a bump that does not exist is refused by name, before there is a dossier to hold a lock in
    with bumpfile._OneProcess(bump_id, RUN_LOCK, _run_refusal(bump_id)):
        data, build = _check_repair(bump_id, flavour, driver, budget_minutes)
        config = firemine_config.load()
        repairs = data["final"].setdefault("repairs", {})
        record = repairs.get(build)
        if record is not None and (code.load(record["job"])["state"] in ("failed", "refused", "escaped") or "untaken" in record):
            record = None  # the last repair of this build ended with no patch (its job did not pass, or its change could not be taken): this is another try
        if record is None:
            job_id = _repair_job(data, build, data["final"]["jobs"][build], driver)
            batch_id = batch.new([job_id], [], budget_minutes, claude_attempts=drivers.only(driver, drivers.ATTEMPTS)[1])
            record = repairs[build] = {"job": job_id, "batch": batch_id}
            bumpfile.save(data)
        if code.load(record["job"])["state"] not in batch.FINISHED:
            jobs.set_status(f"bump {bump_id}: repairing the {build} build")
            note(f"bump {bump_id}: batch {record['batch']} runs the repair job {record['job']} of the {build} build")
            batch.run(record["batch"], config, note=note)
        if code.load(record["job"])["state"] not in batch.FINISHED:
            data = bumpfile.load(bump_id)
            data["why"] = _batch_stopped(bump_id, record["batch"], f"scripts/overgear bump repair {bump_id}" + (f" --flavour {build}" if trees.is_llama(data["family"]) else ""))
            bumpfile.save(data)
            return "stopped"
        return _take_repair(bump_id, build, note)
