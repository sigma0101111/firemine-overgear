"""Phase 7, screen: one cheap arm for each switch of the knob catalog that applies to the base arm, and what each one does to speed and to
the answers.

- `screen <slug> --base <arm.json>` takes the base arm (the baseline's winner, as a file) and the catalog of its engine
  (`overgear.knobs`). Every knob that applies to the base (`knobs.applicable`, which reads the intake and the base's matrix row) gives one arm
  for each of its values (`knobs.arm_specs`: the base with the value's change laid over it, named as the value). Each arm is checked alone
  against the registry and the matrix as the first hold will check it (`phases.check_arms`); one that is refused is left out, with the reason,
  and the screen goes on. An arm must test what its name says, so it is also checked against the base and the matrix's plan before any GPU time (`_arm_problem`): an arm that starts
  the same engine in the same way as `base1`, one that keeps fewer layers with their experts on the host than the matrix's plan for its `-ub` needs (the gate `host_layers`), one whose
  expert cache does not fit (`expert_cache_tight`) and the arm of a `memory_lever` knob whose plan does not move are left out with the reason. What else an arm moves beyond its own change (a K/V type that needs more layers on the host) is recorded as `moved`. The series `screen` is a sweep: `base1`, the knob arms in catalog order, `base2` (the base twice, around them), and
  one compare entry for each knob arm, the two base arms against it, on the judged workloads (default `u2` and `u5`, the prompts an engine
  has not seen), and on the long prompt `w4` too, for an arm of a knob that acts at a filled context (`acts_at_fill`) when the campaign's context holds it (the two bases then run it as well). Every llama.cpp arm runs the exactness probe `x3` first (`overgear.exact`); an arm's compare entry never names it, and a
  Strata arm has no probe: its answers differ from run to run outside the reproducible mode. The run is submitted as a job.
- `screen <slug> --base <arm.json> --again <word> --knobs <ids>` adds a series `screen-<word>` to the phase (running, or decided and set back by `reopen`): the same base (it is refused when
  the base differs), the same judged workloads unless `--workloads` says others, and arms for the knobs it names that the series before it did not make: the catalog's values that no earlier
  series made, and the numbers of each knob's ladder that the report of the series so far names (`next_arms`: the fastest arm of the knob was the last number tried), made as `knobs.ladder_value`
  gives them (`promote16` is `--promote 16`). Its plan is `screen/CANDIDATES-<word>.json`. The report that was there is out of date and is taken away, so that `next` asks for it again.
- `screen-report <slug>` reads the result and the arms' probes of every series of the screen, and writes `screen/SCREEN.json` and `screen/SCREEN.md` in the dossier: for each
  knob arm the verdict of each workload against the base arms of its own series and, for a workload whose cold reads every arm has, of its prompt reading (`<workload>.read`,
  `stats.READ_SUFFIX`), the probe against its series' `base1`, whether it survived (a workload or a read "faster" and none "slower"), whether it
  needs the KL gate (phase 9), whether the catalog's exactness class contradicts the probe, and, for a knob with a ladder whose fastest arm was the last of its numbers (the numbers of every series
  counted), the next numbers to try (`next_arms`).

What the plan decided that the series cannot hold (which arm is which knob, the knobs that did not apply, the candidates that were left
out, the row the knobs were judged on) is written at once in `screen/CANDIDATES.json`; so is what was left out of a screen that has nothing left
to try and makes no series (`overgear.hours` counts it). The class and the numerics of a knob are not: the
report reads them from the catalog as it is when the report is made, so that a class fixed in the catalog (a contradiction stops the campaign
until it is) is the class the next `screen-report` uses.

A knob that does not apply is not "left out": `left_out` holds the candidates that applied and were refused, and `not_applicable` the knobs
that did not apply, each with its reason, so that the reader of the report sees why a knob of the catalog was not tried.

A third list, `by_recipe`, holds the values that the recipe of earlier campaigns judged slower or without effect (`overgear.cookbook`: the
recipe of the model's architecture, the engine and where its weights live; `overgear.cookbook_advice` reads it): no arm is made for them, and each
is said with its reason. The recipe starts the screen from what the last campaign learned and replaces no measurement: every arm that stays is
measured as it always was. It is read only when the screen tries every knob (`--knobs` names the knobs to try, and is never filtered), and
`--no-recipe` screens every value. It judged the values against a plain base arm (`overgear.cookbook.beyond_plain`: the base's `options` are
`max_context` alone, with no `extra_argv`, `env`, `config_patch`, `variant`, `draft_route` or sampling): for any other base nothing is left out,
and the command says so. The recipe is asked what this screen judges (its workloads: an entry that did not judge them all says nothing of a
value), what each value is (the change the catalog gives it now), which values act at a filled context (`acts_at_fill`: a recipe leaves such
a value out only on a verdict at `w4` or `cc`), which depend on the experts the host holds (`depends_on_ram`: an entry speaks for them only when the
share of layers with their experts in RAM is within 10 points) and what the base arm is (the launch it would make, planned and not started, with
the run config of a Strata engine, and its row: an entry whose values were judged on another base leaves nothing out). Its `hints` (what a recipe entry that no longer judges this model found
faster) go to CANDIDATES.json and the command's output and skip nothing. A recipe that cannot be read refuses the command, and so does one
that leaves out every candidate: the message gives the line that skips the phase.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import re
import statistics

from firemine import config as firemine_config, hardware, matrix
from firemine.engines import llama
from overgear import arms, cli, cookbook, cookbook_advice, exact, flags, fsio, handoff, jobs, knobs, logs, paths, phases, series, stats, trees, workloads
from overgear.campaign import COMMAND_LINES, REPORT_STEPS, Campaign
from overgear.common import markdown_table

SCREEN_SID = "screen"
DEFAULT_WORKLOADS = ["u2", "u5"]
PROBE = "x3"
FIRST, LAST = "base1", "base2"
CANDIDATES_FILE = "screen/CANDIDATES.json"
_WORD = re.compile(r"[a-z0-9]+")  # the word of `--again`: the series is `screen-<word>`
_AGAIN_FILE = re.compile(r"CANDIDATES-([a-z0-9]+)\.json")

ERRORS = phases.ERRORS + (knobs.KnobError, cookbook.CookbookError)

IDENTICAL, DIFFERS, NOT_DECIDABLE, NOT_PROBED = "identical", "differs", "not decidable", "not probed"
NEXT_VALUES = 2  # how many values past the end of a knob's list the report names (`next_arms`)


# ------------------------------------------------------------------ the plan

def _workloads(asked: list | None, context: int) -> list:
    if asked is None:
        return list(DEFAULT_WORKLOADS)
    wanted = phases.resolve_workloads(asked, context)
    for name in wanted:
        if workloads.WORKLOADS[name].kind == workloads.PROBE:
            raise phases.PhaseError("workload %s is the exactness probe: the screen runs it first in every llama.cpp arm itself, and judges "
                                    "no speed on it" % name)
    return wanted


def _intake(campaign: Campaign) -> dict:
    path = os.path.join(campaign.dir, "intake.json")
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        raise phases.PhaseError("%s is missing: the knobs are judged on the model's intake (scripts/overgear intake %s)"
                                % (path, campaign.state["slug"])) from None
    except (OSError, ValueError) as error:
        raise phases.PhaseError("cannot read %s: %s" % (path, getattr(error, "strerror", None) or error)) from None


def _chosen(catalog: list, ids: list | None, engine: str, option: str = "--knobs") -> list:
    """The knobs of `catalog` (the engine's) that `ids`, the words of `option`, name, in catalog order; the whole catalog without `ids`."""
    if ids is None:
        return catalog
    known = [found["id"] for found in catalog]
    if not ids:
        raise phases.PhaseError("%s names no knob (the knobs of %s are %s)" % (option, engine, ", ".join(known)))
    for name in ids:
        if name not in known:
            raise phases.PhaseError("%r is not a knob of %s (its knobs are %s)" % (name, engine, ", ".join(known)))
        if ids.count(name) > 1:
            raise phases.PhaseError("knob %r is named twice in %s" % (name, option))
    return [found for found in catalog if found["id"] in ids]


def base_row(config: dict, base: arms.ArmSpec, root: str) -> dict:
    """The row the knobs are judged on: what the base arm starts with (the matrix's row for its context and drafter, its options on top,
    as `arms._choose` makes it), `kv_type`, the K/V type of its target (`arms.kv_type_of`: what `knobs.arm_specs` and `cookbook.base_facts` read), and on a llama.cpp engine `kv_f16_only`, whether the
    model can have no other than f16 (the predicate of that name), `measured_steps`, the larger steps for a prompt that `overgear steps` measured for such a start (`matrix.llama_steps`), and `cache_room_mib`, the expert cache that fits where the row keeps whole layers on the card (`matrix._llama_cache_room`). The base is checked first (`phases.check_arms`), so what the memory left now says against it is not refused here."""
    reading = hardware.probe(root, rocm_path=config["rocm_path"])
    try:
        app = arms.arm_app(config, base)
        entry, adapter, options, row = arms.check_arm(app, base, reading, False)
    except arms.ArmError as error:
        raise phases.PhaseError(str(error)) from None
    effective = {**{key: value for key, value in row["config"].items() if value is not None},
                 **{key: value for key, value in options.items() if value is not None}}
    effective["kv_type"] = arms.kv_type_of(adapter, entry["descriptor"])
    if logs.family(base.engine) == "llama":
        effective["kv_f16_only"] = llama.kv_f16_only(entry["descriptor"]) is not None
        effective["cache_room_mib"] = row["cache_room_mib"]
        effective["measured_steps"] = matrix.llama_steps(app.registry.steps(base.model_id).get(base.engine), adapter.kv_bytes_for(entry["descriptor"]), effective)
    return effective


def _planned(config: dict, spec: arms.ArmSpec, reading: dict) -> tuple:
    """(the options the arm would start with, the matrix's row config for the arm's own plan request): the row's config with the arm's options on top, nulls dropped (as
    `arms._choose` makes them), and the row's config alone, which is what the matrix planned for the context, the drafter, the draft micro-batch, the cache and the load mode the arm asks
    for. ArmError for an arm that the matrix refuses."""
    _, _, options, row = arms.check_arm(arms.arm_app(config, spec), spec, reading, False)
    planned = {key: value for key, value in row["config"].items() if value is not None}
    return {**planned, **{key: value for key, value in options.items() if value is not None}}, planned, row


def _launch_key(config: dict, spec: arms.ArmSpec, campaign: Campaign, root: str) -> str:
    """The launch of `spec` as one string that two arms share only when they start the same engine the same way: the command line without the port (a free one is picked at each
    plan), the variables the launch sets and the files it writes (a Strata engine's run config), with the arm's own directory named alike. Nothing is started or written."""
    arm_dir = os.path.join(campaign.dir, "series", SCREEN_SID, "arms", spec.name)
    launched = arms.plan_launch(spec, arm_dir, config, root, None, memory=False)
    argv, skip = [], False
    for word in launched["argv"]:
        if skip:
            skip = False
        elif word == "--port":
            skip = True
        else:
            argv.append(word.replace(arm_dir, "<arm>"))
    files = {path.replace(arm_dir, "<arm>"): text.replace(arm_dir, "<arm>") for path, text in launched["files"].items()}
    return json.dumps([argv, launched["env_set"], files], sort_keys=True)


class _Base:
    """What the screen asks of the base arm for every candidate and computes once: the options it would start with and the matrix's plan for it (`_planned`), the launch it would make
    (`_launch_key`), and the reading of the machine that the plans are made on (the launcher's own engine's RAM counted free: the hold stops it before an arm starts)."""

    def __init__(self, config: dict, spec: arms.ArmSpec, campaign: Campaign, root: str):
        self.config, self.campaign, self.root = config, campaign, root
        self.reading = phases._planning_machine(config, root)[0]
        self.chosen, self.planned, _ = _planned(config, spec, self.reading)
        self.options = spec.options
        self.launch = _launch_key(config, spec, campaign, root)


def _arm_problem(base: _Base, spec: arms.ArmSpec, found: dict) -> tuple:
    """(why the arm must not be made or None, what else the arm moves): the arm is checked against the matrix and the base before any GPU time.

    - the arm's start has the same command line, variables and run config as `base1`: the base against the base (`_launch_key`);
    - the matrix's row for it says the layers it keeps on the host are fewer than its plan needs (the gate `host_layers`: the matrix plans the `-ub` and the layers that an arm asks for, and fewer
      layers than its count leave more on the card than it computed to fit; the row's findings that depend on the memory left now are not refused here, this one is the card's own);
    - the matrix's row for it says the expert cache asked for does not fit (`expert_cache_tight`: HIP does not spill into system memory, so the start would stop);
    - a `memory_lever` knob whose arm leaves the plan where the base's is (`knobs`: nothing it frees is used).

    What else the arm moves is `{option: [the base's, the arm's]}` for each option of `knobs.PLACEMENT` that the arm's own change did not set and whose value is not the base's: a K/V
    type that needs more layers on the host is two changes in one arm, and the report says so."""
    try:
        chosen, planned, row = _planned(base.config, spec, base.reading)
    except arms.ArmError as error:
        return str(error), {}
    try:
        same = _launch_key(base.config, spec, base.campaign, base.root) == base.launch
    except arms.ArmError as error:
        return str(error), {}
    if same:
        return "it starts the same engine in the same way as base1 (the same command line, variables and run config): it would be the base against the base", {}
    short = [found_gate["message"] for found_gate in row["gates"] if found_gate["code"] == "host_layers" and not found_gate["ok"]]
    if short:
        return short[0], {}
    tight = [warning["message"] for warning in row["warnings"] if warning["code"] == "expert_cache_tight"]
    if tight:
        return tight[0], {}
    if found.get("memory_lever") and all(base.planned.get(key) == planned.get(key) for key in knobs.PLACEMENT):
        return ("it is a memory lever and the matrix plans the same placement with it as for base1: what it frees is not used, so it would be the base against the base"), {}
    named = {key for key in {*spec.options, *base.options} if spec.options.get(key) != base.options.get(key)}
    moved = {key: [base.chosen.get(key), chosen.get(key)] for key in knobs.PLACEMENT if key not in named and base.chosen.get(key) != chosen.get(key)}
    return None, moved


def _candidates(config: dict, base: arms.ArmSpec, catalog: list, intake: dict, row: dict, root: str, campaign: Campaign, made: frozenset | set = frozenset(),
                beyond: dict | None = None) -> tuple:
    """(the arms that stay, the candidates left out, the knobs that do not apply, {arm: what the memory says against it}) for `catalog`
    on the base `base`, whose row is `row`. Each accepted entry is `(knob, spec, what else the arm moves)`. `made` are the arms that a series of the screen made already (`--again` makes none
    of them twice), `beyond` maps a knob's id to the numbers of its ladder that the report named, which become arms too (`knobs.arm_specs`)."""
    accepted, left_out, not_applicable, warned = [], [], [], {}
    context = None
    for found in catalog:
        why = knobs.applicable(found, base.engine, intake, row)
        if why:
            not_applicable.append({"knob": found["id"], "reason": why})
            continue
        try:
            every = knobs.arm_specs(base, found, row, config, (beyond or {}).get(found["id"], ()))
        except knobs.KnobError as error:
            not_applicable.append({"knob": found["id"], "reason": str(error)})
            continue
        specs = [spec for spec in every if spec.name not in made]
        if not specs:
            not_applicable.append({"knob": found["id"], "reason": "every value was made in an earlier series of the screen" if every else "every value is what the base arm has already"})
        for spec in specs:
            try:
                warned.update(phases.check_arms(config, [spec], root, campaign))
                try:
                    context = context or _Base(config, base, campaign, root)
                except arms.ArmError as error:
                    raise phases.PhaseError(str(error)) from None
                problem, moved = _arm_problem(context, spec, found)
            except phases.PhaseError as error:
                left_out.append({"knob": found["id"], "value": spec.name, "reason": str(error)})
                continue
            if problem:
                left_out.append({"knob": found["id"], "value": spec.name, "reason": problem})
                warned.pop(spec.name, None)
            else:
                accepted.append((found, spec, moved))
    return accepted, left_out, not_applicable, warned


def recipe_name(key: dict) -> str:
    """How a refusal and a note call the recipe of `key`: the architecture, the engine and where the weights live."""
    return "the recipe of %s on %s (memory %s)" % (key["arch"], key["engine"], key["memory"])


def _base_facts(campaign: Campaign, config: dict, first: arms.ArmSpec, row: dict, root: str, layers) -> dict:
    """The facts of the base arm (`cookbook.base_facts`) before it runs: its row, the command line and environment of the launch it would make (`arms.plan_launch`: nothing is
    started and nothing is written, the memory the card has left now is not judged, `phases.check_arms` did) and, for a Strata engine, the run config in the files of that launch
    (the engine's own arguments and variables), and `layers`, those of the model. A recipe compares them with those of the base1 its entries ran."""
    try:
        launched = arms.plan_launch(first, os.path.join(campaign.dir, "series", SCREEN_SID, "arms", FIRST), config, root, None, memory=False)
    except arms.ArmError as error:
        raise phases.PhaseError(str(error)) from None
    return cookbook.base_facts(row, launched["argv"], launched["env_set"], arms.run_configs(launched["files"]), layers)


def _by_recipe(campaign: Campaign, config: dict, base: arms.ArmSpec, row: dict, intake: dict, accepted: list, workloads: list, root: str) -> tuple:
    """(the arms that stay, [{"knob", "value", "reason"}] of the arms the recipe leaves out, the recipe's hints, the note that says why nothing was left
    out or None, the recipe's name or None) for the `accepted` arms of `base`, judged on `workloads`. The recipe is the one of the intake and the base's engine in this
    repository; with none (no entry) nothing changes, and neither does a base that is not plain (`cookbook.beyond_plain`). CookbookError for a recipe that cannot be read or
    judged."""
    extra = cookbook.beyond_plain(base)
    layers = intake["model"].get("layers") if isinstance(intake.get("model"), dict) else None
    key, advice = cookbook_advice.ask(intake, base.engine, trees.REPO_ROOT, cookbook.traits_of(campaign, config["data_dir"]), workloads, None if extra else (lambda: _base_facts(campaign, config, base, row, root, layers)),
                                      cookbook.catalog_changes(base.engine), cookbook.catalog_at_fill(base.engine), cookbook.catalog_by_ram(base.engine), config)
    if advice is None:
        return accepted, [], [], None, None
    name = recipe_name(key)
    if extra:
        return accepted, [], [], "the base arm has %s: %s judged the values against a plain base and leaves nothing out" % (", ".join(extra), name), name
    stay, left = [], []
    for found, spec, moved in accepted:
        if spec.name in advice.skip_values:
            left.append({"knob": found["id"], "value": spec.name, "reason": advice.skip_values[spec.name]})
        else:
            stay.append((found, spec, moved))
    return stay, left, list(advice.hints), None, name


def candidates_file(sid: str) -> str:
    """The file of the dossier that holds what the plan of the series `sid` decided: `screen/CANDIDATES.json` for `screen`, `screen/CANDIDATES-<word>.json` for `screen-<word>`."""
    return CANDIDATES_FILE if sid == SCREEN_SID else "screen/CANDIDATES-%s.json" % sid[len(SCREEN_SID) + 1:]


def _keep(campaign: Campaign, sid: str, decided: dict) -> None:
    """Write what the plan of the series `sid` decided into its file of the dossier (`candidates_file`)."""
    os.makedirs(os.path.join(campaign.dir, os.path.dirname(CANDIDATES_FILE)), exist_ok=True)
    fsio.write_json(os.path.join(campaign.dir, candidates_file(sid)), decided)


def screen_series(campaign: Campaign) -> list:
    """The series of the screen, in the order the report reads them: `screen`, then those that `--again` made (`screen-<word>`, by the word) and that were not given up (`drop-series`)."""
    directory = os.path.join(campaign.dir, os.path.dirname(CANDIDATES_FILE))
    words = sorted(found.group(1) for found in map(_AGAIN_FILE.fullmatch, os.listdir(directory) if os.path.isdir(directory) else []) if found)
    return [SCREEN_SID] + [sid for sid in ("%s-%s" % (SCREEN_SID, word) for word in words)
                           if not os.path.exists(os.path.join(campaign.dir, "series", sid, "DROPPED.json"))]


def _again(campaign: Campaign, config: dict, word: str, knob_ids: list | None) -> dict:
    """What `--again <word>` follows: `{"sid", "candidates", "made", "beyond"}`, the series it will make (`screen-<word>`), the plan of the first series of the screen (its base and
    workloads), the names of the arms that the series so far made, and for each knob the numbers that their report names (`next_arms`). PhaseError for a word that is no series name, for a
    call without `--knobs`, for a phase that has no series to follow or is decided (`reopen` sets it back) and for a series of the screen that has not finished."""
    slug = campaign.state["slug"]
    if not _WORD.fullmatch(word):
        raise phases.PhaseError("--again names the series `%s-<word>`: the word is letters and digits, as `a` or `p2`, not %r" % (SCREEN_SID, word))
    if knob_ids is None:
        raise phases.PhaseError("--again needs --knobs: it makes arms for the knobs it names, the catalog's values that no series of the screen made and the numbers that the report "
                                "names (`scripts/overgear next %s` says which knobs), and no other" % slug)
    status = campaign.phase_status("screen")
    if status == "pending":
        raise phases.PhaseError("there is no screen series to follow: scripts/overgear %s" % COMMAND_LINES["screen"].format(slug=slug))
    if status in ("done", "skipped"):
        raise phases.PhaseError("the screen is %s: `scripts/overgear reopen %s screen \"<why>\"` sets it back to running while confirm is not done, and then `--again` adds its series"
                                % (status, slug))
    document, first = _document(campaign, config)
    return {"sid": "%s-%s" % (SCREEN_SID, word), "candidates": first, "made": {arm["name"] for arm in document["arms"]},
            "beyond": {item["knob"]: item["values"] for item in document["next_arms"]}}


def _base_fields(first: arms.ArmSpec) -> dict:
    """The base arm's fields without its name and workloads: the `base` of `screen/CANDIDATES.json`."""
    fields = dataclasses.asdict(first)
    for key in ("name", "workloads"):
        del fields[key]
    return fields


LONG_PROMPT = "w4"  # the workload of the long prompt: 89,500 tokens read cold by its first request


def _fill_arms(accepted: list, wanted: list, context: int) -> list:
    """The names of the arms that are judged on the long prompt (`LONG_PROMPT`) beside the workloads asked for: those of a knob that acts at a filled context (`acts_at_fill`), whatever
    `--workloads` says, because its verdict on prompts of 75 to 100 tokens says nothing of the context it acts at and the prefill chunk shows in the cold read of the long one (the series
    judges that read: `stats.READ_SUFFIX`). None when `LONG_PROMPT` was asked for already, or when the campaign's context cannot hold the prompt (`workloads.W4_MIN_CONTEXT`: the arm would
    fail on its first request); the report then says that the arms of such a knob were judged on short prompts only (`short_only`)."""
    if LONG_PROMPT in wanted or context < workloads.W4_MIN_CONTEXT:
        return []
    return [spec.name for found, spec, _ in accepted if found.get("acts_at_fill")]


def plan(campaign: Campaign, config: dict, base_file: str, knob_ids: list | None, workload_names: list | None, root: str = "/",
         rule_overrides: dict | None = None, no_recipe: bool = False, again: str | None = None, without: list | None = None) -> dict:
    """Phase 7. Make the series `screen` of the base arm in `base_file` (a JSON object with the fields of an `ArmSpec`; a `workloads` key in
    it is replaced) and submit its run as a job. Returns {"sid", "job", "arms", "workloads", "left_out", "not_applicable", "by_recipe", "hints",
    "recipe_note", "warnings", "without"}.

    With `again` (a word) the series is `screen-<word>` in a screen that has its first series, finished and reported or not yet reported (`_again`): the same base (`base_file` must be the
    base of the first series), `knob_ids` required, the judged workloads of the first series unless `workload_names` says others, and, of the knobs named, the arms that no series of the
    screen made: the catalog's values, and the numbers that the report names past the end of a knob's ladder (`next_arms`; `knobs.arm_specs` makes them). The recipe is not read (named knobs
    are never filtered), the plan is `screen/CANDIDATES-<word>.json`, and the report that was made is taken away: it does not hold the new series.

    `without` names the knobs of the catalog that get no arm, because somebody measured them already (the loop of `improve`, in an install); every other one is tried, and the recipe is read as with none left
    out. They are kept in `screen/CANDIDATES.json`. Refused beside `knob_ids` and `again`, which say which knobs are tried.

    `knob_ids` name the knobs to try (default: the catalog of the base's engine), `workload_names` the judged workloads (default `u2` and
    `u5`; the probe is refused: it is added to every llama.cpp arm), `rule_overrides` as in `phases.confirm`. The arm of a knob that acts at a filled context (`acts_at_fill`) also runs
    and is judged on the long prompt `w4`, and so do `base1` and `base2` then (`_fill_arms`), unless `w4` was asked for or the campaign's context cannot hold its prompt. The arms are `base1`, the arm of
    each value of each knob that applies, in catalog order (`knobs.arm_specs`), and `base2`; a llama.cpp arm has `["x3"] + the workloads`, a
    Strata arm the workloads alone. The row that decides whether a knob applies is the base's matrix row with its options and `kv_type`
    (`base_row`). `left_out` lists `{"knob", "value", "reason"}` for each candidate that was refused (an option the engine does not have, a
    draft K/V flag on a target that is not f16, a context that does not fit, fewer layers on the host than the matrix's plan needs, an expert cache that does not fit, an arm that starts what
    base1 starts, a memory lever whose plan does not move: `_arm_problem`); `not_applicable` lists `{"knob", "reason"}` for each knob that did
    not apply to the base; `warnings` maps an arm to what the memory left now says against it, when the card is not free (`phases.confirm`).

    The recipe of earlier campaigns on this architecture, engine and memory placement (`overgear.cookbook`) takes out of the arms the values its
    advice skips (`cookbook_advice.advise`: judged slower or without effect on a build, card, format and size like this one): `by_recipe` lists
    `{"knob", "value", "reason"}` for each, and `hints` the sentences for the entries that no longer judge this model. It is read only without
    `no_recipe` and without `knob_ids` (named knobs are never filtered), and it filters nothing, with `recipe_note` saying why, when the base arm has
    more than a plain base (`beyond_plain`). A candidate the matrix refused stays in `left_out` and is not judged by the recipe. `by_recipe` and
    `hints` are kept in `screen/CANDIDATES.json`.

    The model that drives the command is checked first (`handoff.refuse_own_driver`), then the base's engine (it needs a catalog), the base
    (`phases.check_arms`), each candidate, the recipe (CookbookError when it cannot be read) and the series (`series.check`), all before the phase
    starts: a refusal leaves it pending and makes no series and no job. No arm to try is a refusal too, with the reason of every knob; when the recipe
    left out every arm that applied, it names the recipe and gives the `skip` line that closes the phase with it as the reason and the option
    `--no-recipe`. When the recipe or `without` left something out, that refusal writes `screen/CANDIDATES.json` all the same, with no arm in it: a phase that is skipped has no other
    record of what it was spared. A series that exists already is refused."""
    handoff.refuse_own_driver(campaign, config, os.environ)
    if without is not None and (knob_ids is not None or again is not None):
        raise phases.PhaseError("--without leaves knobs out of the whole catalog, and %s says which ones are tried: give one of the two" % ("--knobs" if knob_ids is not None else "--again"))
    follows = None if again is None else _again(campaign, config, again, knob_ids)
    sid = SCREEN_SID if follows is None else follows["sid"]
    wanted = _workloads(workload_names, campaign.state["invariants"]["context"])
    if follows is not None and workload_names is None:
        wanted = list(follows["candidates"]["workloads"])
    base = series.spec_file(base_file, wanted, replace_workloads=True)
    if base.engine not in knobs.ENGINES:
        raise phases.PhaseError("%s has no knob catalog (the engines that have one are %s)" % (base.engine, ", ".join(knobs.ENGINES)))
    catalog = _chosen(knobs.load(base.engine), knob_ids, base.engine)
    if without is not None:
        left = {found["id"] for found in _chosen(catalog, without, base.engine, "--without")}
        catalog = [found for found in catalog if found["id"] not in left]
    intake = _intake(campaign)
    probed = logs.family(base.engine) == "llama"
    first = dataclasses.replace(copy.deepcopy(base), name=FIRST, workloads=([PROBE] if probed else []) + wanted)
    warned = dict(phases.check_arms(config, [first], root, campaign))
    row = base_row(config, first, root)
    if follows is not None and _base_fields(first) != follows["candidates"]["base"]:
        raise phases.PhaseError("the base arm is not the base of the series %s: --again judges new arms against that base, so that one report holds them all (it is `base` in %s)"
                                % (SCREEN_SID, CANDIDATES_FILE))
    made, beyond = (follows["made"], follows["beyond"]) if follows is not None else (frozenset(), None)
    accepted, left_out, not_applicable, more = _candidates(config, first, catalog, intake, row, root, campaign, made, beyond)
    warned.update(more)
    by_recipe, hints, note, recipe = [], [], None, None
    if not no_recipe and knob_ids is None:
        accepted, by_recipe, hints, note, recipe = _by_recipe(campaign, config, first, row, intake, accepted, wanted, root)
        skipped = {item["value"] for item in by_recipe}
        warned = {arm: why for arm, why in warned.items() if arm not in skipped}
    decided = {"base": _base_fields(first), "row": row, "workloads": wanted, "arms": [{"name": spec.name, "knob": found["id"], "moved": moved} for found, spec, moved in accepted],
               "left_out": left_out, "not_applicable": not_applicable, "by_recipe": by_recipe, "hints": hints, "without": list(without or [])}
    if not accepted:
        if (by_recipe or without) and campaign.phase_status("screen") == "pending":  # else a series is there, and the file is of its plan
            _keep(campaign, sid, decided)
        reasons = (["%s does not apply (%s)" % (item["knob"], item["reason"]) for item in not_applicable] +
                   ["%s was left out (%s)" % (item["value"], item["reason"]) for item in left_out] +
                   ["%s was left out by the recipe (%s)" % (item["value"], item["reason"]) for item in by_recipe] +
                   ["%s was not tried (--without)" % name for name in without or []])
        message = "no knob arm to try on %s: %s" % (base.engine, "; ".join(reasons) or "the catalog is empty")
        if by_recipe:
            message += (". Every value that applies was left out by %s: to skip the phase with the recipe as the reason, run: scripts/overgear skip %s screen "
                        '"%s judged every knob value slower or without effect"; to screen them anyway, run this command again with --no-recipe'
                        % (recipe, campaign.state["slug"], recipe))
        raise phases.PhaseError(message)
    fill = _fill_arms(accepted, wanted, campaign.state["invariants"]["context"])
    longer = lambda spec: dataclasses.replace(spec, workloads=spec.workloads + [LONG_PROMPT])  # noqa: E731
    base_run = longer(first) if fill else first  # the two bases are the old side of every comparison: they run what the longest of them runs
    knob_specs = [longer(spec) if spec.name in fill else spec for _, spec, _ in accepted]
    specs = [base_run] + knob_specs + [dataclasses.replace(copy.deepcopy(base_run), name=LAST)]
    compare = [{"old": [FIRST, LAST], "new": [spec.name], "workloads": wanted + ([LONG_PROMPT] if spec.name in fill else [])} for spec in knob_specs]
    series.check(campaign, sid, "sweep", specs, compare, rule_overrides)
    campaign.start_phase("screen")
    sid = series.create(campaign, sid, "sweep", specs, compare, rule_overrides or {})
    _keep(campaign, sid, decided)
    for path in report_files(campaign) if follows is not None else ():  # the report was made without this series: `next` asks for it again
        if os.path.exists(path):
            os.unlink(path)
    if follows is not None:
        campaign.report_made("screen")  # the old report is put away, as `ncnumerics --again` puts its own: the reopening has done its work, and `next` asks for the series and then for the report
    job = jobs.submit(campaign, ["series", "run", campaign.state["slug"], sid])
    return {"sid": sid, "job": job, "arms": [spec.name for spec in specs], "workloads": wanted, "left_out": left_out,
            "not_applicable": not_applicable, "by_recipe": by_recipe, "hints": hints, "recipe_note": note, "warnings": warned, "without": list(without or [])}


# ------------------------------------------------------------------ the report

def needs_numerics(survivor: bool, exact_class: str, probe: str, numerics: str) -> bool:
    """Whether a knob arm still needs the KL gate (phase 9): it survived, its answers may differ from the base's (its class is not bitwise,
    or the probe says they do), and the gate can judge it (`numerics` is `kl`)."""
    return survivor and (exact_class != "bitwise" or probe == DIFFERS) and numerics == knobs.KL


def numerics_unmeasured(arm: dict) -> str | None:
    """The catalog's sentence when a survivor may answer differently from the base (its class is not bitwise) and nothing judges it: its `numerics` is a sentence, not `kl`, and not the
    sentence of the drafter knobs (`knobs.DRAFTS_VERIFIED`: the target verifies every draft, so the distribution the answers are drawn from is the target's, and the speed verdict decides).
    strata-inkling's and strata-nemochonk's sentences say that their gate is not built; any other sentence says why KL does not apply, and the arm is not cleared by it. Else None. Such an
    arm is not cleared: "needs numerics: no" would say it is."""
    if arm["survivor"] and arm["exact_class"] != "bitwise" and arm["numerics"] != knobs.KL and not arm["numerics"].startswith(knobs.DRAFTS_VERIFIED):
        return arm["numerics"]
    return None


def contradiction(exact_class: str, probe: str, divergence: int | None) -> str | None:
    """The sentence that says the catalog's class is contradicted by the probe, else None: a knob the catalog calls bitwise whose answers
    differ from the base's. The catalog is wrong or the build changed: the campaign stops until the class is fixed with evidence."""
    if exact_class != "bitwise" or probe != DIFFERS:
        return None
    if divergence is None:
        return "the catalog says bitwise and the probe differs in a logprob, with every token the same"
    return "the catalog says bitwise and the probe differs at token %d" % divergence


def _side(described: dict) -> float | None:
    """The mean of the arm medians of one side of a verdict, as the speed verdict pools them; None when an arm of it has no timed run."""
    values = [arm["median"] for arm in described.values() if arm]
    return round(statistics.fmean(values), 3) if values and len(values) == len(described) else None


def _probe(records: dict, name: str, base_probe: str | None) -> tuple:
    """(the probe word, the index of the first token that parts) of the arm `name` against `base1`, from the probes `records`."""
    if base_probe != IDENTICAL or records.get(name) is None:
        return NOT_DECIDABLE, None
    result = exact.compare(records[FIRST], records[name])
    if result["verdict"] == "not comparable":
        return NOT_DECIDABLE, None
    indices = [cell["first_divergence"]["index"] for cell in result["prompts"] if cell["first_divergence"]]
    return result["verdict"], min(indices) if indices else None


def _gain(arm: dict) -> float:
    """The largest gain, in percent, of the workloads that the arm's verdict calls faster (the mean of the arm medians of each side, as `_side` pools them)."""
    gains = [(arm["medians"][workload]["new"] - arm["medians"][workload]["old"]) / arm["medians"][workload]["old"] * 100
             for workload, word in arm["verdicts"].items() if word == stats.FASTER and arm["medians"][workload]["old"] and arm["medians"][workload]["new"] is not None]
    return max(gains, default=0.0)


def next_arms(catalog: dict, rows: list, arm_fields: dict, base: dict, row: dict, config: dict | None) -> list:
    """What to try past the end of a knob's list (`knobs.ladder_next`): for each knob with a ladder whose fastest survivor sits at the highest or the lowest of the numbers tried (those of its
    arms in every series of the screen, and the base's), `{"knob", "after", "option", "env" or "extra_arg", "values"}`: the arm that was fastest, the ladder's name for the number it steps
    along, and the next numbers along the ladder, which no arm of the screen tried. The fastest is the survivor with the largest gain (`_gain`). `arm_fields` maps the name of each arm to its
    fields (SERIES.json's), `base` and `row` are the first series' (`screen/CANDIDATES.json`) and `config` is the launcher's configuration, which holds the first words of a flag ladder's
    `extra_args` (`knobs.ladder_number`). A screen names them and runs none: `screen --again` makes arms for them in a series of its own."""
    named = []
    for knob_id, found in catalog.items():
        of_knob = [arm for arm in rows if arm["knob"] == knob_id]
        survivors = [arm for arm in of_knob if arm["survivor"]]
        if not found.get("ladder") or not survivors:
            continue
        best = max(survivors, key=_gain)
        kind, name = knobs.ladder_axis(found["ladder"])
        tried = [knobs.ladder_number(found, fields, row, config) for fields in [arm_fields[arm["name"]] for arm in of_knob] + [base]]
        values = knobs.ladder_next(found, [number for number in tried if number is not None], knobs.ladder_number(found, arm_fields[best["name"]], row, config), NEXT_VALUES)
        if values:
            named.append({"knob": knob_id, "after": best["name"], kind: name, "values": values})
    return named


def short_only(catalog: dict, rows: list) -> list:
    """The names of the arms whose knob acts at a filled context (`acts_at_fill`) and which were judged on prompts of 75 to 100 tokens alone (none of their verdicts is of a workload of
    `cookbook_advice.FILL_WORKLOADS`, `w4` or `cc`, or of its read cell): their verdict says nothing of the context the knob acts at, and `no difference measured` is what the micro-batch
    gave on 15 of 15 arms of five screens. `plan` gives such an arm the long prompt when the campaign's context holds it (`_fill_arms`), so these are the arms of a campaign that cannot.
    The report says so beside the table; it changes no verdict."""
    fill = tuple(cookbook_advice.FILL_WORKLOADS)
    return [arm["name"] for arm in rows if catalog[arm["knob"]].get("acts_at_fill") and not any(workload.removesuffix(stats.READ_SUFFIX) in fill for workload in arm["verdicts"])]


def report_files(campaign: Campaign) -> tuple:
    """(SCREEN.json, SCREEN.md) of the dossier: the first is the file `next_step` looks for (`campaign.REPORT_STEPS`)."""
    json_path = os.path.join(campaign.dir, REPORT_STEPS["screen"][0])
    return json_path, os.path.join(os.path.dirname(json_path), "SCREEN.md")


def _read(path: str, what: str) -> dict:
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        raise phases.PhaseError("%s is missing: %s" % (path, what)) from None
    except (OSError, ValueError) as error:
        raise phases.PhaseError("cannot read %s: %s" % (path, getattr(error, "strerror", None) or error)) from None


def _series_state(campaign: Campaign, sid: str) -> dict:
    """What the report reads of the series `sid` of the screen: `{"sid", "candidates", "data", "result", "probed", "records", "base_probe", "warnings"}`. `candidates` is the plan of the series
    (`candidates_file`), `data` its SERIES.json, `result` its RESULT.json, `probed` whether its arms ran the exactness probe (llama.cpp), `records` the probe of each arm (None for an arm whose probe is missing), `base_probe` whether
    the probes of its `base1` and `base2` are `identical`, `differs`, or None, and `warnings` the lines about its arms and its probes (those of a series that `--again` made end `(series <sid>)`).
    PhaseError while the series has no `SERIES.json` or no `RESULT.json` and when it is not the one the plan made."""
    slug = campaign.state["slug"]
    directory = os.path.join(campaign.dir, "series", sid)
    own = "" if sid == SCREEN_SID else " (series %s)" % sid
    if not os.path.isfile(os.path.join(directory, "SERIES.json")):
        raise phases.PhaseError("there is no screen series: scripts/overgear %s" % COMMAND_LINES["screen"].format(slug=slug) if sid == SCREEN_SID else
                                "the screen has no series %s: %s lists it, and `series/%s/SERIES.json` is not there" % (sid, candidates_file(sid), sid))
    if not os.path.isfile(os.path.join(directory, "RESULT.json")):
        raise phases.PhaseError("the screen series %shas not finished: %s" % ("" if sid == SCREEN_SID else sid + " ", campaign.next_step()))
    candidates = _read(os.path.join(campaign.dir, candidates_file(sid)), "`overgear screen` writes it when it makes the series")
    data = series.load(campaign, sid)
    result = _read(os.path.join(directory, "RESULT.json"), "the series has no result")
    names = [arm["name"] for arm in candidates["arms"]]
    if data["order"] != [FIRST] + names + [LAST] or [entry["new"] for entry in data["compare"]] != [[name] for name in names]:
        raise phases.PhaseError("the series %s is not the one `overgear screen` made: its arms are %s, not %s"
                                % (sid, " ".join(data["order"]), " ".join([FIRST] + names + [LAST])))
    probed = PROBE in data["arms"][0]["workloads"]
    records = {}
    if probed:
        for name in data["order"]:
            try:
                records[name] = exact.load(os.path.join(directory, "arms", name))
            except exact.ExactError:
                records[name] = None
    base_probe = None
    if probed and records[FIRST] is not None and records[LAST] is not None:
        verdict = exact.compare(records[FIRST], records[LAST])["verdict"]
        base_probe = verdict if verdict in (IDENTICAL, DIFFERS) else None
    warnings = []
    for name in data["order"]:
        arm = result["arms"].get(name)
        if arm is None:
            warnings.append("arm %s has no result%s" % (name, own))
        elif arm["failed"]:
            warnings.append("arm %s failed: %s%s" % (name, arm["failed"], own))
        elif arm["disturbed"]:
            warnings.append("arm %s ran on a machine that was not quiet: its verdicts are not evaluated%s" % (name, own))
        elif arm.get("off_card"):
            warnings.append("arm %s was %s: its verdicts are not evaluated%s" % (name, arm["off_card"], own))
    if probed and base_probe is None:
        warnings.append("the probes of %s and %s cannot be compared: no probe decides%s" % (FIRST, LAST, own))
    if base_probe == DIFFERS:
        warnings.append("%s and %s answered differently: llama.cpp is not deterministic in this setting, so no probe decides%s" % (FIRST, LAST, own))
    return {"sid": sid, "candidates": candidates, "data": data, "result": result, "probed": probed, "records": records, "base_probe": base_probe, "warnings": warnings}


def _joined(states: list, key: str) -> list:
    """The `key` lists of the plans of the series, one after the other, an entry that an earlier plan has already left out."""
    found = []
    for state in states:
        found += [item for item in state["candidates"].get(key, []) if item not in found]
    return found


def _document(campaign: Campaign, config: dict | None = None) -> tuple:
    """(the report, the plan of the first series) of the screen as `report` writes it, made from every series of the screen (`screen_series`) and written nowhere. `config` is the launcher's
    configuration, which a flag ladder reads its base's first words from (`knobs.ladder_number`); `firemine.config.load()` when it is not given and a knob of the screen needs it.
    PhaseError for what `_series_state` refuses, for a campaign that has no catalog entry for a knob of the screen (the catalog changed after it was made) and for a candidates file of an
    older `overgear screen`."""
    slug = campaign.state["slug"]
    states = [_series_state(campaign, sid) for sid in screen_series(campaign)]
    candidates = states[0]["candidates"]
    catalog = {found["id"]: found for found in knobs.load(candidates["base"]["engine"])}
    entries = [(candidate, entry, cells, state["probed"], state["records"], state["base_probe"])
               for state in states for candidate, entry, cells in zip(state["candidates"]["arms"], state["data"]["compare"], state["result"]["compare"])]
    warnings = [warning for state in states for warning in state["warnings"]]
    rows = []
    for candidate, entry, cells, probed, records, base_probe in entries:
        name = candidate["name"]
        if "moved" not in candidate:
            raise phases.PhaseError("arm %s has no `moved` in screen/CANDIDATES.json: that screen was made by an older `overgear screen` (scripts/overgear %s makes it again)"
                                    % (name, COMMAND_LINES["screen"].format(slug=slug)))
        found_knob = catalog.get(candidate["knob"])
        if found_knob is None or name not in knobs.value_names(found_knob):
            raise phases.PhaseError("arm %s was made from knob %s, which has no such value in the catalog now (`scripts/overgear knobs`): the "
                                    "catalog changed after the screen was made" % (name, candidate["knob"]))
        words = {workload: cell["word"] for workload, cell in cells.items()}
        survivor = stats.FASTER in words.values() and stats.SLOWER not in words.values()
        probe, divergence = (NOT_PROBED, None) if not probed else _probe(records, name, base_probe)
        rows.append({
            "name": name, "knob": candidate["knob"], "exact_class": found_knob["exact"], "numerics": found_knob["numerics"],
            "verdicts": words, "medians": {workload: {"old": _side(cell["old"]), "new": _side(cell["new"])} for workload, cell in cells.items()},
            "probe": probe, "first_divergence": divergence, "survivor": survivor,
            "needs_numerics": needs_numerics(survivor, found_knob["exact"], probe, found_knob["numerics"]),
            "contradiction": contradiction(found_knob["exact"], probe, divergence), "moved": candidate["moved"]})
    arm_fields = {arm["name"]: arm for state in states for arm in state["data"]["arms"]}
    flagged = {knob_id for knob_id, found in catalog.items() if "extra_arg" in (found.get("ladder") or {})} & {arm["knob"] for arm in rows}
    if flagged and config is None:
        config = firemine_config.load()
    doc = {"base": candidates["base"], "base_probe": states[0]["base_probe"], "series": [state["sid"] for state in states], "arms": rows, "left_out": _joined(states, "left_out"),
           "not_applicable": _joined(states, "not_applicable"), "by_recipe": _joined(states, "by_recipe"),
           "next_arms": next_arms(catalog, rows, arm_fields, candidates["base"], candidates["row"], config),
           "short_only": short_only(catalog, rows), "flags": flags.of_campaign(campaign, candidates["base"]["engine"]), "warnings": warnings}
    return doc, candidates


def report(campaign: Campaign, config: dict | None = None) -> dict:
    """Write `screen/SCREEN.json` and `screen/SCREEN.md` in the dossier from the result and the probes of every series of the screen (`screen`, and the series `screen-<word>` that `--again`
    added) and return the document: `{"base", "base_probe", "series", "arms", "left_out", "not_applicable", "by_recipe", "next_arms", "short_only", "flags", "warnings"}`.

    `base` is the base arm's fields (without its name and workloads), `series` the names of the series the report read, `base_probe` whether the probes of `base1` and `base2` of the series
    `screen` are `identical`, `differs`, or `None` (Strata, or a probe that is missing or cannot be compared: each other series is judged by its own). Each of `arms`, one for each knob arm in the
    order they ran (the series in the order of `series`), is `{"name", "knob", "exact_class", "numerics", "verdicts", "medians", "probe", "first_divergence", "survivor", "needs_numerics",
    "contradiction", "moved"}`: `moved` what else the plan moved for the arm (the plan's, `_arm_problem`), `verdicts` the word of each judged workload (and of each read cell of the series: `w4.read`), `medians` the mean of the arm medians of each
    side (`old` the two base arms of the arm's own series, `new` the arm), `probe` the arm's probe against the `base1` of its series (`identical`, `differs`, `not decidable` when the base probes differ or an arm has
    none, `not probed` for Strata), `first_divergence` the earliest token at which its answers part from the base's, `survivor` (a workload
    "faster" and none "slower", a read cell included), `needs_numerics` (`needs_numerics`) and `contradiction` (`contradiction`). `warnings` lists the arms that
    failed, were disturbed or were off a card with room for them. PhaseError while a series has no `RESULT.json` (`the screen series has not finished: <next step>`), when the first does
    not exist, when one is not the one `plan` made and when a knob of it is no longer in the catalog. The class and the numerics are the
    catalog's now. `next_arms` is `next_arms`: the numbers past the end of a knob's ladder when its fastest survivor was the last of the numbers tried in any series. `short_only` is `short_only`: the arms of a knob that acts at a filled
    context that were judged without `w4` or `cc`. `flags` is `overgear.flags.of_campaign` for the base's engine: `{"file", "options", "unused", "words", "error"}`, the count of the switches of the engine that no start option, no knob and no table of refused flags covers and the file that lists them, or why there is none (the `engines` phase makes it).
    `by_recipe` is the plan's: the values the recipe left out, `{"knob", "value", "reason"}` each; the CANDIDATES.json of a screen
    made before there was a recipe has none, and is read as if the recipe had left nothing out. A reopened phase (`reopen`) has its report again: the mark is taken off
    (`Campaign.report_made`). The files may be written again."""
    doc, candidates = _document(campaign, config)
    json_path, markdown_path = report_files(campaign)
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    fsio.write_json(json_path, doc)
    with open(markdown_path, "w", encoding="utf-8") as stream:
        stream.write(markdown(doc, candidates))
    campaign.journal("screen", "\n".join(summary_lines(doc) + ["file: %s" % json_path]))
    campaign.report_made("screen")  # a screen that `reopen` set back to running has its report again: `decide` may close it
    return doc


# ------------------------------------------------------------------ the text of the report

def _verdict_text(word: str, medians: dict) -> str:
    old, new = medians["old"], medians["new"]
    if not old or new is None or word.startswith("not evaluated"):  # a median of 0 tok/s has no percentage
        return word
    return "%s (%.1f to %.1f tok/s, %+.1f %%)" % (word, old, new, (new - old) / old * 100)


def _probe_text(arm: dict) -> str:
    if arm["probe"] != DIFFERS:
        return arm["probe"]
    return "differs at token %d" % arm["first_divergence"] if arm["first_divergence"] is not None else "differs in a logprob"


def stops(doc: dict) -> list:
    """The contradictions of a report, one sentence each, with the arm and its knob: the campaign stops for them."""
    return ["%s (knob %s): %s" % (arm["name"], arm["knob"], arm["contradiction"]) for arm in doc["arms"] if arm["contradiction"]]


def summary_lines(doc: dict) -> list:
    """The few lines of a report that the journal keeps."""
    survivors = [arm["name"] for arm in doc["arms"] if arm["survivor"]]
    probed = bool(doc["arms"]) and doc["arms"][0]["probe"] != NOT_PROBED
    lines = ["screen of %s: %d knob arms, %d survivors (%s); base probe %s; %d left out, %d knobs not applicable%s"
             % (doc["base"]["engine"], len(doc["arms"]), len(survivors), ", ".join(survivors) or "none",
                doc["base_probe"] or (NOT_DECIDABLE if probed else NOT_PROBED), len(doc["left_out"]), len(doc["not_applicable"]),
                ", %d left out by the recipe" % len(doc["by_recipe"]) if doc["by_recipe"] else "")]
    lines += ["needs numerics: " + ", ".join(arm["name"] for arm in doc["arms"] if arm["needs_numerics"])] if any(
        arm["needs_numerics"] for arm in doc["arms"]) else []
    lines += ["STOP: " + text for text in stops(doc)]
    lines += [flags.sentence(doc["base"]["engine"], doc["flags"])]
    return lines + ["warning: " + warning for warning in doc["warnings"]]


def markdown(doc: dict, candidates: dict) -> str:
    """SCREEN.md: the report in words and tables. `candidates` is `screen/CANDIDATES.json`: the workloads that were judged and the row the knobs
    were judged on."""
    base, judged, row = doc["base"], candidates["workloads"], candidates["row"]
    lines = ["# Screen of %s on %s" % (base["model_id"], base["engine"]), ""]
    if stops(doc):
        lines += ["## STOP: the catalog contradicts the probe", "",
                  "A knob the catalog calls bitwise gave other answers than the base. The catalog is wrong or the build changed: do not go on "
                  "until the class is fixed in the catalog with evidence (overgear/docs/procedure/07-screen.md).", ""]
        lines += ["- " + text for text in stops(doc)] + [""]
    lines += ["`base1` and `base2` are the base arm run twice, before and after the knob arms; each knob arm is the base with one change, "
              "judged against both on %s. A survivor has a workload \"faster\" and none \"slower\"; a faster arm is a candidate for `confirm`, "
              "not an adoption." % ", ".join(judged), ""]
    if len(doc["series"]) > 1:
        lines += ["The screen has %d series, %s: `screen --again` made the later ones to follow a knob past its last value, each with a `base1` and a `base2` of its own, "
                  "and an arm is judged against the base arms of the series it ran in." % (len(doc["series"]), ", ".join("`%s`" % sid for sid in doc["series"])), ""]
    probes = {IDENTICAL: "`base1` and `base2` answered alike: the probe decides.",
              DIFFERS: "`base1` and `base2` answered differently: llama.cpp is not deterministic in this setting, so no probe decides.",
              None: "No probe decides (Strata arms are not probed, or a base probe is missing)."}
    lines += ["## Base probe", "", probes[doc["base_probe"]], ""]
    columns = list(dict.fromkeys([*judged, *(workload for arm in doc["arms"] for workload in arm["verdicts"])]))  # what was asked for, then what only some arms were judged on (`_fill_arms`, a read cell)
    also = ([("An arm of a knob that acts at a filled context was also judged on %s: the long prompt, and the speed at which its first request read it (`%s`, the tokens read over the "
              "wait for the first token), a dash where an arm was not." % (", ".join(workload for workload in columns if workload not in judged), "<workload>" + stats.READ_SUFFIX)), ""]
            if len(columns) > len(judged) else [])
    header = ["arm", "knob", "class", "probe"] + columns + ["survivor", "needs numerics"]
    rows = [[arm["name"], arm["knob"], arm["exact_class"], _probe_text(arm)] + [
        _verdict_text(arm["verdicts"].get(workload, "-"), arm["medians"].get(workload, {"old": None, "new": None})) for workload in columns] +
        ["yes" if arm["survivor"] else "no", "yes" if arm["needs_numerics"] else "not measured" if numerics_unmeasured(arm) else "no"]
        for arm in doc["arms"]]
    lines += ["## Arms", ""] + also + markdown_table(header, rows) + [""]
    survivors = [arm for arm in doc["arms"] if arm["survivor"]]
    lines += ["## Survivors", ""]
    if survivors:
        for arm in survivors:
            lines.append("- `%s` (knob `%s`, %s): %s%s" % (
                arm["name"], arm["knob"], arm["exact_class"], ", ".join("%s %s" % (w, word) for w, word in arm["verdicts"].items()),
                "; needs the KL gate (phase 9)" if arm["needs_numerics"] else
                "; needs numerics: %s" % numerics_unmeasured(arm) if numerics_unmeasured(arm) else ""))
    else:
        lines.append("No arm survived.")
    lines += [""]
    moved = [arm for arm in doc["arms"] if arm["moved"]]
    if moved:
        lines += ["## Also moved", "", "What the matrix planned differently for these arms beyond what their own change sets (an arm whose change needs more memory is two changes in one; "
                                       "read its verdict with that in mind): the option, the base's value and the arm's.", ""]
        lines += markdown_table(["arm", "knob", "moved"], [(arm["name"], arm["knob"], "; ".join("%s %s to %s" % (key, old, new) for key, (old, new) in arm["moved"].items())) for arm in moved])
        lines += [""]
    if doc["short_only"]:
        lines += ["## Judged on short prompts only", "", "These arms are of knobs that act at a filled context, and this screen judged them on prompts of 75 to 100 tokens: a verdict on them, "
                                                         "`no difference measured` above all, says nothing of the context they act at (`overgear screen <slug> --knobs <knob> --workloads w4` judges one on the long prompt, "
                                                         "and the recipe leaves a value out only on a verdict at `w4` or `cc`): " + ", ".join(doc["short_only"]) + ".", ""]
    if doc["next_arms"]:
        lines += ["## Next values to try", "", "The fastest arm of these knobs was the last of the numbers tried, so the best value may lie past it. No arm of this screen tried these "
                                               "(`screen --again <word> --knobs <knob>` makes arms for them in a series of their own):", ""]
        lines += markdown_table(["knob", "fastest", "sets", "try"], [(item["knob"], item["after"], next(item[kind] for kind in knobs.LADDER_KINDS if kind in item),
                                                            ", ".join(str(number) for number in item["values"])) for item in doc["next_arms"]])
        lines += [""]
    lines += ["## Left out", "", "Candidates that applied and were refused before they started:", ""]
    lines += markdown_table(["knob", "value", "reason"], [(item["knob"], item["value"], item["reason"]) for item in doc["left_out"]]) if doc["left_out"] else ["None."]
    if doc["by_recipe"]:
        lines += ["", "## Left out by the recipe", "", "Values that the recipe of this architecture and engine judged slower or without effect in earlier campaigns, "
                  "so no arm was made for them (`--no-recipe` screens them all):", ""]
        lines += markdown_table(["knob", "value", "reason"], [(item["knob"], item["value"], item["reason"]) for item in doc["by_recipe"]])
    lines += ["", "## Not applicable", "", "Knobs of the catalog that do not apply to this base:", ""]
    lines += markdown_table(["knob", "reason"], [(item["knob"], item["reason"]) for item in doc["not_applicable"]]) if doc["not_applicable"] else ["None."]
    lines += ["", "The knobs were judged on the base's row: %s." % ", ".join("%s %s" % (key, value) for key, value in sorted(row.items())), ""]
    lines += ["## Switches of the engine that nothing uses", "", "The catalog is what overgear knows to try; the engine's own `--help` lists more. Turning one of those into a knob is the driver's work "
              "(its exactness class and its numerics sentence), and none is a verdict.", "", "- " + flags.sentence(base["engine"], doc["flags"]), ""]
    if doc["warnings"]:
        lines += ["## Warnings", ""] + ["- " + warning for warning in doc["warnings"]] + [""]
    return "\n".join(lines)


# ------------------------------------------------------------------ commands

def _cmd_screen(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    result = plan(campaign, firemine_config.load(), args.base, phases.words(args.knobs), phases.words(args.workloads), root=args.root,
                  rule_overrides=series.rule_overrides(args), no_recipe=args.no_recipe, again=args.again, without=phases.words(args.without))
    phases.created(campaign, result["sid"])
    print("workloads: %s" % " ".join(result["workloads"]))
    for item in result["left_out"]:
        print("left out: %s (%s): %s" % (item["value"], item["knob"], item["reason"]))
    for item in result["not_applicable"]:
        print("not applicable: %s (%s)" % (item["knob"], item["reason"]))
    for item in result["by_recipe"]:
        print("left out by the recipe: %s (%s): %s" % (item["value"], item["knob"], item["reason"]))
    for name in result["without"]:
        print("not tried: %s (--without)" % name)
    for hint in result["hints"]:
        print("recipe hint: %s" % hint)
    if result["recipe_note"]:
        print("recipe: %s" % result["recipe_note"])
    for arm, why in result["warnings"].items():
        print(phases.memory_warning("arm %s: %s" % (arm, why)))
    jobs.announce(campaign, result["job"])
    return 0


def _cmd_report(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    doc = report(campaign)
    json_path, markdown_path = report_files(campaign)
    with open(markdown_path, encoding="utf-8") as stream:
        print(stream.read())
    for path in (json_path, markdown_path):
        print("file: %s" % path)
    for text in stops(doc):
        print("STOP: %s" % text)
    print("next: %s" % campaign.next_step())
    return 0


def register(subparsers) -> None:
    screen_ = cli.add_command(subparsers, "screen", "phase 7: one arm for each knob that applies to the base arm, with an exactness probe, as a job",
                              cli.guarded(_cmd_screen, ERRORS))
    screen_.add_argument("slug")
    screen_.add_argument("--base", required=True, metavar="arm.json", help="the base arm (the baseline's winner), a JSON object with the fields of an ArmSpec")
    screen_.add_argument("--knobs", help="comma-separated knob ids (default: every knob of the base's engine that applies)")
    screen_.add_argument("--without", metavar="IDS", help="comma-separated ids of knobs that get no arm, all the others being tried (not beside --knobs or --again)")
    screen_.add_argument("--workloads", help="comma-separated judged workloads (default: u2,u5; the probe x3 is added to every llama.cpp arm)")
    screen_.add_argument("--no-recipe", action="store_true", help="screen every value, including those the recipe of earlier campaigns judged slower or "
                                                                   "without effect (the recipe is not read with --knobs either)")
    screen_.add_argument("--again", metavar="WORD", help="add the series screen-WORD to the screen (running, or decided and set back by `reopen`): the same base, and for the knobs named in --knobs "
                                                         "the values that no series of the screen made and the numbers that the report names past the end of a knob's ladder")
    series.add_rule_option(screen_)
    screen_.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests

    report_ = cli.add_command(subparsers, "screen-report", "phase 7: read the screen's result and probes and write SCREEN.json and SCREEN.md",
                              cli.guarded(_cmd_report, ERRORS))
    report_.add_argument("slug")
