"""`explore`: one arm outside a series, run beside the figures of an arm that ran, with no verdict.

An A-B-B-A takes an hour and gives a word of the series (`faster`, `slower`, `no difference measured`). Most ideas do not deserve it, and on 2026-12-19 three were dropped in ten
minutes each by one arm run by hand beside the figures of the last series. This module is that arm as a command:

- `explore <slug> <arm file> --against <sid>/<arm> --workloads u2,ccn --name <name>` checks everything that can be checked before the GPU is asked for and submits the job
  `explore-run`. It holds the GPU as a series does (`series.gpu_hold`), waits for a quiet machine, and runs the arm (`arms.run_arm`) under the **rules that the base's series froze**
  (so the arm sends the same requests, in the same order, as the base's arms did) into `<campaign>/explore/<name>/`: `arm.json` and the engine's files, and beside them `EXPLORE.json` and
  `EXPLORE.md`. Nothing is written under `series/`, and no phase reads the exploration yet.
- The **base** is `<sid>/<arm>` of the same campaign. Its **twin**, when it has one, is the other arm of its side of an A-B-B-A (the other arm of the same letter): the two arms of one
  configuration say how far apart two runs of the same thing are, which is the measure that a difference must beat. In a sweep the twin is an arm that says the same under another name. With one arm only the spread is the larger of 2 % of its median and half
  the range of its requests over the root of their number, and the record says which one was used.
- The word of a workload is `better` when the explored arm's median is over the base's highest arm median by more than the spread and by more than 2 %, `worse` when it is under the
  lowest by as much, else `unclear`. It is never a word of a series: nothing here is `faster`, and nothing is adopted. What is `better` goes to one A-B-B-A against the base.
  The arms are compared on the requests that all of them have a figure for and that the graphics driver paused in none of them (`seriesresult.left`, which the series judges with), and a
  workload that the arms read cold has a second cell, `<workload>.read`, for its prompt reading.
- An exploration that can no longer be `better` **stops** (`far_worse`): when a whole workload is `worse` and more than 6 % under the base's lowest arm (`STOP_MARGIN`), the workloads after it are not
  sent, and their cells say why. One `worse` cell keeps the whole from `better`, and only what is `better` goes to an A-B-B-A. Half a workload decides nothing (the first five of ten prompts read
  -7.5 % in an arm whose ten ended at +1.5 %), and a prompt reading ends nothing either.
- Refused before the GPU is asked for: a base of another model, another context or another K/V type than the arm's plan says, a base arm that failed or was off a card with room for it (`seriesresult.off_card_arms`), and a base whose workloads lack one that
  was asked for. So is a base that asked the model for another effort than the arm would now. After the run, figures that cannot be compared are not compared: an engine binary that changed between the
  base's run and this one under the same variant, a model, context, K/V type or
  effort (the word that the brain's requests asked for) that is not the base's. Noted and not refused: other programs that used more than 2 cores, a request that the driver paused, a base or a twin that did not have the machine to itself, and
  the settings of the machine that the base's record does not have. An arm that `series` would mark DISTURBED (`seriesresult.disturbed_arms`: the machine was not quiet when it started, another process held the card or
  other programs used more CPU than the rule allows while it ran), a reservation that the launcher dropped while it ran, and everything that `series` calls a regime that differs (`seriesresult._regime`: the machine
  of the base was another one) withhold the word (`unclear`) and keep the figures: `improve` reads the word and no note. So does an arm that was off a card with room for it, which is not run again. An arm that was disturbed, or whose reservation was dropped, is run again first, at once
  and one time, as a series does it (`series.run_again`, by the base's `repeat_disturbed`): the first run is put aside in `disturbed/`, where nothing reads it, and only the second one's figures are compared.
- A card that is not free is no finding about the arm: it is waited for as a series waits for it, again when another program took it while a quiet machine was waited for (`series._wait_for_machine`) or while the
  arm got ready (`arms.run_arm`), and then it is the machine's error (`series.SeriesError`, `gate.GateError`), which leaves no record. The engine that runs is
  named in `RUNNING.json` beside the arm, so that the one that a killed exploration left on the card is stopped by the next exploration of the campaign, once that holds the GPU.
- A speed counts only when the answers are still the model's (`overgear.answers`): the explored arm's answers are looked at beside those of the base and of its twins (the same prompts, at the
  same sampling), and where more of them ended before the token limit than in the base (or the share of the drafts accepted moved with the same options) the engine may no longer compute the
  model: the word is withheld (`unclear`, every cell too, the figures kept) with the sentence that says what was seen, as for a machine that was not quiet.
- And that is looked at before the arm runs when its engine binary is not the base's (`overgear.same`, strata-nemochonk's): one start of each engine with the same forced answers, and the KL between their
  distributions against the base's own repetition. `far` runs no timed arm at all (`unclear` in every cell, the sentence names the figures and where to look); `unsure` runs it and says that the numerics
  come before any adoption; a start that fails fails the exploration, with that reason and no speed.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import dataclasses
import glob
import json
import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

from firemine import config as firemine_config
from overgear import answers, arms, cli, fsio, gate, handoff, jobs, launcher, paths, phases, rules, same, series, seriesresult, stats
from overgear import workloads as catalog
from overgear.campaign import Campaign
from overgear.common import now as _now, say as _say

EXPLORE_DIR = "explore"
EXPLORE_JSON = "EXPLORE.json"
EXPLORE_MD = "EXPLORE.md"
RUNNING = "RUNNING.json"  # the engine of the arm that runs, {"arm", "pgid", "start_ticks"}, as the `running` of a series' progress.json: there from the engine's start to its end
BETTER, WORSE, UNCLEAR = "better", "worse", "unclear"
# The share of the base's median that a difference must exceed, besides the spread.
MIN_REL = 0.02
# How far under the base's lowest arm a whole workload ends an exploration (`far_worse`), in times the 3 % that a verdict asks for (`stats.MIN_REL`): 6 %. Every value up to 2.8 stops the same five of
# the 29 explorations on disk on 2026-12-22 (four `worse` and one `unclear`, the words that they had when they ran whole).
STOP_MARGIN = 2
# Other programs that used more cores than this while the arm ran are noted: the CPU's share of an engine's step is the arm's alone only when nothing else uses the cores. More than the rule
# `verdict.max_others_cores` is a disturbance, which withholds the word.
OTHERS_CORES = 2
_AGAINST = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)")
SAY_NO_VERDICT = "an exploration gives no verdict and adopts nothing: what is better goes to one A-B-B-A against the base"


class ExploreError(ValueError):
    pass


class OtherEffort(ExploreError):
    """The base was asked for another effort than the model would be now: the base's fault, and no finding about the arm."""


ERRORS = phases.ERRORS + (ExploreError, same.SameError)


# ------------------------------------------------------------------ the base

def explore_root(campaign: Campaign) -> str:
    return os.path.join(campaign.dir, EXPLORE_DIR)


def explore_dir(campaign: Campaign, name: str) -> str:
    return os.path.join(explore_root(campaign), name)


def parse_against(text: str) -> tuple[str, str]:
    """(the series, the arm) of `<sid>/<arm>`; ExploreError for any other form."""
    found = _AGAINST.fullmatch(text) if isinstance(text, str) else None
    if not found:
        raise ExploreError("a base is written <sid>/<arm> (for example s1/A1), not %r" % (text,))
    return found.group(1), found.group(2)


def _read_json(path: str, what: str):
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except OSError as error:
        raise ExploreError("cannot read %s %s: %s" % (what, path, error.strerror or error)) from None
    except ValueError as error:
        raise ExploreError("%s %s is not valid JSON: %s" % (what, path, error)) from None


@dataclass
class Base:
    """What an exploration is compared with: the arm `name` of series `sid` (`arm` is its `arm.json`), its `twins` (`[(name, arm.json)]`, the other runs of the same arm in the series, `_twin_names`, that
    can be used), the rules its series froze, and the notes that their own records give (an arm that did not have the machine to itself)."""
    against: str
    sid: str
    name: str
    arm: dict
    twins: list
    rules: dict
    notes: list


def _usable(arm: dict) -> str | None:
    """Why the arm.json cannot be a base or a twin, None when it can: it failed, or where its memory was slowed it down (`seriesresult.off_card_arms`), and beside it every arm would read better."""
    away = seriesresult.off_card_arms({"arm": arm})
    return "failed: %s" % arm["failed"] if arm.get("failed") else "was %s" % away["arm"] if away else None


def load_base(campaign: Campaign, against: str, workloads: list[str]) -> Base:
    """The base `<sid>/<arm>` of the campaign. ExploreError for a series or an arm that is not there (with its path), for rules that were never frozen (a series that was never run), for
    an arm that failed or was off a card with room (`_usable`), and for an arm whose summary lacks a workload that was asked for."""
    sid, name = parse_against(against)
    directory = os.path.join(campaign.dir, "series", sid)
    if not os.path.isdir(directory):
        raise ExploreError("no series %s: %s does not exist" % (sid, directory))
    arm_path = os.path.join(directory, "arms", name, "arm.json")
    if not os.path.isfile(arm_path):
        raise ExploreError("no arm %s: %s does not exist" % (against, arm_path))
    arm = _read_json(arm_path, "the arm")
    if _usable(arm):
        raise ExploreError("the base %s %s: it measured nothing to be compared with" % (against, _usable(arm)))
    summary = arm.get("summary") or {}
    lacking = [workload for workload in workloads if workload not in summary]
    if lacking:
        raise ExploreError("the base %s has no timed figure of %s (its workloads are %s)" % (against, ", ".join(lacking), ", ".join(summary) or "none"))
    try:
        frozen = rules.check(os.path.join(directory, "RULES.json"))
    except rules.RulesError as error:
        raise ExploreError("series %s has no frozen rules, so its arms did not run as a series: %s" % (sid, error)) from None
    notes, twins = [], []
    for twin in _twin_names(directory, name):
        twin_path = os.path.join(directory, "arms", twin, "arm.json")
        try:
            found = _read_json(twin_path, "the twin") if os.path.isfile(twin_path) else None
        except ExploreError as error:
            found, notes = None, notes + [str(error)]
        if found is None:
            notes.append("the twin %s/%s has no record: the spread is not taken from it" % (sid, twin))
        elif _usable(found):
            notes.append("the twin %s/%s %s: the spread is not taken from it" % (sid, twin, _usable(found)))
        else:
            twins.append((twin, found))
    progress = os.path.join(directory, "progress.json")  # what the series itself said of its arms: the wait for a quiet machine that ran out, a reservation that was lost
    marked = (_read_json(progress, "the progress of the series").get("disturbed") or {}) if os.path.isfile(progress) else {}
    ran = {name: arm, **dict(twins)}
    disturbed = seriesresult.disturbed_arms(ran, {"disturbed": {each: sample for each, sample in marked.items() if each in ran}}, frozen)
    notes[:0] = ["the %s %s/%s did not have the machine to itself (%s): its figures may be low"
                 % ("base" if each == name else "twin", sid, each, ", ".join(disturbed[each].get("why") or ["no reason recorded"])) for each in ran if each in disturbed]
    return Base(against, sid, name, arm, twins, frozen, notes)


def vram_of_others(campaign: Campaign, root: str, note) -> int:
    """The bytes of VRAM that other programs hold while no engine is on the card, as an arm reads its `vram_before`; called with the GPU held. An engine that a killed exploration left is stopped
    first, and the figure is read until it has stopped falling: the launcher's engine was stopped for the hold a moment ago, and an engine gives its VRAM back over some moments after its end."""
    _stop_leftovers(campaign, note)
    series.wait_for_card(root, note)
    used = gate.card(root)["vram_used"]
    while True:
        time.sleep(series.CARD_POLL_S)
        last, used = used, gate.card(root)["vram_used"]
        if used >= last:
            return used


def why_no_base(campaign: Campaign, against: str, workloads: list[str], root: str, vram_used: int) -> list[str]:
    """Why an exploration that runs now beside the base `<sid>/<arm>` would have no word, as sentences; an empty list when it can have one. `load_base` refuses the base (a series that an older
    overgear froze), or its arm or a twin did not run on the machine as it is now: `seriesresult._regime` by the rules that the base's series froze, which compares arms that ran, asked before there is one.
    The VRAM that other programs hold now (`vram_used`: `vram_of_others`) is more than `verdict.max_vram_before_gap_mib` from what was in use before an arm started, a setting of the machine has
    another value now (`gate.machine_state`, less `gate.MACHINE_STATE_NOT_COMPARED`; a figure that one side lacks is not compared), or a file that the launch handed the engine was made again
    (`arm.json` `engine_files`). So is an arm that does not say which limits of the clocks it ran under (`gate.CLOCK_LIMITS`): they can change while a campaign goes on, and nothing else in its record
    would show it. And an arm whose requests of the brain asked for another word of the effort than the model would be asked for now (`arms.effort_now`) has no exploration beside it that `incomparable`
    lets have one."""
    try:
        base = load_base(campaign, against, workloads)
        asked_now = arms.effort_now(campaign.state["invariants"]["model"], workloads)
    except ValueError as error:  # an `ExploreError`, or a frozen workload that is no longer as it was
        return [str(error)]
    now, limit, why = gate.machine_state(root), base.rules["verdict"]["max_vram_before_gap_mib"], []
    for name, record in [(base.name, base.arm), *base.twins]:
        then, before = record.get("machine_state") or {}, record.get("vram_before")
        if before is not None and abs(before - vram_used) > limit * gate.MIB:
            why.append("%s had %.0f MiB of VRAM in use before its start and the card holds %.0f MiB now, more than %g MiB apart" % (name, before / gate.MIB, vram_used / gate.MIB, limit))
        why += ["%s did not record %s" % (name, field) for field in gate.CLOCK_LIMITS if field not in then]
        why += ["%s is %s in %s and %s now" % (field, then[field], name, now[field]) for field in sorted(set(then) & set(now) - set(gate.MACHINE_STATE_NOT_COMPARED)) if then[field] != now[field]]
        asked = arms.effort_sent(record)
        why += ["the effort of %s is %s in %s and %s now" % (workload, asked[workload], name, word) for workload, word in asked_now.items() if asked.get(workload, word) != word]
        why += ["%s was made again since %s ran" % (item["path"], name) for item in record.get("engine_files") or []
                if item["size"] is not None and arms._file_facts(item["path"]) != {key: item[key] for key in ("size", "mtime_ns", "files")}]
    return why


def _twin_names(directory: str, name: str) -> list[str]:
    """The other arms of the series that are the arm `name` run again: the other copies of its side of an A-B-B-A (`compare` of SERIES.json: `old` and `new` list the copies of A and of B),
    else the arms of a sweep that say the same in every field but the name and the workloads (`base1` and `base2` of a screen, the pair that `improve` makes of one arm). [] for an arm that
    ran once."""
    path = os.path.join(directory, "SERIES.json")
    if not os.path.isfile(path):
        return []
    planned = _read_json(path, "the series file")
    for entry in planned.get("compare") or []:
        for side in ("old", "new"):
            names = entry.get(side) or []
            if name in names and len(names) > 1:
                return [other for other in names if other != name]
    same = {arm["name"]: {key: value for key, value in arm.items() if key not in ("name", "workloads")} for arm in planned.get("arms") or []}
    return [other for other, fields in same.items() if other != name and name in same and fields == same[name]]


def kv_of(record: dict) -> str | None:
    """The K/V type of an arm or of a plan: the start option `kv` of a Strata engine, else the `kv_type` (or `kv`) of its `config_patch`, else the `-ctk` and `-ctv` of the command line
    of a llama.cpp arm. None when the record names none."""
    options = record.get("options") or {}
    if options.get("kv"):
        return str(options["kv"])
    for path, value in arms.patch_leaves(record.get("config_patch") or {}):
        if path and path[-1] in ("kv_type", "kv") and isinstance(value, str):
            return value
    argv = [str(word) for word in record.get("argv") or []]
    found = {}
    for flag, side in (("-ctk", "K"), ("--cache-type-k", "K"), ("-ctv", "V"), ("--cache-type-v", "V")):
        if flag in argv and argv.index(flag) + 1 < len(argv):
            found[side] = argv[argv.index(flag) + 1]
    return "K %s, V %s" % (found.get("K", "?"), found.get("V", "?")) if found else None


def _other_effort(old: dict, new: dict) -> list[str]:
    """The sentences of the workloads for which the base was asked for one effort and the arm for another: `old` is what `arms.effort_sent` says of the base, `new` what it says of the arm, or `arms.effort_now` of
    one that is still to run. A workload whose word one of the two does not say is not compared."""
    return ["effort: the base was asked for %s and the arm for %s" % (word, new[workload]) for workload, word in old.items() if new.get(workload, word) != word]


def incomparable(base: dict, other: dict, planned: bool = False) -> list[str]:
    """The reasons that figures of `other` (the `arm.json` of the exploration, or its plan as the dictionary of its arm with `planned`) cannot be compared with those of the base's
    `arm.json`: another model, another context (asked or served), another K/V type (`kv_of`), another word for the effort of the brain's requests (`arms.effort_sent`: the model was asked to
    think more, or less), and, under the same variant, another engine binary or other server files (a pin bump or a
    rebuild between the two runs: a variant is the change under exploration and may have its own binary). A plan states what it states: a field that it does not state is not compared.
    An empty list: comparable."""
    why = []
    if other.get("model_id") != base.get("model_id"):
        why.append("model: the base ran %s and the arm %s" % (base.get("model_id"), other.get("model_id")))
    contexts = []
    for getter in (lambda record: (record.get("options") or {}).get("max_context"), lambda record: (record.get("engine_context") or {}).get("served")):
        old, new = getter(base), getter(other)
        if old is not None and new is not None and old != new:
            contexts.append((old, new))
    if contexts:
        why.append("context: the base ran %s tokens and the arm %s" % contexts[0])
    old, new = kv_of(base), kv_of(other)
    if (old != new) and not (planned and new is None):
        why.append("K/V type: the base ran %s and the arm %s" % (old, new))
    why += _other_effort(arms.effort_sent(base), arms.effort_sent(other))
    if not planned and other.get("variant") == base.get("variant"):
        for key, what in (("binary_sha256", "engine binary"), ("server_sha256", "server files")):
            if other.get(key) != base.get(key):
                why.append("%s: another one than the base ran under (%s... and %s...): the engine was rebuilt between the two runs" % (what, str(base.get(key))[:12], str(other.get(key))[:12]))
    return why


# ------------------------------------------------------------------ the words

def _timed_any(arm: dict, workload: str) -> bool:
    return any(record["workload"] == workload and record["timed"] for record in arm["requests"])


def _paused_notes(counts: dict, label: str, notes: list) -> None:
    for who, found in counts.items():
        if found["paused"]:
            notes.append("%s: %d of %d timed requests of %s were paused by the graphics driver and are left out of every arm" % (who, found["paused"], found["timed"], label))


def _cell(workload: str, explored: dict, base: dict, twins: list, read: bool, notes: list) -> dict:
    """The cell of one workload (`<workload>.read` with `read`): the explored arm against the base and its twins on the requests that all of them have a figure for."""
    internal = {"explored": explored, "base": base, **{"twin%d" % number: arm for number, arm in enumerate(twins)}}
    display = {"explored": "explored", "base": base["name"], **{"twin%d" % number: arm["name"] for number, arm in enumerate(twins)}}
    entry = {"old": [key for key in internal if key != "explored"], "new": ["explored"]}
    judged = seriesresult.left(entry, workload, internal, read)
    label = "%s cold read" % workload if read else workload
    counts = {display[key]: found["counts"] for key, found in judged["arms"].items()}
    _paused_notes(counts, label, notes)
    if judged["other_length"]:
        notes.append("%d prompts of %s were read to different lengths by the arms and are left out" % (judged["other_length"], label))
    explored_values, base_values = judged["arms"]["explored"]["values"], judged["arms"]["base"]["values"]
    if not explored_values:
        return {"says": UNCLEAR, "why": "no request of %s that every arm has a figure for and the graphics driver did not pause" % label, "requests": counts}
    medians = {display[key]: stats.median(found["values"]) for key, found in judged["arms"].items() if key != "explored"}
    explored_median = stats.median(explored_values)
    highest, lowest = max(medians.values()), min(medians.values())
    if twins:
        spread, source = highest - lowest, "twin %s" % ", ".join(display[key] for key in entry["old"] if key != "base")
    else:
        floor = MIN_REL * medians[base["name"]]
        half_range = (max(base_values) - min(base_values)) / 2 / math.sqrt(len(base_values))
        spread, source = (half_range, "half the range of its %d requests over the root of their number" % len(base_values)) if half_range > floor else (
            floor, "2 % of its median (the range of its requests is smaller)")
    if highest > 0 and explored_median - highest > spread and (explored_median - highest) / highest > MIN_REL:
        says = BETTER
    elif lowest > 0 and lowest - explored_median > spread and (lowest - explored_median) / lowest > MIN_REL:
        says = WORSE
    else:
        says = UNCLEAR
    return {"says": says, **stats.describe(explored_values), "base_median": medians[base["name"]], "base_n": len(base_values), "base_arms": medians, "base_highest": highest,
            "base_lowest": lowest, "spread": spread, "spread_source": source, "vs_base": explored_median / (sum(medians.values()) / len(medians)) - 1, "requests": counts, "why": None}


def far_worse(base: Base, workloads: list[str], planned: dict[str, int]) -> Callable[[list], str | None]:
    """The `stop` of an exploration's arm (`arms.run_arm`) beside `base`: a function of the records of the requests sent so far that says why the exploration can no longer be `better`, or None. `planned`
    is how many requests, the warm-ups too, the arm sends of each of `workloads`. A workload is judged once, when its last request was sent and another workload is still to come, on the cell that `judge`
    will make of it (`_cell`: the same requests, twins and spread). It ends the arm when that is `worse` with its median under the base's lowest by more than `STOP_MARGIN` times `stats.MIN_REL`. A
    workload that no request can be judged on (each was paused, or has no figure) ends nothing."""
    limit = STOP_MARGIN * stats.MIN_REL

    def stop(requests: list) -> str | None:
        sent, workload = collections.Counter(record["workload"] for record in requests), requests[-1]["workload"]
        if sent[workload] < planned[workload] or all(sent[name] >= planned[name] for name in workloads):
            return None
        cell = _cell(workload, {"requests": requests}, base.arm, [twin for _, twin in base.twins if _timed_any(twin, workload)], False, [])
        if cell["says"] != WORSE:
            return None
        under = (cell["base_lowest"] - cell["median"]) / cell["base_lowest"]
        if under <= limit:
            return None
        return ("%s is %.1f %% under the base's lowest arm (%.2f tok/s against %.2f), more than %g %%: the exploration can no longer be better"
                % (workload, under * 100, cell["median"], cell["base_lowest"], limit * 100))

    return stop


def judge(explored: dict, base: dict, twins: list, workloads: list[str]) -> dict:
    """The words of the exploration: `{"says", "cells", "notes"}`. `explored`, `base` and each of `twins` are `arm.json` records. A workload has a cell (`_cell`) and, when every arm has cold
    reads of it, a second one, `<workload>.read`. A twin with no timed request of a workload is not used for its spread, and a note says so. A workload that an arm did not send because it was stopped
    (`far_worse`) is `unclear` with the sentence that stopped it. The word of the whole is `better` when a cell is
    better and none is worse, `worse` the other way round, else `unclear` (a mixed exploration is not a gain)."""
    cells: dict = {}
    notes: list = []
    for workload in workloads:
        if explored.get("stopped") and not any(record["workload"] == workload for record in explored["requests"]):
            cells[workload] = {"says": UNCLEAR, "why": "not run: %s" % explored["stopped"], "requests": {}}
            continue
        usable = [arm for arm in twins if _timed_any(arm, workload)]
        for arm in twins:
            if arm not in usable:
                notes.append("the twin %s has no timed request of %s: it is not used for its spread" % (arm["name"], workload))
        cells[workload] = _cell(workload, explored, base, usable, False, notes)
        if seriesresult.read_values(explored, workload) and seriesresult.read_values(base, workload):
            cells[workload + stats.READ_SUFFIX] = _cell(workload, explored, base, [arm for arm in usable if seriesresult.read_values(arm, workload)], True, notes)
    others = explored.get("cpu_others") or {}
    if isinstance(others.get("cores_max"), (int, float)) and others["cores_max"] > OTHERS_CORES:
        process = others.get("process")
        notes.append("other programs (the busiest: %s) used up to %.1f cores while the arm ran: the CPU's share of an engine's step is the arm's alone only when nothing else uses the cores"
                     % (process[1] if isinstance(process, (list, tuple)) and len(process) == 2 else "not named", others["cores_max"]))
    words = [cell["says"] for cell in cells.values()]
    says = BETTER if BETTER in words and WORSE not in words else WORSE if WORSE in words and BETTER not in words else UNCLEAR
    return {"says": says, "cells": cells, "notes": notes}


def apart(base: Base, workloads: list[str]) -> str | None:
    """Why the base and its twins do not say how fast their start is, None when they do: a twin read as an exploration beside the base alone has a word on some of `workloads`, though both are the same arm. One of the
    two then ran slow or fast for another reason, and an arm beside them is not seen: of 8 pairs of batch b3 the 2 that were apart each hid one of the two commits that the series called faster, and the other 6 hid
    none. A base that ran once says nothing of it."""
    if not base.twins:
        return "%s ran once" % base.against
    for name, twin in base.twins:
        cells = judge(twin, base.arm, [], workloads)["cells"]
        off = ["%s %+.1f %%" % (workload, cell["vs_base"] * 100) for workload, cell in cells.items() if cell["says"] != UNCLEAR]
        if off:
            return "%s/%s and %s are the same arm and are apart (%s)" % (base.sid, name, base.against, ", ".join(off))
    return None


# ------------------------------------------------------------------ the run

def _intake_done(campaign: Campaign) -> None:
    """ExploreError unless the campaign's intake is done: every arm is checked against the files of the model that a finished intake recorded."""
    status = campaign.state["phases"]["intake"]["status"]
    if status != "done":
        raise ExploreError("intake is %s: the arm is checked against the files of the model, which a finished intake recorded; next: %s" % (status, campaign.next_step()))


def _spec(arm: dict, name: str, workloads: list[str]) -> arms.ArmSpec:
    """The arm of the file under the name of the exploration and the workloads asked: the file's own `name` and `workloads` are replaced (it may have been made for a series).
    ArmError for a name that is not one directory name and for what `arms.check_spec` refuses; SeriesError for a field that is not an arm's."""
    if not isinstance(arm, dict):
        raise ExploreError("an arm is a JSON object, got %s" % type(arm).__name__)
    spec = dataclasses.replace(series.spec_from_dict({**arm, "name": "explore", "workloads": list(workloads)}), name=name)
    arms.check_spec(spec)
    return spec


def _check_plan(base: Base, spec: arms.ArmSpec, workloads: list[str]) -> dict[str, int]:
    """How many requests, the warm-ups too, the arm sends of each workload under the base's rules. ExploreError before the GPU is asked for: workloads that no plan of requests makes, and a plan that
    cannot be compared with the base."""
    try:
        planned = collections.Counter(request.workload for request in catalog.plan_requests(workloads, base.rules["runs"], base.rules["warmup"], base.rules["w4_runs"]))
    except ValueError as error:
        raise ExploreError("workloads: %s" % error) from None
    why = incomparable(base.arm, dataclasses.asdict(spec), planned=True)
    if why:
        raise ExploreError("the arm cannot be compared with %s: %s" % (base.against, "; ".join(why)))
    return planned


def _check_effort(campaign: Campaign, base: Base, workloads: list[str]) -> None:
    """`OtherEffort` before the GPU is asked for, when the model would be asked for another effort now than the base was (the words of its chat template are read in another way since): the arm would do other work, and
    `incomparable` would say so of its figures. It is asked of an arm that is still to run; one that ran is known by what it sent."""
    why = _other_effort(arms.effort_sent(base.arm), arms.effort_now(campaign.state["invariants"]["model"], workloads))
    if why:
        raise OtherEffort("the arm cannot be compared with %s: %s" % (base.against, "; ".join(why)))


def _read_arm_file(path: str) -> dict:
    return _read_json(path, "the arm file")


def _asked(spec: arms.ArmSpec, against: str) -> dict:
    """What the command of an exploration asked for: its arm, with the workloads in it, and its base. It is kept beside a run that was disturbed (`series.run_again`), and is what `submit` knows that run by."""
    return {"against": against, "arm": dataclasses.asdict(spec)}


def submit(campaign: Campaign, config: dict, arm_file: str, against: str, workloads: list[str], name: str, root: str = "/") -> dict:
    """The command `explore`: check everything that can be checked before the GPU is asked for, then submit `explore-run`. Returns {"job", "warnings"} (`warnings`: what the memory left
    now says against the arm when the card is not free, as `probe` has it). The model that drives the command is refused first when it is the campaign's own (the hold would stop its
    engine); a name whose directory holds a result or what a killed job left is refused. One that holds the first run of a disturbed arm and nothing else (`disturbed/`), or nothing, is what a job left that found
    the card taken before the run it was to make: the same command goes on with that run (`run`). The first run of another arm, or beside another base or on other workloads (`_asked`), is refused like a result:
    the second would be of something else."""
    handoff.refuse_own_driver(campaign, config, os.environ)
    _intake_done(campaign)
    arm = _read_arm_file(arm_file)
    base = load_base(campaign, against, workloads)
    spec = _spec(arm, name, workloads)
    _check_plan(base, spec, workloads)
    directory = explore_dir(campaign, name)
    left = os.listdir(directory) if os.path.exists(directory) else []
    if left and (left != [arms.DISTURBED_DIR] or (arms.kept_disturbed(directory) or {}).get("asked") != _asked(spec, against)):
        raise ExploreError("explore %r exists: %s: give another name (an exploration that was started and killed is run again by hand: scripts/overgear run %s -- explore-run ...)"
                           % (name, directory, campaign.state["slug"]))
    warned = phases.check_arms(config, [spec], root, campaign)
    _check_effort(campaign, base, workloads)
    job = jobs.submit(campaign, ["explore-run", campaign.state["slug"], os.path.abspath(arm_file), "--against", against, "--workloads", ",".join(workloads), "--name", name])
    return {"job": job, "warnings": warned}


def _describe_arm(record: dict) -> dict:
    """What an exploration's file says of an arm that was compared: the engine, its binary, its variant, its K/V type and its context."""
    return {"engine": record.get("engine"), "binary_sha256": record.get("binary_sha256"), "variant": record.get("variant"), "kv": kv_of(record),
            "context": (record.get("engine_context") or {}).get("served") or (record.get("options") or {}).get("max_context")}


def run(campaign: Campaign, config: dict, arm: dict, against: str, workloads: list[str], name: str, root: str = "/", note: Callable[[str], None] = print, whole: bool = False,
        held: bool | launcher.Hold = False) -> dict:
    """The job `explore-run`: run `arm` (a dictionary with the fields of an arm) as the exploration `name` beside the base `against`, on `workloads`, and return its `EXPLORE.json`
    (also written, with `EXPLORE.md`, to `<campaign>/explore/<name>/`, beside the arm's own `arm.json` and engine files).

    An exploration that has its `EXPLORE.json` is not run again (a result is never written over): it is said, the GPU is not held, and the record is returned, also when another job of the same command wrote it
    while this one waited for the GPU. One that has its `arm.json` and
    no judgement (the job was killed between the two) is judged without running the arm again, unless that was the first run of a disturbed arm. One that is still to run, or to run again, is refused when the model would be asked for another
    effort now than the base was (`_check_effort`: `OtherEffort`, and the GPU is not asked for). Otherwise, inside one hold of the GPU, an engine that a killed
    exploration left is stopped (`_stop_leftovers`), the engine is checked against the base's when its binary is not
    the base's (`overgear.same.verify`: one start of each, before any speed is read; `far` runs no arm and `unclear` is the word of every cell, a start that fails is `failed`), and the arm runs after
    the waits for a free card and a quiet machine, under the base's frozen rules, to its end when it is asked `whole` and else until it can no longer be better (`far_worse`). A disturbed arm is run again once (`series.run_again`), after the same waits in the same hold, or in a new one when the launcher
    dropped the reservation. ExploreError, before the GPU is asked for, for what `load_base` and `_check_plan` refuse; SeriesError or `gate.GateError`, with no
    record written, for a card that does not become free or an engine that an update of the system broke (`series.wait_for_card`, `arms.run_arm`: the machine's fault, which `improve` waits for and tries again); the arm's own failure is no error: the record says
    `unclear` with `failed`, so that an option the engine does not take is a finding and not a loss.

    With `held` the caller holds the GPU (the batch runner's turn): the arm runs inside that hold, as a series does (`series.run`). `held` may be its reservation, and one that the launcher dropped ends in
    `launcher.LauncherError` (`reservation_lost`) before the arm is run again: the next run of the same exploration does that. The intake of the campaign is not asked for then: a scout's campaign has none, and its series run all the same.

    Keys: `name`, `slug`, `at`, `against`, `twins` (`<sid>/<arm>` of those that gave the spread), `workloads`, `arm` (the arm as it ran), `says` (`better`, `worse` or `unclear`), `cells` (`judge`;
    empty when the arm failed or its figures cannot be compared), `incomparable` (the reasons of `incomparable`), `withheld` (why a word that the cells have was not given: a base that ran on another
    machine than the arm, as `seriesresult._regime` says it, an arm that a series would call disturbed, a reservation that was lost, answers that are not the base's), `failed`, `stopped` (why `far_worse`
    ended the arm; None for one that ran whole, failed or was not run), `repeated` (the first run of an arm that was run again, `series.kept_run`; None for one that ran once or was not run), `notes`, `base` and `explored`
    (`_describe_arm`), `note` (what an exploration is) and `same` (the check of its engine,
    `overgear.same.summary`: `{"says", "sentence", "file", "reused_from"}`, None when the arm's binary is the base's or its engine is not strata-nemochonk's). A check that was made leaves its record
    as `SAME.json` beside `EXPLORE.json`."""
    if not held:
        _intake_done(campaign)
    base = load_base(campaign, against, workloads)
    spec = _spec(arm, name, workloads)
    planned = _check_plan(base, spec, workloads)
    directory = explore_dir(campaign, name)
    finished = os.path.join(directory, EXPLORE_JSON)
    if os.path.exists(finished):
        note("explore %s: done before, skipped" % name)
        return _read_json(finished, "the exploration")
    record_path = os.path.join(directory, "arm.json")
    result = sample = lost = checked = failed = None
    series.kept_run(directory, directory, (RUNNING,))  # what a kill cut short of putting the arm's first run aside is finished
    taken_over = os.path.exists(record_path)
    if taken_over:
        result = _read_json(record_path, "the arm")
        taken_over = not series.run_again(directory, result, None, base.rules, note, (RUNNING,), _asked(spec, against))
    if taken_over:
        note("explore %s: the arm's record is there already: judged without running the arm again" % name)
        checked = _checked(campaign, name)
    else:
        _check_effort(campaign, base, workloads)
    due = not taken_over  # whether the arm is to be run, or run again
    while due:  # one hold is enough, but for an arm that is run again because the launcher dropped the reservation under it
        hold = contextlib.nullcontext(held if isinstance(held, launcher.Hold) else None) if held else series.gpu_hold(campaign, config, "overgear explore %s of %s" % (name, campaign.state["slug"]), note)
        with hold as rid:
            if os.path.exists(finished):  # the command was given twice, and `submit` takes it while the first job waits between two runs of the arm
                note("explore %s: done by another job while this one waited for the GPU, skipped" % name)
                return _read_json(finished, "the exploration")
            _stop_leftovers(campaign, note)
            try:
                checked = same.verify(campaign, config, spec, same.against_of(base.arm), base.rules, name, root=root, note=note, hold=lambda: contextlib.nullcontext(rid))  # before a speed is read: is it the base's engine's model?
            except same.SameError as error:
                failed = "the check that the engine computes the base's distributions failed, and no speed was read: %s" % error
            if failed or (checked is not None and checked["says"] == same.FAR):
                result = None
                break
            lost = None
            while due and not lost:
                series.wait_for_card(root, note)
                sample = series._wait_for_machine(root, name, note)
                launcher.check_held(rid)  # the waits can be long: an engine that starts after the launcher dropped the reservation starts beside whatever it loaded
                jobs.set_status("explore %s" % name)
                result = _run_arm(campaign, spec, base, planned, config, root, note, whole)
                lost = launcher.confirm(rid)
                due = series.run_again(directory, result, seriesresult._disturbed_sample(lost, sample) if lost else sample, base.rules, note, (RUNNING,), _asked(spec, against))
    record = _unrun(campaign, base, spec, workloads, name, checked, failed) if result is None else _judged(campaign, base, result, workloads, name, sample, lost, checked)
    if taken_over:
        record["notes"].append("the arm was judged from the record that an earlier run left: %s" % seriesresult.NOT_ASKED)
    record["repeated"] = None if result is None else series.kept_run(directory, directory)  # a second run that the engine's check did not allow is no run
    if record["repeated"]:
        record["notes"].append("the arm was %s" % seriesresult.repeated_note(record["repeated"]))
    record["arm"] = dataclasses.asdict(spec)
    os.makedirs(directory, exist_ok=True)
    fsio.write_json(finished, record)
    fsio.write_text(os.path.join(directory, EXPLORE_MD), _markdown(record))
    if checked is not None:
        fsio.write_json(os.path.join(directory, same.RECORD_FILE), checked)
    campaign.journal("explore", "%s against %s on %s: %s%s\nfile: %s" % (name, against, ", ".join(workloads), record["says"], " (arm failed: %s)" % record["failed"] if record["failed"] else "", finished))
    return json.loads(json.dumps(record))


def _run_arm(campaign: Campaign, spec: arms.ArmSpec, base: Base, planned: dict[str, int], config: dict, root: str, note, whole: bool = False) -> dict:
    """`arms.run_arm` of the exploration under the base's rules, with its engine named in `RUNNING.json` of the exploration's directory from its start until no process of its group is alive: a
    SIGKILL leaves the file and the engine, and `_stop_leftovers` finds both. An engine that a stop could not end stays named too. The arm's `stop` is `far_worse`, with the requests `planned` (`_check_plan`); a `whole` one has none."""
    path = os.path.join(explore_dir(campaign, spec.name), RUNNING)
    started: list = []

    def engine_started(pgid: int, ticks: int) -> None:
        started.append(pgid)
        fsio.write_json(path, {"arm": spec.name, "pgid": pgid, "start_ticks": ticks})

    try:
        return arms.run_arm(spec, explore_root(campaign), copy.deepcopy(base.rules), config, root=root, note=note, invariants=campaign.state["invariants"], on_start=engine_started,
                            stop=None if whole else far_worse(base, spec.workloads, planned))
    finally:
        if started and not gate.group_alive(started[0]):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)


def _stop_leftovers(campaign: Campaign, note) -> None:
    """Stop the engines that killed explorations of the campaign left running, by the `RUNNING.json` of each (`gate.stop_leftover`: only the process that was recorded, never one that has its id now), and forget
    them; what was found is said and journaled. Called with the GPU held: an exploration that still runs its engine holds it, so what is named then belongs to nobody. The engine is a real process: the machine's
    /proc is read, not the `root` of the gates."""
    for path in sorted(glob.glob(os.path.join(glob.escape(explore_root(campaign)), "*", RUNNING))):
        entry = _read_json(path, "the engine of the exploration")
        text = "leftover explore %s: %s" % (entry["arm"], gate.stop_leftover(entry, grace_s=arms.KILL_GRACE_S))
        note(text)
        campaign.journal("explore", text)
        os.unlink(path)


def _rebuilt(base: Base, checked: dict | None) -> list:
    """A note, when the base's engine is no longer the binary that its own run recorded: the check compared the new engine with the engine of now (`checked["base"]`), and the figures of the base are of the old
    one (`incomparable` says it of an arm of the same variant, after the run)."""
    if checked is None or not checked["base"] or not base.arm.get("binary_sha256") or checked["base"]["identity"] == base.arm["binary_sha256"]:
        return []
    return ["the base %s was built again since its series ran (it recorded the engine %s... and the engine of now is %s...): the check compared the new engine with the engine of now"
            % (base.against, base.arm["binary_sha256"][:12], checked["base"]["identity"][:12])]


def _checked(campaign: Campaign, name: str) -> dict | None:
    """The record of the engine check that an earlier run of this exploration made (`same/<name>/SAME.json`), None when it made none."""
    path = same.record_path(campaign, name)
    return same.read_record(path) if os.path.exists(path) else None


def _describe_spec(spec: arms.ArmSpec, checked: dict | None) -> dict:
    """What an exploration's file says of an arm that was not run: `_describe_arm` from its plan, with the identity of its engine as the check found it."""
    return {"engine": spec.engine, "binary_sha256": checked["new"]["identity"] if checked and checked["new"] else None, "variant": spec.variant, "kv": kv_of(dataclasses.asdict(spec)),
            "context": (spec.options or {}).get("max_context")}


def _unrun(campaign: Campaign, base: Base, spec: arms.ArmSpec, workloads: list[str], name: str, checked: dict | None, failed: str | None) -> dict:
    """The record of an exploration whose arm was not run, because the check of its engine found it far from the base's (`checked`, whose sentence is the reason: every cell says `unclear` with it) or failed
    (`failed`: no cell). No figure was read."""
    sentence = None if failed else checked["sentence"]
    record = {"name": name, "slug": campaign.state["slug"], "at": _now(), "against": base.against, "twins": ["%s/%s" % (base.sid, twin) for twin, _ in base.twins], "workloads": list(workloads),
              "says": UNCLEAR, "cells": {} if failed else {workload: {"says": UNCLEAR, "why": sentence, "requests": {}} for workload in workloads}, "incomparable": [], "withheld": sentence,
              "answers": None, "failed": failed, "stopped": None, "notes": list(base.notes), "base": _describe_arm(base.arm), "explored": _describe_spec(spec, checked), "note": SAY_NO_VERDICT,
              "same": None if checked is None else same.summary(checked, same.record_path(campaign, name))}
    if sentence:
        record["notes"].append("the timed arm was not run: " + sentence)
    record["notes"] += _rebuilt(base, checked)
    return record


def _judged(campaign: Campaign, base: Base, result: dict, workloads: list[str], name: str, sample: dict | None, lost: str | None, checked: dict | None = None) -> dict:
    """The record of an exploration whose arm ended with `result`; `checked` is the record of the check of its engine (`overgear.same`), None when it had none: its summary is in the record, and what it said
    that matters before an adoption (an engine it was not sure of, or could not check) is a note."""
    record = {"name": name, "slug": campaign.state["slug"], "at": _now(), "against": base.against, "twins": ["%s/%s" % (base.sid, twin) for twin, _ in base.twins], "workloads": list(workloads),
              "says": UNCLEAR, "cells": {}, "incomparable": [], "withheld": None, "answers": None, "failed": result.get("failed"), "stopped": None if result.get("failed") else result.get("stopped"),
              "notes": list(base.notes), "base": _describe_arm(base.arm), "explored": _describe_arm(result), "note": SAY_NO_VERDICT,
              "same": None if checked is None else same.summary(checked, same.record_path(campaign, name))}
    if checked is not None and checked["says"] in (same.UNSURE, same.NOT_CHECKED):
        record["notes"].append(checked["sentence"])
    record["notes"] += _rebuilt(base, checked)
    if result.get("failed"):
        return record
    record["incomparable"] = incomparable(base.arm, result)
    if record["incomparable"]:
        record["notes"].append("the figures are not compared with %s: %s" % (base.against, "; ".join(record["incomparable"])))
        return record
    if result.get("variant") != base.arm.get("variant"):
        record["notes"].append("the arm runs the variant %s (the base: %s): its engine binary differs from the base's by design" % (result.get("variant") or "none", base.arm.get("variant") or "none"))
    found = judge(result, base.arm, [twin for _, twin in base.twins], workloads)
    record["cells"], record["notes"] = found["cells"], record["notes"] + found["notes"]
    unsaid = sorted(set(result.get("machine_state") or {}) - set(base.arm.get("machine_state") or {}))
    if unsaid:
        record["notes"].append("the record of %s does not have these figures of the machine (they were not recorded yet, or the card's link was asleep), so a change of them since then does not show: %s"
                               % (base.against, ", ".join(unsaid)))
    record["says"] = found["says"]
    old = {base.against: base.arm, **{"%s/%s" % (base.sid, twin): found_twin for twin, found_twin in base.twins}}
    record["answers"] = answers.check(old, {name: result}, workloads, base.rules["answers"])
    record["notes"] += ["answers not compared: %s" % why for why in record["answers"]["not_compared"]]
    withheld = seriesresult._regime({"old": ["base"], "new": ["explored"]}, {"base": base.arm, "explored": result}, base.rules)
    disturbed = seriesresult.disturbed_arms({name: result}, {"disturbed": {name: sample} if sample else {}}, base.rules).get(name)  # what a series would mark the arm DISTURBED for
    if disturbed:
        before = sample or (result.get("quiet_before") or {}).get("ok") is False
        withheld.append("the machine was not quiet when the arm started (%s)" % json.dumps(disturbed) if before else "the arm was disturbed%s" % seriesresult._why_disturbed(disturbed))
    withheld += ["the arm was %s" % says for says in seriesresult.off_card_arms({name: result}).values()]
    if lost:
        withheld.append("the launcher no longer held the GPU reservation when the arm ended: %s" % lost)
    if record["answers"]["says"]:  # the arm may not compute the model: its speed is no speed, and no cell has a word
        withheld.insert(0, record["answers"]["says"])
        for cell in record["cells"].values():
            if cell["says"] != UNCLEAR:
                cell["says"], cell["why"] = UNCLEAR, record["answers"]["says"]
    if withheld:
        record["withheld"] = "; ".join(withheld)
        record["says"] = UNCLEAR
        record["notes"].append("the word is withheld: " + record["withheld"])
    return record


def _markdown(record: dict) -> str:
    lines = ["# Exploration %s of %s" % (record["name"], record["slug"]), "",
             "Run %s against the base %s%s on %s." % (record["at"], record["against"], " (twins: %s)" % ", ".join(record["twins"]) if record["twins"] else " (no twin)",
                                                       ", ".join(record["workloads"])), "",
             "**%s: %s.**" % (record["name"], record["says"]) + (" The arm failed: %s." % record["failed"] if record["failed"] else "")
             + (" The arm was stopped: %s." % record["stopped"] if record["stopped"] else ""), "",
             "%s%s. No verdict word of a series (`faster`, `slower`) applies to these figures." % (SAY_NO_VERDICT[0].upper(), SAY_NO_VERDICT[1:]), ""]
    if record.get("same"):
        lines += ["Engine check (`overgear.same`, %s): **%s**. %s" % (record["same"]["file"], record["same"]["says"], record["same"]["sentence"]), ""]
    if record["cells"]:
        lines += ["| workload | explored (median, range, n) | base arms | spread (source) | change | says |", "|---|---|---|---|---|---|"]
        for workload, cell in record["cells"].items():
            if "median" not in cell:
                lines.append("| %s | - | - | - | - | %s: %s |" % (workload, cell["says"], cell["why"]))
                continue
            lines.append("| %s | %.2f (%.2f to %.2f, n %d) | %s | %.2f (%s) | %+.1f %% | %s |" % (
                workload, cell["median"], cell["min"], cell["max"], cell["n"], ", ".join("%s %.2f" % item for item in cell["base_arms"].items()), cell["spread"], cell["spread_source"],
                cell["vs_base"] * 100, cell["says"]))
        lines.append("")
    if record["incomparable"]:
        lines += ["Not compared: " + "; ".join(record["incomparable"]), ""]
    if record["notes"]:
        lines += ["Notes:", ""] + ["- " + text for text in record["notes"]] + [""]
    lines += ["The arm as it ran: `%s`" % json.dumps(record["arm"]), ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ commands

def _workload_list(text: str) -> list[str]:
    found = [name for name in text.split(",") if name]
    if not found:
        raise ExploreError("--workloads names no workload (for example u2,ccn)")
    return found


def _cmd_explore(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    found = submit(campaign, firemine_config.load(), args.arm_file, args.against, _workload_list(args.workloads), args.name, root=args.root)
    for arm, why in found["warnings"].items():
        print(phases.memory_warning("arm %s: %s" % (arm, why)))
    jobs.announce(campaign, found["job"])
    return 0


def describe(record: dict, path: str) -> list[str]:
    """The lines `explore-run` prints."""
    lines = ["explore %s: %s (%s)" % (record["name"], record["says"], SAY_NO_VERDICT)]
    if record["failed"]:
        lines.append("  the arm failed: %s" % record["failed"])
    if record.get("stopped"):
        lines.append("  the arm was stopped: %s" % record["stopped"])
    for reason in record["incomparable"]:
        lines.append("  not compared with %s: %s" % (record["against"], reason))
    if record.get("same") and record["same"]["says"] == same.SAME:
        lines.append("  engine check: %s" % record["same"]["sentence"])
    for workload, cell in record["cells"].items():
        if "median" in cell:
            lines.append("  %s: %s: %.2f tok/s against %s, %+.1f %% over the mean of the base arms, spread %.2f (%s)" % (
                workload, cell["says"], cell["median"], " and ".join("%.2f (%s)" % (median, arm) for arm, median in cell["base_arms"].items()), cell["vs_base"] * 100, cell["spread"], cell["spread_source"]))
        else:
            lines.append("  %s: %s: %s" % (workload, cell["says"], cell["why"]))
    lines += ["  note: " + text for text in record["notes"]]
    lines.append("file: " + path)
    return lines


def _cmd_run(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    with jobs.sigterm_unwinds():  # a kill leaves the GPU lock and the reservation
        record = run(campaign, firemine_config.load(), _read_arm_file(args.arm_file), args.against, _workload_list(args.workloads), args.name, root=args.root, note=_say)
    for line in describe(record, os.path.join(explore_dir(campaign, args.name), EXPLORE_JSON)):
        print(line)
    return 1 if record["failed"] or record["incomparable"] else 0


def register(subparsers) -> None:
    def common(command: argparse.ArgumentParser) -> None:
        command.add_argument("slug")
        command.add_argument("arm_file", metavar="arm-file", help="the arm, as a JSON object with the fields of an ArmSpec (its name and its workloads are replaced by --name and --workloads)")
        command.add_argument("--against", required=True, metavar="<sid>/<arm>", help="the arm of a series of this campaign whose figures the exploration is compared with, for example s1/A1")
        command.add_argument("--workloads", required=True, help="comma-separated workloads to run and to compare; the base arm must have run every one of them")
        command.add_argument("--name", required=True, help="the name of the exploration, one directory name under explore/ that nothing has yet")
        command.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests

    common(cli.add_command(subparsers, "explore", "one arm outside a series, beside the figures of an arm that ran, with no verdict: check it and submit the job explore-run",
                           cli.guarded(_cmd_explore, ERRORS)))
    common(cli.add_command(subparsers, "explore-run", "the job of `explore`: hold the GPU, run the arm under the base series' rules, write EXPLORE.json and EXPLORE.md",
                           cli.guarded(_cmd_run, ERRORS)))
