"""`improve`: profile, try the cures, judge what helped, and again, until nothing is left to gain.

On 2026-12-19 the prompt reading of Mistral 5 Nano went from 564 to 1,064 tok/s (a series), and its decode of coding requests from 97 to 130 tok/s in single arms that no series had judged yet, by work
that was done by hand around overgear: a profile, the part that was slowest, an idea, one arm of a few minutes beside the last series, and an A-B-B-A of what the arms favoured. This module is that loop as one job:

- **A round** profiles the **base** (the arm that the campaign adopted or confirmed, then the winner of the last round), asks `overgear.findings` what is slow and which cures it knows, and tries them:
  first the ones that worked before on this kind of engine and memory placement (`cookbook_advice.cures_that_worked`), then by kind, the cheapest first, and the ones that explorations saw nothing in or found worse
  before (`cookbook_advice.cures_tried`: no verdict, one arm each) after the others of their kind, never left out: `arm` (a change of the start: words of the engine's command line, start options of the launcher, variables: `overgear.changes`), `make` (a
  file that overgear makes, then the arm that names it), `simulate` (a search that needs no engine, then its arm), `port` (a patch that the repository has for this engine and that its binary lacks: a
  variant, then its arm), and within a kind the finding whose part has most room over its floor. At most `MAX_EXPLORATIONS` explorations (`overgear.explore`: one arm, no verdict), each beside the
  base's own arms in the last series that ran this start on this binary and on the machine as it is now (`Hands.against`), or beside a pair of arms of the base that the round makes when there is none (`Hands.pair`). A cure with a **ladder** (a few values of one flag, option or variable) is
  explored from its first value on, while each value is better than the one before; what was tried on a binary is known by its values, so a ladder that another finding asks for (the other way, or from where the first
  one ended) is another cure, and a later round tries the values that are new. A value that the machine kept from a word (it was not quiet, it lost the reservation, its memory was short at that moment, a buffer of the engine found no place on a card that had room for it), or the base (it was asked for another effort than the model would be now), is left to a later
  round by itself (`values_left` of its cure), and the values beside it stay judged; a word that is withheld for what the engine computes is the cure's own. The best value of a cure that was better is left too, until a series
  settles it. What a round left is read from what it measured and not from how it ended (`Loop._left`), so one that was closed while it was open leaves what it had found. It holds for the workloads that it was seen on: a loop that
  is given others (`--workloads`) judges its base on them first (below), profiles them, and tries again what was not seen on all of them, and what only a workload that is gone spoke against. A cure whose engine is another binary
  than the base's is checked first against the base's engine (`overgear.same`, inside the exploration): a `far` one has no timed arm and is a cure that was tried, not a try that has to be made again.
- **What the recipes say of a model like this one** (`overgear.cookbook_advice`: of its architecture, or with the same traits) comes before what the findings ask for, but for `improve --no-recipe` (`recipe` of the
  document). What a series called faster there is tried first, the largest gain first, also when no finding asks for it (`seeds`; at most `MAX_SEEDS` such cures a round, and none that the start of the round has): it is a try
  like the others, judged by the same exploration, series and proof. A ladder of a finding that holds the value that won begins there, and then is explored from its first value up to it whatever that one gave (`_ahead`): the
  recipe adds a try and takes none away. What a round left of a ladder and the base has gone past since is asked for by no finding, whose ladders begin after the value of the base: a later round tries each such value as a cure
  of its own (`_left_behind`), until one has tried it or closed it after it was left. A value that a series called slower there is left out when the entry is fresh for this campaign, and the round says so (`lost`); a call without
  the recipes tries it, in the same way when no finding asks for it any more. With the build and the card alone in common it is tried last.
- What was `better` is **bundled** in one arm and judged by one A-B-B-A against the base on the campaign's workloads. A bundle that is `faster` nowhere, or `slower` somewhere, gives way to the single
  best cure in one more A-B-B-A: two cures of one part are each better alone and not together. The arm that a series called faster, and slower nowhere, is the next base, once its numbers are proved.
- **A base is judged on the workloads of now** (`Loop._check_base`). A winner was kept on the workloads of its round. When the loop has one now that this round did not run, the next round begins with the A-B-B-A on all of them
  that such a loop would have made from the beginning, `improve-r<n>-check<k>`: the arm of the winner against the arm that it took the place of, for each such winner, the first one first. A series of the loop that compared the two
  there already is taken at its word. A winner that is slower on one of them is taken back, with those that were kept on top of it, and the base is the arm before it again; else it stays. What was tried beside one that was taken
  back is as if it had not been tried (`Loop._undone`). The cures of a winner are settled only while the base has them, or what took their place (`Loop._has`): a base that lacks them, because they were taken back or because the
  loop was given another start (`--base`), is offered them again, but for those of a winner that its check did not call faster (`Loop._to_judge`).
- **A winner is proved before it is a base** (strata-nemochonk: an engine that was read and not vouched for; llama.cpp: below; the others have no proof). The numerics of exactly that arm (`overgear.ncnumerics`: the engine's
  distributions against llama.cpp on the CPU, on the path that reads and the path that generates) are made as a trial of its own, `engine-numerics-<the series id>`, through `Hands` and in this process: the
  loop is a job already and each step takes the GPU for itself. The reference's files of an earlier check of the model are reused. **Passed**: the arm is the next base, and the proof (the record's file and
  its figures in a sentence) is in the series' entry. **Not passed** (a record that fails its limits, or an engine that fails to run): the arm is not the base; a bundle gives way to the single best cure in one
  more series, which is proved as well, and else the round ends with no winner; the cures of that arm, all but the winner's, are `refused` with the record's `why` and are not offered again on this binary, the single best
  cure of a bundle only once its own series had a verdict (without one the next round asks for it again).
  The loop never changes a limit and never accepts a failed record for the user, who may look at the figures. **Not made** (no `--dump-list` in the engine, a tokenizer that does not run, no reference, the
  memory now): the winner stays the next base and the round, IMPROVE.md and `how_to_adopt` say that its numbers are not proved, and why. The proof is a step like the others: the budget and `--stop` are looked at
  before it and its minutes count, a start that fails for the machine's fault is made again, and one whose record is there for this arm and this engine is not made again.
- **A llama.cpp winner** is proved against the base of its round, by what its cures are (`Loop._compared`, the class that each has in the knob catalog or in its table). One that only chooses which tokens are drafted
  changes no number of the model, because the target verifies every draft: it is laid over the base of the comparison too. Where others are `bitwise` the answers of the exactness probe must be the base's, token for
  token and logprob for logprob (two fresh engines, `<series id>-exact`); where one is `rounding`, then the numerics of the winner against the base with those (`overgear.numerics.prove`, the plan `numerics-<series id>`: teacher
  forcing against the model's own CPU reference, which is hours for a large model the first time and is taken from then on). The three words and what they do are the same. A proof of one round says nothing of the
  ones before it, so the last steps read them all (`Loop._since_start`): with one `not made`, or with more than one winner of the class `rounding`, what is left to do is the numerics of the whole change against the start.
- **The reading of a prompt** is judged by the cells that the series and the explorations already have: a workload that reads a prompt cold has a second cell, `<workload>.read`, in an
  exploration (`overgear.explore`) and in a series, with the words of a decode cell; `_gain` counts it as one of the workloads; an exploration with a cell better and another worse is `unclear` and
  a series with one faster and one slower is `mixed`, so a cure that reads faster and decodes slower is never kept, and neither is one that decodes faster and reads slower. What the reading
  needed is here: a finding of a part of the reading (`view` `read`) is ranked by the share of the time of a chunk that is room, as a part of a step is by its share of a step (`room_share`:
  the ms of a chunk and the ms of a step are not one scale), a cure that only findings of the reading ask for is refused when no workload of the loop reads a prompt cold (`reading_workloads`: the
  coding sessions and the long prompt: its cure could not be seen by any cell), and the goal of its code job speaks of a chunk. The first arm of its cures is the larger steps for a prompt while the context in use is
  short (the knob `short_ubatch`), because they take no memory: what fits in the buffers of the base is measured with the findings, when this build has not said it for such a start (`Hands._larger_steps`).
  A start with experts in the RAM is given them by the launcher as soon as they are measured, which makes it another start: an adopted one is measured before its round begins (`Hands.lacks_steps`), and that of an
  installation before its baseline (`overgear.settle`).
- A `patch` cure (and a patch that the repository has for another engine) is a **code job** with the finding's figures in its goal, made once the finding's other cures were tried and none helped (one that a
  later round tries again holds it back, but in the round that ends the run for `QUIET_ROUNDS`: no later one comes); the loop says its id and goes on. A patch of another build of the same source (the launcher's llama.cpp, for the second one, which has none of its patches) is a `port` job of its own, which carries it onto the engine's pin. An `upstream` cure is made at the same moment and once for each pin: a scout of the
  engine's own upstream for the merged commits that name the finding's operations, and the batch of the first eight (`Hands.upstream_jobs`), which a night runs; when the upstream cannot be fetched it waits. A part that
  is within 15 % of its floor gets neither: no kernel makes the memory faster. For llama.cpp the job is that of a family of `overgear.families`, whose goal and checks it has.
- **It ends** when no cure is left to try on this engine binary (each was tried, or a recipe left it out), after `QUIET_ROUNDS` rounds in a row without a `faster` series, and, to go on when it is called again, at its
  budget, at `improve --stop` and at a hold that `overgear.powerlog` refuses (the machine went off with that step under way, or twice in a day, or lacks a clock limit), all looked at between two steps, at a card that
  does not answer, and at a pair of the base that something else disturbed twice (`Hands.pair`). The sentence of such a hold or card is the run's `why`, and the cure stays to be tried: a person's `--after-power-off`
  goes on after a power-off, and the restart of the PC is enough for a limit and for the card (`Loop._do`). It adopts nothing: when a round since the start has a winner, it says the commands
  that do (`how_to_adopt`). `standing` says the same for a program (`adopt --again`, and `next` through `next_adoption`), and an adoption makes the adopted arm the loop's start (`stand_at`). A stop is of the process that it was asked of: the next one takes the file away as it begins.

`<campaign>/improve/IMPROVE.json` holds every decision and is written after each one, so a loop that was killed goes on at the next step that is not done: an exploration, a series, a profile and a
variant are files of their own that are found done, and no arm runs twice. `IMPROVE.md` is the same for the user. The GPU is held by each step for itself (a hold of `explore` or of a series) and not by
the loop, so other jobs run between two steps. An engine that was built again, or configured in another way, while a round was open closes the round, and so does `improve` when it is asked for another base, other
workloads or other rules: the figures of a round are of one engine and one question. On the same binary the next round goes on with what the closed one had begun or found better, as far as its own findings name it again
(another base, other workloads and another configuration have a profile of their own) and it was better on the workloads that stay.

`Loop` decides, and `Hands` does what it decides on the machine; the tests give the loop other hands.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import fcntl
import hashlib
import itertools
import json
import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable

from firemine import config as firemine_config, engines as firemine_engines, matrix
from firemine.registry import Registry
from firemine.supervisor import CARD_STUCK
from overgear import (adopt, arms, batch, changes, cli, code, conditions, cookbook, cookbook_advice, cpukernels, drafters, enginetable, exact, experts, explore, families, findings, flags, fsio,
                      gate, handoff, jobs, kernel, knobs, launcher, machine, ncnumerics, numerics, paths, phases, powerlog, probe, profile, same, scout, screen, series,
                      seriesresult, stats, trees, variants)
from overgear import workloads as catalog
from overgear.answers import LETTER_TOKENS
from overgear.campaign import ADOPT_AGAIN, DROPPED, OWN_COMMAND_LINES, SERIES_PHASES, Campaign
from overgear.changes import engine_args, flag_pairs, with_args  # noqa: F401 (with_args is for the tests, which lay words over an arm with it)
from overgear.common import now as _now, say as _say
from overgear.cookbook import cure_key

IMPROVE_DIR = "improve"
IMPROVE_JSON, IMPROVE_MD, ARM_FILE = "IMPROVE.json", "IMPROVE.md", "ARM.json"
# The arm that the loop began with, as a file for the command of a series: the old side when its two ends are judged once more on an engine that was built since (`next_adoption`).
START_FILE = "START.arm.json"
# What says where the start of a loop is from begins so once `adopt` moved it (`_adopted`).
ADOPTED = "the arm that the campaign adopted"
# The start of the loop with the cures that choose drafts, and with those that promise the same bits too: what the numbers of the whole change of a llama.cpp arm are compared with (`Loop._since_start`).
WHOLE_FILES = {"plain": "WHOLE.plain.arm.json", "base": "WHOLE.base.arm.json"}
# `improve --stop` writes this file in the directory of the loop, which looks for it between two steps; RUN_LOCK is held by the one process that runs the loop.
STOP_FILE, RUN_LOCK = "STOP", "RUN.lock"
SCHEMA = 1
DEFAULT_BUDGET_MINUTES = 480
MAX_EXPLORATIONS = 6
# How many cures that no finding asks for, the winners of models like this one (`cookbook_advice.seeds`), a round begins with: half of its explorations stay for what this model's own profile says.
MAX_SEEDS = 3
QUIET_ROUNDS = 2
ARM, MAKE, SIMULATE, PORT, PATCH, UPSTREAM, WORDS = "arm", "make", "simulate", "port", "patch", "upstream", "words"
# The order in which the kinds of cures are tried: the cheapest first.
KINDS = (ARM, MAKE, SIMULATE, PORT, PATCH, UPSTREAM)
# The kinds that no exploration tries: the loop makes a job of them once the finding's other cures gave nothing (`Loop._code_jobs`), and a night runs it.
MADE_INTO_JOBS = (PATCH, UPSTREAM)
# The simulator's ceiling (a rule that knows the next uses of the experts, `experts.ceiling_rules`) must cost at least this many percent less than the rule the base has for a better rule to be worth an arm.
CEILING_ROOM = 15.0
# The workload of the long prompt: an A-B-B-A judges it, and an exploration does not run it while another workload reads a prompt cold.
LONG_PROMPT = "w4"
# The states of a cure in a round: `waiting` (not tried yet: the next round offers it again), `tried`, `refused` (it cannot be tried here: `why`), `job` (it is a code job).
WAITING, TRIED, REFUSED, JOB = "waiting", "tried", "refused", "job"
# What a round before says of a value that it gave a cure (`Loop._heard`). Of the best one: a series called it `faster` and the base lacks it, or it was `better` and is still to be judged, or it is `judged`: nothing waits
# for it there. Of another one: it was `seen`, or it is `behind` the value that its run ended at (`_runs`). A value that the round left for another reason has no word.
BETTER, JUDGED, SEEN, BEHIND = "better", "judged", "seen", "behind"
# The engine whose winners are proved by a check of its own (`overgear.ncnumerics`: does the engine still compute the model?); a llama.cpp winner is proved against the base of its round (`Hands.prove`). What a
# proof says: `passed`, `not passed` (the figures, or an engine that failed) and `not made` (the check cannot be made: the winner stays the base, and its numbers are said not to be proved).
PROVED = ncnumerics.ENGINE
# The class of a change that promises the same bits (`overgear.knobs.CLASSES`), the class that a cure without one is taken to have, and the workload of the exactness probe.
BITWISE, ROUNDING = "bitwise", "rounding"
PROBE = "x3"
PASSED, NOT_PASSED, NOT_MADE = "passed", cookbook.PROOF_NOT_PASSED, "not made"  # the cookbook learns nothing of a series whose proof said the second
# What the campaign holds of a measure that a person, or `next`, makes of the whole change since the start, when it has no verdict (`_measured`): nothing, or a part of it.
ABSENT, BEGUN = "absent", "begun"
# A step that fails for the machine's fault (the launcher restarted, the card is not free, an update of the system broke the engine) is made again this many times, after this many seconds; then the loop stops there.
# A card that does not answer ends it at once: no wait mends that.
MACHINE_FAULTS = (launcher.LauncherError, gate.GateError, series.SeriesError)
RETRIES, RETRY_WAIT_S = 2, 120.0
# How long the check of an arm waits for a card that is not free (`Hands.check`): right after a hold the driver has not given the memory back yet, and what the plan says against the arm is only a warning.
CARD_BACK_S, CARD_BACK_POLL_S = 15.0, 1.0
# Explorations in a row that fail, whatever for, before the base is started to tell bad options from a card that hangs or computes wrong (`Loop._suspect`), and rounds in a row that a changed engine may close.
MAX_FAILURES = 2
CARD_MAYBE_WRONG = "Forse la scheda video sbaglia i calcoli: riavvia il PC."  # as `series.CARD_MAYBE_STUCK`, for the user: a base that was sound turns in a circle
MAX_REBUILT = 3
_sleep = time.sleep  # the tests do not wait
SAY_WHAT_IT_IS = "An exploration is one arm and no verdict: `better`, `worse` and `unclear` are its words. Only a series (A-B-B-A) says `faster` or `slower`."
SAY_THE_PROOF = " The arm that a series called faster is the next base once its numbers are proved: the engine's distributions against llama.cpp on the CPU, a trial of its own (`overgear.ncnumerics`)."
SAY_THE_LLAMA_PROOF = (" The arm that a series called faster is the next base once its numbers are proved against the base of its round: by the numerics (`overgear.numerics`) when a cure changes the arithmetic, by the "
                       "answers of the exactness probe when every cure promises the same bits; a cure that only chooses which tokens are drafted has nothing to prove, because the target verifies every draft.")


class ImproveError(ValueError):
    pass


class Refused(ImproveError):
    """A cure cannot be tried here: the engine does not have its option, the arm does not fit, the file cannot be made. The loop writes the reason down and goes on. With `again` the reason is
    the machine's of the moment (the launcher does not answer), or the base's (`base`: it was asked for another effort), and not the cure's: a later round may try it."""

    def __init__(self, why: str, again: bool = False, base: bool = False):
        super().__init__(why)
        self.again, self.base = again, base


class _Ended(Exception):
    """The loop ends here: `why`, and whether it is `finished` (nothing left to do) or goes on when it is called again; `stopped` is a person's word."""

    def __init__(self, why: str, finished: bool, stopped: bool = False):
        super().__init__(why)
        self.why, self.finished, self.stopped = why, finished, stopped


class _Rebuilt(Exception):
    """The engine's binary, or what the configuration gives it, is not what the round began with."""


def proves(engine: str) -> bool:
    """Whether the numbers of a winner on this engine are checked before it is a base: strata-nemochonk's by its own check, llama.cpp's by the reference tool or the exactness probe. No other engine has one."""
    return engine == PROVED or engine in trees.LLAMA_ENGINES


# ------------------------------------------------------------------ the workloads

def explored_workloads(workloads: list) -> list:
    """The workloads of an exploration: the campaign's without the long prompt (minutes of one request), which the series judges, unless no other workload of them reads a prompt that is long
    enough to be timed: a cure of the prompt reading would then be seen by none."""
    short = [name for name in workloads if name != LONG_PROMPT]
    return short if any(catalog.is_messages_workload(name) for name in short) else list(workloads)


def profiled_workloads(workloads: list) -> list:
    """The workloads of a profile, and of a trace of the experts: the loop's without the long prompt, unless it has no other."""
    return [name for name in workloads if name != LONG_PROMPT] or list(workloads)


def reading_workloads(workloads: list) -> list:
    """The workloads, of those given, whose prompts are read cold and long enough to be timed (`arms.COLD_READ_TOKENS`): the coding sessions (the workloads of kind MESSAGES) and the long prompt.
    A cure of the reading is seen by their `<workload>.read` cells and by no other."""
    return [name for name in workloads if catalog.is_messages_workload(name) or name == LONG_PROMPT]


# ------------------------------------------------------------------ the document

def fresh(slug: str, base: arms.ArmSpec, origin: str, workloads: list, rules: dict | None = None) -> dict:
    """The document of a loop that has not begun: its base (`arm`, the fields of an arm, and `from`, where the arm is from), its workloads, the rules that its series get over the defaults and whether it listens to the
    recipes (`recipe`, false with `improve --no-recipe`). `start_rounds` is how many rounds were made before its start was: those of another start (`improve --base`)."""
    return {"schema": SCHEMA, "slug": slug, "engine": base.engine, "workloads": list(workloads), "rules": dict(rules or {}), "recipe": True, "start": {"arm": dataclasses.asdict(base), "from": origin}, "start_rounds": 0,
            "base": {"arm": dataclasses.asdict(base), "from": origin}, "runs": [], "rounds": [], "next": []}


def load(directory: str) -> dict | None:
    """The IMPROVE.json of `directory`, None when there is none. ImproveError for a file that is not one."""
    path = os.path.join(directory, IMPROVE_JSON)
    try:
        with open(path, encoding="utf-8") as stream:
            found = json.load(stream)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise ImproveError("cannot read %s: %s" % (path, getattr(error, "strerror", None) or error)) from None
    if not isinstance(found, dict) or found.get("schema") != SCHEMA:
        raise ImproveError("%s is not the file of a loop (schema %d)" % (path, SCHEMA))
    for round_ in found["rounds"]:  # the loops of before 2026-12-22 wrote their workloads once, for all their rounds, and judged no base again: what they tried stays tried, which is nights of the card
        round_.setdefault("workloads", list(found["workloads"]))
        round_.setdefault("base_checks", [])
        round_.setdefault("sound", 0)
    return found


def _spec(holder: dict) -> arms.ArmSpec:
    """The arm of a part of the document (`{"arm": the fields of an arm, ...}`)."""
    return arms.ArmSpec(**copy.deepcopy(holder["arm"]))


def _entry(cure: dict, key: str, asked_by: list, part: str | None = None, workload: str | None = None, room_ms: float | None = None, reading: bool = False) -> dict:
    """A cure of a round's plan with which nothing was done yet: `asked_by` are the findings that ask for it, none for a winner of the recipes (`Loop._advised`)."""
    return {"id": cure["id"], "key": key, "kind": cure["kind"], "findings": asked_by, "part": part, "workload": workload, "room_ms": room_ms, "what": cure["what"], "cure": cure, "worked": None, "seen": None,
            "state": WAITING, "why": None, "change": None, "values": None, "tries": [], "exploring": None, "best": None, "values_left": None, "unjudged": False, "did": None, "job": None, "reading": reading}


def _gain(record: dict) -> float:
    """What a try gave, as one number to rank it by: the mean of its changes over the base on the workloads (and the prompt readings) that it was compared on."""
    changes = [cell["vs_base"] for cell in record["cells"].values() if cell.get("vs_base") is not None]
    return sum(changes) / len(changes) if changes else 0.0


def _best(entry: dict) -> dict | None:
    return None if entry.get("best") is None else entry["tries"][entry["best"]]


def _saw(entry: dict, value, workloads: list) -> bool:
    """Whether the exploration that `value` is known by (its own, else the last one of its run (`_runs`), which ended the ladder there) has a word for a loop of `workloads`. One that was stopped (`explore.far_worse`) has it
    when the workload that stopped it is among them, or when it ran them all; a word that was withheld is about the engine, whatever the workloads."""
    run = next(run for run in _runs(entry) if value in run)
    tries = [each for each in entry["tries"] if each["value"] in run]
    known = next((each for each in tries if each["value"] == value), tries[-1]) if tries else None
    if known is None or not known.get("stopped") or known["why"]:
        return True
    cells = [known["cells"][workload] for workload in workloads]
    return any(cell["says"] == "worse" for cell in cells) or all(cell["median"] is not None for cell in cells)


def _did(round_: dict, names: list) -> list:
    """The cures of the round by what they did to the arm (the words with the value that was best, the patch), quoted, for a sentence; by their ids for one that was not better."""
    entries = {entry["id"]: entry for entry in round_["plan"]}
    return ["`%s`" % (entries[name]["did"] or name) for name in names]


def _better(round_: dict) -> list:
    """The cures of the round that an exploration found better, the one that gave most first."""
    return sorted((entry for entry in round_["plan"] or [] if entry["best"] is not None), key=lambda entry: -_gain(_best(entry)))


def _cells(cells: dict, workloads: list) -> dict:
    """Of the cells of an exploration, or of the verdicts of a series, those of `workloads`, the ones of their prompt readings (`<workload>.read`) among them."""
    return {name: cell for name, cell in cells.items() if name.removesuffix(stats.READ_SUFFIX) in workloads}


def _read_on(each: dict, now: list) -> dict:
    """A try as a loop that explores the workloads `now`, fewer than it ran, reads it: its cells there, and the word that `explore.judge` takes from them (a cell is better and none is worse). One whose word was withheld, or
    whose arm failed, has none."""
    cells = _cells(each["cells"], now)
    said = {cell["says"] for cell in cells.values()}
    return {**each, "cells": cells, "says": "better" if not each["why"] and not each["failed"] and "better" in said and "worse" not in said else "unclear"}


def _best_for(round_: dict, entry: dict, workloads: list) -> dict | None:
    """The try of a cure of the round that gave most among those that were better, for a loop of `workloads`; None for none. It is the round's own (`_best`), unless this loop explores fewer workloads: the word of each try is
    then taken again on those that stay (`_read_on`). One that was stopped before it ran them all (`_saw`) has none."""
    now = explored_workloads(workloads)
    if not set(now) < set(explored_workloads(round_["workloads"])):
        return _best(entry)
    found = [(_gain(read), each) for each in entry["tries"] if _saw(entry, each["value"], now) and (read := _read_on(each, now))["says"] == "better"]
    return max(found, key=lambda item: item[0])[1] if found else None


def _outcome(judged: dict, workloads: list) -> str | None:
    """What a series says on `workloads`: the outcome (`cookbook.outcome_of`) of the verdicts that it has on them, None when it has none."""
    return cookbook.outcome_of({cell: word for cell, word in _cells(judged["verdicts"], workloads).items() if word in cookbook.WORDS})


def _outcome_with(judged: dict, workloads: list, needed: list) -> str | None:
    """What a series says on `workloads` (`_outcome`), None too when nothing is slower and one of the `needed` ones has no verdict: it does not say that the arm holds there."""
    outcome = _outcome(judged, workloads)
    return None if outcome in (cookbook.FASTER, cookbook.NONE) and any(judged["verdicts"].get(name) not in cookbook.WORDS for name in needed) else outcome


def _unproved(judged: dict) -> bool:
    """Whether the numbers of the arm of a series did not pass."""
    return judged["proof"] is not None and judged["proof"]["says"] == NOT_PASSED


def _last_series(round_: dict, entry: dict, made: list, workloads: list) -> dict | None:
    """Of the series `made`, which judged arms of the round, the one that has the last word on a cure that was better, for a loop of `workloads`; None while it was not made. The cure that gave most has one of its own, after
    a bundle that does not stand; for the others it is the bundle's, as long as this loop would make that bundle: with a cure that is not better on its workloads, or with explorations that did not run them all, it would
    make another."""
    made = [judged for judged in made if entry["id"] in judged["cures"]]
    alone = next((judged for judged in reversed(made) if len(judged["cures"]) == 1), None)
    if alone is not None or not made:
        return alone
    now, bundled = explored_workloads(workloads), [each for each in round_["plan"] if each["id"] in made[-1]["cures"]]
    if not set(now) <= set(explored_workloads(round_["workloads"])) or any(_best_for(round_, each, workloads) is not _best(each) for each in bundled):
        return None
    return None if entry is max(bundled, key=lambda each: _gain({"cells": _cells(_best(each)["cells"], now)})) else made[-1]


def _refused_by(round_: dict, entry: dict) -> dict | None:
    """The series whose numbers did not pass and that refuses a cure of its arm, None for none. Nothing says which cure of a bundle broke the numbers, or whether it was the sum, so the bundle's are all refused, but the one
    that gave most is asked alone first: it is not refused while its own series has no verdict, nor when that series is `faster` and its numbers were not found wanting."""
    last = _last_series(round_, entry, round_["series"], round_["workloads"])
    if last is None or last["outcome"] is None or (last["outcome"] == cookbook.FASTER and not _unproved(last)):
        return None
    return next((judged for judged in round_["series"] if entry["id"] in judged["cures"] and _unproved(judged)), None)


def _tries(round_: dict) -> int:
    return sum(len(entry["tries"]) for entry in round_["plan"] or [])


def won(doc: dict) -> list:
    """The rounds since the start whose winner is in the base: not those that a check of the base took back (`Loop._check_base`)."""
    back = {sid for round_ in doc["rounds"] for check in round_["base_checks"] for sid in check["back"]}
    return [round_ for round_ in doc["rounds"][doc["start_rounds"]:] if round_["winner"] and round_["winner"]["sid"] not in back]


def left_over(doc: dict) -> list:
    """The cures of the last round that were not tried, by their names."""
    return [entry["id"] for entry in doc["rounds"][-1]["plan"] or [] if entry["state"] == WAITING] if doc["rounds"] else []


def _repeats_itself(result: dict) -> bool:
    """Whether every arm of a series that failed did so because the model repeats itself without end: its engine started and answered everything, so nobody is to be told that it did not run."""
    return all(arms.repeats_itself(found["failed"]) for found in result["arms"].values() if found["failed"])


def _values(cure: dict) -> list:
    """The values that a cure tries, in order: those of its ladder, `[None]` without one."""
    return list(cure["ladder"]["values"]) if cure.get("ladder") else [None]


def _at(cure: dict, value) -> dict:
    """A change of the start with the setting of its ladder at `value`, None for one that has no ladder."""
    return cure if value is None else changes.at(cure, cure["ladder"], value)


def _settings(cure: dict, value) -> dict:
    """The settings of a change of the start (`changes.settings`), with the one of its ladder at `value`."""
    return changes.settings(_at(cure, value))


def _given(entry: dict) -> list:
    """The values that a round gave a cure to try, in order: the whole of its ladder (a search says it in the `change` that it makes), or what the rounds before had left of it and the recipes left in."""
    return _values(entry["change"] or entry["cure"]) if entry["values"] is None else entry["values"]


def _runs(entry: dict) -> list:
    """The values that a round gave a cure, by the runs that they are explored in, the first one first. A ladder is one run, from its first value on. One that holds the value that won on a model like this one (`won`) is two: from
    that value on and then, whatever it gave, from the first value up to it. What the finding asks for is so explored as it is without the recipe."""
    ladder = _values(entry["cure"])
    first = ladder[:ladder.index(entry["won"])] if "won" in entry else []
    return [run for run in ([value for value in _given(entry) if value not in first], [value for value in _given(entry) if value in first]) if run]


def _ahead(entry: dict) -> list:
    """The values of a cure that are still to be explored, by runs (`_runs`), the next one first. A run goes on while its last value is its best so far, and ends at one that is not or that was refused."""
    said = {**{each["value"]: each for each in entry["tries"]}, **dict.fromkeys(entry.get("refused", []))}
    left = []
    for run in _runs(entry):
        done = [said[value] for value in run if value in said]
        better = [each for each in done if each and each["says"] == "better"]
        if len(done) < len(run) and (not done or (better and done[-1] is max(better, key=_gain))):
            left.append(run[len(done):])
    return left


def _leave(entry: dict, values: list) -> None:
    """Values of a cure that a later round has still to try."""
    entry["values_left"] = [*(entry["values_left"] or []), *values]


def _passed(ladder: dict, then, now) -> list:
    """The values of a ladder that a start with `now` for its setting stands at or has gone past, which a finding asks for no more: its ladder begins after the start's own value. By their numbers for a start that has none of them;
    `then` is what the start had when the ladder was asked for, and gives one of a single value its way."""
    values = ladder["values"]
    if now in values:
        return values[:values.index(now) + 1]
    try:
        way = float(values[-1]) - float(values[0] if len(values) > 1 else then)
        return [value for value in values if (float(now) - float(value)) * way > 0]
    except (TypeError, ValueError):  # the start does not have the setting, or they are no numbers
        return []


def _adds(round_: dict, change: dict) -> dict:
    """What a change sets (`changes.choices`) that the base of the round does not have already, by what its arm says or by the launcher's own choice (`start`): beside that base, two changes that add the same are one arm."""
    said, found = changes.choices(changes.of_arm(_spec(round_["base"]))), {}
    alone = [{"extra_args": [flag, *values]} for flag, values in flag_pairs(change.get("extra_args") or [])] + [{kind: {name: value}} for kind in ("options", "env") for name, value in (change.get(kind) or {}).items()]
    for each in alone:
        if not changes.choices(each).items() <= said.items() and not changes.held(each, round_.get("start") or {}):
            found.update(changes.choices(each))
    return found


def _one_arm(round_: dict, change: dict, other: dict, each: dict) -> bool:
    """Whether a change of the start, asked for by `round_`, is the arm that a change of the round `other` was: it sets the same, or it was the same arm under other words, because it added the same (`_adds`) to the base of that
    round, and is so beside the base of `round_` too: a cure that lost its place only for the setting that it had in common with that base leaves the rest of it, which is another arm beside this one."""
    if changes.settings(each) == changes.settings(change):
        return True
    added = _adds(other, change)
    return bool(added) and _adds(other, each) == added and _adds(round_, each) == _adds(round_, change)


def _arms_asked(round_: dict, entry: dict) -> list:
    """What each arm that a round gives a change of the start to try adds to its base (what it sets, when the base has all of it), in order. Two ladders that meet at a value are left the same arm when that value is all that is left
    of both."""
    asked = [_at(entry["cure"], value) for value in _given(entry)]
    return [_adds(round_, change) or changes.choices(change) for change in asked]


def _refused_whole(round_: dict, entry: dict) -> bool:
    """Whether a cure of the round was refused for what is true of each of its values: the numbers of its arm did not pass (`_refused_by`, also before the round wrote it down), or it was refused before any value had its turn (no
    workload could show it, its file could not be made)."""
    unproved = entry["tries"] and (entry["state"] == REFUSED or (entry["best"] is not None and _refused_by(round_, entry)))
    return bool(unproved or (entry["state"] == REFUSED and not entry.get("refused")))


def _closed(said: list, ladder: list) -> list:
    """What is settled of a `ladder` (the values that a cure would try, in that order) by what the rounds before say of them (`Loop._heard`).

    The best value of a round that nothing waits for there is settled until a later series calls it faster: an exploration does not undo a series. Another value that was tried is settled until a later round leaves it as its
    best. When two ladders of one round tried a value, what one of them left goes before what the other one settled. A value that a ladder did not reach is settled where it comes after the one that this ladder ended at, while
    that one is settled and no round left this one as its best: nobody saw it, and a ladder that comes to it from the other side is still to say whether it is better."""
    closed: list = []
    for value in ladder:
        mine = [(word, number, end) for each, word, number, end in said if each == value]
        best = [(word, number) for word, number, _ in mine if word in (BETTER, cookbook.FASTER)]
        for word, number, end in mine:
            if word == BEHIND:
                settled = not best and end in closed
            else:
                settled = word in (JUDGED, SEEN) and not any(since == number or (since > number and (waits == cookbook.FASTER or word == SEEN)) for waits, since in best)
            if settled:
                closed.append(value)
                break
    return closed


# ------------------------------------------------------------------ the loop

class Loop:
    """The loop of one campaign in `directory`, on the document `doc` (`load`, or `fresh`) and the `hands` that act. `note` gets its lines and `clock` is what the budget is counted on."""

    def __init__(self, directory: str, doc: dict, hands, note: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic):
        self.directory, self.doc, self.hands, self.note, self.clock = directory, doc, hands, note, clock
        self._other_pc: dict = {}  # {(the round that is open, a round before): what `Hands.elsewhere` says of it}
        self.looked = False  # whether this process looked for the base of a round: one that an earlier process chose may be no base any more

    # -------------------------------------------------------------- the run

    def run(self, budget_minutes: float = DEFAULT_BUDGET_MINUTES) -> dict:
        """Go on from what the document says until the loop ends; return the document. A run that was killed is taken up with what was left of its budget, or with the new `budget_minutes`."""
        with contextlib.suppress(FileNotFoundError):
            os.unlink(os.path.join(self.directory, STOP_FILE))  # it was asked of an earlier process, which may have died before it looked: this one was not asked to stop
        runs = self.doc["runs"]
        if not runs or runs[-1]["ended"]:
            if self.doc["base"]["from"] == self.doc["start"]["from"] and not (self.doc["rounds"] and not self.doc["rounds"][-1]["ended"]):
                self.doc["base"] = copy.deepcopy(self.doc["start"])  # nothing won: the launcher's own build, whatever stood in for it
            runs.append({"started": _now(), "budget_minutes": budget_minutes, "spent_s": 0.0, "ended": None, "finished": False, "stopped": False, "why": None})
        self.now = runs[-1]
        self.now["budget_minutes"] = budget_minutes
        self._save()
        try:
            try:
                while True:
                    round_ = self._open_round()
                    try:
                        self._round(round_)
                    except _Rebuilt:
                        self._close(round_, "the engine was built again, or its configuration changed, while the round was open: its figures are of another engine, and the next round begins with the new one", rebuilt=True)
            except arms.EngineBroken as error:  # an update of the system broke it, which is no cure's fault: they wait, and the next call goes on with the round, or opens it
                raise _Ended(str(error), finished=False) from error
        except _Ended as end:
            self.doc["next"] = self._next()  # first: it writes the arm that the loop kept (ARM_FILE), and `next_adoption` takes a run that ended for one whose file is there. A loop that is killed here has not ended
            self.now.update(ended=_now(), finished=end.finished, stopped=end.stopped, why=end.why)
            self._save()
            self.note("improve ended: %s" % end.why)
        return self.doc

    def _do(self, what: str, work: Callable):
        """One step: end the loop instead when a stop was asked for or the budget is spent, else do `work` and count its time. A fault of the machine (`MACHINE_FAULTS`) is waited for and the step is made again,
        `RETRIES` times: every step goes on from what it left. What only a person mends is no such fault: it ends the loop with its sentence, and is neither waited for nor made again. A hold that is refused because
        the machine went off with that step under way (`powerlog.PowerOffError`) ends it as a stop does (`stopped`: `next` does not print `improve` again): `scripts/overgear --after-power-off improve <slug>` goes on,
        and the flag is a person's word. For a clock limit that is missing (`powerlog.LimitsError`) and a card that does not answer (the launcher's `card_stuck`) the restart of the PC is the whole cure: that run
        goes on when it is called again, as one that its budget ended."""
        if os.path.exists(os.path.join(self.directory, STOP_FILE)):
            raise _Ended("a stop was asked for (`improve --stop`), seen before this step: %s" % what, finished=False, stopped=True)
        if self.now["spent_s"] >= self.now["budget_minutes"] * 60:
            raise _Ended("the budget of %g minutes is spent (%.0f minutes), seen before this step: %s" % (self.now["budget_minutes"], self.now["spent_s"] / 60, what), finished=False)
        jobs.set_status("improve: " + what)
        self.note("improve: " + what)
        began = self.clock()
        try:
            for left in range(RETRIES, -1, -1):
                try:
                    return work()
                except powerlog.PowerOffError as error:  # not a fault that a wait mends: the machine went off with this step, or twice in a day, or lacks a clock limit. The cure stays `waiting`
                    raise _Ended(str(error), finished=False, stopped=not isinstance(error, powerlog.LimitsError)) from error
                except MACHINE_FAULTS as error:
                    if getattr(error, "code", None) == "card_stuck":
                        raise _Ended(CARD_STUCK, finished=False) from error
                    if not left:
                        raise
                    self.note("improve: %s: %s; the step is made again in %g s" % (what, error, RETRY_WAIT_S))
                    _sleep(RETRY_WAIT_S)
        finally:
            self.now["spent_s"] = round(self.now["spent_s"] + self.clock() - began, 1)
            self._save()

    def _save(self) -> None:
        fsio.write_json(os.path.join(self.directory, IMPROVE_JSON), self.doc)
        fsio.write_text(os.path.join(self.directory, IMPROVE_MD), markdown(self.doc))

    def _base_spec(self) -> arms.ArmSpec:
        return _spec(self.doc["base"])

    def _next(self) -> list:
        """The commands that are left for the arm that the loop ends with, and before them what the workloads of now do not say for it: that it was not judged on one of them, or that the check of the base saw no difference
        on any. [] when no winner is in it: a base that is only the start's own variant (`runnable`) is nothing to adopt."""
        kept = won(self.doc)
        if not kept:
            return []
        steps, last = self.hands.next_steps(self._base_spec(), self._since_start()), kept[-1]["winner"]["sid"]
        checks = {check["winner"]: check for round_ in self.doc["rounds"] for check in round_["base_checks"]}  # the newest of each winner
        whys = {round_["winner"]["sid"]: checks.get(round_["winner"]["sid"], {}).get("why") for round_ in self._unjudged()}
        cannot, asked = [sid for sid, why in whys.items() if why], [sid for sid, why in whys.items() if not why]
        unjudged = "No series judged what %s kept on all the workloads of the loop now"
        if cannot:
            steps.insert(0, "%s, and the loop cannot compare it there with the arm that it took the place of: %s. Judge the arm there against the start that you would go back to (`scripts/overgear series new`) before you "
                            "adopt it." % (unjudged % _named(cannot), "; ".join(dict.fromkeys(whys[sid] for sid in cannot))))
        if asked:
            steps.insert(0, "%s: `scripts/overgear improve %s` compares it there with the arm that it took the place of before it tries anything else. Wait for that before you adopt the arm." % (
                unjudged % _named(asked), self.doc["slug"]))
        if not whys and last in checks and checks[last]["sid"] and checks[last]["outcome"] == cookbook.NONE:
            steps.insert(0, "Series `%s` compared the arm on %s with the arm that it took the place of and measured no difference on any of them. What speaks for it is series `%s`, on %s." % (
                checks[last]["sid"], ", ".join(self.doc["workloads"]), last, ", ".join(kept[-1]["workloads"])))
        return steps

    def _since_start(self) -> dict | None:
        """What was proved of the arm that the loop stands at: `{"proofs"}`, None when no series made it. The check of strata-nemochonk is of the whole arm: the last winner's says it all. A
        proof of llama.cpp compares a winner with the base of its own round, so the proofs are those of every winner since the start, and beside them is what the whole change is compared with: the start with the cures
        that only choose drafts (`plain`), and with those that promise the same bits too (`base`), as the arm of one round is (`_compared`). On an engine
        whose winners nothing proves (`proves`) there are no proofs, and `rounding` says how many of the winners changed the arithmetic."""
        kept, proving = won(self.doc), proves(self.doc["engine"])
        proofs = [_judged(round_)["proof"] for round_ in kept] if proving else []
        if not kept or proving and proofs[-1] is None:
            return None
        if self.doc["engine"] == PROVED:
            return {"proofs": proofs[-1:]}
        plain, rounding = _spec(kept[0]["base"]), 0
        bitwise = plain
        for round_ in kept:
            plain, bitwise, classes = self._sides(round_, round_["winner"]["cures"], plain, bitwise)
            rounding += ROUNDING in classes
        return {"proofs": proofs, "plain": plain, "base": bitwise, **({} if proving else {"rounding": rounding})}

    # -------------------------------------------------------------- a round

    def _open_round(self) -> dict:
        """The round that goes on (the last one, when it has no end), or a new one; `_Ended` after `QUIET_ROUNDS` rounds of this run in a row without a winner."""
        rounds, number = self.doc["rounds"], len(self.doc["runs"])
        if rounds and not rounds[-1]["ended"]:
            rounds[-1]["run"] = number
            return rounds[-1]
        mine = self._rounds_of_the_run()
        changed = next((at for at, round_ in enumerate(mine) if not round_["rebuilt"]), len(mine))
        if changed >= MAX_REBUILT:
            raise _Ended("the engine or its configuration changed in %d rounds in a row: something builds it or edits the configuration while the loop runs" % changed, finished=False)
        if self._quiet() >= QUIET_ROUNDS:
            raise _Ended("two rounds in a row gave no `faster` series", finished=True)
        base = self._base_spec()
        if not base.variant:
            self.doc["base"]["arm"] = dataclasses.asdict(self._do("the engine of the base", lambda: self.hands.runnable(base)))
        # a round's number names its series, explorations and checks in the campaign (`improve-r<n>-...`), where a finished one is taken as it is: a loop that begins anew (its IMPROVE.json
        # moved away, another start) must not take the files of an older loop's round of the same number for its own (2026-12-21: a new start was given the profile of the night's)
        taken, notes = self.hands.rounds_taken(), []
        # The launcher gives a start with experts in the RAM its larger steps as soon as they are measured, so they come before the round measures anything of it. What stands on a winner is left as it is: the
        # series that kept it compared starts without them, and `adopt` would refuse it.
        if self.doc["base"]["from"].startswith(ADOPTED) and self.hands.lacks_steps(self._base_spec()):
            self._do("the larger steps for a prompt of the adopted start", lambda: self.hands.measure_steps(self._base_spec(), notes))
        round_ = {"n": max(rounds[-1]["n"] if rounds else 0, taken) + 1, "run": number, "started": _now(), "workloads": list(self.doc["workloads"]), "base": copy.deepcopy(self.doc["base"]), **self.hands.identity(self._base_spec()), "profile": None, "start": None, "parts": None, "table": None,
                  "base_checks": [], "findings": None, "notes": notes, "plan": None, "against": None, "explored": 0, "sound": 0, "bundle": None, "series": [], "winner": None, "rebuilt": False, "ended": None, "why": None}
        rounds.append(round_)
        self._save()
        return round_

    def _rounds_of_the_run(self) -> list:
        """The rounds of this run, the newest first."""
        return [round_ for round_ in reversed(self.doc["rounds"]) if round_["run"] == len(self.doc["runs"])]

    def _quiet(self) -> int:
        """How many rounds of this run have no winner since the last one that has one, the round that is open among them; those that were closed for a changed engine are not counted."""
        mine = self._rounds_of_the_run()
        return sum(not round_["rebuilt"] for round_ in mine[:next((at for at, round_ in enumerate(mine) if round_["winner"]), len(mine))])

    def _close(self, round_: dict, why: str, rebuilt: bool = False) -> None:
        round_.update(ended=_now(), why=why, rebuilt=rebuilt)
        self._save()
        self.note("round %d: %s" % (round_["n"], why))

    def _same_engine(self, round_: dict) -> None:
        if self.hands.identity(_spec(round_["base"])) != {key: round_[key] for key in ("binary", "launch")}:
            raise _Rebuilt

    def _round(self, round_: dict) -> None:
        self._same_engine(round_)
        self._check_base(round_)
        self._find(round_)
        if not round_["plan"]:
            nothing = "no finding has a cure left to try on this engine"
            asked = [name for check in round_["base_checks"] if check["outcome"] is None and not check["why"] for name in check["lacked"]]
            if asked:  # the series of a winner in the base had no verdict: the next round asks again, and `QUIET_ROUNDS` of them end the run
                return self._close(round_, "%s, and the base is still to be judged on %s" % (nothing, ", ".join(dict.fromkeys(asked))))
            self._close(round_, nothing)
            raise _Ended(nothing, finished=True)
        self._explore(round_)
        self._judge(round_)
        self._code_jobs(round_)
        winner = round_["winner"]
        failed = [judged["sid"] for judged in round_["series"] if _unproved(judged)]
        if winner:
            self._close(round_, "%s faster in series %s: the next base%s" % (" and ".join(_did(round_, winner["cures"])), winner["sid"], _proof_tail(_judged(round_)["proof"])))
        elif failed:
            self._close(round_, "no cure was faster in a series whose numbers passed (series %s did not): the base stays" % ", ".join(failed))
        else:
            self._close(round_, "no cure was faster in a series")

    # -------------------------------------------------------------- the base on the workloads of now

    def _unjudged(self) -> list:
        """The rounds of the winners in the base, the first one first, that no series judged on every workload of now: their round did not run them all, and no check of them since did (`_check_base`)."""
        now = set(self.doc["workloads"])
        held = {check["winner"] for round_ in self.doc["rounds"] if now <= set(round_["workloads"]) for check in round_["base_checks"] if check["outcome"] is not None}
        return [round_ for round_ in won(self.doc) if not now <= set(round_["workloads"]) and round_["winner"]["sid"] not in held]

    def _check_base(self, round_: dict) -> None:
        """The base judged on the workloads of now, before anything is tried beside it, when it has winners that were kept on others (`_unjudged`: `improve --workloads` named a new one): each of them, the first one first,
        against the arm that it took the place of (`_judge_winner`). They are not judged together: what one gains would hide what another loses.

        A winner that is slower on one of the workloads is taken back, and so are those that were kept on top of it, because they were judged beside it: the loop goes back to the arm before it, and what was tried or kept beside it
        is offered again (`_undone`). Else it stays. When the last one is faster the base is the arm of that series, by whose name `adopt` finds the verdicts on the workloads of now. One that no workload tells from the arm before
        keeps the name of the series that called it faster: two series disagree, nothing speaks against it, and `next` says so. Without a verdict the next round asks again."""
        for kept in self._unjudged() if round_["profile"] is None else []:
            sid = kept["winner"]["sid"]
            if any(check["winner"] == sid for check in round_["base_checks"]):  # before a kill, and it had no verdict
                continue
            check, standing = self._judge_winner(round_, kept), [each["winner"]["sid"] for each in won(self.doc)]
            round_["base_checks"].append(check)
            if check["outcome"] in (cookbook.SLOWER, cookbook.MIXED):
                check["back"], self.doc["base"] = standing[standing.index(sid):], copy.deepcopy(check["old"])
            elif check["outcome"] == cookbook.FASTER and sid == standing[-1]:
                self.doc["base"] = self._as_judged(kept)
            round_.update(base=copy.deepcopy(self.doc["base"]), **self.hands.identity(self._base_spec()))
            self._save()
            self.note("round %d: %s" % (round_["n"], _check_text(check, self.doc["base"])))
            if check["back"]:
                break

    def _judge_winner(self, round_: dict, kept: dict) -> dict:
        """The winner of the round `kept` against the arm that it took the place of, on the workloads of now: an A-B-B-A, `improve-r<n>-check<k>`, or the word of a series of the loop that compared the two there (`_said`). Its
        outcome needs a verdict on each workload that its own round did not run. Two arms of which one cannot run any more (its variant is gone), or that are one start by now (the launcher's configuration took in what the winner
        changed), are not compared, and the check says so (`why`)."""
        now, standing = self.doc["workloads"], won(self.doc)
        at = standing.index(kept)
        lacked, before = [name for name in now if name not in kept["workloads"]], self._as_judged(standing[at - 1]) if at else copy.deepcopy(kept["base"])
        check = {"sid": None, "winner": kept["winner"]["sid"], "lacked": lacked, "old": before, "binary": None, "launch": None, "arm": self._as_judged(kept)["arm"], "verdicts": {}, "change_pct": {}, "outcome": None, "back": [],
                 "why": None}
        try:
            old, start = self._as_it_runs(before)
            arm = self._base_spec() if kept is standing[-1] else _spec(self._as_it_runs(self._as_judged(kept))[0])
        except (arms.ArmError, ImproveError) as error:
            return {**check, "why": "one of the two cannot run any more (%s)" % error}
        check.update(old=old, arm=dataclasses.asdict(arm), **start)
        if self._alike(_spec(old), arm):
            return {**check, "outcome": cookbook.NONE, "why": "the launcher's configuration has now what the winner changed, so the two are the same start"}
        judged = self._said(start, arm, lacked)
        if judged is None:
            sid = "improve-r%d-check%d" % (round_["n"], len(round_["base_checks"]) + 1)
            judged = {"sid": sid, "arm": check["arm"], **self._do("series %s: what series %s kept, on %s too, against the arm that it took the place of" % (sid, check["winner"], ", ".join(lacked)),
                                                                  lambda: self.hands.judge(_spec(old), arm, sid, now))}
            self._same_engine(round_)
        return {**check, **{key: copy.deepcopy(judged[key]) for key in ("sid", "arm", "verdicts", "change_pct")}, "outcome": _outcome_with(judged, now, lacked)}

    def _as_judged(self, kept: dict) -> dict:
        """The arm of a winner (`{"arm", "from"}`) under the name of the series that called it faster: the newest check of it on the workloads of now, or its own."""
        now, sid, arm = set(self.doc["workloads"]), kept["winner"]["sid"], kept["winner"]["arm"]
        check = next((check for round_ in reversed(self.doc["rounds"]) if now <= set(round_["workloads"]) for check in round_["base_checks"] if check["winner"] == sid and check["outcome"] == cookbook.FASTER), None)
        if check:
            sid, arm = check["sid"], check["arm"]
        return {"arm": {**copy.deepcopy(arm), "name": sid}, "from": "series %s" % sid}

    def _as_it_runs(self, base: dict) -> tuple:
        """(a base of before as overgear can measure it now, its engine: `identity`). ArmError or ImproveError when it cannot run any more."""
        spec = self._do("the engine of the base before (%s)" % base["from"], lambda: self.hands.runnable(_spec(base)))
        return {"arm": dataclasses.asdict(spec), "from": base["from"]}, self.hands.identity(spec)

    def _alike(self, one: arms.ArmSpec, other: arms.ArmSpec) -> bool:
        """Whether two arms are one start: the same engine, which gets the same settings."""
        return one.variant == other.variant and self.hands.settings(one) == self.hands.settings(other)

    def _said(self, start: dict, arm: arms.ArmSpec, needed: list) -> dict | None:
        """The newest series of the loop that compared `arm` with the `start` (its `binary` and `launch`: a round has them, for its base, and a check for the arm before the winner), ran every workload of now and says something
        there, on the `needed` ones too (`_outcome_with`); None for none."""
        now = self.doc["workloads"]
        for round_ in reversed(self.doc["rounds"]):
            for begun, judged in [*((round_, each) for each in reversed(round_["series"])), *((check, check) for check in reversed(round_["base_checks"]))] if set(now) <= set(round_["workloads"]) else []:
                if (begun["binary"], begun["launch"]) == (start["binary"], start["launch"]) and _outcome_with(judged, now, needed) is not None and self._alike(_spec(judged), arm):
                    return judged
        return None

    # -------------------------------------------------------------- what is slow, and what to try

    def _find(self, round_: dict) -> None:
        """The profile, the findings and the plan of the round. The profile of a round before that had the same base on the same binary is this one's too, when it was made on the workloads that this one is made on and under the
        conditions of now (`_elsewhere`)."""
        base = _spec(round_["base"])
        if round_["profile"] is None:
            known = [other["profile"] for other in self.doc["rounds"] if other["profile"] and (other["binary"], other["launch"]) == (round_["binary"], round_["launch"])
                     and set(profiled_workloads(other["workloads"])) == set(profiled_workloads(round_["workloads"])) and not self._elsewhere(other)]
            round_["profile"] = known[-1] if known else self._do("profile of the base (round %d)" % round_["n"], lambda: self.hands.profile(base, "improve-r%d-profile" % round_["n"]))
            self._save()
        if round_["findings"] is None:
            found = self._do("findings of round %d" % round_["n"], lambda: self.hands.findings(round_["profile"], base))
            round_.update(start=found["start"], parts=found["parts"], findings=found["findings"], table=findings.digest(self.doc["engine"]))
            round_["notes"] += found["notes"]
            self._save()
        if round_["plan"] is None:
            round_["plan"] = self._plan(round_)
            self._save()

    def _plan(self, round_: dict) -> list:
        """The cures of the round's findings that are still to be tried on this binary and what the rounds before left behind (`_left_behind`), with what the recipes say of them and the winners that they add (`_advised`), in the
        order they are tried. A cure that two findings name is one entry, and so are two of which the same arms are left (`_joined`)."""
        round_["notes"] += ["what round %d closed is asked again, because it ran under other conditions: %s" % (other["n"], conditions.difference(changes)) for other in self.doc["rounds"][:-1] if (changes := self._elsewhere(other))]
        parts = {part["part"]: part for part in round_["parts"]}
        room = {name: part.get("room_ms") for name, part in parts.items()}
        share = {name: part.get("room_share") for name, part in parts.items()}  # of the time of the part's own view: a step's ms and a chunk's are not one scale
        ranked = sorted(round_["findings"], key=lambda found: (share.get(found["part"]) is None, -(share.get(found["part"]) or 0.0)))
        entries: dict = {}
        for found in ranked:
            for cure in self._usable_cures(found, parts, round_["notes"]):
                entry = entries.get(cure["id"])
                if entry is None:
                    entries[cure["id"]] = _entry(cure, cure_key(cure), [found["id"]], found["part"], found.get("workload"), room.get(found["part"]), (parts.get(found["part"]) or {}).get("view") == "read")
                    continue
                entry["reading"] = entry["reading"] and (parts.get(found["part"]) or {}).get("view") == "read"
                if found["id"] not in entry["findings"]:
                    entry["findings"].append(found["id"])
                if cure["kind"] == PATCH:  # two findings of one rule (two groups of kernels): one job with the figures of both
                    for key, joined in (("says", " "), ("what", "; ")):
                        if cure[key] not in entry["cure"][key]:
                            entry["cure"][key] += joined + cure[key]
        kept = [entry for entry in entries.values() if self._untried(round_, entry)]
        kept += self._left_behind(round_, kept)
        if self.doc["recipe"]:
            kept = self._advised(round_, kept)
        # the cures that worked first, then those that no exploration has seen, then those that explorations saw nothing in or found worse (an exploration is no verdict), at the end those that a series called slower where only
        # the build and the card are this campaign's; stable: within a kind what won on a model like this one, the largest gain first, then the order of the findings, the largest room first
        return self._joined(round_, sorted(kept, key=lambda entry: ("lost" in entry, entry["worked"] is None, entry["seen"] is not None, KINDS.index(entry["kind"]))))

    @staticmethod
    def _joined(round_: dict, entries: list) -> list:
        """The entries with one for those of which the same arms are left (`_arms_asked`), the first of them, with the findings of all: an arm runs once and a series judges it once. What a recipe took out of one that has no place of
        its own in the plan stays with the round (`left_out`)."""
        kept: list = []
        for entry in entries:
            twin = next((each for each in kept if each["kind"] == entry["kind"] == ARM and _arms_asked(round_, each) == _arms_asked(round_, entry)), None)
            if twin is None:
                kept.append(entry)
                continue
            twin["findings"] += [name for name in entry["findings"] if name not in twin["findings"]]
            twin["reading"] = twin["reading"] and entry["reading"]
            if entry.get("left_out"):
                round_.setdefault("left_out", []).append({**entry, "values": []})
        return kept

    def _left_behind(self, round_: dict, entries: list) -> list:
        """The values that a round before left (`_owed`) and that the findings of now (`entries`) do not ask for, each as a cure of its own: beside a base that has a later value, one that is no better says nothing of the next.
        `left_by` is the last round whose finding asked for it.

        A winner of the recipes is tried before the values that come first in its ladder, and once it is in the base no finding asks for those. A value is left until the round that left it or a later one has tried it or closed it
        in the ladder that it is of (`_settled`, `_replaced`), and it is no cure of its own when the arm that it gives beside the base of now (`_adds`) is that of another cure of this round."""
        asked, found = [_adds(round_, _at(entry["cure"], value)) for entry in entries if entry["kind"] == ARM for value in _given(entry)], []
        for other in reversed(self.doc["rounds"]):
            for before, value in self._owed(round_, other):
                cure = {key: each for key, each in _at(before["cure"], value).items() if key != "ladder"}
                adds = _adds(round_, cure)
                if not adds or adds in asked or value in self._settled(round_, before["cure"], other) or self._replaced(round_, cure, other):
                    continue
                asked.append(adds)
                found.append({**_entry({**cure, "id": self._id(cure)}, before["key"], list(before["findings"]), before["part"], before["workload"], before["room_ms"], before["reading"]), "left_by": before.get("left_by", other["n"])})
        return found

    def _owed(self, round_: dict, other: dict) -> list:
        """`[(an arm cure of the round other, a value of it)]` of what that round left and that a later one tries whether a finding asks for it or not:

        - of a ladder that was cut or kept from a word (`_left`), or that waited whole, the values without one that the start has gone past since (`_passed`): the ladders of the findings begin after the value that the start has. Of one
          that began at the value that won (`won`) it is all that have none, because that value took the turn of another. A word on fewer workloads than those of now is one here;
        - what a recipe left out (`left_out`), of a cure that is in the plan or of one that is not (`left_out` of the round). `_advised` hears what the recipes say of it now, and a call without them tries it, as the note of that
          round says.

        None for a round that ran another engine (`improve --base`): nothing of it is asked of this one."""
        found, more = [], not set(explored_workloads(self.doc["workloads"])) <= set(explored_workloads(other["workloads"]))
        for before in [*(other["plan"] or []), *other.get("left_out", [])] if other["base"]["arm"]["engine"] == self.doc["engine"] else []:
            ladder, whole = before["cure"].get("ladder"), before["unjudged"] or (before["state"] == WAITING and not before["tries"])
            left = [] if not ladder else _given(before) if whole else self._left(other, before)
            if ladder and not whole and (more or left is None):  # that round says nothing for the workloads of now: what it left is what had no word there
                left = [*(before["values_left"] or []), *(value for run in _ahead(before) for value in run if before["state"] == WAITING)]
            if left and not whole:  # the best value has a word, and waits for a series
                best = _best_for(other, before, self.doc["workloads"])
                left = [value for value in left if best is None or value != best["value"]]
            if left and (whole or "won" not in before):
                passed = _passed(ladder, changes.value_in(other.get("start") or {}, ladder), changes.value_in(round_["start"], ladder))
                left = [value for value in left if value in passed]
            found += [(before, value) for value in [*left, *before.get("left_out", [])]]
        return found

    def _advised(self, round_: dict, entries: list) -> list:
        """The cures of the findings (`entries`) with what the recipes say of them, and the winners that no finding asks for: what won on a model like this one first, the largest gain first, then the others as they were.

        - `worked` has the words of a series that called the cure faster, by its key. What won on a model like this one (`cookbook_advice.seeds`) is known by what it adds to the start (`_adds`): an entry of which a value adds the
          same has its words while that value is to be tried; one that only has its key (another value of the same option) has none. A ladder that holds the value begins there (`won`: `_ahead`).
        - What a series called slower (`cookbook_advice.lost`) is left out or tried last (`_leave_out`), but for a base that runs a variant: the build of a recipe is the launcher's own. A cure of which nothing is left is no entry
          of the plan: the round keeps it (`left_out`) for one that does not leave it out (`_left_behind`).
        - A winner that adds what no entry does, and that has no word of its own here (`_untried`: a ladder that stopped before it says nothing of it), is an entry of its own, at most `MAX_SEEDS` a round. It has the class that the
          recipe says; one without a class is taken to change the arithmetic, so that its numerics are made.
        - What the campaign closed itself under other conditions (`reopened`) is tried again the same way, after the cures that nobody has seen. The round keeps which levers it heard of (`again`), but for those that `MAX_SEEDS` cut:
          the loop is not offered another time for them as long as the conditions stay."""
        engine = self.doc["engine"]
        worked, seen, winners = self.hands.worked(engine), self.hands.seen(engine), [(_adds(round_, seed["change"]), seed) for seed in self.hands.seeds(engine)]
        lost = [] if _spec(round_["base"]).variant else self.hands.lost(engine)
        kept, asked, added, back = [], [], [], self.hands.reopened(engine)
        for entry in entries:
            entry.update(worked=worked.get(entry["key"]), seen=seen.get(entry["key"]))
            if entry["kind"] == ARM:
                if not self._leave_out(round_, entry, lost):
                    round_.setdefault("left_out", []).append(entry)
                    continue
                ladder, values = _values(entry["cure"]), _given(entry)
                adds = [_adds(round_, _at(entry["cure"], value)) for value in ladder]
                asked += [adds[ladder.index(value)] for value in values]
                here, why = next(((ladder[adds.index(won)], seed["why"]) for won, seed in winners if won and won in adds), (None, None))
                if here is not None:
                    entry["won"] = here
                if why and here in values:
                    entry["worked"] = why
                elif any(seed["key"] == entry["key"] for _, seed in winners):
                    entry["worked"] = None
            kept.append(entry)
        for won, seed in [*winners, *((_adds(round_, item["change"]), item) for item in back if item["change"])]:
            if not won or won in asked:
                continue
            cure = {"kind": ARM, **seed["change"], "what": seed["what"], "exact": seed["class"]["exact"] or ROUNDING, "numerics": seed["class"]["numerics"]}
            entry = {**_entry({**cure, "id": self._id(cure)}, seed["key"], []), **({"seen": seed["why"], "lever": seed["lever"]} if "lever" in seed else {"worked": seed["why"]})}
            if self._untried(round_, entry):
                asked.append(won)
                added.append(entry)
        cut = {entry.get("lever") for entry in added[MAX_SEEDS:]}
        round_["again"] = [item["lever"] for item in back if item["lever"] not in cut]
        order = [seed["why"] for _, seed in winners]
        return sorted(kept + added[:MAX_SEEDS], key=lambda entry: order.index(entry["worked"]) if entry["worked"] in order else len(order))

    @staticmethod
    def _leave_out(round_: dict, entry: dict, lost: list) -> bool:
        """Take the values that a series called slower, where it judges this campaign too (`skips`), out of an entry (`values`, `left_out`), with a note, and say whether it has one left. A value that was slower where only the
        build and the card are this campaign's stays, and the entry goes to the end of the order (`lost`) when that value is its next: a later one is tried only once the value before it was better here."""
        values = _given(entry)
        found = [(value, loss) for value in values for loss in lost if loss["settings"] == _settings(entry["cure"], value)]
        out = {value: loss["why"] for value, loss in found if loss["skips"]}
        if out:
            round_["notes"].append("%s: left out, %s; improve --no-recipe tries it" % (entry["id"], " and ".join(out.values())))
            values = [value for value in values if value not in out]
            entry.update(values=values, left_out=list(out))
        last = next((loss["why"] for value, loss in found if value == values[0]), None) if values else None
        if last:
            entry["lost"] = last
        return bool(values)

    def _usable_cures(self, found: dict, parts: dict, notes: list) -> list:
        """The cures of one finding as entries can hold them, each with its `id`: an `arm` that names a file that a `make` of the finding writes is that cure's `then`; a `port` of a patch of
        another engine is named by the finding's code job (`like`), and one of another build of the same source (`_same_source`) is a code job of its own that carries it (`port`, a `patch` cure); the words are told and not tried."""
        made = {cure["file"]: cure for cure in found["cures"] if cure["kind"] == MAKE}
        own, like = [], []
        for cure in found["cures"]:
            if cure["kind"] != PORT or self._ours(cure):
                own.append(cure)
            elif self._same_source(cure):
                own.append({"kind": PATCH, "port": cure["patch"], "what": cure["what"]})
            else:
                like.append(cure["patch"])
        if like and not any(cure["kind"] == PATCH and not cure.get("port") for cure in own):
            own.append({"kind": PATCH, "what": next(cure["what"] for cure in found["cures"] if cure["kind"] == PORT)})
        usable, at_floor = [], not found.get("own_floor") and (parts.get(found["part"]) or {}).get("bound")
        for cure in own:
            cure = copy.deepcopy(cure)
            words = cure.get("extra_args") or []
            if cure["kind"] == ARM:
                holder = next((each for name, each in made.items() if any(name in word for word in words)), None)
                if holder is not None:
                    continue  # tried with the file, when that is made
                unmade = [word for word in words if word.startswith("{") and word.endswith("}")]
                if unmade:
                    notes.append("%s: `%s` names %s, a file that no cure of the finding makes: not tried" % (found["id"], " ".join(words), unmade[0]))
                    continue
            elif cure["kind"] == MAKE:
                cure["then"] = next((copy.deepcopy(each) for each in found["cures"] if each["kind"] == ARM and any(cure["file"] in word for word in each.get("extra_args") or [])), None)
                if cure["then"] is None:
                    notes.append("%s: nothing reads %s: it is not made" % (found["id"], cure["file"]))
                    continue
            elif cure["kind"] == PATCH:
                if at_floor:
                    notes.append("%s: %s is within 15 %% of its floor: no code job, because a faster kernel does not make the memory faster" % (found["id"], found["part"]))
                    continue
                cure.update(finding=found["id"], says=found["says"], **({"like": like} if like and not cure.get("port") else {}))
            elif cure["kind"] == UPSTREAM:
                if at_floor:
                    continue
                cure.update(finding=found["id"], pin=trees.pin(scout.engine_family(self.doc["engine"]))[:8])
            elif cure["kind"] not in (SIMULATE, PORT):
                continue
            cure["id"] = self._id(cure)
            usable.append(cure)
        return usable

    def _ours(self, cure: dict) -> bool:
        """Whether the patch of a `port` is of the engine that the loop runs (its directory is the engine's): any other engine's is a model for a code job."""
        return os.path.basename(os.path.dirname(cure["patch"])) == scout.engine_family(self.doc["engine"]) + "-patches"

    def _same_source(self, cure: dict) -> bool:
        """Whether the patch of a `port` is of another build of the engine's own source (`trees.Family.mirror`: the launcher's llama.cpp and the second one, which has none of its patches): carried onto the engine's pin,
        it is the same change."""
        mine = trees.FAMILIES[scout.engine_family(self.doc["engine"])]
        theirs = next((family for family in trees.FAMILIES.values() if os.path.basename(family.patch_dir) == os.path.basename(os.path.dirname(cure["patch"]))), None)
        return theirs is not None and mine.mirror is not None and theirs.mirror == mine.mirror

    @staticmethod
    def _id(cure: dict) -> str:
        """How a round calls a cure: its kind and what it does, with the values of its ladder (`arm spec=4/5`): two findings that ask for one ladder are one cure, and two that step along one setting in opposite
        directions are two."""
        if cure["kind"] == ARM:
            ladder = cure.get("ladder")
            return "arm " + " ".join(changes.words(cure, {changes.axis(ladder)[1]: "/".join(map(str, ladder["values"]))} if ladder else {}))
        if cure["kind"] == PATCH:
            return "port " + os.path.basename(cure["port"]) if cure.get("port") else "patch " + cure["finding"]
        if cure["kind"] == UPSTREAM:
            return "%s at %s" % (cure_key(cure), cure["pin"])  # another pin has other commits after it
        return cure_key(cure)

    def _untried(self, round_: dict, entry: dict) -> bool:
        """Whether the cure is still to be tried: the rounds before left something of it on this binary and on the workloads of now (`_left`), and for a code job none of them made it, whatever the binary and the workloads
        (its tree is the pin and the repository's patches). What was tried of a change of the start is known by its values (`_settled`, `_replaced`), whoever asked for them; of another cure, by the rounds that had it. The `values`
        of the entry are those that are left of its ladder, in its order: a rule that a search put first does not wait behind one that ends the ladder."""
        if entry["kind"] == ARM:
            settled, values = self._settled(round_, entry["cure"]), _values(entry["cure"])
            left = [value for value in values if value not in settled and not self._replaced(round_, _at(entry["cure"], value))]
            if len(left) < len(values):
                entry["values"] = left
            return bool(left)
        said: list = []  # what the rounds before say of the values (`_heard`)
        given: list = []  # the values of those that hold for this base
        again: list = []  # [(the values of a round, those of them that it left)] of a search beside another base, and all of those of a round that says nothing on the workloads of now
        unseen: list = []  # the cures of the rounds on this very base that say nothing on the workloads of now
        here = False  # whether a round on this very base says something: what it needed first was made, simulated or built for it
        refused = False  # whether one on this very base was told that it cannot be made, simulated or built
        for other, before in self._before(round_):
            if before["id"] != entry["id"]:
                continue
            if entry["kind"] in MADE_INTO_JOBS:
                return False
            if other["binary"] != round_["binary"]:
                continue
            left, same_base = self._left(other, before), other["launch"] == round_["launch"]
            if left is None:
                again.append((_given(before), _given(before)))
                unseen += [before] if same_base else []
                continue
            if before["change"] is None:  # refused before it had one, for a reason of its own: the same base gives the same answer
                refused = refused or same_base
                continue
            words = self._heard(other, before, left)
            if left and entry["kind"] == SIMULATE and not same_base:  # with this base the rules are simulated again, and the ladder is what that search ranks first
                again.append((_given(before), left))
                said += [each for each in words if each[1] in (BETTER, cookbook.FASTER)]
                continue
            said, given = said + words, given + _given(before)
            if same_base:
                here, entry["change"] = True, copy.deepcopy(before["change"])
        if refused and not here:
            return False
        if here:  # the search of this base is not made again: what it ranked and nothing has a word on now is tried, and what only another one ranked is not
            given = _values(entry["change"]) + given + [value for before in unseen if before["change"] == entry["change"] for value in _given(before)]  # what an earlier search ranked comes after the last one's
        elif any(value not in _closed(said, values) for values, left in again for value in left):
            return True
        if not given:
            return True
        ladder = list(dict.fromkeys(given))
        closed = _closed(said, ladder)
        entry["values"] = [value for value in ladder if value not in closed]
        return bool(entry["values"])

    def _before(self, round_: dict) -> list:
        """`[(a round before, a cure of it)]` of the cures that it tried, refused or made a job of, and of those that it had begun when it was closed: a cure that is begun has its `change`."""
        return [(other, before) for other in self.doc["rounds"] if other is not round_ for before in other["plan"] or [] if (before["state"] != WAITING or before["change"]) and not before["unjudged"]]

    def _elsewhere(self, other: dict) -> dict:
        """What is another now than when the round `other` ran (`Hands.elsewhere`), asked once in each round: the arms of the round that is open are among those that say what this PC is like."""
        key = self.doc["rounds"][-1]["n"], other["n"]
        if key not in self._other_pc:
            self._other_pc[key] = self.hands.elsewhere(other)
        return self._other_pc[key]

    def _undone(self, round_: dict) -> bool:
        """Whether a round on the binary of now stood on a winner that was taken back since (`_check_base`), and whose settings the base of now does not have again (`_has`): what it saw beside that arm says nothing of a cure
        beside this one, which may have been slow for what the winner did."""
        rounds = self.doc["rounds"]
        return any(kept["n"] < round_["n"] < later["n"] and not all(self._has(kept, entry) for entry in kept["plan"] if entry["id"] in kept["winner"]["cures"])
                   for later in rounds for check in later["base_checks"] for kept in rounds if kept["winner"] and kept["winner"]["sid"] in check["back"])

    def _has(self, round_: dict, entry: dict) -> bool:
        """Whether the base of now has the settings of a cure of the winner of `round_`, or what winners put in their place since (`_replaced`). A patch is no setting: which patches a base has, the binary of its round says."""
        laid = _laid(entry, _best(entry)["value"])
        return changes.choices(laid).items() <= self.hands.settings(self._base_spec()).items() or self._replaced(round_, laid)

    def _left(self, other: dict, before: dict) -> list | None:
        """The values that the round `other` gave the cure `before` and that are still to be tried on the workloads of now, in the order of its ladder; None when that round says nothing for them (it did not run them all, it
        stood on a winner that was taken back since: `_undone`, or it ran under other conditions: `_elsewhere`), and the cure is as if it had not been tried. When the end of the round cut the ladder, those after the last one that was tried are among them.

        What an exploration saw holds for the workloads that it ran (`explored_workloads`: not the long prompt, when another one reads a prompt cold), and what a series said for all of the round's: a long prompt that is given
        to the loop later sends back to a series what one judged, and nothing else. With fewer workloads the words are taken again from what was measured on those that stay, so a cure that only a workload that is gone spoke
        against is left, and a ladder that it ended goes on. Left are then the values with no word (`values_left`; `_saw` for one whose exploration was stopped before it ran a workload that is asked now) and, of those that
        were better, the one that gave most, unless a series settled it (`_to_judge`). What a proof refused is refused on any workload: the numbers are the engine's."""
        if before["tries"] and _refused_whole(other, before):
            return []
        if self._undone(other) or self._elsewhere(other):  # what a proof refused is refused beside any arm too, and under any conditions
            return None
        values, now, then = _given(before), set(explored_workloads(self.doc["workloads"])), set(explored_workloads(other["workloads"]))
        best = _best_for(other, before, self.doc["workloads"])
        another = best is not _best(before)  # with fewer workloads, a value that was not the best one, or not better at all, is
        waits = best is not None and (another or self._to_judge(other, before))
        if not now <= then:
            return None if best is None or waits else [value for value in values if value != best["value"]]
        left = list(before["values_left"] or []) + ([best["value"]] if waits else [])
        if now < then or before["state"] == WAITING:  # a ladder that ended for a word that it does not have here, or for the round's end, goes on
            left += [value for run in _ahead({**before, "tries": [_read_on(each, now) for each in before["tries"]] if now < then else before["tries"]}) for value in run]
        return [value for value in values if value in left or not _saw(before, value, now)]

    def _to_judge(self, round_: dict, entry: dict) -> str | None:
        """Whether the best value of a cure that was better in a round before is still to be judged on the workloads of now, as the word that it waits on: BETTER when no series has a verdict on it there, `faster` when one
        called it so; None when it is settled there. It is read from the series and not from how the round ended, so a round that was closed before its series, or before the proof of one that was `faster`, left it.

        A cure of the winner is settled while the base of now has it, or what took its place (`_has`). Another cure, and one of a winner that the base lacks (another start, `improve --base`; a winner that was taken
        back), is settled by a verdict of the series that has the last word on it (`_last_series`), of those that ran every workload that is asked now: the round's, and the checks of its winner.
        But not when one of them that has it is `faster` on those: its numbers were not proved yet, only a workload that is not asked now spoke against its arm, or the base does not have what it kept. One that the bundle
        left out for another that gave more is settled as long as the explorations run the same workloads, which said so."""
        now, then, winner = self.doc["workloads"], round_["workloads"], round_["winner"]
        if round_["bundle"] is not None and entry["id"] not in round_["bundle"]:
            return BETTER if set(explored_workloads(now)) != set(explored_workloads(then)) else None
        made = list(round_["series"]) if set(now) <= set(then) else []
        if winner and entry["id"] in winner["cures"]:
            if not entry["change"]["patches"] and self._has(round_, entry):  # the base of now, which runs the binary that the round's base ran, does not have a patch of the winner
                return None
            made += [{**check, "cures": winner["cures"]} for later in self.doc["rounds"] if set(now) <= set(later["workloads"]) for check in later["base_checks"] if check["winner"] == winner["sid"]]
        if any(_outcome(judged, now) == cookbook.FASTER for judged in made if entry["id"] in judged["cures"]):
            return cookbook.FASTER
        last = _last_series(round_, entry, made, now)
        return BETTER if last is None or _outcome(last, now) is None else None

    @staticmethod
    def _counts(round_: dict, other: dict, since: dict | None) -> bool:
        """Whether the words of the round `other` are words for `round_`: those on its binary are. A value that the round `since` left on another binary has a word too when that round or a later one gave it one, on any binary of the
        engine: what was tried before it was left says nothing of it."""
        return other["binary"] == round_["binary"] or (since is not None and since["binary"] != round_["binary"] and other["n"] >= since["n"] and other["base"]["arm"]["engine"] == round_["base"]["arm"]["engine"])

    def _settled(self, round_: dict, cure: dict, since: dict | None = None) -> list:
        """The values of a change of the start that nothing is left to learn of on this binary (for one that the round `since` left, `_counts` has more) and on the workloads of now, by what every round before says of the values that
        it was given: of those that are the same arm (`_one_arm`), whoever asked for them."""
        values, said = _values(cure), []
        for other, before in self._before(round_):
            left = self._left(other, before) if before["kind"] == ARM and self._counts(round_, other, since) else None
            if left is None:
                continue
            here = {value: [each for each in values if _one_arm(round_, _at(cure, each), other, _at(before["cure"], value))] for value in _given(before)}  # the value that it is in this ladder, if any
            said += [(each, word, number, ended) for value, word, number, end in self._heard(other, before, left) for each in here[value] for ended in (here[end] if word == BEHIND else [None])]
        return _closed(said, values)

    def _heard(self, other: dict, before: dict, left: list) -> list:
        """What the round `other` says, for the workloads of now, of the values that it gave the cure `before` and of which it `left` some (`_left`): `[(the value, the word, the number of the round, for a value that is BEHIND
        the one that its run ended at)]`. A run (`_runs`) ends at a value that was no better than the one before, or at one that could not be tried. A cure that was refused whole (`_refused_whole`) had each of its values asked for."""
        best, whole, said = _best_for(other, before, self.doc["workloads"]), _refused_whole(other, before), []
        for run in _runs(before):
            asked = [value for value in run if whole or value in before.get("refused", []) or any(each["value"] == value for each in before["tries"])]
            for value in run:
                mine = best is not None and value == best["value"]
                if value not in left:
                    word = JUDGED if mine else SEEN if value in asked else BEHIND
                elif mine:
                    word = self._to_judge(other, before) if best is _best(before) else BETTER
                else:
                    continue
                said.append((value, word, other["n"], asked[-1] if word == BEHIND else None))
        return said

    def _sets(self, holder: dict) -> dict:
        """Everything that an arm of the loop starts with, by the names of `changes.choices`: what the engine gets for its words (`Hands.settings`) and, under it, what the launcher chose by itself, as the newest round with this start
        saw it (`start`)."""
        says = self.hands.settings(_spec(holder))
        start = next((other["start"] for other in reversed(self.doc["rounds"]) if other.get("start") and self.hands.settings(_spec(other["base"])) == says), {})
        return {**changes.chosen(start), **says}

    def _replaced(self, round_: dict, change: dict, since: dict | None = None) -> bool:
        """Whether a base before had the change, alone or with more, by what its arm says or by the launcher's own choice (`_sets`), and winners took its place: series on this binary (for a value that the round `since` left,
        `_counts` has more) compared the two on the workloads of now, setting by setting up to the value that the base of now has. A setting that the base of now lacks for another reason (another start, a winner that was taken
        back) was not found worse than what is there."""
        base, mine = self._sets(self.doc["base"]), changes.choices(change)
        steps = [[self._sets(side) for side in step] for step in self._steps(round_, since)]

        def ends_at_the_base(name: str) -> bool:
            reached = [mine[name]]
            for old, new in steps:
                if old.get(name) in reached:
                    reached.append(new.get(name))
            return base.get(name) in reached

        return any(mine.items() <= old.items() for old, _ in steps) and all(ends_at_the_base(name) for name in mine)

    def _steps(self, round_: dict, since: dict | None = None) -> list:
        """`[(the arm before, the arm that took its place)]`, in order, of the series whose words are words for `round_` (`_counts`) and that say so on the workloads of now: those of the winners, and the checks that did not take the
        base back."""
        now, found = self.doc["workloads"], []
        for other in (each for each in self.doc["rounds"] if set(now) <= set(each["workloads"])):
            found += [(check["old"], check) for check in other["base_checks"] if self._counts(round_, {**other, "binary": check["binary"]}, since) and check["old"]["arm"]["variant"] == check["arm"]["variant"]
                      and not check["back"] and check["outcome"] is not None and _outcome(check, now) is not None]
            if other["winner"] and self._counts(round_, other, since) and _outcome(_judged(other), now) == cookbook.FASTER:
                found.append((other["base"], other["winner"]))
        return found

    # -------------------------------------------------------------- the explorations

    def _explore(self, round_: dict) -> None:
        base = _spec(round_["base"])
        for entry in round_["plan"]:
            while entry["state"] == WAITING and entry["kind"] not in MADE_INTO_JOBS:
                if _tries(round_) >= MAX_EXPLORATIONS:
                    if entry["tries"]:  # its ladder is cut here, and the next round goes on with it; a cure that was not begun waits whole
                        _leave(entry, [value for run in _ahead(entry) for value in run])
                        entry["state"] = TRIED
                        self._save()
                    break
                self._try(round_, entry, base)
                self._save()

    def _try(self, round_: dict, entry: dict, base: arms.ArmSpec) -> None:
        """One exploration of the cure, and whether it has another: a ladder goes on while the last value was better than the base and than the value before (`_ahead`). A value that the machine kept from a word (it was not
        quiet, it lost the reservation, it had no memory left at that moment), or the base (`explore.OtherEffort`), and the values after it are left to a later round (`values_left`); a word that is withheld for what the engine computes (its
        distributions are far from the base's, its answers are not the model's) is the cure's own: asking again of the same binary says the same."""
        workloads, runs = explored_workloads(self.doc["workloads"]), []
        try:
            if entry["reading"] and not reading_workloads(workloads):
                raise Refused("no workload of the loop reads a prompt cold, so no cell could show a cure of the reading (the coding sessions, `cc` or `ccn` by the model's template, and the long prompt `%s` do): give "
                              "`--workloads` with one" % LONG_PROMPT)
            if round_["against"] is None:
                self._same_engine(round_)
                round_["against"] = self._do("the series that ran the base last", lambda: self.hands.against(base, workloads)) or self._do(
                    "two arms of the base, which no series of this start and binary has (round %d)" % round_["n"], lambda: self.hands.pair(base, "improve-r%d-pair" % round_["n"], workloads))
                self.looked = True
                self._save()
            if entry["change"] is None:
                entry["change"] = self._change(round_, entry, base)
                self._save()
            if entry["values"] is None:
                entry["values"] = list(entry["change"]["ladder"]["values"]) if entry["change"]["ladder"] else [None]
            runs = _ahead(entry)
            value = runs[0][0]
            spec = self._arm(base, entry["change"], value)
            if dataclasses.asdict(spec) == dataclasses.asdict(base):
                raise Refused("the base has it already")
            self.hands.check(spec)
            if entry["exploring"] is None:  # the name is the cure's before it runs: a record that a kill left is found again by the cure that it was made for, and no other takes it
                round_["explored"] += 1
                entry["exploring"] = "improve-r%d-e%d" % (round_["n"], round_["explored"])
                self._save()
            name = entry["exploring"]
            self._same_engine(round_)
            record = self._do("exploration %s: %s%s" % (name, entry["what"], " (%s)" % value if value is not None else ""),
                              lambda: self.hands.explore(spec, round_["against"], workloads, name))
        except Refused as error:
            if error.base and not self.looked:  # the base that an earlier process chose: the cure waits, and is tried at once beside another one. Not twice in a process: a base that it has just measured is asked for the word of now
                self.note("improve: %s: the round looks for a base again" % error)
                round_["against"] = None
                return
            entry["exploring"] = None
            if runs:
                entry["refused"] = [*entry.get("refused", []), runs[0][0]]
            if entry["tries"] or len(runs) > 1:  # a value of the ladder cannot be tried: the ones before it stand, and when it is the one that won, or comes after it, those before that one have their turn
                round_["notes"].append("%s: %s" % (entry["id"], error))
                if error.again:
                    _leave(entry, runs[0])
                if len(runs) == 1:
                    entry["state"] = TRIED
            else:
                entry.update(state=REFUSED, why=str(error), unjudged=error.again)
            return
        if record["incomparable"]:
            self._same_engine(round_)  # the engine was built again under the arm: the round ends here
        entry["exploring"] = None
        cells = {workload: {key: cell.get(key) for key in ("says", "median", "base_median", "vs_base")} for workload, cell in record["cells"].items()}
        entry["tries"].append({"name": name, "value": value, "arm": dataclasses.asdict(spec), "says": record["says"], "cells": cells, "failed": record["failed"], "stopped": record.get("stopped"),
                               "why": record["withheld"] or "; ".join(record["incomparable"]) or None, "notes": record["notes"]})
        of_the_engine = (record.get("same") or {}).get("says") == same.FAR or bool((record.get("answers") or {}).get("says"))
        latest = entry["tries"][-1]
        if latest["says"] == "better" and (_best(entry) is None or _gain(latest) > _gain(_best(entry))):
            entry["best"] = len(entry["tries"]) - 1
            entry["did"] = " ".join(changes.words(_laid(entry, value)) + [os.path.basename(patch) for patch in entry["change"]["patches"]])
        if not _ahead(entry):
            entry["state"] = TRIED
        if record["withheld"] and not of_the_engine:
            _leave(entry, runs[0])
            if "machine regime differs" in record["withheld"]:  # what is wrong is the base, for every cure after this one too: the next one looks for a base again
                round_["against"] = None
        if latest["failed"]:
            self._suspect(round_, base)

    def _suspect(self, round_: dict, base: arms.ArmSpec) -> None:
        """After `MAX_FAILURES` explorations in a row that failed, whatever for (an engine that never became ready, one that died in a request, answers that turn in a circle), start the base. When it is sound the options
        were bad, and the loop goes on. When it fails too, the card, its driver or the memory of the machine is what is bad, and every cure read from here on would be closed as tried for it: the loop stops
        (ImproveError), and the cures of the round that failed since the base was last seen sound (`sound`: how many explorations the round had then) wait for a later call. They wait from before the base is started and
        are taken again when it is sound, so a stop, the end of the budget or a kill in between leaves none of them as tried on a card that nobody cleared.

        One workload is enough to see that the base runs, one whose answers are long enough to show a letter without end (`LETTER_TOKENS`) when the loop has such a one. It is too little to judge a base that repeats
        itself there: that one is started again on all the explored workloads, which its own arms had without failing (one that failed is no base: `Hands.against`, `Hands.pair`), and the round notes what was seen when it
        is sound there. Neither start is cut short for its speed (`whole`): what is asked is whether the answers are sound."""
        since = sorted(((number, entry, each) for entry in round_["plan"] for each in entry["tries"] if (number := int(each["name"].rsplit("-e", 1)[1])) > round_["sound"]), key=lambda found: found[0])
        if len(since) < MAX_FAILURES or not all(each["failed"] for _, _, each in since[-MAX_FAILURES:]):
            return
        failed = [(entry, each) for _, entry, each in since if each["failed"]]
        name, workloads, before = "improve-r%d-alive%d" % (round_["n"], round_["explored"]), explored_workloads(self.doc["workloads"]), copy.deepcopy(round_["plan"])
        first = next((each for each in workloads if catalog.WORKLOADS[each].max_tokens > LETTER_TOKENS), workloads[0])
        for entry, each in failed:
            best = _best(entry)
            entry["tries"].remove(each)
            entry.update(state=WAITING, best=entry["tries"].index(best) if best else None)
        self._save()

        def look() -> tuple[dict, dict]:
            """The base on one workload and, when it repeats itself there, on all of them. One step: a stop between the two would leave the question open that the first has raised."""
            alone = self.hands.explore(base, round_["against"], [first], name, whole=True)
            if not arms.repeats_itself(alone["failed"]) or workloads == [first]:
                return alone, alone
            self.note("improve: the base repeats itself on %s alone: once more on %s" % (first, ", ".join(workloads)))
            return alone, self.hands.explore(base, round_["against"], workloads, name + "-all", whole=True)

        alone, record = self._do("the base once more: %d explorations in a row failed" % MAX_FAILURES, look)
        if not record["failed"]:
            for entry, was in zip(round_["plan"], before):
                entry.update(was)
            round_["sound"] = round_["explored"]
            if alone["failed"]:
                round_["notes"].append("%s: %d explorations in a row failed, and the base is sound. On %s alone %s; on %s it does not" % (name, MAX_FAILURES, first, alone["failed"], ", ".join(workloads)))
            return
        saw = "; ".join("%s: %s" % (each["name"], each["failed"]) for _, each in failed[-MAX_FAILURES:])
        if arms.repeats_itself(record["failed"]):
            raise ImproveError("%s %d explorations in a row failed (%s), and the base, sound in %s, now repeats itself (%s). `improve` then goes on, and tries those cures again"
                               % (CARD_MAYBE_WRONG, MAX_FAILURES, saw, round_["against"], record["failed"]))
        said = "%d explorations in a row failed (%s), and the base does not run either (%s). `improve` then goes on, and tries those cures again" % (MAX_FAILURES, saw, record["failed"])
        raise ImproveError(said if arms.guard_stopped(record["failed"]) else "%s %s" % (series.CARD_MAYBE_STUCK, said))

    def _change(self, round_: dict, entry: dict, base: arms.ArmSpec) -> dict:
        """What the cure does to the base arm, `{"options", "extra_args", "env", "ladder", "patches", "variant", "says"}` (the first three as `overgear.changes` has them): the file is made, the rules are
        simulated or the variant is built first. `Refused` when it cannot be."""
        cure = entry["cure"]
        change = {"options": dict(cure.get("options") or {}), "extra_args": list(cure.get("extra_args") or []), "env": dict(cure.get("env") or {}), "ladder": cure.get("ladder"), "patches": [], "variant": None,
                  "says": None}
        if cure["kind"] == MAKE:
            made = self._do("make %s" % cure["what"], lambda: self.hands.make(cure, base))
            change["extra_args"] = [word.format_map(made) if word.startswith("{") else word for word in cure["then"]["extra_args"]]
            change["ladder"] = cure["then"].get("ladder")
            change["says"] = ", ".join(made.values())
        elif cure["kind"] == SIMULATE:
            change.update(self._do("simulate %s" % cure["what"], lambda: self.hands.simulate(cure, base, "improve-r%d-trace" % round_["n"])))
        elif cure["kind"] == PORT:
            change["patches"] = [cure["patch"]]
            change["variant"] = self._do("build the engine with %s" % os.path.basename(cure["patch"]), lambda: self.hands.build(base, [cure["patch"]]))
        return change

    @staticmethod
    def _arm(base: arms.ArmSpec, change: dict, value) -> arms.ArmSpec:
        """The base with a change laid over it (and the `value` of its ladder)."""
        spec = changes.with_change(base, _at(change, value))
        return dataclasses.replace(spec, variant=change["variant"]) if change["variant"] else spec

    # -------------------------------------------------------------- the series

    def _judge(self, round_: dict) -> None:
        """One A-B-B-A of the base against everything that was better, and one more with the single best when that bundle does not stand, or when its numbers did not pass; then the cures of an arm
        whose numbers did not pass are refused."""
        better = _better(round_)
        if not better:
            return
        if round_["winner"] is None:
            self._race(round_, better)
        self._refuse_unproved(round_)

    def _race(self, round_: dict, better: list) -> None:
        base = _spec(round_["base"])
        if round_["bundle"] is None:
            round_["bundle"] = self._bundle(round_, better)
            self._save()
        bundle = [entry for entry in round_["plan"] if entry["id"] in round_["bundle"]]
        if len(bundle) > 1:
            self._series(round_, base, bundle, "improve-r%d-bundle" % round_["n"])
            if round_["winner"]:
                return
            bundle = better[:1]
        self._series(round_, base, bundle, "improve-r%d-best" % round_["n"])

    def _bundle(self, round_: dict, better: list) -> list:
        """The names of the cures that go in one arm: every one that was better, less those that set a flag, an option or a variable which a cure that gave more sets to another value: they are alternatives."""
        kept, held = [], {}
        for entry in better:
            mine = changes.choices(_laid(entry, _best(entry)["value"]))
            clash = [name for name, value in mine.items() if held.get(name, value) != value]
            if clash:
                round_["notes"].append("%s sets %s to another value than a cure that gave more: it is not in the bundle" % (entry["id"], ", ".join(clash)))
                continue
            held.update(mine)
            kept.append(entry["id"])
        return kept

    def _series(self, round_: dict, base: arms.ArmSpec, cures: list, sid: str) -> dict | None:
        """The A-B-B-A of the base against the arm of `cures`; one that called its arm faster is settled (`_settle`). The arm is checked first (`Hands.check`), because no exploration ran it when it has more than one
        cure, and the card may have less room than when its cure was explored. One that cannot start has no series (None), and a note of the round says why: a bundle gives way to its best cure for the whole round, and
        a cure alone stays to be tried by a later one (`unjudged`)."""
        outcome = next((judged for judged in round_["series"] if judged["sid"] == sid), None)
        refused = "series %s was not made: " % sid
        said = any(note.startswith(refused) for note in round_["notes"])
        if outcome is None and said and len(cures) > 1:
            return None
        if outcome is None:
            self._same_engine(round_)
            spec, patches = base, []
            for entry in cures:
                spec = dataclasses.replace(self._arm(spec, {**entry["change"], "variant": None}, _best(entry)["value"]), variant=base.variant)
                patches += [patch for patch in entry["change"]["patches"] if patch not in patches]
            if patches:
                spec = dataclasses.replace(spec, variant=self._do("build the engine with %s" % ", ".join(os.path.basename(patch) for patch in patches), lambda: self.hands.build(base, patches)))
            try:
                if not self.hands.begun(sid):
                    self.hands.check(spec)
            except Refused as error:
                if not said:
                    round_["notes"].append(refused + str(error))
                    self.note(refused + str(error))
                if len(cures) == 1:
                    cures[0]["unjudged"] = True
                self._save()
                return None
            for entry in cures:  # one that was refused before a kill may fit now
                entry["unjudged"] = False
            judged = self._do("series %s: %s" % (sid, " and ".join(entry["id"] for entry in cures)), lambda: self.hands.judge(base, spec, sid, self.doc["workloads"]))
            outcome = {"sid": sid, "cures": [entry["id"] for entry in cures], "arm": dataclasses.asdict(spec), "verdicts": judged["verdicts"], "change_pct": judged["change_pct"],
                       "outcome": _outcome(judged, self.doc["workloads"]), "proof": None}
            round_["series"].append(outcome)
            self._save()
            self.note("series %s: %s" % (sid, ", ".join("%s %s" % item for item in judged["verdicts"].items())))
        if outcome["outcome"] == cookbook.FASTER:
            self._settle(round_, outcome)
        return outcome

    def _settle(self, round_: dict, outcome: dict) -> None:
        """A series that called its arm faster: for an engine that has a proof (`proves`) its numbers are proved first, and an arm whose numbers did not pass is not the winner. The winner is the
        round's and the next base. A proof that is there is not made again, so this goes on after a kill at the step that is not done."""
        if round_["winner"] is not None:
            return
        if outcome["proof"] is None and proves(outcome["arm"]["engine"]):
            outcome["proof"] = self._prove(round_, outcome)
            self._save()
        proof = outcome["proof"]
        if proof is not None and proof["says"] == NOT_PASSED:
            self.note("series %s: the numbers of its arm did not pass, so it is not the next base: %s" % (outcome["sid"], proof["sentence"]))
            return
        kept = dataclasses.asdict(dataclasses.replace(_spec({"arm": outcome["arm"]}), name=outcome["sid"]))  # the name of the series' new side, which `adopt` looks for
        round_["winner"] = {"arm": kept, "sid": outcome["sid"], "cures": outcome["cures"]}
        self.doc["base"] = {"arm": kept, "from": "series %s" % outcome["sid"]}
        if proof is not None and proof["says"] == NOT_MADE:
            self.note("series %s: its numbers are not proved (%s): its arm is the next base all the same" % (outcome["sid"], proof["sentence"]))
        rule = stats.decision_problem({workload: word.split(" (")[0] for workload, word in outcome["verdicts"].items()})
        if rule:
            round_["notes"].append("the decision rule of a campaign would not keep it: %s" % rule)
        self._save()

    def _prove(self, round_: dict, outcome: dict) -> dict:
        """The numerics of the arm that the series called faster, as a trial of its own through the hands, with the engine looked at after it (the round looked at it before the series): the arm and the
        binary of the proof are those of the series, or the round ends. A llama.cpp arm is given what it is compared with (`_compared`)."""
        spec = dataclasses.replace(_spec({"arm": outcome["arm"]}), name=outcome["sid"])
        compared = self._compared(round_, outcome) if spec.engine in trees.LLAMA_ENGINES else {}
        proof = self._do("the numerics of the arm of series %s" % outcome["sid"], lambda: self.hands.prove(spec, outcome["sid"], **compared))
        self._same_engine(round_)
        return {**proof, "classes": compared["classes"]} if compared else proof

    def _compared(self, round_: dict, outcome: dict) -> dict:
        """`{"base", "bitwise", "classes"}`: the arm that the numbers of a series' arm are compared with, that arm with the cures that promise the same bits, and the classes of the cures that the series' arm has over
        `base`. `base` is the base of the round with the cures that only choose which tokens are drafted laid over it: the target verifies every draft (`knobs.DRAFTS_VERIFIED`), so they change none of its
        numbers. Those cures, and some of the same bits (a thread count), are words that the reference tool cannot express, because it runs the target alone: on both sides of its comparison they are no difference. A patch,
        and a cure that does not say its class, are taken to change the arithmetic. No class is left when every cure is one of drafts."""
        base = _spec(round_["base"])
        base, bitwise, classes = self._sides(round_, outcome["cures"], base, base)
        return {"base": base, "bitwise": bitwise, "classes": classes}

    @staticmethod
    def _sides(round_: dict, cures: list, plain: arms.ArmSpec, bitwise: arms.ArmSpec) -> tuple:
        """(`plain` with the cures of the round that only choose drafts, `bitwise` with those and the ones that promise the same bits, the classes of the cures that are not in the first): `_compared` says why."""
        entries, found = {entry["id"]: entry for entry in round_["plan"]}, set()
        for name in cures:
            entry = entries[name]
            laid = _laid(entry, _best(entry)["value"])
            if entry["change"]["patches"]:
                found.add(ROUNDING)
            elif str(entry["cure"].get("numerics") or "").startswith(knobs.DRAFTS_VERIFIED):
                plain, bitwise = changes.with_change(plain, laid), changes.with_change(bitwise, laid)
            elif entry["cure"].get("exact") == BITWISE:
                bitwise = changes.with_change(bitwise, laid)
                found.add(BITWISE)
            else:
                found.add(ROUNDING)
        return plain, bitwise, sorted(found)

    def _refuse_unproved(self, round_: dict) -> None:
        """The cures of an arm whose numbers did not pass (`_refused_by`) are refused, with the proof's words, and are not offered again on this binary."""
        refused = [(entry, judged) for entry in _better(round_) if entry["state"] != REFUSED and (judged := _refused_by(round_, entry))]
        for entry, judged in refused:
            entry.update(state=REFUSED, why="the numerics of series %s did not pass: %s" % (judged["sid"], judged["proof"]["sentence"]), values_left=None, unjudged=False)
        if refused:
            self._save()

    # -------------------------------------------------------------- the code jobs

    def _code_jobs(self, round_: dict) -> None:
        """A code job for each `patch` cure, and a batch for each `upstream` one, whose findings have no other cure that was not tried, none that a later round tries again, for the machine's fault or the base's, and none that was better in this round. The last round of a run
        that ends for `QUIET_ROUNDS` leaves nothing to a later one: no cure of it helped, and the loop, which is then `finished`, is not offered again. There only a cure that was never tried holds the job back."""
        parts, last = {part["part"]: part for part in round_["parts"]}, self._quiet() >= QUIET_ROUNDS
        for entry in round_["plan"]:
            others = [other for other in round_["plan"] if other["kind"] not in MADE_INTO_JOBS and set(other["findings"]) & set(entry["findings"])]
            if entry["kind"] not in MADE_INTO_JOBS or entry["state"] != WAITING or any(
                    other["state"] == WAITING or not last and (other["unjudged"] or other["values_left"] or other["best"] is not None) for other in others):
                continue
            carried, family = entry["cure"].get("port"), entry["cure"].get("family")
            label = "improve-%s-%s%s-r%d" % (self.doc["slug"], entry["cure"]["finding"], "-" + os.path.basename(carried)[:4] if carried else "", round_["n"])

            def make() -> str:
                if entry["kind"] == UPSTREAM:
                    return self.hands.upstream_jobs("improve-%s-%s-upstream-%s" % (self.doc["slug"], entry["cure"]["finding"], entry["cure"]["pin"]), self.doc["engine"], entry["cure"]["about"])
                if carried:
                    return self.hands.port_job(label, self.doc["engine"], carried, "What the loop found on this engine: %s" % entry["cure"]["says"])
                if family:
                    return self.hands.family_job(label, family, round_["profile"], "What the loop found on this engine: %s" % entry["cure"]["says"], self.doc["recipe"])
                return self.hands.code_job(label, self._goal(entry, parts.get(entry["part"])), self.doc["engine"], test_name(entry["cure"]["finding"]), bool(entry["cure"].get("faster")))

            try:
                entry["job"] = self._do("%s for %s" % ("the merged changes of the upstream" if entry["kind"] == UPSTREAM else "a code job", entry["cure"]["finding"]), make)
            except Refused as error:
                if error.again:  # the network: the cure waits, and `next` offers the loop again for it
                    round_["notes"].append("%s: %s" % (entry["id"], error))
                    self._save()
                    continue
                entry.update(state=REFUSED, why=str(error))
                self._save()
                continue
            entry["state"] = JOB
            self._save()
            self.note("%s %s made for %s: the loop does not wait for it" % ("batch" if entry["kind"] == UPSTREAM else "code job", entry["job"], entry["cure"]["finding"]))

    def _goal(self, entry: dict, part: dict | None) -> str:
        """The goal of a code job: what to write, the finding with its figures, the part's time and its floor, and the patch of another engine that does the same."""
        cure = entry["cure"]
        of = "prompt chunk" if part and part.get("view") == "read" else "decode step"
        lines = [cure["what"][0].upper() + cure["what"][1:] + ".", "", "What the profile of %s on %s found: %s" % (self.doc["slug"], self.doc["engine"], cure["says"])]
        if part:
            floor = part.get("floor_ms")
            lines.append("The part `%s` takes %g ms of a %s%s." % (part["part"], part["ms"], of,
                                                                 "" if floor is None else "; what it must do or read takes at least %g ms at the rate that was measured on this machine, so %g ms "
                                                                 "are what there is to gain" % (floor, part["room_ms"])))
        if cure.get("like"):
            lines.append("firemine has a patch that does this for another engine, %s: read it as a model of the idea, its code is for other kernels and does not apply." % ", ".join(cure["like"]))
        lines += ["", "The results of the engine stay the same (bit for bit where the sum is in the same order): add a test of the new code against the old one to the engine's unit tests, which prints its name, %s: a check "
                  "of the job looks for it." % test_name(cure["finding"])]
        if self._has_bench():
            lines += ["", "A kernel can be timed alone, before an engine runs with it: if your change is a kernel, write its bench as the section The kernel bench of the task says, the old kernel against the new one "
                      "at the shapes of this part (the tokens that a %s holds, and the model's own matrix sizes, which the launch of the kernel shows), compared with a reference in double precision. " % of,
                      "overgear builds it and runs it on the card after your build and keeps its table; the table says what a kernel alone takes, which is no speed of the engine."]
            if cure.get("faster"):
                lines[-1] += " This job asks for a faster kernel: the check fails when no shape takes %d %% less time." % kernel.MIN_GAIN_PERCENT
        return "\n".join(lines)

    def _has_bench(self) -> bool:
        """Whether the code jobs of the loop's engine have a kernel bench (`overgear.kernel.ENGINE_BENCH`)."""
        try:
            return kernel.has_bench(scout.engine_family(self.doc["engine"]))
        except scout.ScoutError:
            return False


def test_name(finding: str) -> str:
    """The name that the unit test of a code job's change must have: the check of the job looks for it, so that a change without a test of it does not pass."""
    return "improve_" + finding.replace("-", "_")


# ------------------------------------------------------------------ the hands

# The environment of a check that runs on the card: the card alone. With the built-in Radeon graphics visible as a second device, nc_unit_test crashed after its peer test (2026-12-21: exit 139
# with both devices, every test passed with HIP_VISIBLE_DEVICES=0), and the launcher starts every engine on device 0.
CARD_ENV = {"HIP_VISIBLE_DEVICES": "0"}
BASE_ARM = "base"


def _has_word(flag: str, text: str) -> bool:
    """Whether the text has the flag as a word of its own (`--draft` is not in `--draft-vocab`)."""
    return re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(flag), text) is not None


class Hands:
    """What the loop does on the machine, one method for each thing it can decide. A method that runs an arm holds the GPU for itself, and one whose work is found done (a series with its result,
    an exploration with its record, a variant, a list, a code job of the same label) gives it back: a step that is asked for twice is done once."""

    def __init__(self, campaign: Campaign, config: dict, workloads: list, root: str = "/", note: Callable[[str], None] = print, rules: dict | None = None, repo: str = trees.REPO_ROOT):
        self.campaign, self.config, self.workloads, self.root, self.note, self.rules, self.repo = campaign, config, workloads, root, note, dict(rules or {}), repo
        self.directory = os.path.join(campaign.dir, IMPROVE_DIR)
        self._help: dict = {}  # {(the program, the identity of its build): what its --help prints}

    # -------------------------------------------------------------- the engine

    def _configured(self, spec: arms.ArmSpec) -> dict:
        """The launcher's configuration as the arm has it: its variant's engine and its `config_patch` laid over it."""
        config = arms._apply_variant(self.config, spec) if spec.variant else self.config
        return arms.patch_config(config, spec.config_patch) if spec.config_patch else config

    def _section(self, spec: arms.ArmSpec) -> dict:
        """The engine's section of that configuration: its `extra_args` are the words that the engine really gets, the launcher's own and then the arm's."""
        section = self._configured(spec)
        for key in arms.config_path(spec.engine):
            section = section[key]
        return section

    def settings(self, spec: arms.ArmSpec) -> dict:
        """`{name: value}` (`changes.choices`) of what the configuration and the arm set for the engine: words of the arm that the configuration took in since, and that it is without now (`_plain`), are there as before."""
        section = self._section(dataclasses.replace(spec, variant=None))  # a variant is another binary under the same words
        return changes.choices({**changes.of_arm(spec), "extra_args": section.get("extra_args") or [], "env": section.get("env") or {}})

    def _adapter(self, spec: arms.ArmSpec):
        return firemine_engines.from_config(self._configured(spec))[spec.engine]

    def _binary(self, spec: arms.ArmSpec) -> str:
        return flags.binary_of(self._adapter(spec))

    def rounds_taken(self) -> int:
        """The highest number of a round whose files the campaign holds (`improve-r<n>-` in the names of its series, explorations, profiles and engine checks), 0 for none."""
        found = 0
        for sub in ("series", explore.EXPLORE_DIR, "profile", same.SAME_DIR):
            directory = os.path.join(self.campaign.dir, sub)
            for name in os.listdir(directory) if os.path.isdir(directory) else []:
                match = re.match(r"improve-r(\d+)-", name)
                if match:
                    found = max(found, int(match.group(1)))
        return found

    def identity(self, spec: arms.ArmSpec) -> dict:
        """`{"binary", "launch"}`: the engine that the arm runs (its binary and its server's files) and what the configuration and the arm give it, with the larger steps for a prompt that the launcher gives it (`_given_steps`).
        The other options that the launcher's matrix chooses are in neither: they follow from the two and from the memory that is free when an arm starts."""
        adapter = self._adapter(spec)
        binary, server = arms._binary_sha256(adapter), arms.server_sha256(adapter)
        if binary is None:
            raise ImproveError("the binary of %s is not there: nothing says which engine the figures of an arm are of" % spec.engine)
        launch = json.dumps([self._section(spec), spec.options, spec.extra_argv, spec.env, spec.sampled, spec.draft_route, *self._given_steps(spec)], sort_keys=True)
        return {"binary": binary if server is None else hashlib.sha256((binary + server).encode()).hexdigest(), "launch": hashlib.sha256(launch.encode()).hexdigest()}

    def _given_steps(self, spec: arms.ArmSpec) -> list:
        """The larger steps for a prompt that the launcher gives the start of the arm if it keeps experts in the RAM: they are measured once and kept in the registry, so what was measured of the start before that is of another
        one. Nothing when nobody measured them, when none fits, and for an arm that says itself what they are."""
        registry = Registry(self.config["data_dir"])
        measured = [] if "short_ubatch" in spec.options else registry.steps(spec.model_id).get(spec.engine)
        if not measured:
            return []
        adapter, descriptor = self._adapter(spec), registry.get(spec.model_id)["descriptor"]
        given = matrix.llama_steps(measured, adapter.kv_bytes_for(descriptor), {**spec.options, "cpu_moe_layers": True, "drafter": adapter.drafter_of(descriptor, spec.options)})
        return [given] if given else []

    def runnable(self, spec: arms.ArmSpec) -> arms.ArmSpec:
        """The arm as overgear can measure it. An arm of the launcher's own build is refused when the build is not provably the pin and the patches that the repository has now (`arms._check_pinned_build`), and a build
        that is behind the repository's patches is exactly what a `port` is for: the arm then runs the variant of the pin and the patches that the build's stamp names. ImproveError for a build that says nothing. An arm of a
        round before is without what the configuration took in since (`_plain`), as the base is (`run`)."""
        spec = _plain(spec, self.config)
        if spec.variant or not arms.REQUIRE_BUILD_STAMP:
            return spec
        try:
            variants.pinned_stamp(spec.engine, self._binary(spec))
            return spec
        except variants.VariantError as error:
            self.note("%s: the base runs as a variant with the patches of that build" % error)
        try:
            return dataclasses.replace(spec, variant=self.build(spec, []))
        except Refused as error:
            raise ImproveError("no arm of it can be measured: %s" % error) from None

    def check(self, spec: arms.ArmSpec) -> None:
        """`Refused` for an arm that cannot start, before the GPU is asked for: an option that the engine's `--help` does not have, and what the matrix and the campaign's invariants refuse. An engine that an update
        of the system broke is no fault of the arm: `arms.EngineBroken` goes on to the loop, which ends there. A card that is not free makes of what the memory says a warning: it is asked again for `CARD_BACK_S`, and an arm
        that still has one goes on, to be judged when it starts."""
        self._check_options(spec)
        deadline = time.monotonic() + CARD_BACK_S
        try:
            while spec.name in phases.check_arms(self.config, [spec], self.root, self.campaign) and time.monotonic() < deadline:
                _sleep(CARD_BACK_POLL_S)
        except phases.PhaseError as error:
            raise Refused(str(error)) from None

    def _check_options(self, spec: arms.ArmSpec) -> None:
        text = self._help_text(spec)
        for flag, _ in flag_pairs(engine_args(spec)):
            if text is not None and not _has_word(flag, text):
                adds = self._patch_with(flag, spec.engine)
                raise Refused("the engine's help has no %s%s" % (flag, ": %s of this repository adds it, so build the engine with it first" % adds if adds else ""))

    @staticmethod
    def _patch_with(flag: str, engine: str) -> str | None:
        """The first patch of this repository for the engine whose added lines have the flag: the option is there for whoever builds the engine with it."""
        directory = trees.FAMILIES[scout.engine_family(engine)].patch_dir
        for name in sorted(name for name in os.listdir(directory) if name.endswith(".patch")) if os.path.isdir(directory) else []:
            with open(os.path.join(directory, name), encoding="utf-8", errors="replace") as stream:
                if any(line.startswith("+") and _has_word(flag, line) for line in stream):
                    return name
        return None

    def _help_text(self, spec: arms.ArmSpec) -> str | None:
        """What the `--help` of the arm's engine prints, None when it cannot be read. It is read once for each build and not for each path: an engine that is built again while the loop runs may have the option that the
        one before lacked."""
        binary = self._binary(spec)
        build = (binary, arms._binary_sha256(self._adapter(spec)))
        if build not in self._help:
            try:
                self._help[build] = flags.help_text(binary)
            except flags.FlagsError as error:
                self.note("the options of %s are not known (%s): an arm finds out by starting" % (binary, error))
                self._help[build] = None
        return self._help[build]

    # -------------------------------------------------------------- the profile and the findings

    def profile(self, spec: arms.ArmSpec, sid: str) -> dict:
        """`{"sid", "file"}` of the profile of the arm, a series of its own (`profile.companions`) on the loop's workloads without the long prompt. An engine whose table is the plain one has no logger, and nothing is
        started for its profile alone: the start is that of the two arms of the base that the explorations of the round are read beside, a series that ran it twice (`against`) or the pair that they need anyway (`pair`)."""
        if findings.load_table(spec.engine)["reader"] == findings.PLAIN:
            workloads = explored_workloads(self.workloads)
            source = self.against(spec, workloads) or self.pair(spec, "%s-pair" % sid.removesuffix("-profile"), workloads)
            profile.plain(self.campaign, sid, source, spec)
            return {"sid": sid, "file": profile.report_files(self.campaign, sid)[0]}
        specs = profile.companions(self.campaign, self.config, dataclasses.replace(spec, name=BASE_ARM), profiled_workloads(self.workloads), sid)
        try:
            for companion in specs:
                self._check_options(companion)
        except Refused as error:
            raise ImproveError("the engine cannot be profiled: %s" % error) from None
        result = self._series(sid, "sweep", specs, [], {**profile.RULES, **self.rules})
        if all(found["failed"] for found in result["arms"].values()):
            what = "the base repeats itself without end, so there is nothing to profile" if _repeats_itself(result) else "the profile did not run"
            raise ImproveError("%s (%s)" % (what, self._aside(sid, result)))
        profile.report(self.campaign, sid)
        return {"sid": sid, "file": profile.report_files(self.campaign, sid)[0]}

    def findings(self, made: dict, spec: arms.ArmSpec) -> dict:
        """`{"start", "parts", "findings", "notes"}` of a profile (`overgear.findings`), with this machine's figures (measured now when no file of this boot configuration has them), the bytes of the model's
        header, the switches of the engine that nothing uses, what a draft costs on the arms that the campaign ran, the larger steps for a prompt that fit in the buffers of the start (`_larger_steps`) and the expert cache that fits in the place of its layers on the card. `start` is what the engine that was profiled ran with, the launcher's own choices among them
        (`findings.Reader`)."""
        with open(made["file"], encoding="utf-8") as stream:
            doc = json.load(stream)
        doc = self._read_again(made, doc)
        intake = self._intake()
        table = findings.load_table(doc["engine"])
        facts = {} if table["reader"] == findings.PLAIN else machine.facts(self.root, config=self.config, note=self.note)  # no floor is made of them there
        groups = findings.tensor_groups(intake["model"]["path"], table)
        if table["reader"] == "llama":
            facts = {**facts, "cpu_kernels": cpukernels.of_profile(doc, table, intake["model"]["path"], self.root, measure=True, config=self.config, note=self.note)}
        notes: list = []
        try:
            unused = flags.unused(spec.engine, self._configured(spec))
        except flags.FlagsError as error:
            unused = None
            notes.append("the engine's switches that nothing uses were not judged: %s" % error)
        found = findings.ask(doc, facts, intake, groups, unused, table=table, notes=notes, drafting=findings.drafting_of(self.campaign, doc, table), steps=self._larger_steps(spec, notes),
                             cache_room=screen.base_row(self.config, spec, self.root)["cache_room_mib"] if table["reader"] == "llama" else None)
        return {"start": findings.reader(doc, facts, intake, groups, table).start, "parts": findings.parts(doc, facts, intake, groups, table), "findings": found,
                "notes": notes + ["the profile: " + warning for warning in doc[table["section"]]["warnings"]]}

    def lacks_steps(self, spec: arms.ArmSpec) -> bool:
        """Whether the launcher would give the start `spec` larger steps for a prompt (`overgear.steps`) if this build had said them: it keeps experts in the RAM, and does not say itself in how large steps it reads."""
        from overgear import steps  # here: it imports memfit, which imports clues, which imports this module
        return "short_ubatch" not in spec.options and steps.needed(arms.arm_app(self.config, spec), spec) and bool(screen.base_row(self.config, spec, self.root).get("cpu_moe_layers"))

    def measure_steps(self, spec: arms.ArmSpec, notes: list) -> None:
        """Measure the larger steps for a prompt that fit in the buffers of the start `spec`, in a hold of the card that `steps.measure` takes: the launcher's registry has them then. A note when the engine does not say them."""
        from overgear import steps  # here, as above
        with self._or_a_note(notes):
            steps.measure(spec.model_id, spec.engine, spec.options["max_context"], self.config, self.root, self.note, drafter=steps.drafter_asked(spec.options))

    @staticmethod
    @contextlib.contextmanager
    def _or_a_note(notes: list):
        """An engine that does not say its larger steps leaves a note in place of what the body does. A fault of the machine goes to the loop, which waits and makes the step again."""
        from overgear import steps  # here, as above
        try:
            yield
        except (*MACHINE_FAULTS, arms.InvariantError, handoff.HandoffError):
            raise
        except steps.ERRORS as error:
            notes.append("the larger steps for a prompt are not known: %s" % error)

    def _larger_steps(self, spec: arms.ArmSpec, notes: list) -> str | None:
        """The larger steps for a prompt that an arm over the start `spec` can try, measured now when nobody measured them on this build: some 15 seconds. "" when none fits and None when they are not known, both with a note.
        None too for what has nothing to try: a build without firemine's patches, a start that has such steps, and one with experts in the RAM. The launcher gives them to that one by itself, so they are measured before
        its round begins (`lacks_steps`) and never here, between the profile of the base and its arms."""
        from overgear import steps  # here, as above
        if not getattr(self._adapter(spec), "patched", False):
            return None
        with self._or_a_note(notes):
            row = screen.base_row(self.config, spec, self.root)
            if row.get("short_ubatch") or row.get("cpu_moe_layers"):
                return None
            if steps.needed(arms.arm_app(self.config, spec), spec):
                steps.measure(spec.model_id, spec.engine, spec.options["max_context"], self.config, self.root, self.note, drafter=steps.drafter_asked(spec.options))
                row = screen.base_row(self.config, spec, self.root)
            if row["measured_steps"] == "":
                notes.append("no larger step for a prompt than the micro-batch fits in the buffers of this start (`overgear steps`), so there is none to try")
            return row["measured_steps"]
        return None

    def _read_again(self, made: dict, doc: dict) -> dict:
        """The profile `doc` with the reading of a prompt in it as it is now (`profile.read_graph`, None or with its `chunk`): the report of one that was written before is written again from the logs of its series, when they are there."""
        graph = (doc.get("llama") or {"read_graph": None}).get("read_graph", {})
        if graph is None or "chunk" in graph or not os.path.isfile(os.path.join(self.campaign.dir, "series", made["sid"], "arms", "%s-perf" % doc.get("arm"), "engine.log")):
            return doc
        try:
            return profile.report(self.campaign, made["sid"])
        except phases.PhaseError as error:
            self.note("improve: the profile %s stays as it was written: %s" % (made["sid"], error))
            return doc

    def _intake(self) -> dict:
        path = os.path.join(self.campaign.dir, "intake.json")
        try:
            with open(path, encoding="utf-8") as stream:
                return json.load(stream)
        except (OSError, ValueError) as error:
            raise ImproveError("cannot read %s: %s" % (path, getattr(error, "strerror", None) or error)) from None

    def _traits(self) -> dict | None:
        """The traits of the campaign's model (`cookbook.traits_of`), None when they are not known: no recipe of another architecture is then of a model like this one."""
        return cookbook.traits_of(self.campaign, self.config["data_dir"])

    def worked(self, engine: str) -> dict:
        """`{key: sentence}` of the cures that a series called faster on this engine and memory placement (`cookbook_advice.cures_that_worked`): they are tried first."""
        return cookbook_advice.cures_that_worked(self._intake(), engine, self.repo, self._traits())

    def seen(self, engine: str) -> dict:
        """`{key: sentence}` of the cures that explorations on this engine and memory placement saw nothing in or found worse (`cookbook_advice.cures_tried`): they are tried after the others."""
        return cookbook_advice.cures_tried(self._intake(), engine, self.repo, self._traits())

    def seeds(self, engine: str) -> list:
        """What won on the models like this one (`cookbook_advice.seeds`) and a loop may try."""
        return [seed for seed in cookbook_advice.seeds(self._intake(), engine, self.repo, self._traits()) if _may_try(engine, seed["change"])]

    def lost(self, engine: str) -> list:
        """What a series called slower on a workload of the loop (`cookbook_advice.lost`), for the launcher's own build of the engine: it is left out, or tried last."""
        intake = self._intake()
        return cookbook_advice.lost(intake, engine, self.repo, self._traits(), cookbook.build_of(engine), self.workloads, conditions.now(self.config, intake, engine))

    def reopened(self, engine: str) -> list:
        """What the campaign closed under other conditions than those of now (`cookbook_advice.reopened`) and a loop may try."""
        return _closed_elsewhere(self._intake(), engine, self.config, self.repo)

    def elsewhere(self, round_: dict) -> dict:
        """What is another now than when the arms of a round of the loop ran (`conditions.changed`), {} for nothing and for a round that ran none. The build is not among it: the words of a round are of its binary (`Loop._counts`)."""
        intake, engine = self._intake(), round_["base"]["arm"]["engine"]
        changes = conditions.changed(conditions.of_round(intake, engine, round_["n"]), conditions.now(self.config, intake, engine))
        return {name: each for name, each in changes.items() if name != conditions.BUILD}

    # -------------------------------------------------------------- the arms

    def begun(self, sid: str) -> bool:
        """Whether the series `sid` is there: a kill left it, and `judge` goes on with it."""
        return os.path.exists(series.series_file(self.campaign, sid))

    def _series(self, sid: str, kind: str, specs: list, compare: list, rules: dict) -> dict:
        """The result of the series `sid`, made if it is not there and run, or taken up where a kill left it."""
        directory = os.path.join(self.campaign.dir, "series", sid)
        if not self.begun(sid):
            with contextlib.suppress(OSError):
                os.rmdir(directory)  # a kill between the directory and its file
            series.create(self.campaign, sid, kind, specs, compare, rules)
        go = series.resume if os.path.exists(os.path.join(directory, "progress.json")) else series.run
        return go(self.campaign, sid, self.config, root=self.root, note=self.note)

    def _aside(self, sid: str, result: dict, what: str = "failed", why: list | None = None) -> str:
        """Put a series whose arms failed, were `disturbed`, were `off-card` or had the machine `moved` between them (`what`) aside (`series/<sid>-<what>-<n>`), so that the loop makes it anew when it asks for it again, and
        say where it is and why: arm by arm, or in the sentences `why`."""
        directory, number = os.path.join(self.campaign.dir, "series", sid), 1
        while os.path.exists("%s-%s-%d" % (directory, what, number)):
            number += 1
        os.rename(directory, "%s-%s-%d" % (directory, what, number))
        return "series %s-%s-%d: %s" % (sid, what, number, "; ".join(why or ["%s: %s" % (name, found["failed"] or ", ".join(found["why_disturbed"])) for name, found in result["arms"].items() if found[what]]))

    def against(self, spec: arms.ArmSpec, workloads: list) -> str | None:
        """`<sid>/<arm>` of the newest series of the campaign in which this start ran twice on this binary, with a figure of each of the workloads: the launch of both arms is the one that the launcher would
        build now (`adopt._launch_problems`), the requests were sampled alike, neither was disturbed or off a card with room for it, and an exploration beside them can have a word: the machine is the one that they ran on, and the
        model would be asked for the same effort (`explore.why_no_base`; a series that is passed over for that is said, with what changed). None when there is none. The card is read and the launch planned with the GPU held: no engine of the
        launcher is on the card then, and the matrix reads the memory that is free."""
        root = os.path.join(self.campaign.dir, "series")
        finished = [(os.stat(path).st_mtime_ns, sid) for sid in self.campaign._series_ids() if os.path.isfile(path := os.path.join(root, sid, "RESULT.json"))]
        if not finished:
            return None
        with series.gpu_hold(self.campaign, self.config, "overgear improve of %s: which series ran this start" % self.campaign.state["slug"], self.note):
            vram_used = explore.vram_of_others(self.campaign, self.root, self.note)
            start = adopt._plan_start(spec, self.config, self.root, self.campaign.state["invariants"])
        for _, sid in sorted(finished, reverse=True):
            directory = os.path.join(root, sid)
            with open(os.path.join(directory, "RESULT.json"), encoding="utf-8") as stream:
                result = json.load(stream)
            for planned in series.load(self.campaign, sid)["arms"]:
                names = [planned["name"], *explore._twin_names(directory, planned["name"])]
                if len(names) < 2 or planned["engine"] != spec.engine or (planned.get("sampled", False), planned.get("draft_route")) != (spec.sampled, spec.draft_route):
                    continue
                ran = [result["arms"].get(name) for name in names]
                if any(found is None or found["failed"] or found["disturbed"] or found.get("off_card") or set(workloads) - set(found["summary"]) for found in ran):
                    continue
                if adopt._launch_problems(directory, names, start)[0]:
                    continue
                against = "%s/%s" % (sid, planned["name"])
                why = explore.why_no_base(self.campaign, against, workloads, self.root, vram_used)
                if not why:
                    return against
                self.note("improve: %s ran this start, but it is no base now: %s" % (against, "; ".join(why)))
                break  # the other arms of that launch are its twins
        return None

    def pair(self, spec: arms.ArmSpec, sid: str, workloads: list) -> str:
        """Two arms of the start, as a series that judges nothing: how far apart they are is what an exploration must beat. It is asked for when `against` found none, so a finished series of the name is no
        base now, and one that was given up (`drop-series`: a phase is closed so over a pair that a kill cut in two) never goes on. Both keep the name, which the explorations beside a finished one have in
        their records, and the pair is `<sid>-2`, or the next one that is free. ImproveError when the base does not run, repeats itself without end or was off a card with room for it (`seriesresult.off_card_arms`: the same start does the same until a person corrects the engine): nothing can be compared with it. A pair of which an arm
        was disturbed is no base either, because every cure of the round would be read beside figures that something else slowed, and neither is one whose arms ran on two machines (`seriesresult._regime`, the rule
        that withholds a word), because they do not say how far apart two runs of one start are: it is put aside. A pair that the machine moved under is made again once. One with a disturbed arm
        is not, because the series has run such an arm again itself (`series.run_again`). A pair that is no base then is the machine's fault and no cure's: `_Ended`, not finished, which leaves the round open with
        its cures waiting, and the next `improve` makes the pair anew."""
        specs = [dataclasses.replace(copy.deepcopy(spec), name=BASE_ARM + number, workloads=list(workloads)) for number in ("1", "2")]
        name, number = sid, 1
        while any(os.path.isfile(os.path.join(self.campaign.dir, "series", name, file)) for file in ("RESULT.json", DROPPED)):
            number += 1
            name = "%s-%d" % (sid, number)
        waiting = "no cure can be read beside them, and `improve` goes on with them when it is called again"
        for again in (True, False):
            result = self._series(name, "sweep", specs, [], self.rules)
            if any(found["failed"] for found in result["arms"].values()):
                what = "repeats itself without end" if _repeats_itself(result) else "itself did not run"
                raise ImproveError("the base %s, so no cure can be compared with it (%s)" % (what, self._aside(name, result)))
            away = ["%s: %s" % (arm, found["off_card"]) for arm, found in result["arms"].items() if found["off_card"] and not found["disturbed"]]
            if away:
                raise ImproveError("the base was not all on the card, so no cure can be compared with it (%s)" % self._aside(name, result, "off-card", away))
            base = explore.load_base(self.campaign, "%s/%s1" % (name, BASE_ARM), workloads)
            moved = seriesresult._regime({"old": [base.name], "new": [twin for twin, _ in base.twins]}, {base.name: base.arm, **dict(base.twins)}, base.rules)
            if any(found["disturbed"] for found in result["arms"].values()):
                twice = " and ".join(arm for arm, found in result["arms"].items() if found["disturbed"] and found["repeated"])
                raise _Ended("the two arms of the base did not have the machine to themselves (%s)%s: %s" % (self._aside(name, result, "disturbed"), ", %s twice" % twice if twice else "", waiting), finished=False)
            if not moved:
                return base.against
            why = "the machine moved between the two arms of the base (%s)" % self._aside(name, result, "moved", moved)
            if not again:
                raise _Ended("%s, the second time in a row: %s" % (why, waiting), finished=False)
            self.note("improve: %s: they are run again" % why)

    def explore(self, spec: arms.ArmSpec, against: str, workloads: list, name: str, whole: bool = False) -> dict:
        try:
            return explore.run(self.campaign, self.config, dataclasses.asdict(spec), against, list(workloads), name, root=self.root, note=self.note, whole=whole)
        except arms.InvariantError:
            raise  # the model's file, its quantization or its context: no cure's fault, and the loop stops
        except arms.ArmError as error:  # what `check` did not refuse: the memory that is left now
            raise Refused(str(error), again=True) from None
        except explore.OtherEffort as error:  # the base's fault and not the cure's
            raise Refused(str(error), again=True, base=True) from None
        except explore.ExploreError as error:
            raise Refused(str(error)) from None

    def judge(self, base: arms.ArmSpec, new: arms.ArmSpec, sid: str, workloads: list) -> dict:
        """`{"verdicts", "change_pct"}` of the A-B-B-A of the base against the new arm, by the cells of the series (a workload, and its prompt reading): the words, and the change of the mean of the two
        arms' medians in percent."""
        pair = [dataclasses.replace(copy.deepcopy(spec), name=name, workloads=list(workloads)) for spec, name in ((base, BASE_ARM), (new, sid))]
        try:
            cells = self._series(sid, "abba", pair, [{"old": [BASE_ARM], "new": [sid], "workloads": list(workloads)}], self.rules)["compare"][0]
        except series.DroppedError as error:  # a person gave it up: it has no verdict, and the cures stay to be tried
            return {"verdicts": {workload: "not evaluated (%s)" % error for workload in workloads}, "change_pct": {}}
        changes = {}
        for workload, cell in cells.items():
            sides = [[found["median"] for found in cell[side].values() if found] for side in ("old", "new")]
            changes[workload] = round((sum(sides[1]) / len(sides[1]) / (sum(sides[0]) / len(sides[0])) - 1) * 100, 2) if all(sides) else None
        return {"verdicts": {workload: cell["word"] for workload, cell in cells.items()}, "change_pct": changes}

    def prove(self, spec: arms.ArmSpec, sid: str, base: arms.ArmSpec | None = None, bitwise: arms.ArmSpec | None = None, classes: list | None = None) -> dict:
        """The proof of the arm that the series `sid` called faster. For a llama.cpp arm: `_prove_llama`, against `base` and `bitwise`. For strata-nemochonk its numerics, as a trial of the campaign named `sid` (`ncnumerics.prove`: planned here and run here, the reference's files of an earlier check
        taken, a record that is there for this arm and this engine not made again, a half-made one gone on with). `{"says": passed | not passed | not made, "name", "directory", "file" (the record, None
        without one), "sentence"}`: `not passed` for a record that did not pass and for an engine that failed, `not made` for a check that cannot be made (no `--dump-list`, a tokenizer that does not
        run, no reference, the memory now). The machine's faults (`MACHINE_FAULTS`), the model's invariants and the model that drives the loop go on to the loop, which waits for the first and stops at
        the others."""
        if spec.engine in trees.LLAMA_ENGINES:
            return self._prove_llama(spec, sid, base, bitwise, classes or [])
        os.makedirs(self.directory, exist_ok=True)
        arm_file = os.path.join(self.directory, "%s.arm.json" % sid)
        fsio.write_json(arm_file, dataclasses.asdict(dataclasses.replace(spec, name=sid, workloads=list(self.workloads))))
        directory = ncnumerics.directory_of(self.campaign.dir, sid)
        found = {"name": sid, "directory": directory, "file": None}
        try:
            record = ncnumerics.prove(self.campaign, self.config, arm_file, sid, root=self.root, note=self.note)
        except (*MACHINE_FAULTS, arms.InvariantError, handoff.HandoffError):
            raise
        except ncnumerics.EngineFailed as error:
            return {"says": NOT_PASSED, **found, "sentence": "the engine failed: %s" % error}
        except ncnumerics.ERRORS as error:
            return {"says": NOT_MADE, **found, "sentence": str(error)}
        return {"says": PASSED if record["passed"] else NOT_PASSED, **found, "file": ncnumerics.record_path(self.campaign.dir, sid), "sentence": ncnumerics.figures_sentence(record)}

    def _prove_llama(self, spec: arms.ArmSpec, sid: str, base: arms.ArmSpec, bitwise: arms.ArmSpec, classes: list) -> dict:
        """The proof of a llama.cpp arm against `base`, from which it differs in cures of the `classes` (`Loop._compared`), in the form of `prove`. With none nothing is measured: only drafts differ. Where some promise
        the same bits (`bitwise`: the base with those), the answers of the exactness probe must be the base's, token for token and logprob for logprob (`_same_answers`): the whole proof when no other cure is left, and
        the first half of it else. The second is the numerics of the arm against `bitwise` (`numerics.prove`, the plan `numerics-<sid>`: the CPU reference of the model, taken from an earlier plan when it is the same, the
        floor, then the two arms on the card): `not made` for a reference tool that is not built, an arm that it cannot express, the memory now."""
        if not classes:
            return {"says": PASSED, "name": None, "directory": None, "file": None, "sentence": "its cures only choose which tokens are drafted, and the target verifies every draft: nothing of the model's arithmetic differs"}
        os.makedirs(self.directory, exist_ok=True)
        base, bitwise, spec = (dataclasses.replace(each, name=name, workloads=list(self.workloads)) for each, name in ((base, BASE_ARM), (bitwise, BASE_ARM), (spec, sid)))
        for each, name in ((bitwise if ROUNDING in classes else base, sid + ".base"), (spec, sid)):
            fsio.write_json(os.path.join(self.directory, "%s.arm.json" % name), dataclasses.asdict(each))
        said = ""
        if BITWISE in classes:
            same = self._same_answers(base, dataclasses.replace(bitwise, name=sid), sid)
            if same["says"] != PASSED or classes == [BITWISE]:
                return same
            said = same["sentence"] + "; "
        name = "%s-%s" % (numerics.NUMERICS_DIR, sid)
        found = {"name": name, "directory": numerics.numerics_dir(self.campaign, name), "file": None}
        try:
            record = numerics.prove(self.campaign, self.config, bitwise, spec, name, root=self.root, note=self.note)
        except (*MACHINE_FAULTS, arms.InvariantError, handoff.HandoffError):
            raise
        except (*numerics.ERRORS, OSError) as error:
            return {"says": NOT_MADE, **found, "sentence": str(error)}
        passed = record["arms"][sid]["pass"]
        return {"says": PASSED if passed else NOT_PASSED, **found, "file": numerics.report_files(self.campaign, name)[0], "sentence": (said if passed else "") + numerics.figures_sentence(record, sid)}

    def _same_answers(self, base: arms.ArmSpec, spec: arms.ArmSpec, sid: str) -> dict:
        """Whether the arm answers the exactness probe as the base does: one fresh engine each with the same six requests (a sweep `<sid>-exact` that judges no speed), compared by `overgear.exact`. Answers that
        differ do not pass: the cures promised the same bits, and the catalog's word for one of them is then wrong."""
        probe = sid + "-exact"
        result = self._series(probe, "sweep", [dataclasses.replace(each, workloads=[PROBE]) for each in (base, spec)], [], self.rules)
        directory = os.path.join(self.campaign.dir, "series", probe)
        found = {"name": probe, "directory": directory, "file": None}
        for name, says in ((base.name, NOT_MADE), (spec.name, NOT_PASSED)):
            if result["arms"][name]["failed"]:
                return {"says": says, **found, "sentence": "%s failed in the exactness probe: %s" % ("the base" if name == base.name else "the engine", result["arms"][name]["failed"])}
        try:
            compared = exact.compare(*(exact.load(os.path.join(directory, "arms", name)) for name in (base.name, spec.name)))
        except exact.ExactError as error:
            return {"says": NOT_MADE, **found, "sentence": str(error)}
        if compared["verdict"] == "not comparable":
            return {"says": NOT_MADE, **found, "sentence": "the answers of the exactness probe cannot be compared: %s" % compared["why"]}
        prompts = compared["prompts"]
        same = sum(cell["identical"] for cell in prompts)
        if same == len(prompts):
            return {"says": PASSED, **found, "sentence": "the answers of the exactness probe are the base's, token for token and logprob for logprob (%d of %d prompts)" % (same, len(prompts))}
        return {"says": NOT_PASSED, **found, "sentence": "%d of %d answers of the exactness probe are not the base's (%s), and its cures are said to be bitwise the same: the class of one of them is wrong in the catalog" % (
            len(prompts) - same, len(prompts), ", ".join(cell["label"] for cell in prompts if not cell["identical"]))}

    # -------------------------------------------------------------- what a cure needs before its arm

    def make(self, cure: dict, spec: arms.ArmSpec) -> dict:
        """`{name: path}` of the file that the cure makes, for the arm's words that name it. The draft vocabulary is the one that overgear knows how to make (`drafters.make_list`). What the launcher or the card
        does not let it make now is `Refused` for this round, but for a card that does not answer: that ends the loop (`Loop._do`)."""
        name = cure["file"].strip("{}")
        if name != "draft_vocab":
            raise Refused("overgear does not know how to make %s (%s)" % (cure["file"], cure["what"]))
        section = self._section(spec)
        tools = os.path.join(section["root"], "terminal", "tools") if section.get("root") else None
        try:
            return {name: drafters.make_list(self.campaign, self.config, os.path.join(self.directory, "make"), self.note, python=section.get("python"), engine_tools=tools if tools and os.path.isdir(tools) else None)}
        except (launcher.LauncherError, drafters.GpuReservedError) as error:
            if getattr(error, "code", None) == "card_stuck":
                raise
            raise Refused(str(error), again=True) from None
        except drafters.DraftersError as error:
            raise Refused(str(error)) from None

    def simulate(self, cure: dict, spec: arms.ArmSpec, name: str) -> dict:
        """The change that the search favours, `{"extra_args", "ladder", "says"}`: a trace of the experts that the base asks for, the simulator's table on it, and the two cheapest rules that an option of the
        engine runs and that cost less than the rule the base has, whether its arm says that rule or the launcher's configuration does (`_section`). `Refused` when there is none, and when a rule that knew the next uses
        (the ceiling of `experts.split_ceiling`) would cost under `CEILING_ROOM` percent less than the rule the base has: there is no better rule to find."""
        if spec.engine != experts.ENGINE:
            raise Refused("%s has no trace of experts to search on (only %s has)" % (spec.engine, experts.ENGINE))
        text = self._help_text(spec)
        if text is not None and experts.TRACE_FLAG not in text:
            raise Refused("the engine's help has no %s: it writes no trace to search on" % experts.TRACE_FLAG)
        os.makedirs(self.directory, exist_ok=True)
        arm_file = os.path.join(self.directory, name + ".arm.json")
        fsio.write_json(arm_file, dataclasses.asdict(spec))
        try:
            trace = experts.load(experts.run_trace(self.campaign, self.config, arm_file, name, profiled_workloads(self.workloads), spec.variant, root=self.root, note=self.note))
            with series.gpu_lock(self.note, "overgear improve simulate %s of %s" % (name, self.campaign.state["slug"]), self.campaign.state["slug"]):  # no CPU work while a measurement runs; a step of its own for the load log
                rows, ceiling = experts.split_ceiling(experts.simulate(trace, experts.default_rules(experts.ENGINE_HEAT_CHUNK_MOVES) + experts.ceiling_rules(experts.ENGINE_HEAT_CHUNK_MOVES)))
        except experts.ExpertsError as error:
            raise Refused(str(error)) from None
        options = [(experts.engine_option(row.rule), row) for row in rows if experts.engine_option(row.rule)]
        held = dict(flag_pairs(self._section(spec).get("extra_args") or []))  # of a flag that is there twice the engine reads the last, and so does a dictionary
        own = next((row for words, row in options if held.get(words[0]) == tuple(words[1:])), None) or next((row for row in rows if row.rule.name == experts.ENGINE_RULE_STAMPED), None)
        room = experts.room_percent(ceiling, own)
        if room is not None and room < CEILING_ROOM:
            raise Refused("a rule that knows the next uses would cost %.1f %% less: no better rule is worth an arm" % max(room, 0.0))
        cheaper = [(words, row) for words, row in options if own is None or row.cost < own.cost][:2]
        if not cheaper:
            raise Refused("no rule that the engine has an option for costs less than the one it runs (%s)" % own.rule.name)
        (words, best) = cheaper[0]
        return {"extra_args": list(words), "ladder": {"flag": words[0], "values": [each[1] for each, _ in cheaper]},
                "says": "the simulator ranks %s first: %.0f cold experts' worth of memory traffic a step%s" % (" ".join(words), best.cost, "" if own is None else " against %.0f of the rule that the engine runs" % own.cost)}

    def _stamp(self, spec: arms.ArmSpec) -> dict | None:
        found = cookbook._stamp_of(spec.engine)
        return found[0] if found else None

    def _patches(self, spec: arms.ArmSpec, family: str) -> tuple:
        """(the pin, the names of the repository's patches that the engine of the arm was built with): its variant's tree says so, and for the pinned build its stamp, whose digest is looked for among the
        patches of the family's directory taken in order. `Refused` for a build that is neither."""
        fam = trees.FAMILIES[family]
        if spec.variant:
            tree = variants.load(spec.variant)["tree"]
            return tree.get("pin", trees.pin(family)), [patch["name"] for patch in tree["patches"]]
        script = "scripts/%s" % os.path.basename(fam.build_script)
        stamp = self._stamp(spec)
        if stamp is None:
            raise Refused("the engine has no build stamp that is true, so the patches it was built with are not known: run %s" % script)
        if stamp["pin"] != trees.pin(family):
            raise Refused("the engine was built at another pin (%s) than %s has now: run it first, a variant would change more than the patch" % (stamp["pin"][:12], script))
        names, digest = sorted(name for name in os.listdir(fam.patch_dir) if name.endswith(".patch")), hashlib.sha256()
        for number in range(len(names) + 1):
            if digest.hexdigest() == stamp["patches"]:
                return stamp["pin"], names[:number]
            if number < len(names):
                with open(os.path.join(fam.patch_dir, names[number]), "rb") as stream:
                    digest.update(names[number].encode("utf-8") + b"\0" + stream.read() + b"\0")
        raise Refused("the engine was built with patches that %s does not hold any more: run %s" % (os.path.basename(fam.patch_dir), script))

    def build(self, spec: arms.ArmSpec, patches: list) -> str:
        """The id of the variant that is the arm's engine with `patches` (files of the family's patch directory) too, built by the family's script when it is not there. The GPU lock is held while it compiles: no
        measurement runs beside it, and the launcher's engine goes on. `Refused` for a patch that the engine has or that does not apply, and for a build that fails."""
        family = scout.engine_family(spec.engine)
        try:
            pin, known = self._patches(spec, family)
            wanted = [os.path.basename(patch) for patch in patches]
            has = [name for name in wanted if name in known]
            if has:
                raise Refused("the engine has %s already" % ", ".join(has))
            names = sorted({*known, *wanted})
            files = trees.patch_files(trees.FAMILIES[family].patch_dir, names)
            variant = "improve-%s-%s" % (family, hashlib.sha256(json.dumps([pin, [(each["name"], each["sha256"]) for each in files]]).encode()).hexdigest()[:12])
            with contextlib.suppress(variants.VariantError):
                return variants.load(variant)["id"]
            with series.gpu_lock(self.note, "overgear improve build %s of %s" % (variant, self.campaign.state["slug"]), self.campaign.state["slug"]):  # the lock keeps a measurement away; the load log has the build as a step of its own
                dest = variants.tree_dir(variant)
                if os.path.lexists(dest):
                    trees.remove_tree(dest)  # what a killed build left
                tree = trees.make_tree(family, dest, names)
                flavour = trees.LLAMA_ENGINES[spec.engine][1] if trees.is_llama(family) else None
                return variants.build(family, tree, variant, flavour, False, note=self.note, root=self.root, run=code.bounded_run())["id"]
        except (trees.TreeError, variants.VariantError) as error:
            raise Refused(str(error).split("\n")[0]) from None
        except subprocess.TimeoutExpired as error:
            raise Refused("the build did not end in %g s" % error.timeout) from None

    # -------------------------------------------------------------- what the loop does not do itself

    @staticmethod
    def _job_of(label: str) -> str | None:
        """The code job with this label, None for none: a loop that was killed between the job and its own record makes no second one."""
        root = code.code_root()
        for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            with contextlib.suppress(code.CodeError):
                if code.load(name).get("label") == label:
                    return name
        return None

    def family_job(self, label: str, family: str, made: dict, why: str, recipe: bool = True) -> str:
        """The id of the code job of a family of `overgear.families` for the profile of the round (`made`), with `why`, what the finding said, at the end of its goal: the goal, the files and the checks are the
        family's, with this machine's figures (measured now when no file of this boot configuration and of the programs of now has them: the round may have made its findings before that changed). `Refused` for a family
        that the engine does not have or that the recipe skips (which is not asked without `recipe`), and for a profile that lacks what the goal reads. A machine that cannot be measured now refuses nothing: the error
        goes to the loop, and the cure waits."""
        done = self._job_of(label)
        if done:
            return done
        facts = machine.facts(self.root, config=self.config, note=self.note)
        try:
            with open(made["file"], encoding="utf-8") as stream:
                doc = json.load(stream)
            return families.make_one(families.Reading(self.campaign, doc, facts), family, label, why, recipe)
        except families.ERRORS + code.ERRORS + (OSError, ValueError) as error:
            raise Refused("no code job could be made: %s" % error) from None

    def port_job(self, label: str, engine: str, patch: str, why: str) -> str:
        """The id of a `port` job of the engine's family that carries `patch` (a file of this repository, `scripts/llama-patches/...`: one of another build of the same source) onto the engine's pin and every patch of it,
        with the checks of the family's scout table; `why`, what the finding said, is in its goal. `Refused` for a patch that cannot be read and for a job that cannot be made."""
        done = self._job_of(label)
        if done:
            return done
        try:
            family, flavour = scout.engine_family(engine), scout.flavour_of(engine, "improve")
            with open(os.path.join(self.repo, patch), encoding="utf-8") as stream:
                change = stream.read()
            table = scout.table(family)
            goal = ("Carry firemine's patch `%s` onto the pin of %s, which does not have it: the launcher's own llama.cpp is built with it. Where a hunk does not apply, write the same change for the code of this pin; change "
                    "nothing else.\n\n%s" % (patch, family, why))
            return code.new(kind="port", family=family, flavour=flavour, patches=scout.patches(family), goal=goal, checks=list(table["checks"]), files_hint=list(table["paths"]), change=change, label=label)["id"]
        except code.ERRORS + (scout.ScoutError, OSError) as error:
            raise Refused("no code job could be made: %s" % error) from None

    def code_job(self, label: str, goal: str, engine: str, test: str, faster: bool = False) -> str:
        """The id of a `patch` job of the engine's family on the pin and every patch of firemine, with the checks of the family's scout table and, where the family has a unit test, one that looks for the new
        test's name in what it prints. With `faster` its kernel bench fails when no shape is faster (`kernel.check_of`)."""
        done = self._job_of(label)
        if done:
            return done
        try:
            family, flavour = scout.engine_family(engine), scout.flavour_of(engine, "improve")
            table = scout.table(family)
            checks = list(table["checks"])
            bench = kernel.check_of(family, self.config.get("rocm_path"), faster)
            if bench is not None:
                checks.append(bench)
            unit_test = enginetable.FAMILIES[family].unit_test
            if unit_test:  # the check looks for the new test's name in what the program prints
                checks.append({"name": "new-test", "argv": ["{build}/%s" % unit_test], "gpu": True, "took_effect": True, "base_exit": 0, "timeout_s": 1800, "env": dict(CARD_ENV),
                               "expect": {"exit": 0, "stdout_matches": re.escape(test)}})
            return code.new(kind="patch", family=family, flavour=flavour, patches=scout.patches(family), goal=goal, checks=checks, files_hint=list(table["paths"]), label=label)["id"]
        except code.ERRORS + (scout.ScoutError,) as error:
            raise Refused("no code job could be made: %s" % error) from None

    def upstream_jobs(self, label: str, engine: str, about: str) -> str:
        """The id of the batch of the commits of the engine's own upstream that were merged after its pin and that name one of the operations `about` (joined by commas): a scout (`scout.run`) and its jobs (`scout.make`: the
        first eight, the clean ones first) for the campaign's model at its context. Only what a move of the pin would bring too: never an open pull request or a fork. A scout of this `label` that has a batch is the answer; one
        that a kill left without is not gone on with. `Refused` when no commit is left to measure, and for later (`again`) when the upstream cannot be fetched."""
        root = scout.scouts_root()
        for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            with contextlib.suppress(scout.ScoutError):
                found = scout.read(name)
                if found.get("label") == label and found.get("batch"):
                    return found["batch"]
        try:
            family = scout.engine_family(engine)
            scout.flavour_of(engine, "scouting")
            made = scout.run(family, note=self.note, about=about.split(","), label=label)
            found = scout.read(made)
            if not found["candidates"]:
                done = sum(each["why"].startswith(("measured already", "made into a job already")) for each in found["left_out"])
                raise Refused("no merged change of %s after %s names %s%s" % (family, found["pin"][:8], about, " and was not made into a job before (%d were)" % done if done else ""))
            return scout.make(made, self._intake()["model"]["id"], context=self.campaign.state["invariants"]["context"], note=self.note)
        except scout.MirrorError as error:
            raise Refused("the upstream cannot be read now: %s" % error, again=True) from None
        except code.ERRORS + (scout.ScoutError, batch.BatchError, phases.PhaseError, OSError) as error:
            raise Refused("no batch of the upstream's changes could be made: %s" % error) from None

    def next_steps(self, spec: arms.ArmSpec, whole: dict | None = None) -> list:
        """The commands that adopt the arm the loop ends with, in order, as sentences (`how_to_adopt`, with what was proved of the arm since the start, `Loop._since_start`); the arm is written to `ARM.json` first, and beside it
        the arms that the whole change is compared with (`WHOLE_FILES`)."""
        os.makedirs(self.directory, exist_ok=True)
        arm_file = os.path.join(self.directory, ARM_FILE)
        fsio.write_json(arm_file, dataclasses.asdict(dataclasses.replace(spec, workloads=list(self.workloads))))
        if whole is not None and "base" in whole:
            for key, name in WHOLE_FILES.items():
                fsio.write_json(os.path.join(self.directory, name), dataclasses.asdict(dataclasses.replace(whole[key], name="start", workloads=list(self.workloads))))
        return how_to_adopt(self.campaign, self.config, spec, arm_file, _measured(self.campaign, self.config, spec, whole, self.root))


# ------------------------------------------------------------------ the text for the user

def _table(header: list, rows: list) -> list:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |" for row in rows]


def _number(value) -> str:
    return "-" if value is None else "%g" % value


def _changes(cells: dict) -> str:
    """`u2 +3.1 % (better), u5 -0.2 %`: what an exploration saw on each workload."""
    return ", ".join("%s %+.1f %%%s" % (workload, cell["vs_base"] * 100, "" if cell["says"] == "unclear" else " (%s)" % cell["says"]) for workload, cell in cells.items() if cell["vs_base"] is not None) or "-"


def _try_rows(round_: dict) -> list:
    rows = []
    for entry in round_["plan"] or []:
        called, why = "%s: `%s`" % (entry["what"], entry["id"].split(" ", 1)[1]), entry["worked"] or entry.get("lost") or entry["seen"] or ""
        asked_by = (", ".join(entry["findings"]) or "the recipes") + (" of round %d" % entry["left_by"] if "left_by" in entry else "")
        for each in entry["tries"]:
            words = " ".join(changes.words(_laid(entry, each["value"])))
            rows.append((called if not words else "%s: `%s`" % (entry["what"], words), asked_by, each["says"] if not each["failed"] else "failed: %s" % each["failed"],
                         _changes(each["cells"]), each["why"] or why))
        if entry["state"] == REFUSED:
            rows.append((called, asked_by, "refused" if entry["tries"] else "not tried", "-", entry["why"]))
        elif entry["state"] == JOB:
            rows.append((called, asked_by, "%s %s" % (("batch", entry["job"]) if entry["kind"] == UPSTREAM else ("code job", entry["job"])), "-",
                         "`scripts/overgear %s show %s`" % ("batch" if entry["kind"] == UPSTREAM else "code", entry["job"])))
    return rows


def _laid(entry: dict, value) -> dict:
    """The change of a cure that was tried, with its ladder at `value` (None for a cure that has none)."""
    change = {key: (entry["change"] or {}).get(key) for key in ("options", "extra_args", "env")}
    return change if value is None else changes.at(change, entry["change"]["ladder"], value)


def _words_of(holder: dict) -> str:
    """What the arm of a part of the document (`{"arm": ...}`) adds to the launcher's start of the model at its context, in words: the engine's arguments, the options and the variables."""
    return " ".join(changes.words(changes.of_arm(_spec(holder))))


def _verdicts(judged: dict) -> str:
    """What a series said, workload by workload: `u2 faster (+4.1 %), u5 no difference measured (+0.3 %)`."""
    return ", ".join("%s %s%s" % (workload, word, " (%+.1f %%)" % judged["change_pct"][workload] if judged["change_pct"].get(workload) is not None else "") for workload, word in judged["verdicts"].items())


def _quoted(holder: dict) -> str:
    """The arm of a part of the document (`_words_of`) in a sentence: its words, or its engine variant when it has none."""
    words, variant = _words_of(holder), holder["arm"]["variant"]
    return "`%s`" % words if words else "the engine variant `%s`" % variant if variant else "the launcher's own start"


def _named(sids: list) -> str:
    """Series in a sentence, by their names."""
    return "series " + " and ".join("`%s`" % sid for sid in sids)


def _check_text(check: dict, base: dict) -> str:
    """What a check of a winner, which a round began with, looked at and found (`Loop._check_base`); `base` has the arm that the loop went on with."""
    first = "The arm %s was kept by series `%s`, which did not run %s" % (_quoted(check), check["winner"], ", ".join(check["lacked"]))
    before = "the arm that it took the place of (%s: %s)" % (check["old"]["from"], _quoted(check["old"]))
    if check["why"]:
        return "%s. Nothing compared it there with %s, and it stays: %s." % (first, before, check["why"])
    if check["outcome"] is None:
        says = "That is no verdict on %s: it stays, and the next round asks again" % ", ".join(check["lacked"])
    elif check["back"]:
        on_top = ", with what %s kept on top of it" % _named(check["back"][1:]) if check["back"][1:] else ""
        says = "It is slower on one of them: it is taken back%s, and the base is again %s" % (on_top, _quoted(base))
    elif check["outcome"] == cookbook.FASTER:
        says = "It is faster, and slower on none of them: it stays, and that series speaks for it from here on"
    else:
        says = "None of them tells the two apart: it stays, because it was called faster once and nothing speaks against it"
    return "%s. Series `%s` compared it, on the workloads of now, with %s: %s. %s." % (first, check["sid"], before, _verdicts(check), says)


def _round_text(round_: dict) -> list:
    lines = ["## Round %d" % round_["n"], "", "The base: %s%s, on %s. The engine binary is %s." % (
        round_["base"]["from"], ", with `%s`" % _words_of(round_["base"]) if _words_of(round_["base"]) else "", ", ".join(round_["workloads"]), str(round_["binary"])[:40]), ""]
    for check, after in zip(round_["base_checks"], round_["base_checks"][1:] + [round_["base"]]):  # a check judges the base that the one before it left
        lines += [_check_text(check, after), ""]
    if round_["parts"]:
        lines += ["What a decode step and a prompt chunk (the parts that begin with `read`) are made of, and the least that each part can take (the bytes that it must read over the bandwidth, or the flops it "
                  "does over the rate, that were measured on this machine):", ""]
        lines += _table(["Part", "ms a step or a chunk", "Floor ms", "Room ms", "Note"], [(part["part"], _number(part["ms"]), _number(part.get("floor_ms")), _number(part.get("room_ms")),
                                                                              part.get("error") or ("at its floor: bound by the memory" if part.get("bound") else "")) for part in round_["parts"]]) + [""]
    if round_["findings"]:
        lines += ["What was slow:", ""] + ["- **%s**: %s" % (found["id"], found["says"]) for found in round_["findings"]] + [""]
        told = [(found["id"], cure["says"]) for found in round_["findings"] for cure in found["cures"] if cure["kind"] == WORDS]
        if told:
            lines += ["What only a person can do:", ""] + ["- %s: %s" % each for each in told] + [""]
    rows = _try_rows(round_)
    if rows:
        lines += ["What was tried%s:" % (" (each beside %s)" % round_["against"] if round_["against"] else ""), ""] + _table(["Cure", "For", "Exploration", "Change over the base", "Note"], rows) + [""]
    for judged in round_["series"]:
        lines += ["Series `%s` judged %s: %s." % (judged["sid"], " with ".join(_did(round_, judged["cures"])), _verdicts(judged)), ""]
        if judged["proof"] is not None:
            lines += [_proof_text(judged["proof"], len(judged["cures"]) > 1), ""]
    if round_["notes"]:
        lines += ["Notes:", ""] + ["- " + note for note in round_["notes"]] + [""]
    return lines + (["How it ended: %s." % round_["why"], ""] if round_["why"] else [])


def markdown(doc: dict) -> str:
    """IMPROVE.md: what was slow, its floor, what was tried, what it gave and why it stopped, round by round."""
    run = doc["runs"][-1] if doc["runs"] else None
    kept = won(doc)
    back = [(round_, check) for round_ in doc["rounds"][doc["start_rounds"]:] if round_["winner"] for each in doc["rounds"] for check in each["base_checks"] if round_["winner"]["sid"] in check["back"]]
    lines = ["# What was tried to make %s faster" % doc["slug"], "", "Engine %s, workloads %s. %s%s" % (doc["engine"], ", ".join(doc["workloads"]), SAY_WHAT_IT_IS, SAY_THE_PROOF if doc["engine"] == PROVED else SAY_THE_LLAMA_PROOF if proves(doc["engine"]) else ""), ""]
    if kept:
        lines += ["What was kept, each judged faster by a series:", ""]
        lines += ["- %s (series `%s`: %s%s)" % (" with ".join(_did(round_, round_["winner"]["cures"])), round_["winner"]["sid"],
                                                 ", ".join("%s %+.1f %%" % (workload, change) for workload, change in _judged(round_)["change_pct"].items() if change is not None),
                                                 _proof_tail(_judged(round_)["proof"])) for round_ in kept]
        lines += ["", "The arm now: %s, `%s`%s." % (doc["base"]["from"], _words_of(doc["base"]), ", engine variant %s" % doc["base"]["arm"]["variant"] if doc["base"]["arm"]["variant"] else ""), ""]
    elif doc["rounds"]:
        lines += ["Nothing was kept so far: the start is as it was (%s)." % doc["start"]["from"], ""]
    if back:
        lines += ["What was kept once and was taken back, because it is slower on a workload of a later round, or was kept on top of an arm that is:", ""]
        lines += ["- %s (kept by series `%s`, on %s; then series `%s` judged %s: %s)" % (" with ".join(_did(round_, round_["winner"]["cures"])), round_["winner"]["sid"], ", ".join(round_["workloads"]), check["sid"],
                                                                                        "it" if check["winner"] == round_["winner"]["sid"] else "%s, on top of which it was kept" % _quoted(check), _verdicts(check))
                  for round_, check in back] + [""]
    if run is not None:
        lines += ["## Why it stopped", "", "%s." % (run["why"][0].upper() + run["why"][1:]).rstrip(".") if run["ended"] else "It is still running (or was killed: `scripts/overgear improve %s` goes on)." % doc["slug"], "",
                  "%.0f minutes of %g were used." % (run["spent_s"] / 60, run["budget_minutes"]), ""]
        left = left_over(doc)
        if run["ended"] and left:
            lines += ["%d cures were never tried: %s." % (len(left), ", ".join("`%s`" % name for name in left)), ""]
    if doc["next"]:
        lines += ["## What to do now", "", "The loop adopted nothing.", ""] + ["%d. %s" % item for item in enumerate(doc["next"], 1)] + [""]
    for round_ in doc["rounds"]:
        lines += _round_text(round_)
    return "\n".join(lines)


def _judged(round_: dict) -> dict:
    return next(judged for judged in round_["series"] if judged["sid"] == round_["winner"]["sid"])


def _proof_tail(proof: dict | None) -> str:
    """What the end of a round says of its winner's numbers: nothing for an engine that has no proof."""
    return "" if proof is None else ", its numbers passed" if proof["says"] == PASSED else ", its numbers are not proved"


def _proof_text(proof: dict, bundled: bool) -> str:
    """What the numerics of an arm that a series called faster said, for the user: where the trial is, the figures or the reasons, and what the loop did about it (`bundled`: the arm had more than one cure)."""
    if proof["name"] is None:
        return "The numbers of its arm need no check: %s." % proof["sentence"]
    where = "the trial `%s`%s" % (proof["name"], " (`%s`)" % proof["file"] if proof["file"] else "")
    if proof["says"] == PASSED:
        return "The numerics of its arm, %s, passed: %s." % (where, proof["sentence"])
    if proof["says"] == NOT_MADE:
        return "The numerics of its arm, %s, could not be made: %s. Its numbers are **not proved**: the arm is the next base all the same." % (where, proof["sentence"])
    seen = os.path.splitext(proof["file"])[0] + ".md" if proof["file"] else proof["directory"]  # the record's report, beside it under the same name
    asked = " (the single best of them only once its own series had a verdict: without one the next round asks for it again)" if bundled else ""
    return ("The numerics of its arm, %s, did not pass: %s. Its arm is not the next base and its cures are refused on this engine%s. The loop changes no limit and accepts nothing for the user, who may "
            "look at the figures in `%s`." % (where, proof["sentence"], asked, seen))


# ------------------------------------------------------------------ what the loop begins with, and what is left to do after it

def _plain(spec: arms.ArmSpec, config: dict) -> arms.ArmSpec:
    """The arm without what the launcher's configuration holds of its `config_patch` already: laid over it again, a list would say its words twice (`arms.unheld_patch`)."""
    return dataclasses.replace(spec, config_patch=arms.unheld_patch(config, spec.config_patch))


def _read(campaign: Campaign, *names: str):
    found = campaign._read_json(*names)
    return found if isinstance(found, dict) else None


def _planned_arm(planned: dict, name: str) -> arms.ArmSpec:
    """The arm `name` of a SERIES.json, as the start of the loop: without the number of its copy and the workloads of its series."""
    return series.spec_from_dict({**next(arm for arm in planned["arms"] if arm["name"] == name), "name": "start", "workloads": ["u2"]})


def _adopted(spec: arms.ArmSpec, config: dict) -> tuple:
    """(the arm `spec` that the campaign adopted as the start of a loop, where it is from)."""
    return _plain(dataclasses.replace(spec, name="start", workloads=["u2"]), config), "%s (%s)" % (ADOPTED, spec.name)


def base_arm(campaign: Campaign, config: dict, base_file: str | None = None) -> tuple:
    """(the arm that the loop begins with, where it is from): the arm file that is given, else the arm that the campaign adopted, else what its newest confirm judged (the new arm when the series called it
    faster and nowhere slower, else the old one), else the baseline's arm of the engine that the intake chose. ImproveError when the campaign has none of them."""
    if base_file is not None:
        return _plain(dataclasses.replace(series.spec_file(base_file, ["u2"], replace_workloads=True), name="start"), config), "the arm file %s" % os.path.abspath(base_file)
    adopted = _read(campaign, "adopt", "ADOPT.json")
    if adopted is not None:
        return _adopted(adopt.arm_of(adopted), config)
    before = campaign.state["phases"]["confirm"].get("series_before")
    made = []
    for sid in campaign._series_ids() if before is not None else []:
        planned, result = _read(campaign, "series", sid, "SERIES.json"), _read(campaign, "series", sid, "RESULT.json")
        if sid not in before and planned and result and planned.get("kind") == "abba" and not sid.startswith("improve-"):
            made.append((os.stat(os.path.join(campaign.dir, "series", sid, "RESULT.json")).st_mtime_ns, sid, planned, result))
    if made:
        _, sid, planned, result = max(made, key=lambda found: found[:2])
        words = {workload: cell["word"] for workload, cell in result["compare"][0].items() if cell["word"] in cookbook.WORDS}
        kept = cookbook.outcome_of(words) == cookbook.FASTER
        spec = _planned_arm(planned, planned["compare"][0]["new" if kept else "old"][0])
        return _plain(spec, config), "the new arm of series %s" % sid if kept else "the old arm of series %s, whose new one was not kept" % sid
    planned, intake = _read(campaign, "series", phases.BASELINE_SID, "SERIES.json"), _read(campaign, "intake.json") or {}
    chosen = next((arm["name"] for arm in (planned or {}).get("arms", []) if arm["engine"] == intake.get("choice")), None)
    if chosen is None:
        raise ImproveError("the campaign has no adopted arm, no confirm and no baseline of the engine that its intake chose: give the arm to begin with (--base <arm.json>)")
    return _plain(_planned_arm(planned, chosen), config), "the baseline's arm of %s" % intake["choice"]


def loop_workloads(campaign: Campaign, asked: list | None) -> list:
    """The workloads that the loop judges on: those asked for, else the user's prose and code (`u2`, `u5`), the coding sessions of the model's architecture when they are frozen, and the long prompt when the
    campaign's context holds it."""
    context = campaign.state["invariants"]["context"]
    if asked is not None:
        return phases.resolve_workloads(asked, context)
    brain = catalog.brain_workload(series._model_arch(campaign))
    return [*stats.PRIMARY_WORKLOADS, *([brain] if catalog.frozen_exists(brain) else []), *([LONG_PROMPT] if context >= catalog.W4_MIN_CONTEXT else [])]


def how_to_adopt(campaign: Campaign, config: dict, spec: arms.ArmSpec, arm_file: str, whole: dict | None = None) -> list:
    """What is left to do for the arm that the loop ended with, in order, each as a sentence with its command: the engine's build when the arm runs a variant, the numbers (`_numbers`), the adoption, which puts the arm's
    options and its `config_patch` in the model's start (`adopt --again` for a campaign that adopted before: the start that the launcher has gives its place), and the recipe.

    `whole` is what is known of the arm's numbers since the start (`Loop._since_start` with what `_measured` adds; None for an engine that has no proof)."""
    slug, steps, adopted = campaign.state["slug"], [], campaign.state["phases"]["adopt"]["status"] == "done"
    if spec.variant:
        names = ", ".join(patch["name"] for patch in variants.load(spec.variant)["tree"]["patches"]) or "no patch"
        steps.append("The arm runs the engine variant `%s`: the pin with %s. Build the launcher's own engine, which has every patch of the repository (`scripts/%s`), take `variant` out of `%s`, and judge it once more "
                     "against the old start (`scripts/overgear series new`): an adoption is of the binary that the launcher runs." % (spec.variant, names, os.path.basename(trees.FAMILIES[scout.engine_family(spec.engine)].build_script), arm_file))
    for flag, values in flag_pairs(engine_args(spec)):
        for path in (value for value in values if value.startswith(os.path.join(_directory(campaign), ""))):
            steps.append("The arm's `%s` is a file of the dossier, `%s`: copy it to `firemine/mtp_vocab/%s` (with its line in the README there), where the launcher finds it for every start of a model with this tokenizer, and "
                         "take `%s` out of `%s` and judge that arm against the old start (`scripts/overgear series new`): the launcher then gives the engine the repository's file, and an adoption is of the start that was "
                         "measured." % (flag, path, os.path.basename(path), flag, arm_file))
    steps.append(_numbers_step(campaign, spec, arm_file, whole, adopted))
    if adopted:
        command = "`%s`" % ADOPT_AGAIN.format(slug=slug, arm=arm_file)
        before = adopt.start_of(Registry(config["data_dir"]), spec.model_id)
        if before is not None and adopt.plain_start(config, before) == adopt.plain_start(config, spec):
            if _judged_in_place(campaign, config, spec):
                steps.append("The launcher starts the model with this arm already, and the campaign's record is of another one. Adopt it as it is: %s measures the start at the launcher and writes its record." % command)
            else:
                steps.append("The launcher starts the model with this arm already, and no series judged it on the engine of now in the place of the start before it: nothing is left to adopt. `scripts/firemine stop && scripts/firemine "
                             "calibrate %s` measures it at the launcher." % spec.model_id)
        else:
            steps.append("Adopt it%s: %s." % ("" if before is None else " in the place of the start that the launcher has, `%s`" % json.dumps(before), command))
    else:
        steps.append("Adopt it: `scripts/firemine stop && scripts/overgear adopt %s --arm %s`." % (slug, arm_file))
    steps.append("Keep what was learned for the next model on this engine: `scripts/overgear cookbook learn %s`." % slug)
    return steps


def _engine_now(config: dict, engine: str) -> dict | None:
    """What a launch of `engine` would have now of the fields that `adopt.judged_from` compares for a program that starts nothing: its binary and its server. None when the engine is not built."""
    adapter = firemine_engines.from_config(config).get(engine)
    # the rest of a start follows from the memory that is free, and an engine may be running now
    identity = None if adapter is None else {"binary_sha256": arms._binary_sha256(adapter), "server_sha256": arms.server_sha256(adapter), "run_configs": {}}
    return None if identity is None or identity["binary_sha256"] is None else identity


def _ends(directory: str) -> dict | None:
    """The two ends of the loop, `{"start", "arm", "series"}` as `standing` gives them; None for a campaign with no loop, or whose loop kept nothing since its start."""
    doc = load(directory)
    kept = won(doc) if doc is not None else []
    if not kept:
        return None
    loop, spec = Loop(directory, doc, None), _spec(doc["base"])
    return {"start": _spec(doc["start"]), "arm": spec, "series": [loop._as_judged(round_)["arm"]["name"] for round_ in kept[:-1]] + [spec.name]}


def _judged_in_place(campaign: Campaign, config: dict, spec: arms.ArmSpec) -> bool:
    """Whether `adopt --again` has a series to take for the arm `spec`, which the launcher starts already: one that judged it, on the engine of now, in the place of the start that the loop began with. An engine that was built again
    since has none, and none can be made: what the winner changed may be in the launcher's configuration by now, and the two starts are one there."""
    ends, identity = _ends(_directory(campaign)), _engine_now(config, spec.engine)
    if ends is None or identity is None:
        return False
    return adopt.judged_from(campaign, config, spec, adopt.plain_start(config, ends["start"]), ends, identity, ("binary_sha256", "server_sha256"))["newest"] is not None


def _numbers_step(campaign: Campaign, spec: arms.ArmSpec, arm_file: str, whole: dict | None, adopted: bool) -> str:
    """The step of `how_to_adopt` that is of the arm's numbers: what is known of them, then what is left, or what the campaign still asks for although nothing is."""
    slug, found = campaign.state["slug"], _numbers(campaign, spec, arm_file, whole)
    if not found["enough"]:
        return "%s %s" % (found["says"], found["left"])
    if adopted:
        return "%s The campaign's adoption is done, so no other record is needed." % found["says"]
    own = OWN_COMMAND_LINES["numerics"]
    if spec.engine == own[0]:
        make = "`scripts/overgear %s`" % own[1].format(slug=slug).replace("<arm.json>", arm_file)
        if campaign.phase_status("numerics") == "done":  # as `ncnumerics.require` says it
            make = "`scripts/overgear reopen %s numerics \"<why>\"`, then `scripts/overgear %s`" % (slug, own[2].format(slug=slug).replace("<arm.json>", arm_file))
        return ("%s `adopt` takes the campaign's own record of the engine and refuses a trial whatever its figures, so make it for this arm: %s (the reference's files are the trial's: two loads of the engine and a few "
                "minutes)." % (found["says"], make))
    if _phase_closed(campaign):
        return "%s No other record is needed." % found["says"]
    skip = "`scripts/overgear skip %s numerics \"<why>\"` closes it with the trial as the reason" % slug
    record = "`%s` makes its record of the whole change against the old start, and " % shlex.join(_whole_numerics(slug, whole["base"], arm_file, numerics.NUMERICS_DIR)) if found["rounding"] and (spec.engine in trees.LLAMA_ENGINES or spec.engine == numerics.STRATA_ENGINE) else ""
    return "%s The campaign's numerics phase is still open: %s%s." % (found["says"], record, skip)


# ------------------------------------------------------------------ what is known of the numbers of the whole change

def _phase_closed(campaign: Campaign) -> bool:
    """Whether the campaign's own record of the numbers is made, or is not asked for any more: its numerics phase is closed, or it has adopted."""
    phases_ = campaign.state["phases"]
    return phases_["adopt"]["status"] == "done" or phases_["numerics"]["status"] in ("done", "skipped")


def _whole_numerics(slug: str, base_file: str, arm_file: str, name: str) -> list:
    """The command that makes the numerics of the arm against `base_file`, in words: as the plan `name`, or as the campaign's own phase."""
    return ["scripts/overgear", "numerics", slug, "--base", base_file, "--arm", arm_file] + ([] if name == numerics.NUMERICS_DIR else ["--name", name])


def _numbers(campaign: Campaign, spec: arms.ArmSpec, arm_file: str, whole: dict | None) -> dict:
    """What is known of the numbers of the arm `spec`, which is in `arm_file`, against the start, by `whole` (`_measured`): `{"rounding", "enough", "says", "left", "needs", "trial"}`, as `standing` says them. This is the one place
    that has the rule."""
    if spec.engine == PROVED:
        return _engine_numbers(campaign, arm_file, whole)
    if whole is None:
        return {"rounding": 0, "enough": False, "says": "No proof of the numbers of this arm was made.", "needs": [], "trial": None,
                "left": "If the engine is another build, its numbers are checked against the old start: `scripts/overgear numerics %s --base <the old start's arm.json> --arm %s`." % (campaign.state["slug"], arm_file)}
    return _llama_numbers(campaign, spec.name, arm_file, whole) if proves(spec.engine) else _strata_numbers(campaign, spec, arm_file, whole)


def _strata_numbers(campaign: Campaign, spec: arms.ArmSpec, arm_file: str, whole: dict) -> dict:
    """`_numbers` of an arm of an engine whose winners nothing proves (`proves`). Where no winner changed the arithmetic there is nothing to compare. Else strata-q4 has a gate of its own, the numerics of the whole change against the
    start (`whole["record"]`: what the campaign has of it), and the others have none: that is said, and it holds nothing up, because no command would settle it."""
    rounding, record = whole["rounding"], whole.get("record")
    found = {"rounding": rounding, "enough": True, "left": None, "needs": [], "trial": None}
    changed = "%d winner%s changed the arithmetic" % (rounding, "" if rounding == 1 else "s")
    if not rounding:
        return {**found, "says": "The numbers of this arm need no check: every change since the start keeps the same bits, or only chooses drafts that the model verifies."}
    if record is None:
        return {**found, "says": "The numbers of this arm were not compared with the start's: %s, and %s has no check of its numbers that could say how far they are." % (changed, spec.engine)}
    if record["state"] == PASSED:
        return {**found, "says": "The numbers of this arm were compared with the start's as a whole: its numerics passed in `%s`, `%s` (%s)." % (record["name"], record["file"], record["sentence"])}
    says = "The numbers of this arm are not proved against the start: %s, and the loop checks no winner of %s." % (changed, spec.engine)
    if record["state"] == NOT_PASSED:
        return {**found, "enough": False, "says": says, "left": "What is left to do: the numerics of the whole change, `%s`, did not pass (%s), so the user decides." % (record["file"], record["sentence"])}
    slug = campaign.state["slug"]
    command = _whole_numerics(slug, whole["base"], arm_file, record["name"]) if record["state"] == ABSENT else shlex.split(numerics._continue_command(slug, record["name"]))
    return {**found, "enough": False, "says": says, "left": "What is left to do: the numerics of the whole change: `%s`." % shlex.join(command), "needs": [command]}


def _engine_numbers(campaign: Campaign, arm_file: str, whole: dict | None) -> dict:
    """`_numbers` of strata-nemochonk, whose check is of the whole arm and not of a change: the last winner's proof says it all while its record is of the engine that is there now, and else a trial of the same arm does
    (`whole["trial"]`, `_trial_of`; without it the proof is taken at its word). What an adoption before the campaign's first one needs beside it is in `_numbers_step`."""
    slug, proof = campaign.state["slug"], whole["proofs"][-1] if whole and whole["proofs"] else None
    trial = (whole or {}).get("trial") or ({**proof, "state": PASSED} if proof and proof["says"] == PASSED else {"name": "improve", "state": ABSENT, "file": None, "sentence": None})
    found = {"rounding": 0, "enough": trial["state"] == PASSED, "left": None, "needs": [], "trial": None}
    of = "the trial `%s`, `%s` (%s)" % (trial["name"], trial["file"], trial["sentence"])
    if found["enough"]:
        return {**found, "says": "The numbers of this arm are proved: they passed in %s." % of, "trial": trial["name"]}
    if trial["state"] == NOT_PASSED:
        return {**found, "says": "The numbers of this arm did not pass in %s." % of, "left": "The user, who may look at the figures, decides."}
    if proof is None:
        says = "The change of the engine's options can change its numbers."
    elif proof["says"] == PASSED:
        says = "The numbers of this arm passed in the trial `%s`, and the engine is another build now." % proof["name"]
    else:
        says = "The loop could not prove the numbers of this arm (%s)." % proof["sentence"]
    named = ["--name", trial["name"]] if _phase_closed(campaign) else []
    if trial["state"] == BEGUN:
        command = ["scripts/overgear", "run", slug, "--", "ncnumerics-run", slug, "--name", trial["name"]]
    else:
        command = ["scripts/overgear", *OWN_COMMAND_LINES["numerics"][1].format(slug=slug).replace("<arm.json>", arm_file).split(" "), *named]
    after = "" if not named else " (a trial, which `adopt --again` takes)" if campaign.state["phases"]["adopt"]["status"] == "done" else (
        " (a trial: the campaign's own record is made, and `reopen` and `--again` make it anew when `adopt` is to read it)")
    return {**found, "says": says, "left": "What is left to do: `%s`%s." % (shlex.join(command), after), "needs": [command]}


def _unsettled(proofs: list) -> tuple:
    """(whether bits that were promised were compared by nobody, whether nobody knows how far the arithmetic of the whole change is from the start's), by the proofs of a llama.cpp loop's winners. Each winner was compared with the base
    of its own round. That is enough when every one passed and at most one of them changed the arithmetic: the same bits after the same bits are the start's, and a draft is verified. It is not when one could not be proved, or when two
    changed it, because the distance from the start is then nobody's figure."""
    unproved = [proof for proof in proofs if proof["says"] == NOT_MADE]
    # by the name of the probe itself: a proof of both kinds that got as far as its numerics had its answers compared
    return any(proof["name"].endswith("-exact") for proof in unproved), sum(ROUNDING in proof["classes"] for proof in proofs) > 1 or any(ROUNDING in proof["classes"] for proof in unproved)


def _llama_numbers(campaign: Campaign, name: str, arm_file: str, whole: dict) -> dict:
    """`_numbers` of the llama.cpp arm `name`: what the loop's proofs say of each change since the start, and where they leave something open (`_unsettled`) the same two questions of the whole change against the start. The answers of
    the exactness probe of the start with the cures that promise the same bits against those of the start; and the numerics of the arm against the start with everything else of the change laid over it (`whole["base"]`, which the
    reference tool needs: it cannot express a thread count or a floor of the drafts). A measure that is there already is taken for what it says (`_measured`). One that speaks against the arm, and a change that the tool cannot
    express, leave no command: the sentence says so and the user decides."""
    slug, proofs, open_ = campaign.state["slug"], whole["proofs"], _unsettled(whole["proofs"])
    unproved, rounding = [proof for proof in proofs if proof["says"] == NOT_MADE], [proof for proof in proofs if ROUNDING in proof["classes"]]
    compared, left, needs, stuck = [], [], [], False
    if open_[0]:
        seen, sides = whole.get("answers") or {}, ["whole-%s-%s" % (name, side) for side in ("old", "new")]
        if seen.get("same"):
            compared.append("the answers of the exactness probe are the same, token for token and logprob for logprob (`probes/%s`, `probes/%s`)" % tuple(sides))
        elif seen.get("why"):
            stuck = True
            left.append("the answers of the cures that promise the same bits do not say that they keep them (%s), so the user decides" % seen["why"])
        else:
            probes = [["scripts/overgear", "run", slug, "--", "probe-run", slug, whole[key], side] if state == BEGUN else ["scripts/overgear", "probe", slug, whole[key], "--name", side]
                      for key, side, state in zip(("plain", "base"), sides, seen.get("states") or (ABSENT, ABSENT)) if state != PASSED]
            compare = ["scripts/overgear", "exact", slug, *("probes/" + side for side in sides)]
            needs += [*probes, compare]
            left.append("the answers of the cures that promise the same bits: %s, then `%s`, which must say identical" % (", ".join("`%s`" % shlex.join(each) for each in probes), shlex.join(compare)))
    if open_[1]:
        record = whole.get("record") or {"name": "%s-whole-%s" % (numerics.NUMERICS_DIR, name) if _phase_closed(campaign) else numerics.NUMERICS_DIR, "state": ABSENT}
        if record["state"] == PASSED:
            compared.append("its numerics passed in `%s`, `%s` (%s)" % (record["name"], record["file"], record["sentence"]))
        elif record["state"] == NOT_PASSED:
            stuck = True
            left.append("the numerics of the whole change, `%s`, did not pass (%s), so the user decides" % (record["file"], record["sentence"]))
        elif whole.get("cannot"):
            stuck = True
            left.append("the reference tool cannot compare the two whatever is built (%s), so the user decides without figures" % whole["cannot"])
        else:
            if whole.get("tool"):
                needs.insert(0, shlex.split(whole["tool"]["command"]))
                left.insert(0, "the reference tool of the engine (%s): `%s`" % (whole["tool"]["why"], whole["tool"]["command"]))
            command = _whole_numerics(slug, whole["base"], arm_file, record["name"]) if record["state"] == ABSENT else shlex.split(numerics._continue_command(slug, record["name"]))
            needs.append(command)
            left.append("the numerics of the whole change: `%s`" % shlex.join(command))
    found = {"rounding": len(rounding), "enough": not left, "left": "What is left to do: %s." % "; ".join(left) if left else None, "needs": [] if stuck else needs, "trial": None}
    if left:
        why = ["`%s` could not be made (%s)" % (proof["name"], proof["sentence"]) for proof in unproved]
        if len(rounding) > 1:
            why.append("%d winners changed the arithmetic, and each was compared with the base of its own round" % len(rounding))
        return {**found, "says": "The numbers of this arm are not proved against the start: %s.%s" % ("; ".join(why), " Of the whole change, %s." % "; ".join(compared) if compared else "")}
    if compared:
        return {**found, "says": "The numbers of this arm were compared with the start's as a whole: %s." % "; ".join(compared)}
    made = ["in the trial `%s`%s (%s)" % (proof["name"], ", `%s`" % proof["file"] if proof["file"] else "", proof["sentence"]) for proof in proofs if proof["name"]]
    if made:
        return {**found, "says": "The loop proved the numbers of this arm: %s passed against the base of its round, %s." % ("they" if len(made) == 1 else "each change", "; ".join(made))}
    return {**found, "says": "The numbers of this arm need no check: %s." % proofs[-1]["sentence"]}


def _measured(campaign: Campaign, config: dict, spec: arms.ArmSpec, whole: dict | None, root: str = "/") -> dict | None:
    """`whole` (`Loop._since_start`) with what the campaign holds by now of the numbers of the whole change, for the arm `spec`: the commands that `_numbers` names leave it there. Nothing is written or started.

    For strata-nemochonk `trial`: `_trial_of`. For an engine that the loop proves nothing of, `record` (`_whole_record`) where it is strata-q4 and a winner changed the arithmetic, else None. For llama.cpp the two arms that the whole change is compared with by their files (`WHOLE_FILES`, which the loop writes as it ends), and only where its proofs leave a question open:
    `answers` (`_whole_answers`), and `cannot`, why the reference tool cannot compare the two whatever is built, `tool`, the command that builds it and why it is needed (`numerics.check_tool`), and `record` (`_whole_record`)."""
    if spec.engine == PROVED:
        proofs = whole["proofs"] if whole else []
        return {"proofs": proofs, "trial": _trial_of(campaign, config, spec, proofs[-1] if proofs else None, root)}
    if whole is None:
        return None
    files = {key: os.path.join(_directory(campaign), name) for key, name in WHOLE_FILES.items()}
    if not proves(spec.engine):
        gate = whole["rounding"] and spec.engine == numerics.STRATA_ENGINE
        return {**whole, **files, "record": _whole_record(campaign, config, dataclasses.replace(whole["base"], name="start"), spec, root) if gate else None}
    found, (bits, arithmetic) = {**whole, **files}, _unsettled(whole["proofs"])
    if bits:
        found["answers"] = _whole_answers(campaign, spec.name)
    if arithmetic:
        base = dataclasses.replace(whole["base"], name="start")
        found.update(cannot=_inexpressible(campaign, config, base, spec, root), tool=None, record=_whole_record(campaign, config, base, spec, root))
        try:
            numerics.check_tool(spec.engine)
        except numerics.NumericsError as error:
            found["tool"] = {"command": numerics._commands(spec.engine)[1], "why": str(error)}
    return found


def _inexpressible(campaign: Campaign, config: dict, base: arms.ArmSpec, spec: arms.ArmSpec, root: str = "/") -> str | None:
    """Why the reference tool cannot compare the arm with `base` whatever is built (a word of the command line that it does not have), None when it can."""
    try:
        old, new = (arms.plan_launch(each, os.path.join(_directory(campaign), "arms", each.name), config, root, campaign.state["invariants"], memory=False) for each in (base, spec))
        numerics.ref_args(old, new, spec.name)
    except arms.EngineBroken:
        return None  # an engine that plans no start now says nothing of its words
    except (numerics.NumericsError, arms.ArmError) as error:
        return str(error)
    return None


def _whole_answers(campaign: Campaign, name: str) -> dict:
    """The answers of the exactness probe that the campaign holds for the arm `name`: of the start and of the start with the cures that promise the same bits, `whole-<name>-old` and `whole-<name>-new`. `states` has a word of
    each, ABSENT, BEGUN (it was killed: `probe-run` goes on) or PASSED (its answers are there), `same` whether the two gave the same answers, `why` what keeps them from it: a probe that failed, or what `exact` says of them."""
    names, states = ["whole-%s-%s" % (name, side) for side in ("old", "new")], []
    for each in names:
        record = _read(campaign, "series", series.PROBES_SID, "arms", each, "arm.json")
        if record is not None and (record.get("failed") or record.get("probe") is None):
            return {"states": None, "same": False, "why": "the probe `%s` failed: %s" % (each, record.get("failed") or "no answers were saved")}
        states.append(PASSED if record is not None else BEGUN if os.path.isdir(os.path.join(probe.arms_dir(campaign), each)) else ABSENT)
    if states != [PASSED, PASSED]:
        return {"states": states, "same": False, "why": None}
    try:
        found = exact.compare(*(exact.load(os.path.join(probe.arms_dir(campaign), each)) for each in names))
    except exact.ExactError as error:
        return {"states": states, "same": False, "why": str(error)}
    differ = [cell["label"] for cell in found["prompts"] if not cell["identical"]]
    return {"states": states, "same": found["verdict"] == "identical", "why": found.get("why") or ("%d of %d answers differ (%s)" % (len(differ), len(found["prompts"]), ", ".join(differ)) if differ else None)}


def _whole_record(campaign: Campaign, config: dict, base: arms.ArmSpec, spec: arms.ArmSpec, root: str = "/") -> dict:
    """The numerics of the arm `spec` against `base` that the campaign holds, `{"name", "state": ABSENT | BEGUN | PASSED | NOT_PASSED, "file", "sentence"}`: the campaign's own when their plan is of these two arms, else the plan
    `numerics-whole-<the arm>`, or the next one of that name with a number when that is of two others (the launcher's configuration changed) or was begun with an engine that is gone. An ABSENT one has the name to make it by."""
    whole = "%s-whole-%s" % (numerics.NUMERICS_DIR, spec.name)
    for name in itertools.chain((numerics.NUMERICS_DIR, whole), ("%s-%d" % (whole, number) for number in itertools.count(2))):
        path = numerics.report_files(campaign, name)[0]
        plan, record = _read(campaign, name, numerics.PLAN_FILE), _read(campaign, name, os.path.basename(path))
        if plan is None:
            if name == numerics.NUMERICS_DIR and _phase_closed(campaign):
                continue
            return {"name": name, "state": ABSENT, "file": None, "sentence": None}
        try:
            if not numerics.is_plan_of(campaign, config, name, base, spec, root):
                continue
            if record is None and numerics.other_engine(campaign, config, plan, name):
                continue
        except (*numerics.ERRORS, OSError):  # a start that cannot be planned now is of no plan
            continue
        if record is None:
            return {"name": name, "state": BEGUN, "file": None, "sentence": None}
        return {"name": name, "state": PASSED if record["arms"][spec.name]["pass"] else NOT_PASSED, "file": path, "sentence": numerics.figures_sentence(record, spec.name)}


def _trial_of(campaign: Campaign, config: dict, spec: arms.ArmSpec, proof: dict | None, root: str = "/") -> dict:
    """The trial of strata-nemochonk's check that speaks for the arm `spec` on the engine that is there now, in the form of `_whole_record`: the loop's own `proof` when it passed and its record is of that engine, else the trial
    `improve`, or the next one with a number when that is of another arm."""
    def of(name: str) -> dict:
        try:
            record = ncnumerics.made_record(campaign, config, name, root, lambda line: None)
        except (*ncnumerics.ERRORS, OSError):  # an arm that cannot be planned now
            record = None
        return {"name": name, "state": BEGUN if record is None else PASSED if record["passed"] else NOT_PASSED, "file": None if record is None else ncnumerics.record_path(campaign.dir, name),
                "sentence": None if record is None else ncnumerics.figures_sentence(record)}

    if proof is not None and proof["says"] == PASSED:
        found = of(proof["name"])
        if found["state"] == PASSED:
            return found
    wanted = dataclasses.asdict(ncnumerics.start_arm(config, dataclasses.replace(spec, workloads=list(numerics.PLACEHOLDER_WORKLOADS))))
    for number in itertools.count(1):
        name = "improve" if number == 1 else "improve-%d" % number
        plan = _read(campaign, os.path.basename(ncnumerics.directory_of(campaign.dir, name)), ncnumerics.PLAN_FILE)
        if plan is None:
            return {"name": name, "state": ABSENT, "file": None, "sentence": None}
        if plan.get("arm") == wanted:
            return of(name)


# ------------------------------------------------------------------ what the loop kept and the campaign has not adopted

def standing(campaign: Campaign, config: dict, root: str = "/") -> dict | None:
    """What the campaign's loop stands at beyond its start, for `adopt --again`, for `next` and for whoever goes on from there; None for a campaign with no loop, or whose loop kept nothing since its start (`stand_at` moves the
    start to what is adopted). Nothing is written or started.

    `{"start", "arm": the two arms, as the loop has them; "series": the series that kept each winner since the start, the first one first (the last one judged `arm`, which has its name); "rounding": how many of the winners changed
    the arithmetic; "enough": whether their numbers are proved against the start's; "says": that in a sentence; "left": when it is not enough, the sentence of what is left to do; "needs": its commands, each a list of words, in order
    (none when only the user can decide); "trial": for strata-nemochonk, the trial that proves the arm}`."""
    directory = _directory(campaign)
    ends = _ends(directory)
    if ends is None:
        return None
    found = _numbers(campaign, ends["arm"], os.path.join(directory, ARM_FILE), _measured(campaign, config, ends["arm"], Loop(directory, load(directory), None)._since_start(), root))
    return {**ends, **{key: found[key] for key in ("rounding", "enough", "says", "left", "needs", "trial")}}


def looks_again(doc: dict, engine: str) -> bool:
    """Whether a loop that finished is to be offered once more for `engine`: the table of findings is another one than its last round read (a round of before 2026-12-23 does not say), or a search of the engine's upstream
    waits for the network."""
    last = doc["rounds"][-1] if doc.get("rounds") else None
    return last is not None and (last.get("table") != findings.digest(engine) or any(entry["kind"] == UPSTREAM and entry["state"] == WAITING for entry in last.get("plan") or []))


def _may_try(engine: str, change: dict) -> bool:
    """Whether a change that the recipes have is a loop's to make: none that sets the context or the K/V type (`findings.FIXED_OPTIONS`) or what the engine's table calls no switch of its speed (the sampling). A series that a
    person made may have judged such a one."""
    return not {*findings.FIXED_OPTIONS, *findings.load_table(engine)["not_a_speed_switch"]} & set(changes.settings(change))


def _closed_elsewhere(intake: dict, engine: str, config: dict, repo: str) -> list:
    return [item for item in cookbook_advice.reopened(intake, engine, repo, conditions.now(config, intake, engine)) if _may_try(engine, item["change"] or {})]


def reopened(campaign: Campaign, engine: str, config: dict, repo: str = trees.REPO_ROOT) -> list:
    """What the next run of `improve` has to try again: what the campaign's recipe has as closed on `engine` under other conditions than those of now (`cookbook_advice.reopened`), but for what a round of its loop heard of under
    those of now (`again`) and did not leave waiting. ImproveError for a loop that cannot be read, CookbookError for a recipe."""
    intake = _read(campaign, "intake.json")
    found = _closed_elsewhere(intake, engine, config, repo) if intake else []
    rounds = (load(_directory(campaign)) or {"rounds": []})["rounds"] if found else []
    here, heard = conditions.now(config, intake, engine) if rounds else {}, set()
    for round_ in rounds:
        if not round_["rebuilt"] and not conditions.changed(conditions.of_round(intake, engine, round_["n"]), here):
            heard |= set(round_.get("again", [])) - {entry.get("lever") for entry in round_["plan"] or [] if entry["state"] == WAITING}
    return [item for item in found if item["lever"] not in heard]


def may_still_give(job: str) -> bool:
    """Whether what a loop left in `job` (a code job, or the batch of an `upstream` cure) may still make the engine faster: a code job that has not ended, or that passed and whose series is not finished or says `faster`
    somewhere; a batch that is not done, or that holds such a series. False for a job that is gone."""
    try:
        if job.startswith("b"):
            data = batch.Batch.open(job).read()
            return data["state"] != "done" or any(_open_or_faster(entry) for entry in data["speed"])
        state = code.load(job)["state"]
        entries = batch.entries_of(job)
    except (code.CodeError, batch.BatchError):
        return False
    return state not in batch.FINISHED or state == "passed" and (not entries or any(_open_or_faster(entry) for entry in entries))


def _open_or_faster(entry: dict) -> bool:
    """Whether the series of a speed entry of a batch is still to be finished, or called its engine faster on a workload."""
    if entry["state"] != "done":
        return entry["state"] not in batch.ENDED
    try:
        with open(os.path.join(paths.campaign_root(), entry["campaign"], "series", entry["sid"], "RESULT.json"), encoding="utf-8") as stream:
            compared = json.load(stream)["compare"]
    except (OSError, ValueError, KeyError):
        return False
    return any(cell["word"].split(" (")[0] == stats.FASTER for cells in compared for cell in cells.values())


def next_adoption(campaign: Campaign, root: str = "/") -> str | None:
    """The command that is next for what the loop of an adopted campaign kept: the first thing that its numbers need, then, when the engine was built again since its series, the A-B-B-A of the loop's two ends on the engine of now
    (a second one when something disturbed the first and what it judged decides nothing), and then the adoption in the place of the start that the launcher has. None when nothing is left that a program may do: nothing was kept, the launcher starts the arm already, a start cannot hold the arm (a variant), the launcher
    has a start that no series compared with the arm (somebody wrote it), the numbers wait for the user, or the series speaks against the arm."""
    directory, slug = _directory(campaign), campaign.state["slug"]
    try:
        doc = load(directory)
        if doc is None or not won(doc):
            return None
    except (ImproveError, KeyError, TypeError):  # not the document of a loop: nobody's winner is in it
        return None
    config = firemine_config.load()
    kept, arm_file = standing(campaign, config, root), os.path.join(directory, ARM_FILE)
    spec, before = kept["arm"], adopt.start_of(Registry(config["data_dir"]), kept["arm"].model_id)
    if before is None or adopt.plain_start(config, before) == adopt.plain_start(config, spec) or any(getattr(spec, field) for field in adopt.NOT_ADOPTABLE):
        return None
    identity = _engine_now(config, spec.engine)
    if identity is None or not os.path.exists(arm_file):
        return None
    judged = adopt.judged_from(campaign, config, spec, before, kept, identity, ("binary_sha256", "server_sha256"))
    if not judged["began"]:
        return None
    if not kept["enough"]:
        first = kept["needs"][0] if kept["needs"] else None
        return None if first is None or any(word.startswith(os.path.join(directory, "")) and not os.path.exists(word) for word in first) else shlex.join(first)
    words = {} if judged["newest"] is None else {workload: cell["word"].split(" (")[0] for workload, cell in judged["newest"]["cells"].items()}
    if words and not stats.decision_problem(words):
        return ADOPT_AGAIN.format(slug=slug, arm=arm_file)
    if stats.SLOWER in words.values() or words and all(word in cookbook.WORDS for workload, word in words.items() if not workload.endswith(stats.READ_SUFFIX)):
        return None  # it speaks against the arm, or every workload was judged and none is faster; what a disturbed one would say is not known
    start_file = os.path.join(directory, START_FILE)
    if not judged["chain"] or not os.path.exists(start_file) or _plain(spec, config) != spec:  # its old side is in no file here, or the configuration has a part of the change now: the two would be one start in that part
        return None
    for sid in ("again-%s" % spec.name, "again-%s-2" % spec.name):  # and never a third time: something disturbs them, or the engine is built again and again
        where = os.path.join(campaign.dir, "series", sid)
        if not os.path.exists(os.path.join(where, "SERIES.json")):
            return shlex.join(["scripts/overgear", "series", "new", slug, sid, "--abba", start_file, arm_file, "--workloads", ",".join(doc["workloads"])])
        if os.path.exists(os.path.join(where, DROPPED)):
            return None
        if not os.path.exists(os.path.join(where, "RESULT.json")):
            return shlex.join(["scripts/overgear", "run", slug, "--", "series", "resume" if os.path.exists(os.path.join(where, "progress.json")) else "run", slug, sid])
    return None


def stand_at(campaign: Campaign, config: dict, spec: arms.ArmSpec) -> None:
    """The campaign adopted the arm `spec`: its loop goes on from it (`adopt` calls this for every adoption, once the registry has the start and the commit is made). The arm is the start and the base of the loop, so what was kept
    before is no candidate any more; the rounds and what they tried stay. A round that is open on another arm is closed, as `improve --base` closes it; one that is open on this arm goes on, with what it kept on top of it already.
    A campaign that has no loop has nothing to move, no job is started, and a second call writes the same."""
    directory = _directory(campaign)
    doc = load(directory)
    if doc is None:
        return
    start, origin = _adopted(spec, config)
    round_ = doc["rounds"][-1] if doc["rounds"] and not doc["rounds"][-1]["ended"] else None
    on_top = None
    if round_ is not None and _as_start(_spec(round_["base"]), config) != _as_start(start, config):
        _close_open(doc, "the campaign adopted another arm while the round was open")
    elif round_ is not None and round_["winner"]:
        on_top = doc["base"]
    _begin_at(doc, start, origin)
    doc["base"], doc["next"] = on_top or doc["base"], []
    _write(directory, doc)


def _as_start(spec: arms.ArmSpec, config: dict) -> arms.ArmSpec:
    """The arm by what tells one start from another: without its name and its workloads."""
    return dataclasses.replace(_plain(spec, config), name="start", workloads=[])


# ------------------------------------------------------------------ the speed of a code job

def _entry_of(docs, code_id: str) -> dict | None:
    """The plan entry whose code job is `code_id`, from the first of the loops that has it."""
    return next((entry for doc in docs if doc is not None for round_ in doc["rounds"] for entry in round_["plan"] if entry["job"] == code_id), None)


def speed_of(code_id: str) -> dict | None:
    """The speed entry (`batch.speed_entry`) of a code job that a loop made, None for any other job: the A-B-B-A of its variant against the base variant of the same pin and patches, in the campaign of the loop, with the
    numerics of a faster variant. The campaign is the one whose loop, or one that was put aside beside it (`improve-*`), has a plan entry with the job; the label only says where to look. The arm (its `variant` left out: the job
    was built on the pin with firemine's patches) and the workloads are those of the loop of now, so without its IMPROVE.json there is no speed: the long prompt is left out for a finding of a decode step
    (`explored_workloads`), and a finding of the reading has them all."""
    job = code.load(code_id)
    label, root = job.get("label") or "", paths.campaign_root()
    for slug in sorted(os.listdir(root)) if label.startswith("improve-") and os.path.isdir(root) else []:
        if not label.startswith("improve-%s-" % slug):
            continue
        campaign = Campaign.open(root, slug)
        doc = load(_directory(campaign))
        if doc is None:
            continue
        aside = sorted(name for name in os.listdir(campaign.dir) if name.startswith(IMPROVE_DIR + "-"))
        entry = _entry_of(itertools.chain([doc], (load(os.path.join(campaign.dir, name)) for name in aside)), code_id)
        if entry is None:
            continue
        arm = _spec(doc["base"])
        return batch.speed_entry(code_id, slug, "speed-" + code_id, code.base_variant_id(job["tree"], job["flavour"]), arm.model_id, arm.engine, {**arm.options, "max_context": campaign.state["invariants"]["context"]},
                                 list(doc["workloads"]) if entry.get("reading") else explored_workloads(doc["workloads"]), config_patch=arm.config_patch, numerics=True)
    return None


# ------------------------------------------------------------------ the commands

@contextlib.contextmanager
def only_one(directory: str, slug: str):
    """Hold the loop's lock for the body of the `with`; ImproveError when another process runs the loop. The system lets it go however the process ends."""
    with open(os.path.join(directory, RUN_LOCK), "a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ImproveError("the loop of %s is run by another process: `scripts/overgear improve %s --stop` ends it after its step" % (slug, slug)) from None
        yield


def _directory(campaign: Campaign) -> str:
    return os.path.join(campaign.dir, IMPROVE_DIR)


def _write(directory: str, doc: dict) -> None:
    """The document of a loop that does not run, its text, and the arm that it begins with as a file (`START_FILE`)."""
    os.makedirs(directory, exist_ok=True)
    fsio.write_json(os.path.join(directory, START_FILE), {**doc["start"]["arm"], "workloads": doc["workloads"]})
    fsio.write_json(os.path.join(directory, IMPROVE_JSON), doc)
    fsio.write_text(os.path.join(directory, IMPROVE_MD), markdown(doc))


def _close_open(doc: dict, why: str) -> None:
    """Close the round that is open, if one is: its figures are beside what the loop stood at before."""
    if doc["rounds"] and not doc["rounds"][-1]["ended"]:
        doc["rounds"][-1].update(ended=_now(), rebuilt=True, why=why)


def _begin_at(doc: dict, start: arms.ArmSpec, origin: str) -> None:
    """The loop of the document begins at `start`: what the rounds that ended had kept is of another start. A round that is open goes on beside this one, and what it keeps is this start's."""
    holder = {"arm": dataclasses.asdict(start), "from": origin}
    doc.update(engine=start.engine, start=holder, start_rounds=sum(bool(round_["ended"]) for round_ in doc["rounds"]), base=copy.deepcopy(holder))


def submit(campaign: Campaign, config: dict, base_file: str | None, workloads: list | None, rules: dict, budget_minutes: float, recipe: bool = True) -> str:
    """The command `improve`: check everything that can be checked, write what the loop begins with (or lay what was asked for over the document that is there) and submit `improve-run`; return the job's id.

    A document that is there is gone on with: its base, its rounds and what was tried stay. Another base (`base_file`), other workloads or other rules close the round that is open, because its figures are of
    the ones before. `recipe` (false with `--no-recipe`) is what this call asks for, whatever the one before did: a round that has its plan keeps it, and the next ones are made so. Refused: a budget that is not
    positive, an intake that is not done, a phase of a series that is open (the loop's series would be counted among its own), a job of the campaign that runs, an adoption that has not come to its end, the campaign's own
    model as the driver, and a name that is no engine's (`findings.load_table`)."""
    if budget_minutes <= 0:
        raise ImproveError("the budget is a number of minutes above 0, not %g" % budget_minutes)
    handoff.refuse_own_driver(campaign, config, os.environ)
    explore._intake_done(campaign)
    for phase in SERIES_PHASES:
        if campaign.phase_status(phase) == "running":
            raise ImproveError("%s is running: the loop's series would be counted among its own; close it first (next: %s)" % (phase, campaign.next_step()))
    job = campaign.running_job()
    if job:
        raise ImproveError("job %s of the campaign runs: scripts/overgear wait %s %s" % (job, campaign.state["slug"], job))
    unfinished = campaign.unfinished_adoption()
    if unfinished:
        raise ImproveError("an adoption of the campaign is not at its end, and it says where the loop goes on from: %s" % unfinished)
    directory = _directory(campaign)
    doc = load(directory)
    if doc is None or base_file is not None:
        base, origin = base_arm(campaign, config, base_file)
    else:
        base, origin = _spec(doc["base"]), doc["base"]["from"]
    findings.load_table(base.engine)
    wanted = loop_workloads(campaign, workloads) if doc is None or workloads is not None else doc["workloads"]
    if doc is None:
        doc = fresh(campaign.state["slug"], base, origin, wanted, rules)
    else:
        changed = [what for what, new, old in (("another base", dataclasses.asdict(base), doc["base"]["arm"]), ("other workloads", wanted, doc["workloads"]), ("other rules", rules or doc["rules"], doc["rules"])) if new != old]
        if changed:  # the same arm again leaves the round open
            _close_open(doc, "%s was asked for while the round was open" % " and ".join(changed))
        if base_file is not None:
            _begin_at(doc, base, origin)
        doc.update(workloads=wanted, rules=rules or doc["rules"])
    doc["recipe"] = recipe
    _write(directory, doc)
    return jobs.submit(campaign, ["improve-run", campaign.state["slug"], "--budget-minutes", "%g" % budget_minutes])


def stop(campaign: Campaign) -> None:
    """Ask the loop that runs to end after its step. ImproveError when none does."""
    directory, slug = _directory(campaign), campaign.state["slug"]
    if os.path.isdir(directory):
        try:
            with only_one(directory, slug):
                pass
        except ImproveError:
            fsio.write_text(os.path.join(directory, STOP_FILE), _now() + "\n")
            return
    raise ImproveError("no loop of %s runs" % slug)


def run(campaign: Campaign, config: dict, budget_minutes: float, root: str = "/", note: Callable[[str], None] = print) -> dict:
    """The job `improve-run`: the loop of the campaign, from what its document says, until it ends; return the document."""
    directory, slug = _directory(campaign), campaign.state["slug"]
    doc = load(directory)
    if doc is None:
        raise ImproveError("%s has no loop to run: scripts/overgear improve %s" % (slug, slug))
    with only_one(directory, slug):
        for holder in [doc["base"]] + [round_["base"] for round_ in doc["rounds"][-1:] if not round_["ended"]]:
            holder["arm"] = dataclasses.asdict(_plain(_spec(holder), config))  # what the configuration took in since is the start's, not the arm's
        doc = Loop(directory, doc, Hands(campaign, config, doc["workloads"], root=root, note=note, rules=doc["rules"]), note=note).run(budget_minutes)
    kept = [name for round_ in won(doc) for name in _did(round_, round_["winner"]["cures"])]
    campaign.journal("improve", "%s\nkept: %s\nfile: %s" % (doc["runs"][-1]["why"], ", ".join(kept) or "nothing", os.path.join(directory, IMPROVE_MD)))
    return doc


ERRORS = tuple(dict.fromkeys(phases.ERRORS + (ImproveError,) + adopt.ERRORS + code.ERRORS + machine.ERRORS + findings.ERRORS + experts.ERRORS + explore.ERRORS + drafters.ERRORS + (scout.ScoutError,)))


def _cmd_improve(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    if args.stop:
        stop(campaign)
        print("the loop of %s ends after the step that it is making; `scripts/overgear improve %s` goes on from there" % (args.slug, args.slug))
        return 0
    job = submit(campaign, firemine_config.load(), args.base, phases.words(args.workloads), series.rule_overrides(args), args.budget_minutes, not args.no_recipe)
    print("file: %s" % os.path.join(_directory(campaign), IMPROVE_MD))
    jobs.announce(campaign, job)
    return 0


def _cmd_run(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    with jobs.sigterm_unwinds():  # a kill leaves the GPU lock and the reservation
        doc = run(campaign, firemine_config.load(), args.budget_minutes, root=args.root, note=_say)
    print("%s: %d rounds, the arm now: %s" % (args.slug, len(doc["rounds"]), doc["base"]["from"]))
    for number, step in enumerate(doc["next"], 1):
        print("%d. %s" % (number, step))
    print("file: %s" % os.path.join(_directory(campaign), IMPROVE_MD))
    print("next: %s" % campaign.next_step())
    return 0


def register(subparsers) -> None:
    text = "profile the engine, try the cures of what is slow, judge what helped in a series, and again until nothing is left to gain: one detached job (--stop ends it after its step)"
    command = cli.add_command(subparsers, "improve", text, cli.guarded(_cmd_improve, ERRORS))
    command.add_argument("slug")
    command.add_argument("--base", metavar="arm.json", help="the arm to begin with (default: where the loop was, else the arm that the campaign adopted, else the one that its confirm kept, else the baseline's)")
    command.add_argument("--workloads", help="what the loop judges on, comma-separated (default: u2,u5, the coding sessions when they are frozen, and w4 when the context holds it)")
    command.add_argument("--no-recipe", action="store_true", help="leave the recipes of the cookbook out: try what the profile asks for in its own order, nothing first because it won on another model and nothing left "
                                                                  "out because it lost on one (the next call without it listens to them again)")
    command.add_argument("--stop", action="store_true", help="end the loop that runs after the step that it is making")
    series.add_rule_option(command)
    run_ = cli.add_command(subparsers, "improve-run", "the job of `improve`: go on with the loop of the campaign from what IMPROVE.json says", cli.guarded(_cmd_run, ERRORS))
    run_.add_argument("slug")
    for parser in (command, run_):
        parser.add_argument("--budget-minutes", type=float, default=DEFAULT_BUDGET_MINUTES, help="no step begins after this many minutes of them (default %(default)g); the next call goes on")
    run_.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests
