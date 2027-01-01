"""Series: arms run one after the other in a few holds of the GPU, then judged by the frozen rules.

A series is a directory `<campaign>/series/<sid>/`:

- `SERIES.json`: `{"sid", "kind", "arms", "order", "compare"}`. `arms` are the `ArmSpec`s as objects, in run order; `order` is
  their names. Kind `abba` takes two arms A and B and runs `A1, B1, B2, A2` (each a copy of the spec, its name with a 1 or a 2);
  kind `sweep` runs the arms in the order given. `compare` lists what is judged: `{"old": [arm names], "new": [arm names],
  "workloads": [...], "targets": {workload: tok/s}}`, with a name of an abba arm written as the arms it stands for. A sweep may
  judge nothing (`compare` empty: the baseline measures, it compares no arm with another); its result then lists the numbers of
  its arms (`RESULT.md` section "Arms", `seriesresult.summary`).
- `RULES.json`, `RULES.lock`: the rules (rules.py), checked against the defaults' keys and kinds and frozen when the first arm starts.
- `progress.json`: `{"finished", "timing", "disturbed", "repeated", "running"}`. Written when the series starts, when an arm's engine starts
  and after every arm: the arms that have a result (a failed arm has one too, and so has an arm that was not run), when each ran (`{"start", "end", "failed"}`, epoch
  seconds; nothing for an arm that was not run), the quiet sample of an arm that ran on a machine that was not quiet, the arms whose first run was disturbed and put aside
  (`repeated`, `kept_run`: where it is, why, when it ran), and the engine that runs now (`running`:
  `{"arm", "pgid", "start_ticks"}`, or null between arms). A series has started if this file exists: `run` is for a series that has
  not, `resume` for one that has.
- `RUN.lock`: empty. `run` and `resume` hold a lock on it while they work, so that one process at a time runs the series; a second
  one is refused, not queued. The lock goes when the process ends, however it ends (SIGKILL too).
- `arms/<name>/`: what `arms.run_arm` writes. The state of the machine (`gate.GateError`: a card that is not free, an engine that an
  update of the system broke) stops the series, and the arm that met it has no result: a resume runs it. An arm that `run_arm` refuses
  before it starts an engine, for anything else but the invariants
  (the memory left cannot hold it, a draft K/V flag on a target that is not f16, a variable the adapter sets), is a failed arm: its
  `arm.json` says `failed` with the reason (`arms.write_refused`), the series goes on, and a resume does not run it
  again. An arm that breaks an invariant (`arms.InvariantError`: another model file, quantization or context, a file that changed)
  stops the series.
- `arms/<name>/disturbed/`: the first run of an arm that was run again, whole, with `DISTURBED.json` (why, and when it ran) beside its files (`run_again`). No verdict reads it.
- `RESULT.json` and `RESULT.md`: the verdicts, when every arm has a result (a result that is written is never written again: `resume` of a finished series returns it as it is),
  and for each arm the figures of the machine
  (`machine`: `arm.json`'s memory, KFD, GPU, CPU, drafter, guard and quiet figures), why it was disturbed (`why_disturbed`), its first run when it was run again (`repeated`) and the prompt reading (`seriesresult.prompt_reading`: the client's speed on the requests that read a long prompt
  cold, and the engine's own beside it where its log has one). Neither of these figures is a verdict; the verdict of the reads is a cell of a compare entry of its own, `<workload>.read`
  (`seriesresult.read_values`, `seriesresult._cell`).

`run` and `resume` run the arms in holds. A hold is one reservation of the GPU at the launcher and one take of the GPU lock; in
it the arms run one after the other, each after the card is free and the machine is quiet. Holds are cut only between groups
that were made to be compared back to back: an `abba` is one group of four arms, so it runs in one hold, however long
it takes (a hold that passes `max_hold_minutes` says so in the log), and a resume runs the arms that are left in one hold. The
arms of a `sweep` are groups of one: a hold ends when the arm that comes next would not fit before `max_hold_minutes` of the rules
(estimated from the arms that ran to the end), and holds of one arm each are made until there is an estimate. Between holds,
other jobs may take the lock. Two jobs never run arms at once: the second waits at the lock, which is taken before the reservation
(`hold_gpu`), and its job file says "waiting for the GPU lock".

An arm that was disturbed (the last paragraph says by what) takes the word of every comparison that it is in, whatever the other arms read. It is therefore run again at once, before the next arm, and
once (`run_again`; the rule `repeat_disturbed`): in the same hold, which a sweep's `max_hold_minutes` does not cut between the two, and after the same wait for the card and for a quiet machine that every
arm has. Only a reservation that was lost ends the hold there, and the arm is then the first of the next one. The second run has the arm's name and its place in every verdict, and the first is kept aside
and named, with its reasons, in the job's log, `progress.json`, `RESULT.json` and `RESULT.md`. A second run that is disturbed too stays, and so does the only one under a rule of 0. An arm that failed is
not run again, on a loud machine or not, except one whose engine the ROCm runtime aborted (`arms.runtime_aborted`): that fault strikes any engine on HIP at random and is no fault of the arm.

An arm that was disturbed in both of its runs met something that goes on: no other arm of the series is run again until one has run on a quiet machine, which shows that it has gone (`_ended`). An arm that
is disturbed before that keeps its one run. A program that holds the card or the processors for hours so costs a series one second run and not one for every arm, whether its arms are one comparison, many
(a screen: each knob is one) or none (a baseline).

An arm that failed, or that was disturbed and is not run again for one of these two reasons, makes every comparison that it is in "not evaluated", whatever the other arms of it read. The arms that are in
such comparisons only are therefore not run, neither for the first time nor again (`no_word_left`, asked after every arm and before the first of a resume): each gets an `arm.json` whose `failed` says
`refused before the engine started: not run: ...` with the arms that failed or were disturbed, no engine starts for it and no hold is taken. An arm whose engine never became ready does not count (the arm
after it tells a bad arm from a hung card: `_StartFailures`), and neither does one that was disturbed under a rule of 0. A series that judges nothing runs every arm.

An arm of which a part was in the PC's memory while the card had room for it (`seriesresult.off_card_arms`) has no word either, and takes that of its comparisons as an arm that failed does: it was slowed by where a buffer went and
not by its start. It is not run again, because the same start does the same: both new arms of two series did, on 2026-12-29, and one of the two called the change 41.6 % slower. An arm on a card that was full is judged.

Exit code of `series run` and `series resume`: 0 when finished and every verdict is evaluated and no arm failed or was disturbed;
3 when finished and RESULT.md is written but a verdict is "not evaluated" or an arm failed or was disturbed (a job that ends so is
recorded `failed`, exit code 3: the series did not crash, read RESULT.md); 1 when stopped by an error; 143 when killed by SIGTERM.

An interruption (Ctrl-C, SIGTERM, a kill, a reboot) leaves `progress.json` as it was after the last finished arm. A Ctrl-C or a
SIGTERM stops the engine of the arm on the way out, and `running` is cleared; a SIGKILL or a reboot cannot, and `running` still names
the engine. `resume` takes the series' `RUN.lock` (a series that is being run by a live process is refused), checks that the rules are
still the frozen ones, stops the engine that `running` names when it is still the process that was recorded (`gate.stop_leftover`),
takes over an arm that has a result and no note in `progress.json` (`_adopt`: with the times of its own file), and runs the arms that are missing, in the order of `SERIES.json`. A disturbed arm that was
the last to run and has not been run again is put aside first, and what a kill cut of that is finished (`_list_kept`: `arms/<name>/disturbed/` says whether an arm had its second run, so that it has one
whenever the process ended). A series frozen before a rule
existed is resumed under that rule's default (`rules.check`), and the journal and RESULT.md say which rules were taken so.

How the arms are judged when they have run, and what `RESULT.json` and `RESULT.md` say of them, is `overgear.seriesresult`.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from collections.abc import Callable, Collection, Iterator
from dataclasses import asdict, fields, replace
from datetime import datetime

from firemine import config as firemine_config
from overgear import arms, cli, fsio, gate, handoff, hours, jobs, launcher, paths, powerlog, rules, seriesresult, stats, workloads
from overgear.campaign import DROPPED, Campaign, CampaignError
from overgear.common import say as _say
from overgear.fsio import read_json as _read

KINDS = ("abba", "sweep")
# The file of a series' directory that its one running process holds a lock on, for as long as it runs.
RUN_LOCK = "RUN.lock"
# The directory of `series/` where `probe` keeps its arms (`overgear.probe`). It has no SERIES.json, which is what makes every listing of the series skip it, so no series
# may be named so: a series made there would have the probes among its arms.
PROBES_SID = "probes"
# The user unit that runs the launcher (docs/agent-guide.md, section 3; `Restart=on-failure`, `RestartSec=3`), how long a launcher that refuses the connection while that unit is on its
# way back is waited for before a hold is taken without it, and how often it is looked for. Seconds of a start that is not an hour of a series: a hold taken in the three seconds
# of a restart would measure with the GPU lock alone, and the driver's first request would load its model beside the series when the launcher is back (a value of the user's).
LAUNCHER_UNIT = "firemine-serve"
LAUNCHER_BACK_WAIT_S = 60.0
LAUNCHER_BACK_POLL_S = 1.0
# After an arm that failed, how long the memory that its dead engine held is waited for before the next arm starts (MemAvailable comes back over some seconds: on 2026-12-10 six
# arms were refused for it 36 to 57 s after a crash), how often it is looked at, and how far below what the failed arm started with it may stay: the page cache is never the
# same twice (the user's values).
MEMORY_RECOVER_WAIT_S = 120.0
MEMORY_RECOVER_POLL_S = 2.0
MEMORY_RECOVER_SLACK_GIB = 2.0
# How long a card that is not free (another engine, an engine of an interrupted arm) is waited for before the series stops.
CARD_WAIT_S = 300.0
CARD_POLL_S = 1.0
# How long a machine that is not quiet is waited for before the arm is labelled DISTURBED and run anyway; one sample takes
# QUIET_SECONDS.
QUIET_WAIT_S = 180.0
QUIET_SECONDS = 2.0
# What the user reads first after several engines in a row that did not start. The launcher's `stuck` alone is sure of it (`firemine.supervisor.CARD_STUCK`).
CARD_MAYBE_STUCK = "Forse la scheda video non risponde: riavvia il PC."
# The exit code of `series run` and `series resume` when the series is finished but a verdict is "not evaluated" or an arm
# failed or was disturbed.
NOT_EVALUATED_CODE = 3
EXIT_CODES = ("exit code 0: finished, every verdict evaluated (except a read cell, `<workload>.read`, the prompt reading: RESULT.md says when one was not, and nothing fails for it), "
              "no arm failed or disturbed. 3: finished too, RESULT.md is written, "
              "but a verdict is \"not evaluated\" or an arm failed or was disturbed; as a job it is recorded `failed` with exit code 3: "
              "read RESULT.md, the series did not crash. 1: stopped by an error (a message on stderr); `series resume` goes on. 143: stopped by SIGTERM.")

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SPEC_FIELDS = tuple(field.name for field in fields(arms.ArmSpec))
_ENTRY_KEYS = ("old", "new", "workloads", "targets")


class SeriesError(ValueError):
    pass


class DroppedError(SeriesError):
    """A series that was given up (`drop-series`): what no later turn changes, unlike the other `SeriesError`s, which say how the machine is. `batch` skips its entry."""


# ------------------------------------------------------------------ the arms of a series

def spec_from_dict(data: dict) -> arms.ArmSpec:
    """An `ArmSpec` from its JSON object. `name`, `model_id`, `engine` and `workloads` are needed; a field this program does
    not know is refused (a typo would otherwise be dropped silently)."""
    if not isinstance(data, dict):
        raise SeriesError("an arm is a JSON object, got %s" % type(data).__name__)
    unknown = sorted(set(data) - set(_SPEC_FIELDS))
    if unknown:
        raise SeriesError("arm %r: unknown field %s (the fields are %s)" % (data.get("name"), ", ".join(unknown), ", ".join(_SPEC_FIELDS)))
    where = "arm %r" % (data.get("name"),)
    for key in ("name", "model_id", "engine"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise SeriesError("%s: %s must be a non-empty string" % (where, key))
    options, env = data.get("options", {}), data.get("env", {})
    extra_argv, wanted = data.get("extra_argv", []), data.get("workloads")
    if not isinstance(options, dict):
        raise SeriesError("%s: options must be an object" % where)
    if not isinstance(env, dict):
        raise SeriesError("%s: env must be an object" % where)
    if not isinstance(extra_argv, list) or not all(isinstance(word, str) for word in extra_argv):
        raise SeriesError("%s: extra_argv must be a list of strings" % where)
    if not isinstance(wanted, list) or not wanted or not all(isinstance(name, str) for name in wanted):
        raise SeriesError("%s: workloads must be a non-empty list of workload names" % where)
    if not isinstance(data.get("sampled", False), bool):
        raise SeriesError("%s: sampled must be true or false" % where)
    if not isinstance(data.get("draft_route"), (dict, type(None))):
        raise SeriesError("%s: draft_route must be an object or null" % where)
    if not isinstance(data.get("config_patch"), (dict, type(None))):
        raise SeriesError("%s: config_patch must be an object or null" % where)
    if not isinstance(data.get("variant"), (str, type(None))):
        raise SeriesError("%s: variant must be a variant id or null" % where)
    return arms.ArmSpec(name=data["name"], model_id=data["model_id"], engine=data["engine"], options=options, extra_argv=extra_argv,
                        env=env, workloads=wanted, sampled=data.get("sampled", False), draft_route=data.get("draft_route"),
                        config_patch=data.get("config_patch"), variant=data.get("variant"))


def _check_arm(spec: arms.ArmSpec) -> None:
    """Refuse at `new` an arm that `arms.run_arm` would refuse hours into the run: its own check of the spec, and the names
    of its workloads."""
    try:
        arms.check_spec(spec)
    except arms.ArmError as error:
        raise SeriesError(str(error)) from None
    for name in spec.workloads:
        if name not in workloads.WORKLOADS:
            raise SeriesError("arm %r: unknown workload %r (the workloads are %s)" % (spec.name, name, ", ".join(workloads.WORKLOADS)))


def _copies(spec: arms.ArmSpec) -> list[arms.ArmSpec]:
    return [replace(copy.deepcopy(spec), name=spec.name + number) for number in ("1", "2")]


def _targets(number: int, entry: dict) -> dict:
    targets = entry.get("targets") or {}
    if not isinstance(targets, dict):
        raise SeriesError("compare %d: targets must be an object of workload -> tok/s" % number)
    for name, value in targets.items():
        if name not in entry["workloads"]:
            raise SeriesError("compare %d: target for %r, but the workloads compared are %s" % (number, name, ", ".join(entry["workloads"])))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise SeriesError("compare %d: target for %r must be a positive number, got %r" % (number, name, value))
    return dict(targets)


def _compare_entry(number: int, entry, names: dict, specs: dict) -> dict:
    """One compare entry with its arm names spelled out: `names` maps what a name may stand for to the arm names (an abba's A
    to A1 and A2). Every workload must be known and run by every arm of the entry."""
    if not isinstance(entry, dict):
        raise SeriesError("compare %d must be an object" % number)
    unknown = sorted(set(entry) - set(_ENTRY_KEYS))
    if unknown:
        raise SeriesError("compare %d: unknown key %s (the keys are %s)" % (number, ", ".join(unknown), ", ".join(_ENTRY_KEYS)))
    sides = {}
    for side in ("old", "new"):
        given = entry.get(side)
        if not isinstance(given, list) or not given or not all(isinstance(name, str) for name in given):
            raise SeriesError("compare %d: %s must name at least one arm" % (number, side))
        resolved = []
        for name in given:
            if name not in names:
                raise SeriesError("compare %d: unknown arm %r (the arms are %s)" % (number, name, ", ".join(names)))
            resolved += [arm for arm in names[name] if arm not in resolved]
        sides[side] = resolved
    both = [arm for arm in sides["old"] if arm in sides["new"]]
    if both:
        raise SeriesError("compare %d: arm %s is on both sides" % (number, both[0]))
    wanted = entry.get("workloads")
    if not isinstance(wanted, list) or not wanted or not all(isinstance(name, str) for name in wanted):
        raise SeriesError("compare %d: workloads must be a non-empty list of workload names" % number)
    for workload in wanted:
        if workload not in workloads.WORKLOADS:
            raise SeriesError("compare %d: unknown workload %r (the workloads are %s)" % (number, workload, ", ".join(workloads.WORKLOADS)))
        if workloads.WORKLOADS[workload].kind == workloads.PROBE:
            raise SeriesError("compare %d: workload %s is the exactness probe: it has no speed to judge, `overgear exact` compares its answers"
                              % (number, workload))
        for arm in sides["old"] + sides["new"]:
            if workload not in specs[arm].workloads:
                raise SeriesError("compare %d: arm %s does not run workload %s" % (number, arm, workload))
    return {"old": sides["old"], "new": sides["new"], "workloads": list(wanted), "targets": _targets(number, {**entry, "workloads": wanted})}


def _check_sid(sid: str) -> str:
    if not isinstance(sid, str) or not _NAME.fullmatch(sid):
        raise SeriesError("series name %r is not one directory name (letters, digits, '.', '_' and '-', not starting with a dot)" % (sid,))
    return sid


def series_file(campaign: Campaign, sid: str) -> str:
    return os.path.join(campaign.dir, "series", sid, "SERIES.json")


def load(campaign: Campaign, sid: str) -> dict:
    """SERIES.json of the series `sid` as it was made (`create`): sid, kind, arms, order, compare."""
    return _read(series_file(campaign, _check_sid(sid)))


def _plan(sid: str, kind: str, arm_specs: list, compare: list) -> tuple:
    """(specs by name, the order they run in, the compare entries with their arm names spelled out) of a series that
    `create` would make; SeriesError for what it refuses. Nothing is read from or written to the disk."""
    _check_sid(sid)
    if sid == PROBES_SID:
        raise SeriesError("series name %r is the directory of the exactness probes (`overgear probe`), which holds no series: another name" % sid)
    if kind not in KINDS:
        raise SeriesError("series kind %r: the kinds are %s" % (kind, ", ".join(KINDS)))
    for spec in arm_specs:
        _check_arm(spec)
    given = [spec.name for spec in arm_specs]
    for name in given:
        if given.count(name) > 1:
            raise SeriesError("arm name %r is used twice" % name)
    if kind == "abba":
        if len(arm_specs) != 2:
            raise SeriesError("an abba takes two arms (A and B), got %d" % len(arm_specs))
        first, second = (_copies(spec) for spec in arm_specs)
        specs, order = first + second, [first[0].name, second[0].name, second[1].name, first[1].name]
        names = {spec.name: [copy_.name for copy_ in copies] for spec, copies in zip(arm_specs, (first, second))}
    else:
        specs, order = list(arm_specs), given
        names = {}
    by_name = {spec.name: spec for spec in specs}
    names.update({name: [name] for name in by_name})
    if not isinstance(compare, list) or (kind == "abba" and not compare):  # only a sweep may judge nothing (the baseline)
        raise SeriesError("a series needs at least one compare entry: what is judged against what (only a sweep may judge nothing)")
    return by_name, order, [_compare_entry(number, entry, names, by_name) for number, entry in enumerate(compare, 1)]


def _model_arch(campaign: Campaign) -> str | None:
    """The GGUF architecture of the campaign's model, from `model.arch` of its `intake.json`; None for a campaign with no intake (skipped, or not done)."""
    try:
        with open(os.path.join(campaign.dir, "intake.json"), encoding="utf-8") as stream:
            arch = (json.load(stream).get("model") or {}).get("arch")
    except (OSError, ValueError, AttributeError):
        return None
    return arch if isinstance(arch, str) else None


def _check_brain_workloads(campaign: Campaign, arm_specs: list) -> None:
    """Refuse an arm of the campaign that names the brain's workload under the name of other models (`workloads.check_brain_workload`): its figures would be apart from those of its model."""
    arch = _model_arch(campaign)
    for spec in arm_specs:
        for name in spec.workloads:
            try:
                workloads.check_brain_workload(name, arch)
            except ValueError as error:
                raise SeriesError("arm %r: %s" % (spec.name, error)) from None


def check(campaign: Campaign, sid: str, kind: str, arm_specs: list, compare: list, rule_overrides: dict | None = None) -> None:
    """Raise SeriesError for everything `create` would refuse of this series, and RulesError for a `rule_overrides` that `rules.write`
    would refuse, and write nothing. A command that starts a phase for a series calls it first, so that a refusal leaves the phase
    as it was."""
    _check_brain_workloads(campaign, arm_specs)  # first: the sentence that names the right workload is more use than "not frozen"
    _plan(sid, kind, arm_specs, compare)
    rules.resolve(rule_overrides or {})
    directory = os.path.join(campaign.dir, "series", sid)
    if os.path.exists(directory):
        raise SeriesError("series %r exists: %s" % (sid, directory))


def create(campaign: Campaign, sid: str, kind: str, arm_specs: list, compare: list, rule_overrides: dict) -> str:
    """Make the series `sid` of the campaign: SERIES.json and RULES.json (the defaults with `rule_overrides`, not frozen yet).
    Returns `sid`. Everything is checked first; a refused series leaves no directory."""
    _check_brain_workloads(campaign, arm_specs)
    by_name, order, entries = _plan(sid, kind, arm_specs, compare)

    directory = os.path.join(campaign.dir, "series", sid)
    os.makedirs(os.path.dirname(directory), exist_ok=True)
    try:
        os.mkdir(directory)
    except FileExistsError:
        raise SeriesError("series %r exists: %s" % (sid, directory)) from None
    try:
        rules.write(os.path.join(directory, "RULES.json"), rule_overrides)
        fsio.write_json(series_file(campaign, sid), {"sid": sid, "kind": kind, "arms": [asdict(by_name[name]) for name in order],
                                                      "order": order, "compare": entries})
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    campaign.journal("series", "series %s created: %s of %d arms (%s)\n%s"
                     % (sid, kind, len(order), " ".join(order), series_file(campaign, sid)))
    return sid


# ------------------------------------------------------------------ run and resume

def _directory(campaign: Campaign, sid: str) -> str:
    directory = os.path.join(campaign.dir, "series", _check_sid(sid))
    if not os.path.isfile(os.path.join(directory, "SERIES.json")):
        raise SeriesError("no series %r in campaign %s: %s" % (sid, campaign.state["slug"], directory))
    return directory


def _estimate(progress: dict) -> float | None:
    """Seconds an arm takes, as the mean of the arms that ran to the end; None before any has. A failed arm stopped early
    (an engine that never became ready, one that died) and says nothing about how long an arm takes."""
    seconds = [moment["end"] - moment["start"] for moment in progress["timing"].values() if not moment["failed"]]
    return sum(seconds) / len(seconds) if seconds else None


def _save(directory: str, progress: dict) -> None:
    fsio.write_json(os.path.join(directory, "progress.json"), progress)


def wait_for_card(root: str, note) -> bool:
    """Return when the card holds less than `gate.FREE_VRAM_BYTES`: False when it did at the first look, True when it was waited for. Raise SeriesError after CARD_WAIT_S seconds, or when the
    card cannot be read (an engine that has just stopped gives its VRAM back a moment later). The GPU runs of `numerics` wait for it too."""
    deadline = time.monotonic() + CARD_WAIT_S
    told = False
    while True:
        try:
            used = gate.card(root)["vram_used"]
        except gate.GateError as error:
            raise SeriesError("cannot read the card: %s" % error) from None
        if used < gate.FREE_VRAM_BYTES:
            return told
        if time.monotonic() >= deadline:
            raise SeriesError("card not free after %g s: %.2f GB of VRAM in use. Another engine holds the GPU, or the engine of an "
                              "arm that was killed and that `progress.json` does not name still runs (`ps -eo pid,pgid,args` shows it): stop it by its "
                              "process group, then resume" % (CARD_WAIT_S, used / 1e9))
        if not told:
            note("waiting for the card to be free: %.2f GB of VRAM in use" % (used / 1e9))
            told = True
        time.sleep(CARD_POLL_S)


def _mem_available(root: str) -> int | None:
    """MemAvailable in bytes, None when it cannot be read."""
    try:
        return gate.meminfo(root)["mem_available"]
    except gate.GateError:
        return None


def wait_for_memory(root: str, wanted: int, note) -> None:
    """Return when MemAvailable is `wanted` bytes or more, or cannot be read, or `MEMORY_RECOVER_WAIT_S` seconds have passed (the arm then starts on the machine as it is, and
    `note` says so). The arm that failed gave back what its engine held, but the kernel returns it over some seconds, and an arm that the matrix judges in that time is refused for
    memory that is only on its way (`arms.row_findings`), or started on a machine that the guard then stops."""
    deadline = time.monotonic() + MEMORY_RECOVER_WAIT_S
    told = False
    while True:
        have = _mem_available(root)
        if have is None or have >= wanted:
            return
        if time.monotonic() >= deadline:
            note("MemAvailable is %.1f GiB after %g s, %.1f GiB below what the arm that failed started with: the next arm starts on the machine as it is"
                 % (have / gate.GIB, MEMORY_RECOVER_WAIT_S, (wanted - have) / gate.GIB))
            return
        if not told:
            note("waiting for the memory of the arm that failed to come back: MemAvailable is %.1f GiB, %.1f GiB are wanted (up to %g s)" % (have / gate.GIB, wanted / gate.GIB,
                                                                                                                                    MEMORY_RECOVER_WAIT_S))
            told = True
        time.sleep(MEMORY_RECOVER_POLL_S)


class _RamGate:
    """What a `run` or `resume` of a series keeps of the memory from one arm to the next. The matrix judges the RAM at the arm's start, on the MemAvailable of that moment, at a
    margin that its own error spans (across 95 resident arms the margin it predicted was off by -1.6 to +0.7 GiB, and six arms were refused 36 to 57 s after a crash that had not
    given its memory back yet), so the series makes that judgement once: the arms go on without it from the first that passes it (`memory`), which is the plan of the series
    (`phases.check_arms` judged every arm already), and the guard of each arm stops an engine that runs out of memory. An arm that was refused for it does not count as passed: the
    next is judged again. What the plan says of the card is judged for every arm: the card is free and was waited for before each, so it is no margin of some seconds. After an arm that failed, `wanted` is the MemAvailable it started with less `MEMORY_RECOVER_SLACK_GIB`, which the next arm waits for (`before`)."""

    def __init__(self):
        self.passed = False
        self.wanted: int | None = None

    @property
    def memory(self) -> bool | str:
        """What of the memory left the next arm is judged on (`arms.run_arm`'s `memory`): all of it until an arm has passed, then the card alone."""
        return arms.CARD if self.passed else True

    def before(self, root: str, note) -> None:
        """Wait for the memory of the arm that failed, once."""
        wanted, self.wanted = self.wanted, None
        if wanted is not None:
            wait_for_memory(root, wanted, note)

    def after(self, result: dict) -> None:
        """Take what `result` (the `arm.json` of the arm that ended) says: whether the arm got past the judgement of the memory (it was not refused before its engine started), and
        what the next arm waits for when this one failed."""
        refused = bool(result["failed"]) and result["failed"].startswith(arms.REFUSED_PREFIX)
        self.passed = self.passed or not refused
        started = (result.get("memory_start") or {}).get("mem_available")
        self.wanted = max(int(started - MEMORY_RECOVER_SLACK_GIB * gate.GIB), 0) if result["failed"] and not refused and started else None


def _wait_for_quiet(root: str, name: str, note) -> dict | None:
    """None when the machine is quiet (or cannot be sampled); else the last sample, after QUIET_WAIT_S seconds of waiting."""
    deadline = time.monotonic() + QUIET_WAIT_S
    told = False
    while True:
        try:
            sample = gate.quiet(root, seconds=QUIET_SECONDS)
        except gate.GateError as error:
            note("arm %s: cannot sample the machine (%s): going on without the quiet check" % (name, error))
            return None
        if sample["ok"]:
            return None
        if time.monotonic() >= deadline:
            note("arm %s: DISTURBED: the machine is not quiet after %g s (%s); it runs, and this run has no verdict"
                 % (name, QUIET_WAIT_S, json.dumps(sample)))
            return sample
        if not told:
            note("arm %s: waiting for a quiet machine (%s)" % (name, json.dumps(sample)))
            told = True


def _wait_for_machine(root: str, name: str, note) -> dict | None:
    """What `_wait_for_quiet` says of the machine of an arm that has waited for the card (`wait_for_card`). When another program took the card in those minutes, the samples were of that program and not of the
    machine that the arm will have: the card is waited for again, and after it a quiet machine. `arms.run_arm` looks at the card once more, right before its engine starts."""
    while True:
        sample = _wait_for_quiet(root, name, note)
        if not wait_for_card(root, note):
            return sample
        note("arm %s: another program took the card while a quiet machine was waited for: it has given it back, and a quiet machine is waited for again" % name)


def _run_arm(campaign: Campaign, directory: str, spec: arms.ArmSpec, position: str, progress: dict, config: dict, root: str,
             note, ram: _RamGate, hold: launcher.Hold | None = None) -> dict:
    """Judge the machine and run one arm under the lock; record the result in `progress.json` and return it.

    `ram` is what this run keeps of the memory from arm to arm (`_RamGate`): the arm waits for the memory of an arm that failed before it, and is judged on what the RAM
    left says only until an arm has passed that; the card is judged for every arm.

    `hold` is the reservation that the arm runs under (`hold_gpu` yields it): when the launcher no longer held it by the time the arm ended (`launcher.lost`: the arm ran
    beside whatever the launcher loaded for the next request), the arm is DISTURBED with that reason, in the job log and in `progress.json`, and so are its cells."""
    frozen = rules.check(os.path.join(directory, "RULES.json"))  # an edit since the first arm stops the series here, not at the verdict
    wait_for_card(root, note)
    ram.before(root, note)
    sample = _wait_for_machine(root, spec.name, note)
    if sample:
        progress["disturbed"][spec.name] = sample
        _save(directory, progress)
    elif progress["disturbed"].pop(spec.name, None):  # an earlier try of this arm was disturbed, this one is not
        _save(directory, progress)
    jobs.set_status("arm %s (%s)" % (spec.name, position))
    started = time.time()

    def engine_started(pgid: int, ticks: int) -> None:  # `arm.json` comes only when the arm ends: this is what a SIGKILL leaves to find
        progress["running"] = {"arm": spec.name, "pgid": pgid, "start_ticks": ticks}
        _save(directory, progress)

    try:
        try:
            result = arms.run_arm(spec, os.path.join(directory, "arms"), frozen, config, root=root, note=note,
                                  invariants=campaign.state["invariants"], on_start=engine_started, memory=ram.memory)
        except arms.ArmError as error:
            if isinstance(error, arms.InvariantError):
                raise  # the arm would break the contract: the series stops
            # the arm cannot be set up as the machine is now (the memory left, a flag that needs the adapter's K/V type): it is an arm that failed, with its
            # reason, and the series goes on; `arm.json` is what a resume looks for, so it is not tried again
            result = arms.write_refused(spec, os.path.join(directory, "arms"), str(error), note, root)
        ram.after(result)
    except BaseException:  # Ctrl-C, SIGTERM, an error: `arms.run_arm` has stopped its engine on the way out
        _forget_engine_if_gone(directory, progress)
        raise
    lost = launcher.confirm(hold)  # asked now: the renewal thread's own turn comes every 40 s, and a drop in the last of them would mark the next arm
    if lost:  # the reservation went while the arm ran: nothing it measured can be told apart from a run that shared the card
        note("arm %s: DISTURBED: %s" % (spec.name, lost))
        progress["disturbed"][spec.name] = seriesresult._disturbed_sample(lost, progress["disturbed"].get(spec.name))
    progress["finished"].append(spec.name)
    progress["timing"][spec.name] = {"start": started, "end": time.time(), "failed": bool(result["failed"])}
    progress["running"] = None  # the engine is stopped: the same save that lists the arm as finished says so
    _save(directory, progress)
    return result


def _forget_engine_if_gone(directory: str, progress: dict) -> None:
    """After an arm that ended in an exception: clear `running` when no process of the engine's group is alive. A group that still has
    one (a stop that failed) stays named, so that the next resume looks again."""
    entry = progress["running"]
    if entry is not None and not gate.group_alive(entry["pgid"]):
        progress["running"] = None
        _save(directory, progress)


def _status_note(note: Callable[[str], None]) -> Callable[[str], None]:
    """`note` that also writes the text into the job file's status: the job file and the log both say it, not only the log."""
    def say(text: str) -> None:
        jobs.set_status(text)
        note(text)

    return say


def command_line() -> str:
    """This process's overgear command as the hold's step when its caller gave no reason: `overgear adopt <slug> --arm B.json`. A person's flag (`powerlog.FLAG`) is not part of it: a command is one step
    with the flag and without it, so that a record of a power-off is matched by the plain command and cleared by the flagged one."""
    return " ".join(["overgear", *(word for word in sys.argv[1:] if word != powerlog.FLAG)])


@contextlib.contextmanager
def gpu_lock(note: Callable[[str], None], reason: str | None = None, campaign: str | None = None, reserved: contextlib.AbstractContextManager | None = None) -> Iterator[launcher.Hold | None]:
    """The GPU lock (`gate.gpu_lock` on `paths.gpu_lock_path()`) for the body of the `with`. Without `reserved` it is the lock alone, with no reservation at the launcher: for a command that makes the
    launcher's own engine serve a model (`launcher.load_model`, inside `launcher.guest`), which a reservation would refuse (503 `gpu_reserved`). `reserved` is the reservation that `hold_gpu` takes once it has the
    lock, and what it yields is yielded. The wait for the lock is said in `note` and in the job's status, and so is the lock once it is held.

    This is the one place that every GPU hold of overgear ends in (`hold_gpu` and `gpu_hold` take their lock through it), so it is where the load log is kept for the body
    (`powerlog.watching`, under `reason`, the step: the command line when the caller gave none, and the `campaign`'s name), where a step that the machine went off with is refused
    (`PowerOffError`, with the lock released: nothing was begun), and where the hold is counted in the hours of its campaign (`hours.counted`)."""
    step = reason or command_line()
    with gate.gpu_lock(paths.gpu_lock_path(), wait_note=_status_note(note)), reserved or contextlib.nullcontext() as rid:
        jobs.set_status("has the GPU lock")
        with powerlog.watching(step, campaign, note), hours.counted(step, campaign, note):
            yield rid


def _launcher_answers(url: str) -> bool:
    """Whether an HTTP server answers at the launcher's address (`launcher.launcher_url`), whatever it says: not whether it is the launcher. An open port is not
    enough: a launcher that is stopping no longer serves, but the kernel still accepts the connection, and the reservation asked for on it is cut. The question is
    the launcher's `/health`, without its body."""
    address = urllib.parse.urlsplit(url)
    connection = http.client.HTTPConnection(address.hostname, address.port, timeout=5)
    try:
        connection.request("HEAD", "/health")
        connection.getresponse()
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()
    return True


def _unit_state(unit: str) -> str | None:
    """The `ActiveState` of the user unit `unit` (`systemctl --user show`): `active`, `activating` (also the three seconds between a crash and the restart), `inactive`, `failed`...;
    None when systemd does not say (no systemctl, no such unit, no answer in five seconds)."""
    try:
        done = subprocess.run(["systemctl", "--user", "show", "--property=ActiveState", "--value", unit], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def wait_for_launcher(config: dict, note: Callable[[str], None]) -> None:
    """Return when the launcher answers, or when waiting is no use: its unit is not up or on its way (`LAUNCHER_UNIT` is not `active`, `activating` or `deactivating`, which is the first
    part of a restart, and becomes `inactive` when it was a stop: no unit, stopped on purpose, failed, or a launcher run by hand), or `LAUNCHER_BACK_WAIT_S` is over. A launcher that is there needs no wait. `reservation` takes "the connection is refused" for "no
    launcher" and measures with the GPU lock alone, and a launcher that the unit brings back a few seconds later loads the driver's next model beside the series (nothing holds the
    GPU for it): a restart is the one time that the launcher is not there and the machine's own launcher is coming back. A machine with no unit waits for nothing."""
    url = launcher.launcher_url(config)
    deadline = time.monotonic() + LAUNCHER_BACK_WAIT_S
    told = False
    while not _launcher_answers(url):
        if time.monotonic() >= deadline:
            return
        state = _unit_state(LAUNCHER_UNIT)
        if state not in ("active", "activating", "deactivating"):
            return
        if not told:
            note("the launcher does not answer and its unit %s is %s: waiting for it, up to %g s, so that the GPU is reserved at it and not held with the lock alone"
                 % (LAUNCHER_UNIT, state, LAUNCHER_BACK_WAIT_S))
            told = True
        time.sleep(LAUNCHER_BACK_POLL_S)


@contextlib.contextmanager
def hold_gpu(config: dict, reason: str, note: Callable[[str], None], on_busy: Callable[[str], None] | None = None, campaign: str | None = None) -> Iterator[launcher.Hold | None]:
    """Hold the GPU for the body of the `with`: the GPU lock, then the launcher's reservation, in that order, and yield the reservation (a `launcher.Hold`; None when
    there is no launcher and the lock alone holds the GPU). The reservation stops the launcher's engine, and while another process has the lock that engine may be what it measures. It refuses nothing: a caller that the model it stops could be driving (`gpu_hold`) refuses first, and the
    batch runner, which no model drives while it measures, holds the GPU for a whole turn with this and runs its series with `held=` the yielded reservation.

    The reservation is what tells the body that the launcher no longer holds the GPU for it (`launcher.lost`, `launcher.check_held`): a body whose work cannot be told
    apart from a measurement that shared the card asks it between its steps.

    A launcher that refuses the connection while its unit is coming back is waited for first (`wait_for_launcher`).

    `reason` is what the launcher shows for the reservation and `note` where the hand-over is said (also in the job file's status); it is the hold's **step** for the load log and for
    the record of a power-off (`powerlog`): a step that the machine went off with is refused here (`PowerOffError`) before the launcher is asked for anything, so that its engine is not
    stopped for a hold that will not be given. `campaign` is the name that the load log keeps beside the step.
    `on_busy(code)` is called once when the launcher is busy (default: say so); the lock's own wait is said the same way."""
    powerlog.guard(reason)
    with gpu_lock(note, reason, campaign, _reserved(config, reason, note, on_busy)) as rid:
        yield rid


@contextlib.contextmanager
def _reserved(config: dict, reason: str, note: Callable[[str], None], on_busy: Callable[[str], None] | None) -> Iterator[launcher.Hold | None]:
    """The launcher's part of `hold_gpu`, for a process that has the GPU lock."""
    say = _status_note(note)
    jobs.set_status("asking the launcher for the GPU")  # not the "arm A1 (1 of 4)" of the hold before
    wait_for_launcher(config, say)
    with launcher.reservation(launcher.launcher_url(config), "overgear", reason, note=note, api_key=config.get("api_key"),
                              on_busy=on_busy or (lambda code: say("waiting for the GPU (launcher: %s)" % code))) as rid:
        yield rid


@contextlib.contextmanager
def gpu_hold(campaign: Campaign, config: dict, reason: str, note: Callable[[str], None],
             on_busy: Callable[[str], None] | None = None) -> Iterator[launcher.Hold | None]:
    """`hold_gpu` after the refusal: `handoff.refuse_own_driver` (HandoffError) when the model that drives this process is the campaign's own,
    because its engine is what the reservation stops; nothing is asked of the launcher and no lock is taken then. Every GPU command of overgear
    but the batch runner holds the GPU through this. It yields what `hold_gpu` yields."""
    handoff.refuse_own_driver(campaign, config, os.environ)
    with hold_gpu(config, reason, note, on_busy, campaign.state["slug"]) as rid:
        yield rid


class _StartFailures:
    """The arms of one `run` or `resume`, in a row, whose engine never became ready (`arms.engine_start_failed`: it exited first, or was not ready in time, or another
    process answered on its port). An engine that does not start twice running, on a card that took the first one's model, is a hung GPU or a broken driver and not two bad
    arms: the series stops there and says so in the user's words, instead of spending an hour of the ready timeout on every arm that is left. The count (`max_start_failures` of the rules) is
    of this run: a series that was stopped here and is resumed tries again from none."""

    def __init__(self, limit: int, slug: str, sid: str):
        self.limit, self.slug, self.sid, self.failed = limit, slug, sid, []

    def after(self, name: str, result: dict) -> None:
        """Count the arm `name` that ended with `result`; SeriesError when `limit` arms in a row did not get an engine started."""
        if not arms.engine_start_failed(result["failed"]):
            self.failed = []  # an engine that started: the run of failures is over
            return
        self.failed.append((name, result["failed"]))
        if len(self.failed) >= self.limit:
            raise SeriesError("%s %d arms in a row did not get their engine started (%s), so no other arm is run on it now. `scripts/overgear series resume %s %s` runs the arms that are left "
                              "(it tries again from none; the rule `max_start_failures` is the count)"
                              % (CARD_MAYBE_STUCK, len(self.failed), "; ".join("%s: %s" % item for item in self.failed), self.slug, self.sid))


def no_word_left(entries: list, name: str, failed: dict[str, str | None], twice: dict[str, dict] | None = None, once: Collection[str] = (), away: Collection[str] = ()) -> str | None:
    """Why the arm `name` is not worth running, or None. `entries` is the `compare` of SERIES.json, `failed` the `failed` of every arm that has a result, `twice` has the arms that were disturbed in both of their
    runs (`run_again`), each with the sample of the second, `once` those that were disturbed and keep their one run (`_ended`), and `away` those that were off a card with room (`seriesresult.off_card_arms`). An arm that failed, was
    disturbed so or was off the card makes every cell of its entries "not evaluated" (`seriesresult._cell`), whatever their other arms read, so an arm that is in such entries only has no word left to give. None for an arm that is in no entry (a series that judges nothing has none). An arm
    whose engine never became ready (`arms.engine_start_failed`) does not count here: the arm after it tells a bad arm from a hung card (`_StartFailures`)."""
    twice = twice or {}
    theirs = [names for names in (entry["old"] + entry["new"] for entry in entries) if name in names]
    dead = [[arm for arm in names if arm in twice or arm in once or arm in away or failed.get(arm) and not arms.engine_start_failed(failed[arm]) and not arms.not_run(failed[arm])] for names in theirs]
    if not dead or not all(dead):
        return None
    broken = list(dict.fromkeys(arm for found in dead for arm in found))
    kept, off = [arm for arm in broken if arm in once], [arm for arm in broken if arm in away]
    died = [arm for arm in broken if arm not in twice and arm not in kept and arm not in off]
    why = ["%s failed" % (("arm %s" if len(died) == 1 else "arms %s") % ", ".join(died))] if died else []
    why += ["arm %s was disturbed twice%s" % (arm, " (%s)" % ", ".join(twice[arm]["why"]) if twice[arm].get("why") else "") for arm in broken if arm in twice]
    why += ["%s disturbed and not run again" % (("arm %s was" if len(kept) == 1 else "arms %s were") % ", ".join(kept))] if kept else []
    why += [("arm %s was not all on the card, which had room for it" if len(off) == 1 else "arms %s were not all on the card, which had room for them") % ", ".join(off)] if off else []
    return "%s, so no comparison of arm %s can be judged" % (" and ".join(why), name)


def _ended(directory: str, progress: dict, frozen: dict) -> tuple[dict, dict, dict, dict]:
    """How the arms that have a result ended, by their files, so that a run and the resume of one that was killed decide alike: `({arm: its `failed`}, {an arm that was disturbed in both of its runs: the sample of
    the second}, {an arm that was disturbed and keeps its one run: the sample of it}, {an arm of none of these that was off a card with room: what `seriesresult.off_card_arms` says of it})`. What disturbs an arm in both of its runs goes on, and it would double every arm of a screen, whose knobs are comparisons of
    their own: from there no arm that is disturbed is run again, until one has run on a quiet machine. An arm that failed says nothing about the machine."""
    results = {name: _read(os.path.join(directory, "arms", name, "arm.json")) for name in progress["finished"]}
    failed, disturbed = {name: arm["failed"] for name, arm in results.items()}, seriesresult.disturbed_arms(results, progress, frozen)
    twice, once, there = {}, {}, False
    for name in progress["finished"]:  # in the order in which they ran
        if failed[name]:
            continue
        if name not in disturbed:
            there = False
        elif name in progress["repeated"]:
            twice[name], there = disturbed[name], True
        elif there:
            once[name] = disturbed[name]
    return failed, twice, once, {name: says for name, says in seriesresult.off_card_arms(results).items() if not failed[name] and name not in twice and name not in once}


def _leave_out(directory: str, series: dict, specs: dict, todo: list, progress: dict, frozen: dict, note) -> list:
    """The arms of `todo` that are still worth running, for the first time or again (`run_again`). Each of the others (`no_word_left`, by how the arms before them `_ended`) gets its result here, one that says why it
    was not run (`arms.NOT_RUN`), and is `finished` with no `timing`. It is for good: with the last arm given up the series has its result. A caller that holds the GPU can run a series again that stopped for the
    machine, so in its hold `_hold` asks the machine first."""
    failed, twice, once, away = _ended(directory, progress, frozen)
    left = []
    for name in todo:
        why = no_word_left(series["compare"], name, failed, twice, once, away)
        if why is None:
            left.append(name)
            continue
        arms.write_refused(specs[name], os.path.join(directory, "arms"), arms.NOT_RUN + why, note)
        progress["finished"].append(name)
        _save(directory, progress)
    return left


def due_again(arm_dir: str, result: dict, sample: dict | None, frozen: dict) -> dict | None:
    """The sample that says why the arm whose run in `arm_dir` ended with `result` (its `arm.json`) is still to be run again, or None: the run was disturbed (`seriesresult.disturbed_arms`, by `sample`, what the caller saw of the
    machine before the arm or of its reservation, and by the arm's own record), it is the first of the arm, and the rules `frozen` have `repeat_disturbed`. Never for an arm that failed, on a loud machine or
    not: it has no figures for a reason of its own. One failure is not the arm's: the ROCm runtime aborted its engine (`arms.runtime_aborted`), and the arm is due as one that was disturbed."""
    if not frozen["repeat_disturbed"] or arms.kept_disturbed(arm_dir):
        return None
    if result["failed"]:
        return seriesresult._disturbed_sample(arms.RUNTIME_ABORT, sample) if arms.runtime_aborted(arm_dir) else None
    return seriesresult.disturbed_arms({result["name"]: result}, {"disturbed": {result["name"]: sample} if sample else {}}, frozen).get(result["name"])


def run_again(arm_dir: str, result: dict, sample: dict | None, frozen: dict, note, leave: tuple = (), asked: dict | None = None) -> bool:
    """Whether the arm whose run in `arm_dir` ended with `result` is run again (`due_again`). The run is then put aside whole (`arms.keep_disturbed`, with its reasons and its times; the entries `leave` stay), so that
    the second one takes the arm's name and its place in every verdict, and `note` says so. A series asks it after every arm (`_put_aside`), and an exploration after its one (`overgear.explore`), with what its
    command `asked`, which is kept with the reasons."""
    found = due_again(arm_dir, result, sample, frozen)
    if found is None:
        return False
    start, end = _times(os.path.join(arm_dir, "arm.json"), result)
    arms.keep_disturbed(arm_dir, {**found, "start": start, "end": end, **({"asked": asked} if asked else {})}, leave)
    note("arm %s: DISTURBED%s: it is run again, once; the run that was disturbed is kept in %s" % (result["name"], seriesresult._why_disturbed(found), os.path.join(arm_dir, arms.DISTURBED_DIR)))
    return True


def kept_run(arm_dir: str, within: str, leave: tuple = ()) -> dict | None:
    """What a file of the directory `within` says of the first run of the arm in `arm_dir`, when that was put aside (`run_again`): `{"kept": where it is, from `within`, "why": the reasons, "start", "end":
    when it ran, epoch seconds}`; None for an arm that has no such run. A move that a kill cut is finished here."""
    record = arms.kept_disturbed(arm_dir)
    if record is None:
        return None
    arms.keep_disturbed(arm_dir, record, leave)
    return {"kept": os.path.relpath(os.path.join(arm_dir, arms.DISTURBED_DIR), within), "why": record.get("why") or [], "start": record["start"], "end": record["end"]}


def _list_kept(directory: str, order: list, progress: dict) -> None:
    """Write in `progress.json` which arms had a first run that was put aside (`repeated`), as the arms' own directories say it, and nothing more of an arm whose second run has no result yet: the lines that it had
    were of the first. The directories decide, so that a process that ended at any moment between the arm and its repeat leaves one way to go on."""
    progress["repeated"] = {}
    for name in order:
        arm_dir = os.path.join(directory, "arms", name)
        kept = kept_run(arm_dir, directory)
        if kept is None:
            continue
        progress["repeated"][name] = kept
        if not os.path.exists(os.path.join(arm_dir, "arm.json")):
            progress["finished"] = [each for each in progress["finished"] if each != name]
            progress["timing"].pop(name, None)
            progress["disturbed"].pop(name, None)
    _save(directory, progress)


def _put_aside(directory: str, order: list, name: str, result: dict, progress: dict, frozen: dict, note) -> bool:
    """`run_again` for the arm `name` of the series, the last that ran, which ended with `result`; never while what disturbed an arm before it twice may still be there (`_ended`). True: it is an arm that has not
    run, and the next to run."""
    _, twice, once, _ = _ended(directory, progress, frozen)
    if name in once:
        note("arm %s: DISTURBED%s: it is not run again, because arm %s was disturbed in both of its runs and no arm has run on a quiet machine since" % (name, seriesresult._why_disturbed(once[name]), list(twice)[-1]))
        return False
    if not run_again(os.path.join(directory, "arms", name), result, progress["disturbed"].get(name), frozen, note):
        return False
    _list_kept(directory, order, progress)
    return True


def _hold(campaign: Campaign, sid: str, directory: str, specs: dict, todo: list, total: int, progress: dict, frozen: dict,
          config: dict, root: str, note, series: dict, held: bool | launcher.Hold, failures: _StartFailures, ram: _RamGate) -> list:
    """One hold: the reservation, the lock, and the arms of `todo`: all of them for an `abba` (one group, never cut), as many as
    fit in `max_hold_minutes` for a `sweep` (`series` is the SERIES.json). Returns the arms that are left to run. With `held` the caller holds the GPU already (the batch runner's turn):
    every arm of `todo` runs inside that hold, a sweep too, because the caller's turn is not this series' to cut. An arm that failed, was disturbed and is not run again or was off a card with room takes with it the arms that no comparison
    can be judged with any more (`_leave_out`, after every arm), so that no hold is taken for them. In the caller's hold, the one in which that arm ran or that of a later resume, they are given up here
    alone, and only once the reservation is seen to be held and the card to be free: else the series stops there, as it does before an arm that runs, and the batch runner can run it again
    (`batch.stale_arms`). An arm that was disturbed is run again before the next one (`_put_aside`): it is the first of the arms that are left, and no sweep's hold is cut between the two.

    A reservation that the launcher dropped while its holder lived (`launcher.lost`) ends the hold after the arm that ran under it, which is DISTURBED (`_run_arm`): the
    arms that are left, that one the first of them, run in a new reservation, which `_execute_alone` takes (the rest of an A-B-B-A is then two holds).
    A reservation that is lost before the first arm of a hold (the wait for the lock was long), or, in the caller's hold, before an arm, is `launcher.LauncherError`
    (`reservation_lost`): no arm runs under it, and the series stops; `resume` goes on. `failures` stops the series at the arm that makes `max_start_failures` in a row, and `ram`
    is the memory of the run (`_RamGate`)."""
    if held:
        rid = held if isinstance(held, launcher.Hold) else None  # a caller that holds the GPU hands its reservation over, so that a loss is seen; True: it does not
        while todo:
            launcher.check_held(rid)
            *_, away = _ended(directory, progress, frozen)
            if away or progress["repeated"] or any(moment["failed"] for moment in progress["timing"].values()):  # maybe for the machine, now or in an earlier turn: a series that stops can be run again, one with its result cannot
                wait_for_card(root, note)
                launcher.check_held(rid)  # the wait is up to minutes long, and the reservation may have been lost in it
            todo = _leave_out(directory, series, specs, todo, progress, frozen, note)
            if todo:
                name = todo[0]
                result = _run_arm(campaign, directory, specs[name], "%d of %d" % (len(progress["finished"]) + 1, total), progress, config, root, note, ram, rid)
                failures.after(name, result)
                if not _put_aside(directory, series["order"], name, result, progress, frozen, note):
                    todo = todo[1:]
        return todo
    cap = float(frozen["max_hold_minutes"]) * 60
    one_arm = _estimate(progress) is None
    with gpu_hold(campaign, config, "series %s of %s" % (sid, campaign.state["slug"]), note) as rid:
        launcher.check_held(rid)
        start = time.monotonic()
        while todo:
            name = todo[0]
            result = _run_arm(campaign, directory, specs[name], "%d of %d" % (len(progress["finished"]) + 1, total), progress, config,
                              root, note, ram, rid)
            failures.after(name, result)
            again = _put_aside(directory, series["order"], name, result, progress, frozen, note)
            if not again:
                todo = _leave_out(directory, series, specs, todo[1:], progress, frozen, note)
            if launcher.lost(rid):
                if todo:
                    note("the GPU reservation was lost: the hold ends after arm %s, and the %d arms that are left run in a new one" % (name, len(todo)))
                break
            if series["kind"] == "sweep" and not again and (one_arm or time.monotonic() - start + _estimate(progress) > cap):
                break
        if time.monotonic() - start > cap:
            note("hold of %.1f minutes passed max_hold_minutes (%g): an A-B-B-A is one hold, never cut"
                 % ((time.monotonic() - start) / 60, cap / 60))
    return todo


def _stop_leftover(campaign: Campaign, directory: str, progress: dict, note) -> None:
    """Stop the engine that an earlier run of this series left running (`progress["running"]`) and forget it.

    A run killed with SIGKILL, or by a reboot, cannot stop the engine of its arm; the engine has a session of its own and goes on
    holding the card. It is stopped only when its process group id still names the process that was recorded
    (`gate.stop_leftover`). What was found is printed and written in DIARIO.md. The engine is a real process: the machine's /proc
    is read, not the `root` of the gates."""
    entry = progress["running"]
    if entry is None:
        return
    text = "leftover %s: %s" % (entry["arm"], gate.stop_leftover(entry, grace_s=arms.KILL_GRACE_S))
    note(text)
    campaign.journal("series", text)
    progress["running"] = None
    _save(directory, progress)


def _times(path: str, arm: dict) -> tuple[float, float]:
    """When the arm of the `arm.json` at `path` ran, by its own file, in epoch seconds: its `started` and the time at which the file was written, which is also the start of an arm that started no engine (it was
    refused)."""
    ended = os.path.getmtime(path)
    return datetime.fromisoformat(arm["started"]).timestamp() if arm.get("started") else ended, ended


def _adopt(directory: str, order: list, progress: dict, note) -> None:
    """Take over the arms that have a result and no note in `progress.json` (the process ended between the two). When such an arm ran is read from its own file (`_times`, by which `batch.stale_arms` goes too),
    so that its wait for the arms that run now is judged like any other (`seriesresult._apart`). What was to be asked of the launcher when it ended, whether
    the GPU was still reserved (`_run_arm`), can no longer be: `taken_over` of its timing says so, and so do the job log and the result (`seriesresult.arm_notes`). An arm that was not run
    (`_leave_out`) is only listed: it has no times, and nothing was to be asked."""
    changed = False
    for name in order:
        path = os.path.join(directory, "arms", name, "arm.json")
        if name not in progress["finished"] and os.path.exists(path):
            arm = _read(path)
            started, ended = _times(path, arm)
            progress["finished"].append(name)
            changed = True
            if not arms.not_run(arm["failed"]):
                progress["timing"][name] = {"start": started, "end": ended, "failed": bool(arm["failed"]), "taken_over": True}
                note("arm %s has a result that progress.json did not list: taken over, not run again; %s" % (name, seriesresult.NOT_ASKED))
    if changed:
        _save(directory, progress)


@contextlib.contextmanager
def _one_runner(directory: str, sid: str, slug: str) -> Iterator[None]:
    """Hold the series' `RUN.lock` for the body of the `with`, or raise SeriesError when another process holds it.

    A second `run` or `resume` of a series that is being run would otherwise stop the engine of the live run as a leftover
    (`progress.json` names it). The lock is a `flock`: the system releases it when the process ends, killed with SIGKILL too, so
    the engine of a killed run is found by the next resume. Nothing else is looked at or written before the lock is held."""
    with open(os.path.join(directory, RUN_LOCK), "a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SeriesError("series %s is being run by another process: wait for its job (`scripts/overgear next %s` names it)"
                              % (sid, slug)) from None
        yield  # closing the file at the end of the block releases the lock


def _refuse_dropped(directory: str, sid: str) -> None:
    """DroppedError (a SeriesError) for a series that was given up (`Campaign.drop_series` wrote its DROPPED.json): `next` no longer asks for it and a decision no longer waits for it, so a `run` or a
    `resume` of it by hand would make arms that nothing reads. The reason is the one that was written down. Nothing else is looked at or written before this."""
    path = os.path.join(directory, DROPPED)
    if not os.path.exists(path):
        return
    try:
        reason = _read(path)["reason"]
    except (OSError, ValueError, KeyError, TypeError):
        reason = "its %s cannot be read" % DROPPED
    raise DroppedError("series %s was dropped: %s" % (sid, reason))


def _execute(campaign: Campaign, sid: str, config: dict, root: str, note, resuming: bool, held: bool | launcher.Hold) -> dict:
    directory = _directory(campaign, sid)
    _refuse_dropped(directory, sid)
    with _one_runner(directory, sid, campaign.state["slug"]):
        return _execute_alone(campaign, sid, directory, config, root, note, resuming, held)


def _written_result(directory: str) -> dict | None:
    """The RESULT.json of a series whose result is written (RESULT.json and RESULT.md both there), as it is on disk; None when the result is not written yet or was left
    half written, in which case it is made from the arms. A change of the verdict rule, of a default or of a code that reads the arms must not rewrite what an earlier run
    judged: `adopt` cites the newest series by its RESULT.json, and a word that moved after the fact would move with it."""
    json_path, text_path = os.path.join(directory, "RESULT.json"), os.path.join(directory, "RESULT.md")
    if not (os.path.exists(json_path) and os.path.exists(text_path)):
        return None
    return _read(json_path)


def _execute_alone(campaign: Campaign, sid: str, directory: str, config: dict, root: str, note, resuming: bool, held: bool | launcher.Hold) -> dict:
    slug = campaign.state["slug"]
    series = _read(os.path.join(directory, "SERIES.json"))
    rules_path = os.path.join(directory, "RULES.json")
    progress_path = os.path.join(directory, "progress.json")
    started = os.path.exists(progress_path)
    if resuming and not started:
        raise SeriesError("series %s is not started: run it with `scripts/overgear series run %s %s`" % (sid, slug, sid))
    if started and not resuming:
        raise SeriesError("series %s already started: continue it with `scripts/overgear series resume %s %s`" % (sid, slug, sid))
    if resuming:
        written = _written_result(directory)
        if written is not None:  # a result is not written over: the verdict of the code and the rules of that day stays what it was
            note("series %s is finished: its RESULT.json is returned as it is" % sid)
            return written
    # a run that its own model drives changes nothing: no frozen rules, no progress.json, no journal line, no leftover stop (`gpu_hold`
    # checks again for the commands that hold the GPU without a series)
    handoff.refuse_own_driver(campaign, config, os.environ)
    if not resuming:
        rules.freeze(rules_path)
        _save(directory, {"finished": [], "timing": {}, "disturbed": {}, "repeated": {}, "running": None})
    frozen = rules.check(rules_path)  # before the GPU is asked for: RulesError with both hashes if the rules were edited
    progress = _read(progress_path)
    specs = {entry["name"]: spec_from_dict(entry) for entry in series["arms"]}
    order = series["order"]
    _list_kept(directory, order, progress)
    _adopt(directory, order, progress, note)
    last = next((name for name in reversed(progress["finished"]) if name in progress["timing"]), None)
    if last:  # the process may have ended between the arm and its repeat. Of an arm that others have followed the moment is past
        _put_aside(directory, order, last, _read(os.path.join(directory, "arms", last, "arm.json")), progress, frozen, note)
    todo = [name for name in order if name not in progress["finished"]]
    if not held:  # before the GPU is asked for: with nothing left to run it is not. In a caller's hold `_hold` gives arms up, once it has asked the machine
        todo = _leave_out(directory, series, specs, todo, progress, frozen, note)
    campaign.journal("series", "series %s %s: %d of %d arms to run (%s)"
                     % (sid, "resumed" if resuming else "started", len(todo), len(order), " ".join(todo)))
    added = rules.added_later(rules_path)
    if resuming and added:  # the series was frozen before these rules existed: they are the defaults of today, and the journal says so
        campaign.journal("series", "series %s resumed under rules it was frozen without, taken from today's defaults: %s" % (sid, ", ".join(added)))
    if not resuming:  # every rule that is not the default is written down once, when the rules are frozen
        campaign.journal("series", "series %s rules frozen (sha256 %s), differing from the defaults: %s"
                         % (sid, _read(os.path.join(directory, "RULES.lock"))["sha256"], rules.describe(rules.differences(frozen))))
    try:
        _stop_leftover(campaign, directory, progress, note)  # before the GPU is asked for: the engine it names holds the card
        failures, ram = _StartFailures(frozen["max_start_failures"], slug, sid), _RamGate()
        while todo:
            todo = _hold(campaign, sid, directory, specs, todo, len(order), progress, frozen, config, root, note, series, held, failures, ram)
        result = seriesresult._result(directory, series, progress)
    except BaseException as error:
        reason = type(error).__name__ + (": %s" % error if str(error) else "")
        campaign.journal("series", "series %s stopped after %d of %d arms: %s" % (sid, len(progress["finished"]), len(order), reason))
        raise
    campaign.journal("series", "series %s finished: %s\n%s" % (sid, os.path.join(directory, "RESULT.md"), "\n".join(seriesresult.summary(result))))
    return result


def run(campaign: Campaign, sid: str, config: dict, root: str = "/", note=print, held: bool | launcher.Hold = False) -> dict:
    """Freeze the rules, run every arm of the series in holds, write RESULT.json and RESULT.md, and return the result.

    `config` is the launcher's configuration (`firemine.config.load`), `root` the root of the sysfs and procfs the gates read,
    `note` where progress lines go. With `held` the caller holds the GPU (`hold_gpu`): every arm runs inside that hold, which this series
    neither asks the launcher for nor takes the lock of (it would wait for its caller's own), and a sweep is not cut by `max_hold_minutes`. `held` may be the
    reservation that `hold_gpu` yielded: the series then sees when the launcher no longer holds it (an arm that ran after that is DISTURBED, and the next one is not
    started: `launcher.LauncherError`, `reservation_lost`), which a caller that passes `True` leaves to itself.
    Raises SeriesError for a series that was dropped (`drop-series`), for a series that has started (use `resume`), when the card does not
    become free, when `max_start_failures` arms in a row did not get their engine started, and for what `arms.run_arm` refuses as an invariant (`arms.InvariantError`;
    any other refusal of an arm is a failed arm, `arms.write_refused`); RulesError when the rules were edited after the first arm. `gate.GateError` when an arm
    cannot run for the state of the machine (a card that cannot be read, an engine that an update of the system broke: `arms.EngineBroken`): that arm and those
    after it have no result, and `resume` runs them."""
    return _execute(campaign, sid, config, root, note, resuming=False, held=held)


def resume(campaign: Campaign, sid: str, config: dict, root: str = "/", note=print, held: bool | launcher.Hold = False) -> dict:
    """Run the arms that `progress.json` does not list, in the order of SERIES.json, under the rules as frozen (`rules.check`),
    and write the result. The GPU is not asked for when none of them is left to run (`no_word_left`). An engine that `progress.json` names as running, left by a run that was killed, is stopped first
    (`gate.stop_leftover`). A series that is finished (its RESULT.json and RESULT.md are written) is not touched: its result is returned as it is on disk, with no rules
    checked, no journal line and no file written. `held` is as for `run`."""
    return _execute(campaign, sid, config, root, note, resuming=True, held=held)


# ------------------------------------------------------------------ commands

ERRORS = (SeriesError, CampaignError, rules.RulesError, firemine_config.ConfigError, arms.ArmError, launcher.LauncherError, gate.GateError,
          jobs.JobError, handoff.HandoffError)


def spec_file(path: str, wanted: list, replace_workloads: bool = False) -> arms.ArmSpec:
    """The arm in the JSON file `path` (the fields of an `ArmSpec`), run on `wanted` workloads; a file that names other
    workloads is refused, so they are given in one place. The commands that make an A-B-B-A (`series new`, `confirm`) read their arms so.
    With `replace_workloads` the file's own `workloads` are replaced by `wanted` instead (`profile`: the base arm may be a file that
    was made for another series, and the workloads of the profile are its own option)."""
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except OSError as error:
        raise SeriesError("cannot read %s: %s" % (path, error.strerror or error)) from None
    except ValueError as error:
        raise SeriesError("%s is not valid JSON: %s" % (path, error)) from None
    if isinstance(data, dict) and "workloads" in data and data["workloads"] != wanted and not replace_workloads:
        raise SeriesError("%s names workloads %s, --workloads says %s: give them in one place" % (path, data["workloads"], wanted))
    return spec_from_dict({**data, "workloads": wanted} if isinstance(data, dict) else data)


def parse_targets(given: list) -> dict:
    """{workload: tok/s} from `--target w=value` words."""
    targets = {}
    for text in given:
        name, separator, value = text.partition("=")
        if not separator or not name:
            raise SeriesError("--target takes w=value (for example u2=100), got %r" % text)
        try:
            targets[name] = float(value)
        except ValueError:
            raise SeriesError("--target %s: %r is not a number" % (name, value)) from None
    return targets


def add_rule_option(parser) -> None:
    """The `--rule key=value` option of the commands that make a series (`series new`, `baseline`, `profile`, `screen`, `confirm`), of `numerics`, of `duel` and of `quality`."""
    parser.add_argument("--rule", action="append", default=[], metavar="key=value",
                        help="a rule of this series other than its default, for example runs=3, guard.mem_available_min_gib=4 or "
                             "targets.u2=100 (RULES.md lists the rules); every one is logged in DIARIO.md (and in RESULT.md for a series, "
                             "in DUEL.md for a duel, in QUALITY.md for the quality phase)")


def rule_overrides(args) -> dict:
    """The overrides of the `--rule` words of `args` (RulesError for a word that is not key=value)."""
    return rules.parse_overrides(args.rule)


def _cmd_new(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    wanted = [name for name in args.workloads.split(",") if name]
    old, new = (spec_file(path, wanted) for path in args.abba)
    compare = [{"old": [old.name], "new": [new.name], "workloads": wanted, "targets": parse_targets(args.target)}]
    sid = create(campaign, args.sid, "abba", [old, new], compare, rule_overrides(args))
    path = series_file(campaign, sid)
    print("created series %s: abba of %s (old) and %s (new), order %s" % (sid, old.name, new.name, " ".join(_read(path)["order"])))
    print("file: %s" % path)
    print("rules: %s (frozen when the first arm starts; set with --rule, or edit the file now: it is checked and logged when it is frozen)"
          % os.path.join(os.path.dirname(path), "RULES.json"))
    print("next: scripts/overgear run %s -- series run %s %s" % (args.slug, args.slug, args.sid))
    return 0


def _cmd_run(args, resuming: bool) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    with jobs.sigterm_unwinds():  # a kill (the end of a tool call's time) stops the engine and lets go of the lock like Ctrl-C
        result = (resume if resuming else run)(campaign, args.sid, firemine_config.load(), root=args.root, note=_say)
    print("series %s finished: %s" % (args.sid, os.path.join(campaign.dir, "series", args.sid, "RESULT.md")))
    for line in seriesresult.summary(result):
        print(line)
    print("next: %s" % Campaign.open(paths.campaign_root(), args.slug).next_step())  # as the dossier is now, not as it was when this job started
    # A read cell that could not be judged is said in the lines above and does not fail the job: the cold read of `w4` is one request an arm, and the driver pauses it often (50 of 59
    # real arms of strata-q4), so a series whose decode was judged would be recorded as failed for a reading nobody asked of it.
    unevaluated = [cell["word"] for entry in result["compare"] for name, cell in entry.items() if cell["word"].startswith("not evaluated") and not name.endswith(stats.READ_SUFFIX)]
    broken = [name for name, arm in result["arms"].items() if arm["failed"] or arm["disturbed"]]
    return NOT_EVALUATED_CODE if unevaluated or broken else 0


def _cmd_series(args) -> int:
    if args.series_command == "new":
        return _cmd_new(args)
    return _cmd_run(args, resuming=args.series_command == "resume")


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "series", "A-B-B-A and sweep series: new, run, resume", cli.guarded(_cmd_series, ERRORS))
    actions = group.add_subparsers(dest="series_command", metavar="ACTION", required=True)

    new = actions.add_parser("new", help="make an A-B-B-A series of two arms", description="make an A-B-B-A series of two arms")
    new.add_argument("slug")
    new.add_argument("sid", help="the name of the series")
    new.add_argument("--abba", nargs=2, required=True, metavar=("A.json", "B.json"),
                     help="the old arm and the new arm, as JSON objects with the fields of an ArmSpec (not its workloads)")
    new.add_argument("--workloads", required=True, help="comma-separated workloads both arms run and the series judges (w1,w2,w4,w5,u2,u5)")
    new.add_argument("--target", action="append", default=[], metavar="w=value", help="tok/s the new arms should reach on a workload")
    add_rule_option(new)

    for name, text in (("run", "freeze the rules and run every arm of a series that has not started"),
                       ("resume", "run the arms of a started series that have no result, under the frozen rules")):
        action = actions.add_parser(name, help=text, description=text, epilog=EXIT_CODES, formatter_class=argparse.RawDescriptionHelpFormatter)
        action.add_argument("slug")
        action.add_argument("sid")
        action.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests
