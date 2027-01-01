"""The hours of the GPU that a campaign took, by phase.

Every GPU hold of overgear ends in `series.gpu_lock`, which enters `counted` once it has the lock. At its end the hold is an entry of the **ledger** of its campaign, the key `hours` of `stato.json`:
`{"started", "minutes", "phase", "part", "step", "job", "cut"}`. Neither a wait for the lock nor a step that `powerlog.guard` refuses is an entry. What the batch runner does for a campaign inside the hold of its
turn is counted by the runner, which enters `counted` around it. Nothing here fails a hold: a ledger that cannot be written is one line of the job's log.

- `place` says what a hold was for: a phase of the campaign, `improve` (its loop) or `by hand`, and the part of it. It reads the **step** of the hold (`series s3 of <slug>`, what the load log calls it) and the command of
  the job that held it. `JOB_PHASES` is the one table of the kinds of work that are no series: a command that begins to hold the card has its line there, and until then it is `by hand` under its own name.
- A hold is of the campaign that it names, else of the one whose job it is, else of none (`_dossier`). A duel, a batch and an exam are of none.
- The ledger lacks a hold that was killed or that the machine went off with, because its process wrote nothing at its end, and what was held before the ledger existed. `entries` takes both from the load logs
  (`powerlog.holds`), and from the job files of before the load log, whole. A hold of the load log that has no end is **cut**, and lasts to its last line of figures, unless it runs now.
- `by_phase` adds the entries up (the `phase_minutes` of a recipe, `overgear.cookbook`), and `by_arm` says which arms the minutes of each row of the report went to, by the arms' own records: how many ran, how long
  a whole one took, and which ones a rule of overgear spared. Minutes follow the speed of the model: only the arms say whether a campaign took fewer of them because less was run.
- `write` puts into the ledger what only the load logs had, because the logs of `powerlog.KEEP_LOGS` boots are kept, and writes `ORE.md`: one campaign, or two beside each other. The command `hours` calls it, and so
  does an upgrade that ends, for each of its campaigns (`overgear.upgrade`).

`series` and `duel` end in importing this module, so it imports neither, and nothing that imports one of them, but inside a function."""

from __future__ import annotations

import contextlib
import glob
import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta

from overgear import cli, fsio, gate, paths, powerlog
from overgear.campaign import ENV_JOB, PHASES, SERIES_PHASES, Campaign, CampaignError
from overgear.common import now as _now
from overgear.powerlog import _moment

REPORT_FILE = "ORE.md"
DUELS_DIR = "duels"  # `overgear.duel`'s, which this module cannot import
IMPROVE, BY_HAND = "improve", "by hand"
ORDER = (*PHASES, IMPROVE, BY_HAND)
# The kinds of work that are no series, and the phase of each: the first word of the step, or the command of the job without its `-run`. A kind that is not here is `by hand`.
JOB_PHASES = {"refusals": "quality", "drafters-vocab": "drafters", "numerics": "numerics", "ncnumerics": "numerics", "adopt": "adopt", "improve": IMPROVE,
              "explore": BY_HAND, "same": BY_HAND, "kernel": BY_HAND, "probe": BY_HAND, "experts": BY_HAND}
# The parts of the loop, by how the step begins. Any other is `other`: the loop also takes holds that name no step of its own (`overgear machine` for the figures of this boot, and its own command line while
# `drafters.make_list` runs).
LOOP_PARTS = ((r"(nc)?numerics of |series \S+-exact of ", "proof"), (r"series \S+-profile of ", "profile"), (r"series \S+-pair(-\d+)? of ", "pair"), (r"series \S+-(bundle|best) of ", "series"),
              (r"overgear explore ", "explorations"), (r"overgear experts trace |overgear improve simulate ", "search"), (r"overgear improve build ", "build"),
              (r"overgear improve of \S+: which series ran this start", "planning"))
# A step that is the loop's whoever holds it: a command of `improve`, and the names that a round gives to its series and explorations (`improve-r2-pair`).
_LOOP = re.compile(r"overgear improve(-run)? |(series|overgear \S+( \S+)?) improve-r\d+-\S+ of ")
_SERIES = re.compile(r"series (\S+) of ")
_AGAIN = re.compile(r"screen-[a-z0-9]+")  # the series that `screen --again <word>` adds to the phase
# The steps that are of no campaign, whatever name comes with them: `series.gpu_hold` gives the name of a duel as a campaign's, and a duel may be called what a campaign is called.
_OF_NONE = ("duel ", "batch ", "exams ")
# A hold of the load log and an entry of the ledger with the same step are one hold when they began this many seconds apart or less.
SAME_HOLD_S = 60
# What the report calls an arm that a rule of overgear spared: one that its series did not run (`arms.not_run`); one that was ended before its last workload (`explore.far_worse`) or that reads one workload where the
# others of its series read more (`profile.COUNTS`); and the values that the screen did not try, because the recipe of earlier campaigns left them out or because the loop had tried their knob (`screen --without`).
NOT_RUN, CUT_SHORT, BY_RECIPE, BY_LOOP = SPARED = ("not run", "cut short", "left out by the recipe", "left to the loop")
_clock = time.monotonic  # the tests put another in its place


class HoursError(ValueError):
    pass


ERRORS = (HoursError, CampaignError, OSError)


# ------------------------------------------------------------------ what a hold is for

def _kind(step: str) -> str:
    """The kind of work of a step that is no series: `numerics of <slug>`, `overgear explore <name> of <slug>` and `overgear refusals-run <slug>` are `numerics`, `explore` and `refusals`."""
    return (step.removeprefix("overgear").split() or [""])[0].removesuffix("-run")


def place(step: str, command: str | None) -> tuple[str, str]:
    """`(phase, part)` of the hold `step`, held by a job whose command is `command` (the first word of its argv; None when there is no job, or its file is gone: the step says it alone). What an `improve-run`
    holds is of the loop, with the part that `LOOP_PARTS` says. A series of a phase is its phase's, and any other is a `confirm`, whose part is the series. The part of `by hand` is the kind of work.
    There is no step that this refuses."""
    if command == "improve-run" or _LOOP.match(step):
        return IMPROVE, next((part for begins, part in LOOP_PARTS if re.match(begins, step)), "other")
    series = _SERIES.match(step)
    if series:
        sid = series[1]
        phase = "screen" if _AGAIN.fullmatch(sid) else sid if sid in SERIES_PHASES else "confirm"
        return phase, sid if phase == "confirm" else "-"
    phase = JOB_PHASES.get(_kind(step), BY_HAND)
    return phase, _kind(step) or "-" if phase == BY_HAND else "-"


def _step_of(argv: list) -> str:
    """The step of the hold that a job with this command line makes."""
    return "series %s of %s" % (argv[3], argv[2]) if argv[0] == "series" else "overgear " + " ".join(map(str, argv))


def phase_of_job(argv) -> str | None:
    """The phase of a job by its command line: `series run|resume <slug> <sid>`, or a command that `JOB_PHASES` knows. None for a job of no phase: a batch, which counts what it does for a campaign itself, and
    `series new`, which holds nothing."""
    if not isinstance(argv, list) or not argv:
        return None
    known = len(argv) >= 4 and argv[1] in ("run", "resume") if argv[0] == "series" else _kind(str(argv[0])) in JOB_PHASES
    return place(_step_of(argv), argv[0])[0] if known else None


# ------------------------------------------------------------------ the ledger

def _dossier(step: str, slug: str | None, job_file: str | None) -> str | None:
    """The directory of the campaign that a hold is of: the one that the hold names (`slug`), else the one that has its job (`<dossier>/jobs/<id>.json`), None when neither is a campaign and for a step of `_OF_NONE`."""
    if step.startswith(_OF_NONE):
        return None
    for directory in (slug and os.path.join(paths.campaign_root(), slug), job_file and os.path.dirname(os.path.dirname(job_file))):
        if directory and os.path.isfile(os.path.join(directory, "stato.json")):
            return directory
    return None


def _job(path: str | None) -> dict:
    """What a job file says, {} with no job and for a file that is gone or cannot be read."""
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as stream:
            job = json.load(stream)
    except (OSError, ValueError):
        return {}
    return job if isinstance(job, dict) else {}


def _entry(directory: str, step: str, job_file: str | None, started: str, minutes: float, cut: bool = False) -> dict:
    """The entry of a hold in the ledger of the dossier `directory`. The job is named when it is that campaign's: the `j1` of a batch is not the `j1` of the campaign whose series the batch runs."""
    argv = _job(job_file).get("argv")
    phase, part = place(step, argv[0] if argv else None)
    own = job_file is not None and os.path.dirname(job_file) == os.path.join(directory, "jobs")
    return {"started": started, "minutes": round(minutes, 3), "phase": phase, "part": part, "step": step, "job": os.path.basename(job_file).removesuffix(".json") if own else None, "cut": cut}


@contextlib.contextmanager
def counted(step: str, slug: str | None, note: Callable[[str], object]) -> Iterator[None]:
    """Add the body of the `with`, a hold of the GPU, to the ledger of its campaign (`_dossier`: `slug`, else the job that this process is) when it ends, with an exception or not. It takes the minutes of the
    monotonic clock. It fails nothing: what stops the entry is said once through `note`, with the minutes, and the body's own exception goes on."""
    started, before = _now(), _clock()
    try:
        yield
    finally:
        minutes = (_clock() - before) / 60
        try:
            job_file = os.environ.get(ENV_JOB)
            directory = _dossier(step, slug, job_file)
            if directory is not None:
                Campaign.open(*os.path.split(directory)).add_hold(_entry(directory, step, job_file, started, minutes))
        except Exception as error:  # the hold is a measurement, the ledger is an account of it
            with contextlib.suppress(Exception):  # a disk that is full takes no line of the job's log either
                note("the hours of the campaign lack this hold (%s: %s): %.1f minutes of `%s`" % (type(error).__name__, " ".join(str(error).split()), minutes, step))


# ------------------------------------------------------------------ what the ledger lacks

def _lasted(begin: str | None, end: str | None) -> float:
    """The minutes between two times, 0 when one of them is none (a hold that was cut before its first line of figures)."""
    first, last = _moment(begin), _moment(end)
    return 0.0 if first is None or last is None else max((last - first).total_seconds() / 60, 0.0)


def _logged() -> list:
    """Every hold of the load logs (`powerlog.holds`), each with two more facts: `now`, whether it runs now, and `minutes`. The hold that runs now is the last of this boot's log, has no end, and its process
    lives; any other that has no end was cut, and lasts to its last line of figures."""
    boot = powerlog.boot_id()
    found = []
    for path in sorted(glob.glob(os.path.join(glob.escape(powerlog.power_dir()), "*.log"))):
        holds = powerlog.holds(path)
        for hold in holds:
            hold["now"] = hold["ended"] is None and hold is holds[-1] and boot is not None and os.path.basename(path) == powerlog.short(boot) + ".log" and gate.alive(hold["pid"])
            hold["minutes"] = _lasted(hold["at"], hold["ended"] or (_now() if hold["now"] else hold["last_time"]))
        found += holds
    return found


def _holds_of(directory: str, logged: list) -> list:
    return [hold for hold in logged if _dossier(hold["step"], hold["campaign"], hold["job"]) == directory]


def _lacking(directory: str, ledger: list, logged: list) -> list:
    """The entries of the holds of the load logs that are over and that the ledger lacks. A hold is there when an entry has its step and began within `SAME_HOLD_S` of it, one for one and the nearest first: a
    loop holds the same step twice in a minute (`planning`)."""
    over = [_entry(directory, hold["step"], hold["job"], hold["at"], hold["minutes"], cut=hold["ended"] is None) for hold in _holds_of(directory, logged) if not hold["now"]]
    near = sorted((apart, at, number) for at, hold in enumerate(over) for number, entry in enumerate(ledger) if entry["step"] == hold["step"]
                  and (apart := abs((_moment(entry["started"]) - _moment(hold["started"])).total_seconds())) <= SAME_HOLD_S)
    there, taken = set(), set()
    for _, at, number in near:
        if at not in there and number not in taken:
            there.add(at)
            taken.add(number)
    return [hold for at, hold in enumerate(over) if at not in there]


def _whole_jobs(directory: str) -> list:
    """The jobs of a dossier that ran before the load log, whole, by their start: nothing says when each held the card. They are the ones whose file names no boot (`jobs.submit` writes `boot_id` since the
    load log is kept). A job that names its boot and has no hold in the logs or in the ledger held no GPU: it took what another had made, or ended in its CPU reference."""
    found = []
    for path in glob.glob(os.path.join(glob.escape(directory), "jobs", "*.json")):
        job = _job(path)
        if "boot_id" not in job and _moment(job.get("started")) and _moment(job.get("finished")):
            found.append((path, job))
    return sorted(found, key=lambda each: _moment(each[1]["started"]))


def entries(campaign: Campaign, logged: list | None = None) -> list:
    """Every hold of the campaign that is over, as the entries of the ledger: the ledger, then the holds of the load logs that it lacks, then the jobs of before the load log. It writes nothing. `logged` is what
    `_logged` gave when it was asked already; it is asked before the ledger is read, so that a hold that ends between the two is found in the ledger."""
    logged = _logged() if logged is None else logged
    ledger = Campaign.open(*os.path.split(campaign.dir)).state["hours"]
    return [*ledger, *_lacking(campaign.dir, ledger, logged),
            *(_entry(campaign.dir, _step_of(job["argv"]), path, job["started"], _lasted(job["started"], job["finished"])) for path, job in _whole_jobs(campaign.dir) if phase_of_job(job.get("argv")))]


def _sum(found: list) -> float:
    return sum(entry["minutes"] for entry in found)


def by_phase(found: list) -> dict[str, float]:
    """`{phase: minutes}` of the entries, in the order of `ORDER`, to a tenth; a phase with no entry is left out."""
    phases = {entry["phase"] for entry in found}
    return {phase: round(_sum([entry for entry in found if entry["phase"] == phase]), 1) for phase in ORDER if phase in phases}


# ------------------------------------------------------------------ the arms

ASIDE = ("failed", "disturbed", "off-card", "moved")  # why the loop put a series aside (`improve.Hands._aside`), in the name that it has since then: the step of its hold keeps the first one
_ASIDE = re.compile(r"-(?:%s)-\d+$" % "|".join(ASIDE))


def _arms(campaign: Campaign) -> Iterator[dict]:
    """Every arm of the dossier that has a record, the first run of one that was run again too: `named`, the words of the step of its hold that can say whose it is (its series, also as it was called before the loop put it
    aside, else its own name, for a probe and an exploration), `started` (None for one whose engine never started), `ended` (None when no `progress.json` of a series says it), `spared` (a word of `SPARED`, or None) and `whole`, whether it ended well with every
    workload asked."""
    from overgear import arms, profile, series  # here: they end in importing this module

    for places in (("series", "*", "arms", "*"), ("explore", "*")):
        for run in ((), (arms.DISTURBED_DIR,)):
            for path in sorted(glob.glob(os.path.join(glob.escape(campaign.dir), *places, *run, "arm.json"))):
                names = os.path.relpath(path, campaign.dir).split(os.sep)
                record, short = campaign._read_json(*names), False
                if record is None:
                    continue
                if names[0] == "series" and names[3].endswith("-" + profile.COUNTS):
                    asked = {arm["name"]: len(arm["workloads"]) for arm in (campaign._read_json("series", names[1], "SERIES.json") or {"arms": []})["arms"]}
                    short = asked.get(names[3], 0) < max(asked.values(), default=0)
                short = short or bool(record.get("stopped"))
                times = ((campaign._read_json("series", names[1], "progress.json") or {}).get("timing") or {}).get(names[3]) if names[0] == "series" and not run else None
                failed = record.get("failed")
                named = names[3] if names[:2] == ["series", series.PROBES_SID] else names[1]
                yield {"named": {named, _ASIDE.sub("", named)} if names[0] == "series" else {named}, "started": _moment(record.get("started")),
                       "ended": datetime.fromtimestamp(times["end"]).astimezone() if times else None,
                       "spared": NOT_RUN if arms.not_run(failed) else CUT_SHORT if short else None, "whole": not failed and not short}


def _left_out(campaign: Campaign) -> Counter:
    """How many values the campaign's screen did not try, by the word of `SPARED` that says why, in the plans of all its series (`overgear.screen`), or in that of a screen with nothing left to try, which made none. A plan
    names the knobs that were left to the loop and not their values: these are the ones that the catalog of now has for its base, as the screen would have made arms of them."""
    from overgear import arms, knobs  # here: as in `_arms`

    intake, recipe, loop = campaign._read_json("intake.json") or {}, set(), set()
    for path in glob.glob(os.path.join(glob.escape(campaign.dir), "screen", "CANDIDATES*.json")):
        plan = campaign._read_json("screen", os.path.basename(path)) or {}
        recipe |= {(item["knob"], item["value"]) for item in plan.get("by_recipe") or []}
        if plan.get("without"):
            base = arms.ArmSpec(name="base", workloads=[], **plan["base"])
            for found in knobs.load():
                if found["id"] in plan["without"] and knobs.applicable(found, base.engine, intake, plan["row"]) is None:
                    with contextlib.suppress(knobs.KnobError):  # a knob that the row cannot resolve makes no arm in a screen either
                        loop |= {(found["id"], spec.name) for spec in knobs.arm_specs(base, found, plan["row"])}
    return +Counter({BY_RECIPE: len(recipe), BY_LOOP: len(loop)})


def by_arm(campaign: Campaign, found: list) -> dict[tuple[str, str], dict]:
    """What the arms of the campaign took of the entries `found`, by row of the report: `{(phase, part): {"arms", "whole", "minutes", "spared"}}`, with how many arms ran, how many of them ran whole in a hold that was not
    cut, the minutes of these, and a Counter of `SPARED`. A row that ran no arm by its nature (a count of refusals, a numerics) is not here. That of the screen is here with no hold too: what was left out of it
    can be all that there was to try.

    An arm is of the hold whose step names it and in which it started. One that ran in a hold that nobody knows is of none: its minutes are in no row either. A hold is shared out by the starts of its arms: each lasts to
    the start of the next, the first from the beginning of the hold, so that the waits before an arm are an arm's too. The last one lasts to its own end when that is known: what follows it is an arm that was stopped, which
    has no record. Else it lasts to the end of the hold."""
    begins = [_moment(entry["started"]) for entry in found]
    ends = [begin + timedelta(minutes=entry["minutes"]) for begin, entry in zip(begins, found)]
    rows: dict = {}
    ran: dict = {}  # the number of a hold: the arms that started in it

    def row(phase: str, part: str) -> dict:
        return rows.setdefault((phase, part), {"arms": 0, "whole": 0, "minutes": 0.0, "spared": Counter()})

    for arm in _arms(campaign):
        holds = [number for number, entry in enumerate(found) if arm["named"] & set(entry["step"].split()) and (arm["started"] is None or begins[number] <= arm["started"] <= ends[number])]
        if holds:
            mine = row(found[holds[0]]["phase"], found[holds[0]]["part"])
            mine["spared"].update([arm["spared"]] if arm["spared"] else [])
            if arm["started"]:
                mine["arms"] += 1
                ran.setdefault(holds[0], []).append(arm)
    for number, held in ran.items():
        held.sort(key=lambda arm: arm["started"])
        marks = [begins[number], *(arm["started"] for arm in held[1:]), min(held[-1]["ended"] or ends[number], ends[number])]
        for arm, begin, end in zip(held, marks, marks[1:]):
            if arm["whole"] and not found[number]["cut"]:
                mine = row(found[number]["phase"], found[number]["part"])
                mine["whole"] += 1
                mine["minutes"] += (end - begin).total_seconds() / 60
    left_out = _left_out(campaign)
    if left_out:
        row("screen", "-")["spared"].update(left_out)
    return rows


# ------------------------------------------------------------------ the report

def _duels(campaign: Campaign, logged: list) -> list:
    """What the report says of each duel that the campaign's `QUALITY.json` cites: its holds in the load logs and its jobs of before them. The logs of `powerlog.KEEP_LOGS` boots are kept and a duel has no
    ledger, so the minutes of an old one may not be known."""
    quality = campaign._read_json("quality", "QUALITY.json")
    said = []
    for name in dict.fromkeys(duel["name"] for duel in (quality or {}).get("duels") or []):
        minutes = [hold["minutes"] for hold in logged if hold["step"] == "duel " + name]
        minutes += [_lasted(job["started"], job["finished"]) for _, job in _whole_jobs(os.path.join(paths.campaign_root(), DUELS_DIR, name))]
        said.append("duel %s, %s" % (name, "%.1f minutes" % sum(minutes) if minutes else "minutes not known"))
    return said


def _spared(spared: Counter) -> str:
    return ", ".join("%d %s" % (spared[word], word) for word in SPARED if spared[word]) or "0"


def _all(arms: dict) -> tuple[int, str]:
    """How many arms ran in all the rows of `by_arm`, and what was spared in them."""
    return sum(row["arms"] for row in arms.values()), _spared(sum((row["spared"] for row in arms.values()), Counter()))


def _each(row: dict) -> float:
    """The minutes of a whole arm of a row of `by_arm`, 0 when none ran whole."""
    return row["minutes"] / row["whole"] if row["whole"] else 0.0


def _arm_cells(row: dict) -> tuple[str, str, str]:
    """How many arms, the minutes of a whole one and what was spared, as the tables say them."""
    return "%d" % row["arms"], "%.1f" % _each(row) if row["whole"] else "-", _spared(row["spared"])


def _signed(minutes: float) -> str:
    return "%+.1f" % (round(minutes, 1) + 0.0)  # what rounds to zero has no minus


def _split(own: dict, other: dict, difference: float) -> tuple[float, float, float]:
    """The `difference` of the minutes of a row in two campaigns, in three parts that add up to it: what comes from how many arms ran whole, at the minutes of an arm of the other campaign; what comes from how long one
    took; and the rest, which is of the arms that did not run whole and of the holds that were cut. When one of the two ran no whole arm there is no length to compare, and what the other's took is of how many."""
    if own["whole"] and other["whole"]:
        many, long = (own["whole"] - other["whole"]) * _each(other), own["whole"] * (_each(own) - _each(other))
    else:
        many, long = own["minutes"] - other["minutes"], 0.0
    return many, long, difference - many - long


def _arms_against(slug: str, against: str, rows: list, arms: dict, their_arms: dict) -> list[str]:
    """The table of the arms of two campaigns beside each other, with where the difference of each row comes from (`_split`), and the line of the rows that ran no arm. [] when neither campaign has an arm."""
    none = {"arms": 0, "whole": 0, "minutes": 0.0, "spared": Counter()}
    lines, without, totals = [], [], [0.0, 0.0, 0.0]
    for phase, part, _, minutes, other in rows:
        if (phase, part) not in arms and (phase, part) not in their_arms:
            without.append("%s %s" % (phase if part == "-" else "%s (%s)" % (phase, part), _signed(minutes - other)))
            continue
        both = arms.get((phase, part), none), their_arms.get((phase, part), none)
        split = _split(*both, minutes - other)
        lines.append("| %s | %s | %s | %s |" % (phase, part, " | ".join("%s against %s" % cells for cells in zip(*map(_arm_cells, both))), " | ".join(map(_signed, split))))
        totals = [total + more for total, more in zip(totals, split)]
    if not lines:
        return []
    (ran, spared), (they_ran, they_spared) = _all(arms), _all(their_arms)
    return ["", "The arms of %s against those of %s, and what the difference of the minutes comes from: how many arms ran whole, how long one took, and the rest, which is of the arms that did not." % (slug, against), "",
            "| phase | part | arms | minutes per arm | spared | how many | how long | the rest |", "|---|---|---|---|---|---:|---:|---:|", *lines,
            "| **total** | | %d against %d | | %s against %s | %s |" % (ran, they_ran, spared, they_spared, " | ".join(map(_signed, totals))),
            *(["", "No arm ran in the rest of the difference: %s." % ", ".join(without)] if without else [])]


def report(slug: str, mine: list, arms: dict, duels: list, against: str | None = None, theirs: list | None = None, their_arms: dict | None = None) -> str:
    """The text of `ORE.md`: the line for the user, in Italian; the table, a row for each part of a phase with the longest part of each phase first, with its `arms` (`by_arm`), and beside it, with `against`, the
    minutes `theirs` of that campaign and the difference; the phases that only one of the two ran; the arms of the two (`_arms_against`); the duels."""
    theirs, their_arms = theirs or [], their_arms or {}
    parts: dict = {key: ([], []) for key in [*arms, *their_arms]}  # (phase, part): its entries, and those of the other campaign; a screen that had nothing to try has none
    for which, found in enumerate((mine, theirs)):
        for entry in found:
            parts.setdefault((entry["phase"], entry["part"]), ([], []))[which].append(entry)
    rows = sorted(((phase, part, own, _sum(own), _sum(other)) for (phase, part), (own, other) in parts.items()), key=lambda row: (ORDER.index(row[0]), -row[3], -row[4], row[1]))
    total, other_total = _sum(mine), _sum(theirs)

    def share(minutes: float) -> str:
        return "%.0f %%" % (100 * minutes / total if total else 0)

    lines = ["Nessuna ora di GPU: questa campagna non ha ancora tenuto la scheda."]
    if mine:
        phase, part, _, longest, _ = max(rows, key=lambda row: row[3])
        lines = ["In tutto %s ore di GPU; la voce più lunga è %s, %s." % (("%.1f" % (total / 60)).replace(".", ","), phase if part == "-" else "%s (%s)" % (phase, part), share(longest))]
    if rows:
        lines += ["", "| phase | part | holds | minutes | share | arms | minutes per arm | spared |" + (" %s | difference |" % against if against else ""), "|---|---|---:|---:|---:|---:|---:|---|" + ("---:|---:|" if against else "")]
        for phase, part, own, minutes, other in rows:
            cut, ran = sum(entry["cut"] for entry in own), arms.get((phase, part))
            lines.append("| %s | %s | %d%s | %.1f | %s | %s |" % (phase, part, len(own), " (%d cut)" % cut if cut else "", minutes, share(minutes), " | ".join(_arm_cells(ran) if ran else ("-", "-", "-")))
                         + (" %.1f | %s |" % (other, _signed(minutes - other)) if against else ""))
        lines.append("| **total** | | %d | %.1f | | %s | | %s |" % (len(mine), total, *(_all(arms) if arms else ("-", "-")))
                     + (" %.1f | %s |" % (other_total, _signed(total - other_total)) if against else ""))
    if against:
        here, there = ({entry["phase"] for entry in found} for found in (mine, theirs))
        alone = ["Only %s ran: %s." % (name, ", ".join(phase for phase in ORDER if phase in phases)) for name, phases in ((slug, here - there), (against, there - here)) if phases]
        lines += ["", " ".join(alone)] if alone else []
        lines += _arms_against(slug, against, rows, arms, their_arms)
    if duels:
        lines += ["", "Not in the total, because other campaigns may cite them too: %s." % "; ".join(duels)]
    return "\n".join(lines) + "\n"


def write(campaign: Campaign, against: Campaign | None = None, logged: list | None = None) -> tuple[str, str]:
    """Add to the ledger of the campaign the holds that only the load logs had, and write its `ORE.md`, beside the campaign `against` when it is given, which is only read. Returns the path and the text. `logged`: as
    for `entries`."""
    logged = _logged() if logged is None else logged
    with campaign._transaction():  # one for all of them: two processes at once must not both add a hold
        campaign.state["hours"] += _lacking(campaign.dir, campaign.state["hours"], logged)
    mine, theirs = entries(campaign, logged), entries(against, logged) if against else []
    beside = (against.state["slug"], theirs, by_arm(against, theirs)) if against else ()
    path, text = os.path.join(campaign.dir, REPORT_FILE), report(campaign.state["slug"], mine, by_arm(campaign, mine), _duels(campaign, logged), *beside)
    fsio.write_text(path, text)
    return path, text


def _cmd_hours(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    if args.against == args.slug:
        raise HoursError("%s cannot be compared with itself; name another campaign after --against" % args.slug)
    other = Campaign.open(paths.campaign_root(), args.against) if args.against else None
    logged = _logged()
    path, text = write(campaign, other, logged)
    print(text, end="")
    for hold in _holds_of(campaign.dir, logged):
        if hold["now"]:  # not in the file, which is read when it no longer is so
            print("now: `%s` holds the GPU since %s, %.1f minutes: not in the table" % (hold["step"], hold["at"], hold["minutes"]))
    print("file: %s" % path)
    return 0


def register(subparsers) -> None:
    parser = cli.add_command(subparsers, "hours", "the hours of the GPU that a campaign took, by phase and by arm, from every hold: writes and prints ORE.md of its dossier", cli.guarded(_cmd_hours, ERRORS))
    parser.add_argument("slug")
    parser.add_argument("--against", metavar="SLUG", help="another campaign, whose minutes and the difference are beside each row, and whose arms are beside these ones")
