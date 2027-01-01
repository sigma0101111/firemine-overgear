"""`upgrade --continue`: the upgrades go on by themselves after a restart, and what they wait for is asked for again.

A timer of the user's session runs the command three minutes after each start of the PC and at two every night (`scripts/overgear-continue.timer`), and `overgear resume` ends with the same (`go_on`). It starts one job
at most, does not wait for it, and starts none while an upgrade is at work: one is made at a time.

**An upgrade whose runner is gone** (`running` in its record, and nobody there) is taken up, the newest one alone. A runner ends without writing how when the PC restarts or goes off, or when it is killed. `_judge`
says which: a clock limit that is missing is waited for; one power-off is let go by the program while the limits are in force, for one start, as the user's `Riprova una volta` does; a second one within a day is his to
allow, and so is the first when nobody can say whether the limits are there; a runner that ended twice at one step, with the PC running all the while, is a step that fails.

**An upgrade that waits** is tried at the pace of `upgrade.PACE`, one at a time, the one tried longest ago, and never beside one that is being made, asks or was paused.

What the user stopped stays stopped: an upgrade that `<lab>/PAUSED.json` names (one that waited when he pressed `Ferma` is there too), one whose pause no runner has seen yet, and those that are `paused`, `asks` or have
ended. Only upgrades are taken up here: a job file of another boot that says `running` proves nothing, and the loops and the batches of a night are not this command's.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from overgear import batch, jobs, powerlog, upgrade, upgradeengines, upgradereport

WAIT_RETRY_H = 20  # what is tried once a day is not tried again before this: the hour of the night's run is not the same to the second


def go_on(config: dict, note: Callable[[str], None] = print) -> int:
    """Take up the upgrade whose runner is gone, try one that waits, or have a model tried whose works check judged nothing; with how many it did something, 0 or 1. `note` gets the sentence that he was told, or that says what is tried. The caller holds `pause.only_one`, so
    that no press starts or stops anything meanwhile. The old boots are looked at first (`powerlog.examine`): after a start of the PC this is the first command of overgear."""
    powerlog.examine()
    every, stopped, records = upgrade._every(), jobs.paused()["upgrades"], []
    if any(map(_at_work, every)):
        return 0
    for made in every:
        with contextlib.suppress(upgrade.UpgradeError):  # nobody can say what that one is
            records.append((made, made.read()))
    running = [made for made, doc in records if doc["state"] == "running"]
    if running:
        his = running[-1].state["slug"] in stopped or os.path.exists(os.path.join(running[-1].dir, upgrade.PAUSE_FILE))
        return 0 if his else _take_up(running[-1], config, note)
    waiting = [(made, doc) for made, doc in records if doc["state"] == "waits" and doc["id"] not in stopped and _due(doc, config)]
    if upgrade.under_way():
        return 0
    if not waiting:
        return _check(records, stopped, config, note)
    made, doc = min(waiting, key=lambda each: _tried(each[1]))
    if doc["wait"] and doc["wait"]["what"] == "limits":
        return _take_up(made, config, note)
    jobs.submit(made, ["upgrade-run", doc["id"]])
    note("Provo di nuovo con %s." % upgradereport.title(doc))
    return 1


def _check(records: list, stopped: list, config: dict, note: Callable[[str], None]) -> int:
    """Start the job that makes the works check of the newest model whose own judged nothing (`upgradeengines.unjudged`), in the hours that he gave to overgear and with the clock limits in force: it takes the card."""
    unjudged = [made for made, doc in records if doc["id"] not in stopped and upgradeengines.unjudged(doc)]
    if not unjudged or not _in_the_window(config) or upgrade.missing_limits():
        return 0
    jobs.submit(unjudged[-1], ["upgrade-run", unjudged[-1].state["slug"]])
    note("%s: rifaccio la prova di funzionamento." % upgradereport.title(unjudged[-1].read()))
    return 1


def _runners(made: upgrade.Upgrade) -> list[dict]:
    """The job files of the runners of an upgrade as the jobs are now, the first one first. One that cannot be read is left out: it is being made, or was when the PC went off."""
    found = []
    for job_id in upgrade._jobs(made):
        with contextlib.suppress(OSError, jobs.JobError):
            found.append(jobs.current(jobs._job_path(made, job_id), job_id))
    return found


def _at_work(made: upgrade.Upgrade) -> bool:
    """Whether a process has the upgrade: a job that runs, which may not hold it yet, or whoever holds its `RUN.lock`, as the command `upgrade` does, which searches with no job."""
    if any(job["state"] == "running" for job in _runners(made)):
        return True
    try:
        with made.only_one():
            return False
    except upgrade._Held:
        return True


# ------------------------------------------------------------------ one whose runner is gone

def _take_up(made: upgrade.Upgrade, config: dict, note: Callable[[str], None]) -> int:
    """Write what becomes of the upgrade (`_judge`), start its job when it goes on, and say what he was told."""
    runner = upgrade.Runner(made.dir, config, upgrade.Hands(note), note=lambda says: None)
    try:
        with made.only_one():
            runner.doc = made.read()
            _judge(runner, _runners(made))
    except upgrade._Held:  # somebody was faster
        return 0
    if runner.doc["state"] == "running":
        jobs.submit(made, ["upgrade-run", runner.doc["id"]])
    note(runner.doc["notices"][-1]["says"])
    return 1


def _judge(runner: upgrade.Runner, ran: list[dict]) -> None:
    """The first of these that is true, of what happened since the newest of its runners (`ran`) began: a clock limit is missing (it waits, whatever ended the runner); the PC went off, and did so twice within a day or
    nobody can say whether the limits are in force (the question `power`); the two newest runners ended by themselves at one step (the question `failed`). Else it goes on, after a power-off with the word that lets one
    start go."""
    names, step = upgrade.missing_limits(), runner._where()
    if names:
        return runner._wait(upgrade._for_the_limits(names), "limits")
    began = powerlog._moment(ran[-1]["started"]) if ran else None
    # one that left nothing but the file of the job has the time at which the job began
    went_off = began is not None and any(at >= began for at in map(powerlog._moment, (item.get("at") for item in powerlog.standing()["pending"])) if at)
    runner._unsay()
    runner.doc["state"] = "running"
    if went_off and (names is None or powerlog.repeated()):
        runner._ask(runner._went_off(step))
    elif not went_off and _died_twice(runner.doc, ran):
        runner._ask(runner._failed_twice(step))
    else:
        if went_off:
            runner.doc["asked"]["after_power_off"] = True
        runner._goes_on()


def _died_twice(doc: dict, ran: list[dict]) -> bool:
    """Whether the two newest runners ended by themselves, and since the first of them began no step was finished (`limits` is made by every one of them) and no answer of his came."""
    if len(ran) < 2 or not all(map(_died, ran[-2:])):
        return False
    began = powerlog._moment(ran[-2]["started"])
    since = [*(step["at"] for step in doc["steps"] if step["state"] == "done" and step["name"] != "limits"), *(given["at"] for given in doc["answered"])]
    return not any(at > began for at in map(powerlog._moment, since) if at)


def _died(job: dict) -> bool:
    """Whether a runner ended by itself: with an error, or without a word in this boot. A restart is no death: it ends a job with a SIGTERM, or takes it with it."""
    code = job.get("exit_code")
    return code not in (0, *jobs.HE_STOPPED_IT) if isinstance(code, int) else job.get("boot_id") == powerlog.boot_id()


# ------------------------------------------------------------------ one that waits

def _tried(doc: dict) -> datetime:
    """When what the upgrade waits for was last tried; long ago for one that was waiting for its turn, whose job is gone."""
    return doc["ask"] and powerlog._moment(doc["wait"]["tried"]) or datetime.min.replace(tzinfo=timezone.utc)


def _due(doc: dict, config: dict) -> bool:
    """Whether it is time to try: always, but for what is tried once a day, which waits for the hours that he gave to overgear too (`batch.window`), and for a card that does not answer, which a restart of the PC alone cures."""
    if upgradeengines.same_boot(doc):
        return False
    if not doc["ask"] or upgrade.PACE.get(doc["wait"]["what"]) != upgrade.DAILY:
        return True
    return _in_the_window(config) and powerlog._moment(upgrade._now()) - _tried(doc) > timedelta(hours=WAIT_RETRY_H)


def _in_the_window(config: dict) -> bool:
    """Whether it is one of the hours that he gave to overgear: every hour when he gave none."""
    span = batch.window(config)
    return span is None or batch.in_window(span, batch._wall().time())
