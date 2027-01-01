"""The programs that the user opened are kept on one half of the processors while an arm runs.

An arm is DISTURBED when other programs used more CPU than `verdict.max_others_cores` where its engine runs (`gate.Guard.others_cpu`), and what a CPU set keeps off half of the engine's CPUs is counted
apart. The machine's queue of heavy jobs confines what goes through it. What a terminal or an editor starts beside the queue ran everywhere, and ended the series kernels9 of 2026-12-30: its first arm was
disturbed two times running (4.5 and 6.1 cores). With the editor's control group on one half, the same programs disturbed no arm of the next series (3.3 cores at the most).

`confined` gives each `app-*.scope` of the user's systemd manager (what the desktop starts: the editor, a terminal, a browser) `AllowedCPUs=` for the body of the `with`, and the whole processor back at
the end. Left alone are the group that this process is in, whose engine would be confined with it, and one that has a CPU set already, which somebody gave it. A program that is opened later is confined from
the next arm on. The setting is `--runtime`: it is gone when the machine starts again. It is given back in two steps, a set of every processor and then none: with none alone systemd takes the CPU sets
away and the kernel leaves each process where it was, for as long as it runs. A terminal that was left so gave its half to every job that was started from it, engine and all (the series s4 of ds41-iq1s,
2026-12-31: 4.2 tok/s in place of 10.7), so every command of overgear takes the whole processor for itself first (`whole_processor`). While it holds, `<lab>/CONFINED.json` names the groups and the process: when that one is killed, `give_back` does it in
its place, called by the next arm, by `jobs` when it finds a job lost, and by `overgear pause`.

Nothing here fails an arm: where there is no systemd, or it refuses, the arm runs as it did before, and the guard says what disturbed it.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from collections.abc import Callable, Iterator

from overgear import fsio, gate, paths

SYSTEMCTL_TIMEOUT_S = 10.0


def _record() -> str:
    return os.path.join(paths.lab_root(), "CONFINED.json")


def cpu_words(cpus: list[int]) -> str:
    """The CPUs as systemd and the kernel write them: `8-15,24-31`."""
    words, cpus = [], sorted(cpus)
    while cpus:
        run = 1
        while run < len(cpus) and cpus[run] == cpus[0] + run:
            run += 1
        words.append(str(cpus[0]) if run == 1 else "%d-%d" % (cpus[0], cpus[run - 1]))
        cpus = cpus[run:]
    return ",".join(words)


def other_half(root: str = "/") -> str | None:
    """The half of the processors that the programs are kept on: the last of the CPUs that share a last-level cache, as many of these groups as make up no more than half (`8-15,24-31` of a Ryzen 9 with
    two dies: the half that the queue of heavy jobs takes too). None where there are not two such groups."""
    base, groups = os.path.join(root, "sys/devices/system/cpu"), {}
    try:
        for name in os.listdir(base):
            if not (name.startswith("cpu") and name[3:].isdigit()):
                continue
            with contextlib.suppress(OSError), open(os.path.join(base, name, "cache/index3/shared_cpu_list"), encoding="utf-8") as stream:
                groups.setdefault(stream.read().strip(), []).append(int(name[3:]))
    except OSError:
        return None
    taken: list[int] = []
    for cpus in sorted(groups.values(), key=min, reverse=True):
        if 2 * (len(taken) + len(cpus)) <= sum(map(len, groups.values())):
            taken += cpus
    return cpu_words(taken) or None


def _own_group() -> str:
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as stream:
            return stream.read().strip().rpartition("0::")[2]
    except OSError:
        return ""


def programs(groups: str | None = None, own: str | None = None) -> list[str]:
    """The `app-*.scope` units of the user's manager that can be confined: not the one that this process is in, and none that has a CPU set. `groups` is the directory of their control groups and `own` the
    group of this process."""
    uid, own = os.getuid(), _own_group() if own is None else own
    groups = groups or "/sys/fs/cgroup/user.slice/user-%d.slice/user@%d.service/app.slice" % (uid, uid)
    found = []
    with contextlib.suppress(OSError):
        for name in sorted(os.listdir(groups)):
            if not (name.startswith("app-") and name.endswith(".scope")) or name in own.split("/"):
                continue
            with contextlib.suppress(FileNotFoundError), open(os.path.join(groups, name, "cpuset.cpus"), encoding="utf-8") as stream:
                if stream.read().strip():
                    continue
            found.append(name)
    return found


def whole_processor() -> None:
    """This process, and what it starts from now on, may run on every processor that its control group has: it does not keep the ones that a confined program had when it started it."""
    with contextlib.suppress(OSError):
        os.sched_setaffinity(0, range(os.cpu_count() or 1))


def _online() -> str:
    """Every processor of the machine, in the words of the kernel: `0-31`."""
    try:
        with open("/sys/devices/system/cpu/online", encoding="utf-8") as stream:
            return stream.read().strip()
    except OSError:
        return "0-%d" % ((os.cpu_count() or 1) - 1)


def _allow(unit: str, cpus: str) -> str | None:
    """Keep the programs of `unit` on `cpus`, with no CPU set when that is empty; what systemd says when it refuses, else None."""
    try:
        done = subprocess.run(["systemctl", "--user", "set-property", "--runtime", unit, "AllowedCPUs=" + cpus], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=SYSTEMCTL_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as error:
        return str(error)
    return None if done.returncode == 0 else done.stderr.strip() or "systemctl ended with %d" % done.returncode


def give_back(mine: bool = False) -> list[str]:
    """Give the whole processor back to what a process that is gone had confined, or to what this one did (`mine`), and return the units. A process that still runs keeps its own."""
    record = _record()
    try:
        held = fsio.read_json(record)
        pid, start, units = held["pid"], held["pid_start"], list(held["units"])
    except (OSError, ValueError, KeyError, TypeError):
        return []
    if not mine and gate.alive(pid) and gate.start_ticks(pid) == start:
        return []
    for unit in units:
        for cpus in (_online(), ""):  # the first moves the processes, the second takes the set away and moves none; a unit that has ended since is no error: its setting went with it
            _allow(unit, cpus)
    with contextlib.suppress(OSError):
        os.unlink(record)
    return units


@contextlib.contextmanager
def confined(note: Callable[[str], object], root: str = "/") -> Iterator[list[str]]:
    """For the body of the `with`, the programs that the user opened run on one half of the processors only (`other_half`); yields the units. With another `root` than the machine's nothing is done."""
    units: list[str] = []
    begun = False
    try:
        if root == "/":
            give_back()
            cpus = other_half()
            waiting = programs() if cpus and not os.path.exists(_record()) else []
            if waiting:
                with contextlib.suppress(OSError):
                    os.makedirs(paths.lab_root(), exist_ok=True)
                    fsio.write_json(_record(), {"pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid()), "units": waiting, "cpus": cpus})  # before the first is confined: a kill after it is made good
                    begun = True
            for unit in waiting if begun else []:
                refused = _allow(unit, cpus)
                if refused:
                    note("%s cannot be kept off the engine's processors: %s" % (unit, refused))
                else:
                    units.append(unit)
            if units:
                note("kept on the processors %s while the arm runs: %s" % (cpus, ", ".join(units)))
        yield units
    finally:
        if begun:
            give_back(mine=True)
