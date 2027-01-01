"""One engine process at a time: start, readiness, logs, stop, failure capture.

The engine runs in its own session (process group), so a stop reaches the whole tree (Strata's
server and the engine it spawns): SIGTERM to the group, then SIGKILL after a grace period. The
running engine is recorded in <state>/run/engine.json with its kernel start time, so a launcher
that died can be followed by one that stops the orphaned engine and frees the GPU.

An engine that pins most of the RAM must be the first to go when the RAM runs out, not the user's editor
(2026-12-18): it gets the kernel's highest `oom_score_adj` (`ENGINE_OOM_SCORE_ADJ`) and, with `engine_slice`, a
systemd scope of its own (`own_scope`), so that systemd-oomd, which kills a whole control group, does not take
the launcher that shares the service's group with it (docs/multi-engine.md, "Supervisor").

An engine that crashes writes no core (`ENGINE_CORE_LIMIT`): a crashed ComfyUI kept the machine busy for 8 to 10 minutes handing a 45 GB core
to systemd-coredump. How an engine ended is kept until the next start (`status()["exit"]`, said by `exit_reason`): its exit code, the signal
that killed it, and the kills of the kernel's OOM killer in its scope, counted by the launcher's own slice that holds its scopes (`launcher_slice`).

An engine has ended when its whole group has. A process that waits in the driver for a card that does not answer outlives its SIGKILL, and only a reboot frees the card: `STUCK_AFTER_S` after the SIGKILL the state is
`stuck`, in which nothing is started, and the group is watched on, because some do end late.
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import itertools
import json
import os
import resource
import signal
import socket
import shutil
import subprocess
import threading
import time

from . import hardware
from .engines.base import LOOPBACK, drop_page_cache

ACTIVE_STATES = ("starting", "ready", "stopping", "stuck")
FAILURE_TAIL_LINES = 8
GUARD_STOP_GRACE_S = 5.0  # an engine the memory guard stops is swapping: it gets less time to exit than a stop the person asked for
GUARD_STOPPED = "stopped by the memory guard"  # how `error` begins for such an engine; `overgear.brain` tells by it that the PC had no memory left
# A guard sample drops the engine's own files' page cache only when its MemFree is under this (MiB). Above it the kernel does not reclaim, so a drop
# would likely only make the engine read the same files from the disk again (inferred from the times, no read was counted): dropping at every sample cost the two starts of 2026-12-06 116 and 108 samples
# (232 s and 219 s) against 146 to 150 s for the eleven that did not (SATA disk). Under it the drop is meant to keep MemFree above the kernel's watermarks,
# where reclaim would swap the engine's anonymous memory out rather than give back clean cache (`vm.swappiness` 150 on this machine; the stop of 07:42 had
# MemFree 306 MiB, Cached 8383 MiB, swap +3903 MiB). It did not in every start: the first two live starts under it (2026-12-06) had 18 drops and MemFree
# down to 3329 MiB (08:58), and 25 drops and MemFree down to 384 MiB with Cached 7179 MiB at ready (09:10, swap +6 MiB, 153.9 s). A sample at exactly this
# does not drop, and a MemFree the system does not give never does.
DROP_BELOW_FREE_MIB = 4096
# The `oom_score_adj` of an engine: 1000 is the most the kernel has, which puts the engine ahead of every process with less, whatever it holds. The
# launcher's own service has 200 (`OOMScoreAdjust=` of firemine-serve.service on this machine), which an engine inherits without this. Raising it
# needs no privilege. systemd-oomd does not read it: it ranks the leaf control groups by their page scans (memory pressure) or their swap in use.
ENGINE_OOM_SCORE_ADJ = 1000
# How long the launcher tries to write it. While a process that was started a moment ago changes into the engine (its exec) the kernel lets nobody
# write it (EACCES): 2 of 3,000 starts at a load of 86, for 1 to 1.3 ms (2026-12-22). Such an engine kept the launcher's score, without a fault.
OOM_SCORE_WAIT_S = 0.5
# The exit codes of a process that was told to stop: by the signal itself, or 128 + its number from a program that handled it
STOP_EXIT_CODES = frozenset(code for sent in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP) for code in (-sent, 128 + sent))
# The core file size limit of an engine, soft and hard (`no_core_dumps`): a crashed ComfyUI left a 45 GB core that kept the machine busy for 8 to 10
# minutes in systemd-coredump (2026-12-21). This machine's core_pattern pipes the core to `/usr/lib/systemd/systemd-coredump ... %c ...`. For a pipe the
# kernel ignores the limit and sends the whole memory, except for a limit of exactly 1, its mark for a crash of the pipe's own helper, with which it
# sends nothing; systemd-coredump reads the limit from `%c` and saves nothing under a page. Both were tried here (systemd 262, processes started as an
# engine is and killed by SIGSEGV): with 0 no file was written, the process was gone 33 ms (64 MiB touched) and 40 ms (4 GiB) after the signal, and
# the journal kept the record of the crash, "Resource limits disable core dumping for process N (python3)" and "terminated abnormally without
# generating a coredump"; with 1 it was gone in 1 ms and the only record was the kernel's line "RLIMIT_CORE is set to 1, aborting core". 0 keeps
# that record (which process of the engine's tree crashed, and how) and is no special case: a core_pattern that names a file gets no core under a
# page either. A pipe helper that ignored `%c` would take the whole core with 0; 1 is the value for that one.
ENGINE_CORE_LIMIT = 0
# The systemd slice that holds the slices of the launchers' engines (`launcher_slice`). systemd removes a scope's control group, and with it the scope's
# memory.events, within a millisecond of its last process's exit (0.3 ms measured on this machine, 2026-12-21), before the launcher sees the exit: three
# scopes that the OOM killer emptied (64 MiB) were gone before a poll for the file's change could read their `oom_kill`. A slice stays when its scopes
# end, and its memory.events counts the kills in every group under it. A name without a dash: a dash would put it inside another slice.
ENGINES_SLICE = "firemine.slice"
# How long after the SIGKILL of the engine's group a process of it may live before the card is said not to answer. An engine that the kernel can end gives its memory back in seconds.
STUCK_AFTER_S = 60.0
CARD_STUCK = "La scheda video non risponde: riavvia il PC."


class EngineBusy(RuntimeError):
    pass


class CardStuck(EngineBusy):
    """Nothing is started beside an engine that is `stuck`: it holds the card, and no wait frees it."""


def _mib(value) -> str:
    return "unknown" if value is None else "%d MiB" % value


def memory_line(memory: dict) -> str:
    """The memory the machine has right now, as the engine's log records it before a start: what a start that was stopped by the memory
    guard, or that burst into swap without being stopped, had to work with. `memory` is hardware.memory()."""
    return "MemFree %s, MemAvailable %s, Cached %s, AnonPages %s, swap in use %s" % (
        _mib(memory.get("ram_free_mib")), _mib(memory.get("ram_available_mib")), _mib(memory.get("ram_cached_mib")),
        _mib(memory.get("ram_anon_mib")), _mib(memory.get("swap_used_mib")))


@dataclasses.dataclass
class StartRecord:
    """What the memory did while a start the guard watches was `starting`: the log's `memory at ready` and `memory at the guard's stop` lines
    are made from it. `swap_at_start` and `lowest_free_mib` begin with the reading taken at the start; `drop_files` are the engine's own files
    whose clean page cache a guard sample drops when its MemFree is under `DROP_BELOW_FREE_MIB` (`LaunchSpec.drop_cache`: a resident start reads
    them while it loads, and the cache they refill is what the kernel kept while it swapped the engine's anonymous memory out on 2026-12-06),
    empty for a start that drops nothing."""
    swap_at_start: int | None
    lowest_free_mib: int | None
    drop_files: list
    drops: int = 0  # how many samples dropped the cache of drop_files while starting
    files_advised: int = 0  # how many distinct files the last drop advised

    def see(self, memory: dict) -> None:
        free = memory.get("ram_free_mib")
        if free is not None and (self.lowest_free_mib is None or free < self.lowest_free_mib):
            self.lowest_free_mib = free

    def wants_drop(self, memory: dict) -> bool:
        """Whether the sample `memory` (hardware.memory()) drops: the start has files to drop and the sample's MemFree, known, is under `DROP_BELOW_FREE_MIB`."""
        free = memory.get("ram_free_mib")
        return bool(self.drop_files) and free is not None and free < DROP_BELOW_FREE_MIB

    def drop(self) -> None:
        self.files_advised = drop_page_cache(self.drop_files)
        self.drops += 1

    def line(self, moment: str, memory: dict) -> str:
        """`=== memory at <moment>: <memory_line>; while starting: swap grew N MiB, MemFree fell to M MiB[; page cache of K files dropped S times]`:
        `memory` is the reading at that moment, the swap growth is since the start's reading, MemFree is the lowest of every reading while starting;
        S counts the samples that dropped and K is the files the last of them advised, so a start whose MemFree stayed high reads `page cache of its
        files dropped 0 times`."""
        self.see(memory)
        swap = memory.get("swap_used_mib")
        grew = "unknown" if swap is None or self.swap_at_start is None else "%d MiB" % (swap - self.swap_at_start)
        line = "=== memory at %s: %s; while starting: swap grew %s, MemFree fell to %s" % (
            moment, memory_line(memory), grew, _mib(self.lowest_free_mib))
        if self.drop_files:
            line += "; page cache of %s dropped %d times" % ("%d files" % self.files_advised if self.drops else "its files", self.drops)
        return line


def own_service(cgroup_file: str = "/proc/self/cgroup") -> str | None:
    """The name of the systemd service this process runs in (`firemine-serve.service`), or None when it runs in a scope, a terminal or no
    unit at all: the last part of its control group."""
    try:
        with open(cgroup_file, encoding="utf-8") as stream:
            lines = stream.read().strip().splitlines()
    except OSError:
        return None
    name = os.path.basename(lines[-1].split(":", 2)[-1]) if lines else ""
    return name if name.endswith(".service") else None


def launcher_slice(port: int) -> str:
    """The slice of the engines of the launcher that serves on `port`, `firemine-<port>.slice`: the dash puts it inside `ENGINES_SLICE`. One engine
    runs at a time in a launcher, so what this slice's `oom_kill` gained between an engine's start and its end is that engine's (`oom_kills`).
    firemine-serve, the private launchers that run beside it, and the tests each have their own: in one shared slice, another launcher's engine
    that the OOM killer took while this one ran was this one's kill. A port names one launcher at a time and few of them over the user's session,
    so the slices, which stay when their scopes end, stay few."""
    return "firemine-%d.slice" % port


def slice_path(name: str) -> str:
    """The control group of a slice of the user manager under `user@<uid>.service`: systemd nests `a-b.slice` inside `a.slice`."""
    parts = name[:-len(".slice")].split("-")
    return "/".join("-".join(parts[:count]) + ".slice" for count in range(1, len(parts) + 1))


def own_scope(engine: str, slice_name: str, cgroup_file: str = "/proc/self/cgroup") -> list:
    """The words in front of an engine's command that give it a control group of its own, `firemine-engine-<engine>-<number>.scope` in `slice_name`:
    `systemd-run --user --scope` registers a scope with the user manager, moves itself into it and then becomes the command, so the process (its
    id, its start time, its session and process group, its pipes) is the engine's. systemd-oomd kills a whole control group when the memory
    runs out, and an engine that shares the group of firemine-serve.service takes the launcher with it. A scope takes only resource-control
    and dependency properties (a try with OOMScoreAdjust= answers "Unknown assignment"): the score is `raise_oom_score`'s.

    Out of the service's group the engine would outlive a launcher that crashed or was killed, which systemd used to clean up with the rest of the
    service, and keep the GPU and the RAM. A launcher that runs in a service binds the scope to it (`BindsTo=` and `Before=`): the scope stops
    with the service, however it ended (a kill -9 of the service's process was tried on transient units). `Before=`, not `After=`: systemd stops
    units in the reverse of their order, so on `systemctl --user stop|restart` the launcher gets SIGTERM first and closes the media queue (the job
    that runs stays in queue.json) before its engine is stopped; with `After=` the scope was stopped first and the launcher got SIGTERM only
    once the engine had exited, so it ended the job meanwhile and dropped it from queue.json (measured with transient units, 2026-12-22). Empty where no systemd
    user manager runs: the engine then shares the launcher's group.

    The scope has `MemorySwapMax=0`: nothing of the engine goes to swap. With zram and a swappiness of 150 the kernel moved 2.4 to 2.7 GiB of
    strata-nemochonk's freshly loaded experts (45 GiB of anonymous memory) to swap within a minute, with 24 GiB of RAM free, and the memory
    guard stopped both starts for the swap that grew (2026-12-19); in a scope with no swap the same engine loaded and ran. Weights in swap are
    read back at the swap's speed, so an engine that does not fit the RAM is to be killed (the highest `oom_score_adj`), not swapped.

    The scope goes in the launcher's slice (`launcher_slice`), not in the user manager's `app.slice`: the slice's memory.events still counts the OOM
    kills of a scope that systemd has removed (`engine_slice_events`)."""
    tool = shutil.which("systemd-run")
    runtime = os.environ.get("XDG_RUNTIME_DIR") or "/run/user/%d" % os.getuid()
    if tool is None or not os.path.exists(os.path.join(runtime, "systemd", "private")):
        return []
    service = own_service(cgroup_file)
    bound = ["-p", "BindsTo=" + service, "-p", "Before=" + service] if service else []
    return [tool, "--user", "--scope", "--quiet", "--collect", "--unit=firemine-engine-%s-%d" % (engine, time.time_ns()), "--slice=" + slice_name,
            "-p", "MemorySwapMax=0", *bound, "--"]


def engine_slice_events(slice_name: str) -> str:
    """The memory.events of slice `slice_name`, where systemd puts a slice of the user manager: `user@<uid>.service` in `user-<uid>.slice`. A layout
    that differs gives a file that cannot be read, and an engine's OOM kills are then unknown, never 0."""
    uid = os.getuid()
    return "/sys/fs/cgroup/user.slice/user-%d.slice/user@%d.service/%s/memory.events" % (uid, uid, slice_path(slice_name))


def oom_kills(events_file: str):
    """The `oom_kill` of a control group's memory.events: how many processes of the group, and of every group under it, the kernel's OOM killer has
    killed (each process of a group kill, `oom_group_kill`, among them), whether the RAM of the machine ran out or a limit of the group. None when the
    file cannot be read."""
    try:
        with open(events_file, encoding="ascii") as stream:
            counters = dict(line.split() for line in stream if line.strip())
        return int(counters["oom_kill"])
    except (OSError, ValueError, KeyError):
        return None


def signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return "signal %d" % number


def exit_record(returncode: int, oom_kill, at: float) -> dict:
    """`status()["exit"]`: `code`, the exit code (None when a signal killed it), `signal`, the signal's name (`SIGKILL`, `SIGSEGV`), `oom_kill`, how many
    processes of its scope the kernel's OOM killer killed while it ran (None when unknown: no scope, or a slice that could not be read), and `at`,
    when the launcher saw the end (seconds since the epoch)."""
    killed = returncode < 0
    return {"code": None if killed else returncode, "signal": signal_name(-returncode) if killed else None, "oom_kill": oom_kill, "at": round(at, 3)}


def exit_reason(end: dict, when: str = "") -> str:
    """How an engine ended (`exit_record`), as the words that follow its name, `when` after the verb: `exited with code 3 while loading`,
    `was killed by SIGSEGV while serving`, `was killed by SIGKILL while serving: out of memory, the kernel's OOM killer killed 1 process of its scope
    (oom_kill in memory.events)`. The OOM clause comes whatever the end: a server whose engine child was killed exits with a code of its own. A SIGKILL
    without it is someone else's: systemd-oomd's (it sends SIGKILL to a whole group itself), or the launcher's after a stop's grace."""
    how = ("was killed by %s" % end["signal"]) if end.get("signal") else "exited with code %s" % end.get("code")
    if when:
        how += " " + when
    kills = end.get("oom_kill")
    if kills:
        how += ": out of memory, the kernel's OOM killer killed %d %s of its scope (oom_kill in memory.events)" % (kills, "process" if kills == 1 else "processes")
    return how


def raise_oom_score(pid: int, value: int = ENGINE_OOM_SCORE_ADJ) -> bool:
    """Put the `oom_score_adj` of process `pid` at `value`, or leave it where it is when it is already as high (a process may not lower it); the
    children it forks later inherit it. A file that may not be written is tried again for `OOM_SCORE_WAIT_S`: a process that was started a moment
    ago may be in its exec. False when the process is gone or the file cannot be written."""
    path, deadline = "/proc/%d/oom_score_adj" % pid, time.monotonic() + OOM_SCORE_WAIT_S
    while True:
        try:
            with open(path, encoding="ascii") as stream:
                if int(stream.read()) >= value:
                    return True
            with open(path, "w", encoding="ascii") as stream:
                stream.write("%d\n" % value)
            return True
        except PermissionError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.001)
        except (OSError, ValueError):
            return False


def no_core_dumps(pid: int) -> bool:
    """Put the core file size limit of process `pid` at `ENGINE_CORE_LIMIT`, soft and hard: neither the engine nor the children it forks later (they
    inherit it, and keep it through exec) can raise it again. A scope takes no `LimitCORE=` ("Unknown assignment", as for `OOMScoreAdjust=`), so the
    launcher sets it on the process, which a scope's `systemd-run` becomes. False when the process is gone."""
    try:
        resource.prlimit(pid, resource.RLIMIT_CORE, (ENGINE_CORE_LIMIT, ENGINE_CORE_LIMIT))
        return True
    except (OSError, ValueError):
        return False


def own_oom_score() -> str:
    """The launcher's own `oom_score_adj`, which an engine whose score could not be raised keeps."""
    try:
        with open("/proc/self/oom_score_adj", encoding="ascii") as stream:
            return stream.read().strip()
    except OSError:
        return "unknown"


def own_core_limit() -> str:
    """The launcher's own core file size limit, `soft <n>, hard <n>`, which an engine whose limit could not be set keeps."""
    return "soft %s, hard %s" % tuple("unlimited" if value == resource.RLIM_INFINITY else value for value in resource.getrlimit(resource.RLIMIT_CORE))


def free_port(base: int, attempts: int = 200) -> int:
    """The first loopback port from `base` that can be bound now (a bind test, never a connect
    probe: llama-server accepts connections while it loads)."""
    for port in list(range(base, min(base + attempts, 65536))) + [0]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((LOOPBACK, port))
            except OSError:
                continue
            return probe.getsockname()[1]
    raise OSError("no free loopback port")


def start_ticks(pid: int):
    """Process start time in clock ticks since boot (/proc/<pid>/stat field 22), or None."""
    try:
        with open("/proc/%d/stat" % pid, encoding="ascii", errors="replace") as stream:
            return int(stream.read().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _members(pgid: int):
    """`(pid, start ticks, name)` of each process of the group that has not ended, its leader first. A zombie has ended, although the kernel counts it (`os.killpg(pgid, 0)`) until its parent collects it; one
    with threads left (field 20) has not: its main thread ended, and another one is still in the driver."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return
    except PermissionError:
        pass
    for name in itertools.chain([str(pgid)], (name for name in os.listdir("/proc") if name.isdigit() and int(name) != pgid)):
        try:
            with open("/proc/%s/stat" % name, encoding="ascii", errors="replace") as stream:
                command, _, rest = stream.read().rpartition(")")
            fields = rest.split()
            if int(fields[2]) == pgid and (fields[0] not in ("Z", "X") or int(fields[17]) > 1):
                yield int(name), int(fields[19]), command.partition("(")[2]
        except (OSError, ValueError, IndexError):
            continue


def process_alive(pid: int, began) -> bool:
    """Whether process `pid` is the one that began at `began` (its `start_ticks`) and still runs: the pid alone is used again by another process, and
    a process that is dead and waits for its parent to collect it (a zombie) does not run."""
    try:
        with open("/proc/%d/stat" % pid, encoding="ascii", errors="replace") as stream:
            fields = stream.read().rsplit(")", 1)[1].split()
        return began is not None and int(fields[19]) == began and fields[0] not in ("Z", "X")
    except (OSError, ValueError, IndexError):
        return False


def _listening_inodes(port: int, proc_root: str) -> set:
    """The inodes of the sockets that listen on TCP `port` at any local address (`<proc_root>/net/tcp` and `tcp6`: the state `0A` is LISTEN)."""
    found = set()
    for name in ("tcp", "tcp6"):
        try:
            with open(os.path.join(proc_root, "net", name), encoding="ascii", errors="replace") as stream:
                rows = stream.read().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            try:
                if len(fields) > 9 and fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == port:
                    found.add(int(fields[9]))
            except ValueError:
                continue
    return found


def _socket_holders(inodes: set, proc_root: str) -> list:
    """[(pid, pgid, session, command)] of every process that holds a socket with one of `inodes` open. A process whose descriptors cannot be
    read (another user's) is not listed."""
    wanted = {"socket:[%d]" % inode for inode in inodes}
    holders = []
    for name in os.listdir(proc_root):
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(proc_root, name, "stat"), encoding="ascii", errors="replace") as stream:
                fields = stream.read().rsplit(")", 1)[1].split()
            pgid, session = int(fields[2]), int(fields[3])
            descriptors = os.path.join(proc_root, name, "fd")
            held = any(os.readlink(os.path.join(descriptors, fd)) in wanted for fd in os.listdir(descriptors))
        except (OSError, ValueError, IndexError):
            continue
        if held:
            try:
                with open(os.path.join(proc_root, name, "cmdline"), "rb") as stream:
                    command = stream.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            except OSError:
                command = ""
            holders.append((int(name), pgid, session, command))
    return holders


def foreign_listener(port: int, pgid: int, proc_root: str = "/proc") -> str | None:
    """Who listens on loopback `port` when it is not the engine that started in process group `pgid`, as a phrase (`process 4321 (python3 fake.py ...)`);
    None when a process of the group holds the listening socket, and when nothing listens at all. `adapter.is_ready` asks the port and cannot tell
    whose answer it hears: a server of another start, or a test's fake, that holds the port while the real engine loads (a Strata engine opens
    its port only when it is loaded) is taken for the engine, and the start goes on to measure or serve it. A listener whose holder cannot be
    read (another user's process) is reported too: it is not the engine, which belongs to this user. A system that gives no socket table has no
    answer, and no complaint."""
    inodes = _listening_inodes(port, proc_root)
    if not inodes:
        return None
    holders = _socket_holders(inodes, proc_root)
    if any(pgrp == pgid or session == pgid for _, pgrp, session, _ in holders):
        return None
    if not holders:
        return "a process whose sockets this one cannot read"
    pid, _, _, command = holders[0]
    return "process %d (%s)" % (pid, command[:120] if command else "no command line")


def _group_alive(pgid: int) -> bool:
    return next(_members(pgid), None) is not None


def _signal_group(pgid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


def terminate_group(pgid: int, grace_s: float, poll_s: float = 0.1) -> bool:
    """SIGTERM the group, wait up to grace_s for it to empty, then SIGKILL what is left; whether it came to the SIGKILL. What outlives that is not waited for here (`Supervisor._see_stuck`)."""
    _signal_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while _group_alive(pgid) and time.monotonic() < deadline:
        time.sleep(poll_s)
    if not _group_alive(pgid):
        return False
    _signal_group(pgid, signal.SIGKILL)
    return True


def stop_wait_s(stop_grace_s: float) -> float:
    """How long a caller waits for a stop that it needs the end of: by then the engine has ended or is `stuck`."""
    return stop_grace_s + STUCK_AFTER_S + 30


class Supervisor:
    def __init__(self, state_dir: str, start_timeout_s: float = 1800.0, stop_grace_s: float = 15.0,
                 poll_interval_s: float = 0.5, ring_lines: int = 2000, engine_slice: str | None = None):
        self.state_dir = state_dir
        # each engine in a systemd scope of its own (`own_scope`) in this slice (`launcher_slice`), or None: in the launcher's group. `firemine serve`
        # gives its slice; a test of another module need not
        self.engine_slice = engine_slice
        self.start_timeout_s = start_timeout_s
        self.stop_grace_s = stop_grace_s
        self.poll_interval_s = poll_interval_s
        # called with the name of an engine that has become ready, once for each start, or None (`firemine serve`: `system.Health.remember`)
        self.on_ready = None
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._lines = collections.deque(maxlen=ring_lines)
        self._reset()

    def _reset(self) -> None:
        self._state, self._engine, self._model_id = "stopped", None, None
        self._proc, self._port, self._adapter, self._log_path = None, None, None, None
        self._started_at, self._ready_at, self._error = None, None, None
        self._argv, self._env_set = None, {}
        self._guard, self._record = None, None
        self._told_to_stop = False
        self._group, self._run_record = None, None  # the engine's process group, which is the pid of its leader, and what `run/engine.json` says of it
        self._stop_asked = False  # by `stop`: the end of the engine is `stopped` and no failure
        self._killed_at = None  # time.monotonic() of the first SIGKILL of the group
        self._exit = None  # exit_record of the last engine, until the next start
        self._oom = None  # (engine_slice_events(engine_slice), its oom_kill at the start) for an engine in a scope

    # ------------------------------------------------------------ queries

    def status(self) -> dict:
        with self._lock:
            active = self._state in ACTIVE_STATES
            return {"state": self._state, "engine": self._engine, "model_id": self._model_id,
                    "pid": self._group if active else None,
                    "port": self._port if active else None,
                    "started_at": self._started_at, "ready_at": self._ready_at,
                    "uptime_s": round(time.time() - self._started_at, 1) if active and self._started_at else None,
                    "error": CARD_STUCK if self._state == "stuck" else self._error, "exit": dict(self._exit) if self._exit else None, "log_file": self._log_path,
                    "argv": self._argv, "env": dict(self._env_set)}

    def ready_port(self):
        with self._lock:
            return self._port if self._state == "ready" else None

    def told_to_stop(self) -> bool:
        """Whether the engine that `failed` was told to stop by somebody else than this supervisor, which says nothing of whether it runs on this machine: a `kill`
        by hand, or systemd ending the engine's scope while the launcher, not told anything yet, looks on (`own_scope` orders the scope `Before=` the launcher's
        service so that a stop of the service or of the PC reaches the launcher first, which then stops its engine itself; an engine started by a launcher before
        that order, or a scope stopped on its own, still ends so). An engine ends so at a stop signal (`STOP_EXIT_CODES`: llama-server has no
        handler while it loads, Strata's server raises an interrupt that nothing catches), and with exit code 0 once it serves, which no engine does by itself. An
        end that the supervisor brought about because the start was no good (too slow, the memory guard, a port that another process held) is not one."""
        with self._lock:
            return self._told_to_stop

    def logs(self, tail: int = 200) -> list:
        with self._lock:
            lines = list(self._lines)
        return lines[-tail:] if tail > 0 else []

    def wait_for(self, states, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self._changed:
            while self._state not in states:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._changed.wait(left)
            return True

    # ------------------------------------------------------------ start

    def start(self, adapter, model: dict, options: dict, also_drop=None) -> dict:
        """Start `adapter` on `model`. `also_drop`: a function that gives more files (other registered models') whose page cache is dropped,
        in the same call, when the start asks for a drop at all (`LaunchSpec.drop_cache`): a start that fills the RAM must not begin beside
        the files an earlier run of another model left in the cache; a start that asks for nothing drops nothing, and for it the function
        is not called. That drop and the memory reading after it run under the lock that `status()` waits for, which is why a drop of every
        registered model's files holds `GET /api/status` for its duration (the drops at the guard samples run outside it)."""
        with self._lock:
            if self._state == "stuck":
                raise CardStuck(CARD_STUCK)
            if self._state in ACTIVE_STATES:
                raise EngineBusy("%s is %s (model %s); stop it first" % (self._engine, self._state, self._model_id))
            port = free_port(adapter.port_base)
            spec = adapter.build_launch(model, options, port)
            self._reset()
            self._lines.clear()
            self._engine, self._model_id, self._adapter, self._port = adapter.name, model["id"], adapter, port
            self._argv, self._env_set = list(spec.argv), dict(spec.env_set)
            self._launch(spec, also_drop)
            self._group = self._proc.pid
            self._run_record = {"pid": self._group, "start_ticks": start_ticks(self._group), "engine": self._engine, "model_id": self._model_id, "port": self._port}
            self._write_run_file()
            self._set_state("starting")
            proc = self._proc
        pump = threading.Thread(target=self._pump, args=(proc,), daemon=True, name="engine-log")
        pump.start()
        threading.Thread(target=self._watch, args=(proc, adapter, port, pump), daemon=True,
                         name="engine-watch").start()
        return self.status()

    def _launch(self, spec, also_drop=None) -> None:
        for path, text in spec.files.items():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(text)
        log_dir = os.path.join(self.state_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        self._log_path = os.path.join(log_dir, "%s-%s.log" % (self._engine, self._model_id))
        self._started_at = time.time()
        if spec.drop_cache:
            more = also_drop() if also_drop else ()
            self._log("=== page cache of %d files dropped before the start" % drop_page_cache([*spec.drop_cache, *more]))
        memory = hardware.memory()  # after the drop; the guard's first reading too
        self._log("=== memory before the start: " + memory_line(memory))
        for note in spec.notes:
            self._log("=== " + note)
        env = " ".join("%s=%s" % (k, "(removed)" if v is None else v) for k, v in sorted(spec.env_set.items()))
        scope = own_scope(self._engine, self.engine_slice) if self.engine_slice else []
        unit = next((word[len("--unit="):] for word in scope if word.startswith("--unit=")), None)
        # the start line, written once the score and the core limit are set: it says what they are, not what was meant
        start = "=== %s start: %s%s | %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(spec.argv), " | env: " + env if env else "",
                                            "scope %s.scope, " % unit if unit else "")
        self._guard = spec.memory_guard
        self._record = StartRecord(memory.get("swap_used_mib"), memory.get("ram_free_mib"), list(spec.drop_cache)) if self._guard else None
        if scope:  # the slice's count before the engine: None until a first scope makes the slice, which then begins at 0
            events = engine_slice_events(self.engine_slice)
            self._oom = (events, oom_kills(events))
        try:
            self._proc = subprocess.Popen([*scope, *spec.argv], cwd=spec.cwd, env=spec.env, stdin=subprocess.DEVNULL,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          start_new_session=True)
        except OSError as error:
            self._error = "cannot start %s: %s" % (spec.argv[0], error.strerror or error)
            self._log(start + "not started")
            self._set_state("failed")
            raise
        # Both in the parent, right after the start, the core limit first: a scope's systemd-run asks the user manager for the scope before it becomes
        # the engine, an engine without one runs its own start-up first, and the engine allocates its memory, crashes or forks long after this
        cores = no_core_dumps(self._proc.pid)
        score = raise_oom_score(self._proc.pid)  # its children inherit the score
        self._log(start + "oom_score_adj %s, RLIMIT_CORE %s" % (
            ENGINE_OOM_SCORE_ADJ if score else "NOT raised to %d (the launcher's: %s)" % (ENGINE_OOM_SCORE_ADJ, own_oom_score()),
            ENGINE_CORE_LIMIT if cores else "NOT set to %d (the launcher's: %s)" % (ENGINE_CORE_LIMIT, own_core_limit())))

    def _write_run_file(self) -> None:
        run_dir = os.path.join(self.state_dir, "run")
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "engine.json"), "w", encoding="utf-8") as stream:
            json.dump(self._run_record, stream)

    def _remove_run_file(self) -> None:
        with contextlib.suppress(OSError):
            os.unlink(os.path.join(self.state_dir, "run", "engine.json"))

    # ------------------------------------------------------------ background threads

    def _log(self, line: str) -> None:
        with self._lock:
            self._lines.append(line)
            path = self._log_path
        if path:
            with contextlib.suppress(OSError), open(path, "a", encoding="utf-8") as stream:
                stream.write(line + "\n")

    def _pump(self, proc) -> None:
        for raw in iter(proc.stdout.readline, b""):
            self._log(raw.decode("utf-8", "replace").rstrip("\r\n"))
        proc.stdout.close()

    @staticmethod
    def _memory_problem(guard, swap_at_start, memory: dict):
        """Why the machine's memory no longer allows the start the guard watches (a sentence), or None; `memory` is a reading
        (hardware.memory()). A reading the system does not give is no problem."""
        available, swap = memory.get("ram_available_mib"), memory.get("swap_used_mib")
        free, cached = _mib(memory.get("ram_free_mib")), _mib(memory.get("ram_cached_mib"))
        if available is not None and available < guard.min_available_mib:
            return (GUARD_STOPPED + ": MemAvailable fell to %d MiB (MemFree %s, Cached %s), under the %d MiB the machine needs to "
                    "stay usable. Close other programs, or start with a shorter context" % (available, free, cached, guard.min_available_mib))
        if swap is not None and swap_at_start is not None and swap - swap_at_start > guard.max_swap_growth_mib:
            return (GUARD_STOPPED + ": the swap in use grew by %d MiB since the start (limit %d MiB, MemAvailable %s, MemFree %s, "
                    "Cached %s): the engine's memory was being swapped out, which makes it run at the disk's speed. Close other programs, "
                    "or start with a shorter context" % (swap - swap_at_start, guard.max_swap_growth_mib, _mib(available), free, cached))
        return None

    def _watch(self, proc, adapter, port: int, pump) -> None:
        deadline = time.monotonic() + self.start_timeout_s
        with self._lock:
            guard, record = self._guard, self._record
        next_sample = time.monotonic()
        while proc.poll() is None:
            with self._lock:
                starting = self._state == "starting" and self._proc is proc and self._error is None  # with an error it was judged, and is being stopped
            if starting and guard and time.monotonic() >= next_sample:
                next_sample = time.monotonic() + guard.interval_s
                memory = hardware.memory()
                record.see(memory)
                problem = self._memory_problem(guard, record.swap_at_start, memory)
                if problem:
                    with self._lock:
                        self._error = problem
                    self._log("=== " + problem)
                    self._log(record.line("the guard's stop", memory))
                    self._terminate(proc.pid, min(self.stop_grace_s, GUARD_STOP_GRACE_S))
                    guard = None
                    continue
                if record.wants_drop(memory):
                    record.drop()  # outside the lock: GET /api/status waits for it, and the drop walks the cache of every file
            if starting and adapter.is_ready(port, timeout=1.0):
                foreign = foreign_listener(port, proc.pid)
                if foreign:  # the answer is not the engine's: another process holds the port, and this start would serve it
                    with self._lock:
                        self._error = "port %d answers, but %s holds it, not the engine this start began" % (port, foreign)
                    self._log("=== " + self._error)
                    self._terminate(proc.pid, self.stop_grace_s)
                    continue
                line = record.line("ready", hardware.memory()) if record else None  # outside the lock too
                with self._lock:
                    became_ready = self._state == "starting" and self._proc is proc
                    if became_ready:
                        self._ready_at = time.time()
                        if line:
                            self._log(line)  # before the state changes: whoever waits for `ready` finds it
                        self._set_state("ready")
                if became_ready and self.on_ready:
                    try:
                        self.on_ready(adapter.name)  # outside the lock: it may ask the engine's Python and write a file
                    except Exception as error:  # the engine serves, whatever its listener could not do
                        self._log("=== on_ready failed: %s: %s" % (type(error).__name__, error))
            elif starting and time.monotonic() > deadline:
                with self._lock:
                    self._error = "not ready after %.0f s" % self.start_timeout_s
                self._terminate(proc.pid, self.stop_grace_s)
            self._see_stuck(proc.pid)
            time.sleep(self.poll_interval_s)
        self._finish(proc, pump)

    def _terminate(self, pgid: int, grace_s: float) -> None:
        """`terminate_group` for the engine's group. When it comes to the SIGKILL, its time is kept for `_see_stuck`, and the processes that got it are written to `run/engine.json` for `reap_stale` of the next
        launcher: the leader may be gone while one of them hangs."""
        if not terminate_group(pgid, grace_s):
            return
        left = [[pid, ticks] for pid, ticks, _ in _members(pgid)]
        with self._lock:
            if self._group == pgid and self._state in ACTIVE_STATES and self._killed_at is None:  # not one that has ended meanwhile, nor the engine after it
                self._killed_at = time.monotonic()
                self._run_record["left"] = left
                with contextlib.suppress(OSError):  # a full disk is no reason to stop watching the engine
                    self._write_run_file()

    def _see_stuck(self, pgid: int) -> None:
        """Say `stuck` once a process of the group lives `STUCK_AFTER_S` after its SIGKILL. Whoever watches the group asks at every look, and goes on looking after: the process may still end."""
        with self._lock:
            if self._group != pgid or self._state == "stuck" or self._killed_at is None or time.monotonic() - self._killed_at < STUCK_AFTER_S:
                return
        left = ", ".join("%d (%s)" % (pid, name) for pid, _, name in _members(pgid))
        if left:
            with self._lock:
                self._log("=== %s stuck: %.0f s after the SIGKILL of the engine's group these processes live: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), STUCK_AFTER_S, left))
                self._set_state("stuck")

    def _outlast(self, pgid: int) -> None:
        """Return when the group is empty, however late that is."""
        while _group_alive(pgid):
            self._see_stuck(pgid)
            time.sleep(self.poll_interval_s)

    def _finish(self, proc, pump) -> None:
        at = time.time()
        with self._lock:
            oom = self._oom if self._proc is proc else None
            ending = self._stop_asked or self._killed_at is not None
        kills = None
        if oom:  # the slice outlives the scope; no other engine starts before this one is `stopped` or `failed`
            events, before = oom
            after = oom_kills(events)
            kills = None if after is None else after - (before or 0)
        if not ending:  # children (Strata's engine) may outlive a server that ended by itself. A group that is being ended already gets no second grace, in which nobody would look for `stuck`
            self._terminate(proc.pid, self.stop_grace_s)
        self._outlast(proc.pid)
        pump.join(timeout=2.0)
        with self._lock:
            if self._proc is not proc:
                return
            self._exit = exit_record(proc.returncode, kills, at)
            self._log("=== %s end: %s %s" % (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(at)), self._engine, exit_reason(self._exit)))
            if self._stop_asked and not self._error:
                self._set_state("stopped")
            else:
                phase = "loading" if self._ready_at is None else "serving"
                self._told_to_stop = self._error is None and (proc.returncode in STOP_EXIT_CODES or (proc.returncode == 0 and phase == "serving"))
                reason = self._error or "%s %s" % (self._engine, exit_reason(self._exit, "while " + phase))
                said = [line for line in self._lines if not line.startswith("=== ")]
                meaning = self._adapter.explain(said)  # of all it said: llama-server writes its usage after an error
                self._error = "\n".join([reason, *said[-FAILURE_TAIL_LINES:], *([meaning] if meaning else [])])
                self._set_state("failed")
            self._remove_run_file()

    def _set_state(self, state: str) -> None:
        with self._changed:
            self._state = state
            self._changed.notify_all()

    # ------------------------------------------------------------ stop

    @property
    def stop_wait_s(self) -> float:
        return stop_wait_s(self.stop_grace_s)

    def stop(self, wait: bool = False, timeout: float | None = None) -> dict:
        """Stop the engine and answer its status: at once, or with `wait` when it has ended or is `stuck`, for at most `timeout`. The engine may be ending already, at a stop that
        did not wait (`firemine stop`, the Control Center's button): it is not told again, and a caller that waits waits for that end. One that is `stuck` is not waited for."""
        with self._lock:
            stopping, group = self._state == "stopping", self._group
            if not stopping:
                if self._state not in ("starting", "ready"):
                    return self.status()
                self._stop_asked = True
                self._set_state("stopping")
        if not stopping:
            threading.Thread(target=self._terminate, args=(group, self.stop_grace_s), daemon=True, name="engine-stop").start()
        if wait:
            self.wait_for(("stopped", "failed", "stuck"), timeout if timeout is not None else self.stop_grace_s + 10)
        return self.status()

    def shutdown(self) -> None:
        self.stop(wait=True)

    def reap_stale(self):
        """Stop an engine a previous launcher left running; returns a note, or None. One that its SIGKILL has not ended when this returns is this launcher's from then on, with the engine, the model and the pid of
        its record: `stopping`, then `stuck`, and the record stays until its group is empty."""
        path = os.path.join(self.state_dir, "run", "engine.json")
        try:
            with open(path, encoding="utf-8") as stream:
                record = json.load(stream)
        except (OSError, ValueError):
            return None
        pid = record.get("pid")
        # one of these that still runs proves that the group is the engine's: the number alone may be another program's now
        known = [[pid, record.get("start_ticks")], *record.get("left", [])]
        if not isinstance(pid, int) or not any(ticks is not None and start_ticks(each) == ticks for each, ticks in known):
            self._remove_run_file()
            return None
        with self._lock:
            self._reset()
            self._group, self._run_record, self._engine, self._model_id = pid, record, record.get("engine"), record.get("model_id")
            self._set_state("stopping")
        self._terminate(pid, self.stop_grace_s)
        if _group_alive(pid):
            threading.Thread(target=self._end_stale, args=(pid,), daemon=True, name="engine-watch").start()
            return "%s (pid %d), left running by a previous launcher, got its SIGKILL and has not ended yet" % (record.get("engine"), pid)
        self._end_stale(pid)
        return "stopped %s (pid %d) left running by a previous launcher" % (record.get("engine"), pid)

    def _end_stale(self, pgid: int) -> None:
        self._outlast(pgid)
        with self._lock:
            self._reset()
            self._remove_run_file()
            self._set_state("stopped")
