"""Machine gates: the GPU lock, the free-card check, the quiet-machine check and the memory guard.

Each one is a rule of a measurement that the code enforces instead of the driver remembering it. They come from
the lab harnesses of the Qwen4 campaign and keep their proven behaviour:

- `gpu_lock`: the `flock` every GPU job runs under (docs/agent-guide.md section 6);
- `card`, `card_free`: the card is free when the RX 7900 XTX holds less than 1.5e9 bytes of VRAM;
- `engine_memory`: where the memory is that an engine asked of the card, on it or in the PC's memory;
- `quiet`: lab `speed/quiet.py`, the whole-machine CPU and disk activity over a short sample (the traffic of every whole disk, so that a model that moves to
  another disk is still watched), and what the campaign's card is doing: its busy share, the GPU time of the other processes that hold it (`gpu_sample`,
  `gpu_clients`: DRM fdinfo, as `nvtop` reads it, which sees graphics and Vulkan work and not a ROCm program's compute) and the processes that hold the ROCm side of it
  (`kfd_clients`: a queue or memory of a GPU in their directory of `/sys/class/kfd/kfd/proc`);
- `Guard`: lab `speed/memguard.sh`, stops an engine's process group when MemAvailable falls below 3 GiB, or when the kernel swaps pages back in
  (`pswpin` of /proc/vmstat) at 256 MiB/s or more over 15 s while MemAvailable is below 6 GiB: swap that only grows is idle pages moved out and stops nothing;
- `drop_model_cache`: lab `dropcache.py`, through the launcher's own `drop_page_cache`; `warm_model_cache`, its counterpart for an engine whose
  launch drops nothing: a read of the model's files, so that every arm of a series starts from the same cache state;
- `machine_state`: the settings that make one night of the machine another (the card's power profile, cap and highest clock, the link to its slot, the CPU's governor and highest clock, the
  scheduler, THP, the kernel), which an arm records and a verdict compares;
- `start_ticks`, `alive`, `group_alive`, `stop_leftover`: the engine that an overgear killed with SIGKILL left running is stopped
  by the next `series resume`, and only when its process group id still names the process that was recorded.

Every file is read from under `root` ("/" on the machine), as `firemine/hardware.py` does, so tests give the gates a
fake sysfs and procfs. Nothing here writes outside the lock file and its directory, and nothing signals a process but
the guard, which signals only the process group it was given.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import operator
import os
import re
import signal
import threading
import time
from collections.abc import Callable, Iterator
from typing import NamedTuple

from firemine import hardware
from firemine.engines.base import drop_page_cache
from firemine.supervisor import DROP_BELOW_FREE_MIB

# PCI device id of the Radeon RX 7900 XTX; the iGPU (0x13c0) is another card in the same directory. Its maker, and the class of a PCI bridge: the ports of the switch on the card (`_slot_port`).
CARD_DEVICE = "0x744c"
CARD_VENDOR, PCI_BRIDGE_CLASS = "0x1002", "0x0604"
# The card is free when it holds less VRAM than this (docs/agent-guide.md section 6).
FREE_VRAM_BYTES = 1.5e9
LOCK_WAIT_NOTE = "waiting for the GPU lock"
GIB = 1 << 30
MIB = 1 << 20
# The unit of the counters of /proc/vmstat (`vmstat`): pages of 4 KiB.
PAGE_BYTES = 4096
# How many of the busiest processes `quiet` names.
TOP_PROCESSES = 5
# The machine is not quiet while the campaign's card is busy this many percent or more (the highest of the readings at the start and the end of
# the sample), or while the other processes that hold it ran this many milliseconds or more of GPU work per second of the sample.
QUIET_GPU_BUSY_PCT = 10
QUIET_GPU_OTHERS_MS_PER_S = 20
# The whole disks of /proc/diskstats that `quiet` watches (a partition, a device mapper, a loop device and the zram swap are not among them: their traffic is a disk's already, or is
# not a disk's), by the names the kernel gives them.
_WHOLE_DISK = re.compile(r"(?:sd[a-z]+|hd[a-z]+|vd[a-z]+|xvd[a-z]+|nvme\d+n\d+|mmcblk\d+)")
# The counters of /proc/vmstat that say the memory is being moved around (compaction, huge-page collapse, direct reclaim, page migration), kept beside the swap counters when the
# kernel has them: the graphics driver's pauses come "while Linux moved memory the GPU uses", and these are what moving memory looks like.
PRESSURE_COUNTERS = ("compact_stall", "thp_collapse_alloc", "pgscan_direct", "pgscan_kswapd", "pgmigrate_success")
# The figures of `machine_state` that two arms may differ in without being on different machines.
MACHINE_STATE_NOT_COMPARED = ("boot_id",)
# Its two limits of the clocks, which the levers of `scripts/gpu-stability.sh` set: a record from before they were recorded does not say which its arm ran under.
CLOCK_LIMITS = ("gpu_sclk_max_mhz", "cpu_max_mhz")
# The size of the blocks `warm_model_cache` reads a file in.
WARM_BLOCK_BYTES = 16 << 20
# How long `stop_leftover` waits for a process group to end after SIGKILL, in seconds.
KILL_WAIT_S = 5.0
# How often `stop_leftover` looks whether the group has ended, in seconds.
STOP_POLL_S = 0.05

HZ = os.sysconf("SC_CLK_TCK")
# The flag of a thread of the kernel among the flags of /proc/<pid>/stat (PF_KTHREAD).
KERNEL_THREAD = 0x00200000

# Used by `quiet` only. Tests replace them to change the fake files "during" the sample and say how long it took.
_sleep = time.sleep
_clock = time.monotonic


class GateError(RuntimeError):
    """A reading the gates need is missing or malformed (no such card, no such disk, an unreadable file)."""


def _join(root: str, *parts: str) -> str:
    return os.path.join(root, *parts)


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            return stream.read().strip()
    except OSError as error:
        raise GateError("cannot read %s: %s" % (path, error)) from error


# ------------------------------------------------------------------ the GPU lock

@contextlib.contextmanager
def gpu_lock(path: str, wait_note: Callable[[str], object] | None = None) -> Iterator[float]:
    """Hold the exclusive `flock` on `path` for the body of the `with` and yield the seconds waited for it.

    When the lock is busy, `wait_note("waiting for the GPU lock")` is called once, then the call blocks until the holder
    lets go. The lock is the one of `flock <path> <command>`, so shell scripts and overgear exclude each other. It is
    released when the block ends, with an exception or not.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        started = time.monotonic()
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if wait_note is not None:
                wait_note(LOCK_WAIT_NOTE)
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield time.monotonic() - started  # closing the file at the end of the block releases the lock


# ------------------------------------------------------------------ the card

def _find_card(root: str) -> str:
    """The name of the RX 7900 XTX's directory under <root>/sys/class/drm ("card1"): found by its PCI device id (0x744c) and never by its
    number, the lowest number when two match. GateError when there is none."""
    drm = _join(root, "sys", "class", "drm")
    try:
        names = os.listdir(drm)
    except OSError:
        names = []
    for name in sorted((n for n in names if re.fullmatch(r"card\d+", n)), key=lambda n: int(n[4:])):
        try:
            if _read(_join(drm, name, "device", "device")).lower() == CARD_DEVICE:
                return name
        except GateError:
            continue
    raise GateError("no card with device id %s under %s" % (CARD_DEVICE, drm))


def card(root: str = "/") -> dict:
    """The RX 7900 XTX: `{"card": "card1", "vram_used": bytes, "gtt_used": bytes}`.

    The card is found by its PCI device id (0x744c) and never by its number: the iGPU may be card0 or card1. With two
    such cards the lowest number wins. Raises GateError when there is none or its memory use cannot be read: a gate that
    cannot see the card must not call it free.
    """
    name = _find_card(root)
    device = _join(root, "sys", "class", "drm", name, "device")
    try:
        return {"card": name, "vram_used": int(_read(_join(device, "mem_info_vram_used"))),
                "gtt_used": int(_read(_join(device, "mem_info_gtt_used")))}
    except (GateError, ValueError) as error:
        raise GateError("cannot read the memory use of %s: %s" % (name, error)) from error


def card_free(root: str = "/", limit: float = FREE_VRAM_BYTES) -> bool:
    """Whether the RX 7900 XTX holds less than `limit` bytes of VRAM, i.e. no engine is on it."""
    return card(root)["vram_used"] < limit


def pci_address(card_dir: str) -> str:
    """The PCI address of a card ("0000:03:00.0"): the name of the directory that `<card_dir>/device` links to. It is what a process's
    DRM fdinfo names (`drm-pdev`), and so tells the clients of one GPU from those of another."""
    return os.path.basename(os.path.realpath(os.path.join(card_dir, "device")))


def engine_memory(pid: int, root: str = "/") -> dict | None:
    """Where the memory is that the engine `pid` asked of the card: `hardware.process_card_memory`, in bytes, with `free`, what the card had free at that moment (None when it does not say its size). None where the driver does
    not say it, for a process that is gone and for a card that cannot be read."""
    try:
        now = card(root)
    except GateError:
        return None
    directory = _join(root, "sys", "class", "drm", now["card"])
    held, total = hardware.process_card_memory(pid, pci_address(directory), root), _number(_join(directory, "device", "mem_info_vram_total"))
    return held and {**held, "free": None if total is None else total - now["vram_used"]}


def card_holders(root: str = "/") -> list:
    """The programs that hold memory of the card, the one that holds the most first (`hardware.card_holders`)."""
    return hardware.card_holders(pci_address(_join(root, "sys", "class", "drm", card(root)["card"])), root)


def _hwmon_dir(device: str) -> str | None:
    base = os.path.join(device, "hwmon")
    try:
        names = sorted(name for name in os.listdir(base) if name.startswith("hwmon"))
    except OSError:
        return None
    return os.path.join(base, names[0]) if names else None


def _number(path: str | None, divisor: float = 1):
    """The number in the file `path` over `divisor`, None when the file is missing or holds no whole number."""
    if path is None:
        return None
    try:
        value = int(_read(path))
    except (GateError, ValueError):
        return None
    return value if divisor == 1 else value / divisor


def gpu_sample(root: str = "/") -> dict:
    """How busy the campaign's card is now: `{"busy_pct", "sclk_mhz", "mclk_mhz", "junction_c", "mem_c", "power_w"}`, from the amdgpu driver's
    files (`gpu_busy_percent`, and under `hwmon/hwmon*`: `freq1_input` and `freq2_input` in Hz, `temp2_input` and `temp3_input` in millidegrees, the
    junction's and the memory's, and `power1_average` in microwatts). A figure whose file cannot be read is None; with no such card all are."""
    try:
        device = _join(root, "sys", "class", "drm", _find_card(root), "device")
    except GateError:
        device = None
    hwmon = _hwmon_dir(device) if device else None

    def sensor(name: str, divisor: float):
        return _number(os.path.join(hwmon, name) if hwmon else None, divisor)

    return {"busy_pct": _number(os.path.join(device, "gpu_busy_percent") if device else None),
            "sclk_mhz": sensor("freq1_input", 1e6), "mclk_mhz": sensor("freq2_input", 1e6),
            "junction_c": sensor("temp2_input", 1000), "mem_c": sensor("temp3_input", 1000), "power_w": sensor("power1_average", 1e6)}


_FDINFO_PDEV = re.compile(r"(?m)^drm-pdev:\s*(\S+)")
_FDINFO_CLIENT = re.compile(r"(?m)^drm-client-id:\s*(\d+)")
_FDINFO_ENGINE = re.compile(r"(?m)^drm-engine-(?:gfx|compute):\s*(\d+) ns")


def gpu_clients(root: str = "/", pci: str | None = None, exclude_pgid: int | None = None) -> dict[str, int]:
    """The GPU time of every client of one GPU: DRM client id -> nanoseconds of graphics plus compute work since it opened the device.

    Read from `/proc/<pid>/fdinfo/<fd>` of every descriptor that links to `/dev/dri/*` and whose `drm-pdev` is `pci` (default: the
    campaign's card, found by `_find_card`; GateError when there is none and `pci` is not given). The desktop that draws on the iGPU is not a
    client of the card. A client id is counted once, however many descriptors and processes hold its file. The processes of group
    `exclude_pgid` and of the session that it leads are left out (the engine's own: the server leads a session of its own, and an engine that it starts may take a
    process group of its own inside it, as Strata's does). A process that cannot be read, or that ends meanwhile, is skipped. GateError when
    /proc cannot be listed."""
    if pci is None:
        pci = pci_address(_join(root, "sys", "class", "drm", _find_card(root)))
    proc = _join(root, "proc")
    try:
        names = os.listdir(proc)
    except OSError as error:
        raise GateError("cannot list %s: %s" % (proc, error)) from error
    found: dict[str, int] = {}
    for name in names:
        if not name.isdigit():
            continue
        if exclude_pgid is not None:
            fields = _stat_fields(int(name), root)
            if fields is None or len(fields) < 4 or str(exclude_pgid) in fields[2:4]:  # the process group is field 5 of the stat line, the session field 6
                continue
        descriptors = _join(proc, name, "fd")
        try:
            numbers = os.listdir(descriptors)
        except OSError:
            continue
        for number in numbers:
            try:
                if not os.readlink(_join(descriptors, number)).startswith("/dev/dri/"):
                    continue
                with open(_join(proc, name, "fdinfo", number), encoding="utf-8", errors="replace") as stream:
                    text = stream.read()
            except OSError:
                continue
            device, client = _FDINFO_PDEV.search(text), _FDINFO_CLIENT.search(text)
            if device is None or client is None or device.group(1) != pci or client.group(1) in found:
                continue
            found[client.group(1)] = sum(int(ns) for ns in _FDINFO_ENGINE.findall(text))
    return found


def gpu_others_ms(before: dict[str, int], after: dict[str, int]) -> float:
    """The GPU time in milliseconds that the clients in `after` ran since `before` (both from `gpu_clients`): the growth of each client that was
    there, and all the time of one that was not (it opened the device in between). A client that has closed its file is not in `after`: its
    time is not known and is left out."""
    return sum(max(0, ns - before[client]) if client in before else ns for client, ns in after.items()) / 1e6


def _uses_a_gpu(directory: str) -> bool:
    """Whether the process whose amdkfd directory is `directory` has a queue on a GPU (an entry of `queues/`, compute or SDMA) or memory of one (a `vram_<gpu>` file above 0, in bytes). Both are looked at:
    a program that starts has memory a moment before its first queue, and one that ends keeps its memory for a while after its last queue has gone. False for a directory that is gone meanwhile."""
    try:
        if any((_number(_join(directory, name)) or 0) > 0 for name in os.listdir(directory) if name.startswith("vram_")):
            return True
        return bool(os.listdir(_join(directory, "queues")))
    except OSError:
        return False


def kfd_clients(root: str = "/", exclude_pgid: int | None = None) -> dict[int, str] | None:
    """The processes that hold the ROCm side of the GPUs, each one with a queue or with memory of a GPU (`_uses_a_gpu`): {pid: command name}. The amdkfd driver gives a directory of
    `/sys/class/kfd/kfd/proc`, named by the pid, to every process that has /dev/kfd open, and loading the runtime opens it. A program that only imported torch is listed there with no queue and 0 bytes:
    it uses no GPU and is not among these. A ROCm program's compute does not show in DRM fdinfo (`gpu_clients`), so this is the only way to see a HIP engine, a ComfyUI that runs torch, or a lab run
    that another job started on the card. The processes of group `exclude_pgid` and of the session that it leads are left out (the arm's own engine). A directory whose process has gone
    meanwhile is skipped. {} when the machine has no amdkfd (nobody can hold it), None when the directory cannot be listed."""
    base = _join(root, "sys", "class", "kfd", "kfd", "proc")
    try:
        names = os.listdir(base)
    except FileNotFoundError:
        return {}
    except OSError:
        return None
    found: dict[int, str] = {}
    for name in names:
        if not name.isdigit() or not _uses_a_gpu(_join(base, name)):
            continue
        if exclude_pgid is not None:
            fields = _stat_fields(int(name), root)
            if fields is not None and len(fields) >= 4 and str(exclude_pgid) in fields[2:4]:
                continue
        try:
            found[int(name)] = _read(_join(root, "proc", name, "comm"))
        except GateError:
            continue
    return found


def kfd_evicted_ms(root: str, pids) -> dict[str, int] | None:
    """The time in milliseconds that the driver has kept the queues of the processes `pids` evicted from each GPU since they opened it, from
    `/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms`: {gpu: ms summed over the pids}, None when no such file can be read. It is the number behind the pause lines that
    Strata prints (and it counts every ROCm engine, llama.cpp's HIP one too, which prints none): the growth of it over a request is the pause that hit the request, and the engine
    prints the sum of the two nodes, so it is twice the real one on this machine (one node is the integrated GPU, which the process holds as well)."""
    total: dict[str, int] = {}
    for pid in pids:
        base = _join(root, "sys", "class", "kfd", "kfd", "proc", str(pid))
        try:
            nodes = sorted(name for name in os.listdir(base) if name.startswith("stats_"))
        except OSError:
            continue
        for node in nodes:
            try:
                total[node[len("stats_"):]] = total.get(node[len("stats_"):], 0) + int(_read(_join(base, node, "evicted_ms")))
            except (GateError, ValueError):
                continue
    return total or None


def threads_kernel_ms(pid: int, root: str = "/") -> dict[int, int] | None:
    """The time in milliseconds that each thread of process `pid` has spent in the kernel since it began (field 15 of /proc/<pid>/task/<thread>/stat, in ticks of 10 ms): `{thread: ms}`, None when
    the process cannot be read. The growth of it over an answer is what the engine waits for in system calls that compute nothing: submissions to the card, reads of the disk, the search for free memory."""
    base = _join(root, "proc", str(pid), "task")
    found = {}
    try:
        threads = os.listdir(base)
    except OSError:
        return None
    for thread in threads:
        try:
            found[int(thread)] = int(_read(_join(base, thread, "stat")).rpartition(")")[2].split()[12]) * 1000 // HZ
        except (GateError, ValueError, IndexError):
            continue  # a thread that ended meanwhile
    return found or None


# ------------------------------------------------------------------ memory

def meminfo(root: str = "/") -> dict:
    """`{"mem_available": bytes, "mem_total": bytes, "swap_used": bytes, "mem_free": bytes}` from /proc/meminfo (MemAvailable; MemTotal;
    SwapTotal - SwapFree; MemFree)."""
    values = {}
    for line in _read(_join(root, "proc", "meminfo")).splitlines():
        match = re.match(r"(\w+):\s+(\d+)\s*kB", line)
        if match:
            values[match.group(1)] = int(match.group(2)) * 1024
    for key in ("MemAvailable", "MemTotal", "SwapTotal", "SwapFree", "MemFree"):
        if key not in values:
            raise GateError("%s has no %s" % (_join(root, "proc", "meminfo"), key))
    return {"mem_available": values["MemAvailable"], "mem_total": values["MemTotal"], "swap_used": values["SwapTotal"] - values["SwapFree"],
            "mem_free": values["MemFree"]}


def vmstat(root: str = "/") -> dict:
    """`{"pswpin": pages, "pswpout": pages}` from /proc/vmstat: the pages the kernel has read back from swap and written to it since boot (4 KiB each,
    `PAGE_BYTES`), and beside them each of `PRESSURE_COUNTERS` that the kernel has (compaction stalls, huge-page collapses, reclaim and migration: the memory being moved
    around). GateError when the file cannot be read, or has no swap counter or a counter that is not a number."""
    path = _join(root, "proc", "vmstat")
    found = {}
    for line in _read(path).splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] in ("pswpin", "pswpout", *PRESSURE_COUNTERS):
            try:
                found[fields[0]] = int(fields[1])
            except ValueError as error:
                raise GateError("%s: %s is not a number: %s" % (path, fields[0], error)) from error
    for key in ("pswpin", "pswpout"):
        if key not in found:
            raise GateError("%s has no %s" % (path, key))
    return found


def swap_in_rate(samples: list, window_s: float) -> float | None:
    """MiB a second that the kernel swapped in over the last `window_s` seconds, from `samples`, `(seconds, pswpin)` oldest first with the newest last.
    The rate is measured from the newest sample that is at least `window_s` older than the last one to the last one, so that it spans the window (and
    at most one sampling period more). None while there is no such sample: the samples do not span the window yet and the rate is not judged. A counter
    that went back (a reboot between two samples) is no swap-in."""
    if not samples:
        return None
    now, pages = samples[-1]
    anchor = None
    for seconds, earlier in samples[:-1]:
        if now - seconds >= window_s:
            anchor = (seconds, earlier)
        else:
            break
    if anchor is None:
        return None
    return max(0, pages - anchor[1]) * PAGE_BYTES / MIB / (now - anchor[0])


# ------------------------------------------------------------------ a quiet machine

def _worked(line: str) -> int:
    """The clock ticks of a cpu line of /proc/stat that were work: user, nice, system, irq, softirq and steal. Idle and iowait are not
    work, and guest time is already inside user time."""
    values = [int(field) for field in line.split()[1:]]
    return sum(values[:3]) + sum(values[5:8])


def _busy_ticks(root: str) -> int:
    """Clock ticks the whole machine spent working (`_worked`)."""
    path = _join(root, "proc", "stat")
    lines = _read(path).splitlines()
    if not lines or not lines[0].startswith("cpu "):
        raise GateError("%s does not start with the cpu line" % path)
    try:
        return _worked(lines[0])
    except ValueError as error:
        raise GateError("%s: %s" % (path, error)) from error


def _busy_by_cpu(root: str) -> dict[int, int]:
    """Clock ticks each CPU spent working (`_worked`), by its number; {} when /proc/stat cannot be read."""
    try:
        return {int(line.split(None, 1)[0][3:]): _worked(line) for line in _read(_join(root, "proc", "stat")).splitlines() if re.match(r"cpu\d", line)}
    except (GateError, ValueError):
        return {}


_CPUS_ALLOWED = re.compile(r"(?m)^Cpus_allowed:\s*([0-9a-f,]+)$")


def _allowed_cpus(root: str, pid: int) -> int | None:
    """The CPUs that process `pid` may run on, one bit for each (`Cpus_allowed` of /proc/<pid>/status, `ff00ff00`: its own affinity inside the CPU set of its cgroup), None when it cannot be read."""
    try:
        mask = _CPUS_ALLOWED.search(_read(_join(root, "proc", str(pid), "status")))
    except GateError:
        return None
    return int(mask.group(1).replace(",", ""), 16) if mask else None


def _cpu_list(text: str) -> int:
    """The CPUs of a list as the kernel writes it (`8-15,24-31`), one bit for each."""
    cpus = 0
    for part in text.split(","):
        first, _, last = part.partition("-")
        cpus |= (2 << int(last or first)) - (1 << int(first))
    return cpus


def _cpu_set_groups(root: str) -> dict[str, tuple[int, int]]:
    """{control group: (the CPUs that it keeps its programs on, one bit for each, the microseconds of CPU that they used since it was made)} of every control group (cgroup v2) that has a CPU set of its own
    (`cpuset.cpus`: systemd's `AllowedCPUs=`; a group below such a one is inside it and is not looked at). The kernel adds the time of a program to its group and to those above it, and it stays there when
    the program ends: nothing in /proc keeps that. {} when there is none."""
    base, found = _join(root, "sys", "fs", "cgroup"), {}
    for directory, below, files in os.walk(base):
        if "cpuset.cpus" not in files or not _first_line(directory, "cpuset.cpus"):
            continue
        below.clear()
        try:
            used = dict(line.split() for line in _read(_join(directory, "cpu.stat")).splitlines())["usage_usec"]
            found["/" + os.path.relpath(directory, base)] = (_cpu_list(_read(_join(directory, "cpuset.cpus.effective"))), int(used))
        except (GateError, KeyError, ValueError):
            continue
    return found


def _in_groups(root: str, pid: int, groups: list) -> bool:
    """Whether process `pid` is in one of the control groups `groups` or in a group below one (the `0::` line of /proc/<pid>/cgroup)."""
    path = (_first_line(root, "proc", str(pid), "cgroup") or "").rpartition("0::")[2]
    return any(path == group or path.startswith(group + "/") for group in groups)


class _Process(NamedTuple):
    """What /proc/<pid>/stat says of a process (`_process_ticks`)."""
    name: str  # the command name
    ticks: int  # the clock ticks that it used, user and system
    children: int  # those of its children that ended, of the ones that it waited for
    kernel: bool  # it is a thread of the kernel


def _process_ticks(root: str, exclude_pgid: int | None = None, excluded: dict | None = None) -> dict:
    """pid -> `_Process` for every process that can be read; one that ends meanwhile is
    skipped. The processes of the process group `exclude_pgid` and of the session that it leads are left out (the engine's: `Guard` asks what the others used, and the engine that
    a server starts may take a group of its own in the server's session), and put into `excluded` when it is given."""
    proc = _join(root, "proc")
    found = {}
    try:
        names = os.listdir(proc)
    except OSError as error:
        raise GateError("cannot list %s: %s" % (proc, error)) from error
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(_join(proc, name, "stat"), encoding="utf-8", errors="replace") as stream:
                text = stream.read()
            # the name may hold spaces and parentheses: the fields start after the last parenthesis
            fields = text[text.rindex(")") + 2:].split()
            ours = exclude_pgid is not None and str(exclude_pgid) in fields[2:4]
            if ours and excluded is None:
                continue
            (excluded if ours else found)[int(name)] = _Process(text[text.index("(") + 1:text.rindex(")")], int(fields[11]) + int(fields[12]), int(fields[13]) + int(fields[14]),
                                                                bool(int(fields[6]) & KERNEL_THREAD))
        except (OSError, ValueError, IndexError):
            continue
    return found


def _disk_sectors(root: str) -> dict[str, int] | None:
    """Sectors (512 bytes each) read plus written since boot, by the name of each whole disk of /proc/diskstats (`_WHOLE_DISK`: sda, nvme0n1, not sda1 or nvme0n1p1);
    None when the file cannot be read. No disk by those names gives {}: the traffic is then not known."""
    path = _join(root, "proc", "diskstats")
    try:
        lines = _read(path).splitlines()
    except GateError:
        return None
    found = {}
    for line in lines:
        fields = line.split()
        if len(fields) > 9 and _WHOLE_DISK.fullmatch(fields[2]):
            try:
                found[fields[2]] = int(fields[5]) + int(fields[9])
            except ValueError as error:
                raise GateError("%s: %s" % (path, error)) from error
    return found


def _gpu_reading(root: str):
    """(busy share of the campaign's card, its clients' GPU time, the processes that hold its ROCm side): None for what cannot be read."""
    try:
        clients = gpu_clients(root)
    except GateError:
        clients = None
    return gpu_sample(root)["busy_pct"], clients, kfd_clients(root)


def quiet(root: str = "/", seconds: float = 2.0, busy_cores: float = 0.5, disk_kbps: float = 2048,
          gpu_busy_pct: float = QUIET_GPU_BUSY_PCT, gpu_others_ms_per_s: float = QUIET_GPU_OTHERS_MS_PER_S) -> dict:
    """Sample the machine for `seconds` and say whether it is quiet enough to measure.

    Returns `{"ok", "why", "busy_cores", "disk_kbps", "disks", "top", "gpu_busy_pct", "gpu_others_ms", "kfd_clients"}`: the whole machine's CPU use in cores, the traffic of
    the whole disks in KiB/s (`disk_kbps` their sum, `disks` each one's: every whole disk of /proc/diskstats is watched, so a model that lives on another disk than today's
    is still seen), and the busiest processes as `(pid, name, cores)`, busiest first, from the deltas of /proc/stat, /proc/<pid>/stat and /proc/diskstats; and the
    campaign's card: its busy share in percent (the higher of the two readings, at the start and the end of the sample), the GPU time in milliseconds that the processes holding
    it ran during the sample (`gpu_others_ms`, from DRM fdinfo: the desktop that draws on the iGPU is not among them) and the processes that held its ROCm side at the start or at the
    end of the sample (`kfd_clients`, `(pid, name)`: a HIP or torch program's compute is not in DRM fdinfo at all, so this is what sees one; any process that has a queue or memory of a GPU
    is a disturbance, because nothing of overgear's holds the card before an engine starts, and one that only loaded the runtime is none).
    `ok` is true when the CPU use is below `busy_cores`, the disk traffic below `disk_kbps`, the card's busy share below `gpu_busy_pct`, the others' GPU time below
    `gpu_others_ms_per_s` per second of the sample and no process holds the card's ROCm side; `why` says each rule that was broken, in words with the figure and the limit. A figure that
    cannot be read is None (the disks: no whole disk in /proc/diskstats, or the file unreadable) and does not decide `ok`, whatever the others say. A process that appears or ends
    during the sample has no CPU rate and is left out; a GPU client that appears counts all its time, one that ends is left out (`gpu_others_ms`).
    """
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    busy0, processes0, sectors0, gpu0, started = _busy_ticks(root), _process_ticks(root), _disk_sectors(root), _gpu_reading(root), _clock()
    _sleep(seconds)
    busy1, processes1, sectors1, gpu1, ended = _busy_ticks(root), _process_ticks(root), _disk_sectors(root), _gpu_reading(root), _clock()
    elapsed = ended - started
    cores = (busy1 - busy0) / HZ / elapsed
    disks = {}
    if sectors0 is not None and sectors1 is not None:
        disks = {name: (sectors1[name] - sectors0[name]) * 512 / 1024 / elapsed for name in sorted(set(sectors0) & set(sectors1))}
    kbps = sum(disks.values()) if disks else None
    rates = [(pid, program.name, (program.ticks - processes0[pid].ticks) / HZ / elapsed)
             for pid, program in processes1.items() if pid in processes0]
    top = sorted((row for row in rates if row[2] > 0), key=lambda row: row[2], reverse=True)[:TOP_PROCESSES]
    readings = [busy for busy in (gpu0[0], gpu1[0]) if busy is not None]
    card_busy = max(readings) if readings else None
    others = gpu_others_ms(gpu0[1], gpu1[1]) if gpu0[1] is not None and gpu1[1] is not None else None
    holders = {**(gpu0[2] or {}), **(gpu1[2] or {})}
    why = []
    if not cores < busy_cores:
        why.append("CPU %.2f cores (limit %g)" % (cores, busy_cores))
    if kbps is not None and not kbps < disk_kbps:
        busiest = max(disks, key=disks.get)
        why.append("disk %.0f KiB/s, %s %.0f (limit %g)" % (kbps, busiest, disks[busiest], disk_kbps))
    if card_busy is not None and not card_busy < gpu_busy_pct:
        why.append("GPU busy %g %% (limit %g)" % (card_busy, gpu_busy_pct))
    if others is not None and not others / elapsed < gpu_others_ms_per_s:
        why.append("other processes ran %.0f ms of GPU work a second (limit %g)" % (others / elapsed, gpu_others_ms_per_s))
    if holders:
        why.append("a ROCm process holds the card: %s" % ", ".join("%s (%d)" % (name, pid) for pid, name in sorted(holders.items())))
    return {"ok": not why, "why": why, "busy_cores": cores, "disk_kbps": kbps, "disks": disks, "top": top, "gpu_busy_pct": card_busy, "gpu_others_ms": others,
            "kfd_clients": sorted(holders.items())}


def _first_line(root: str, *parts: str):
    """The text of one file under `root`, None when it cannot be read."""
    try:
        return _read(_join(root, *parts))
    except GateError:
        return None


def _slot_port(device: str) -> str:
    """The directory of the PCI function whose link is the card's link to its slot. The RX 7900 XTX hangs from a switch soldered on the card (0000:01:00.0, the port to the slot, and
    0000:02:00.0 below it, both of the card's maker and bridges), and the link of its own function (0000:03:00.0) is the one to that switch, whatever the slot trained to: so the topmost
    port of the card's own switch is walked up to. `device` itself for a card with no such switch."""
    port = os.path.realpath(device)
    while _first_line(os.path.dirname(port), "vendor") == CARD_VENDOR and (_first_line(os.path.dirname(port), "class") or "").startswith(PCI_BRIDGE_CLASS):
        port = os.path.dirname(port)
    return port


def machine_state(root: str = "/") -> dict:
    """The settings that make the same machine another one from one night to the next, each as the kernel gives it (None for one that cannot be read): `boot_id`,
    `kernel`, `gpu_power_profile` (the name that the card's `pp_power_profile_mode` marks with a star: `COMPUTE`, `3D_FULL_SCREEN`; the launcher's Vulkan jobs ran under the
    second until the `gfxoff runpm profile` lever of 2026-12-14 made it the first, and a speed from before and after is not the same machine's), `gpu_dpm_level`
    (`power_dpm_force_performance_level`), `gpu_power_cap_w`, `gpu_sclk_max_mhz` (the highest shader clock that OverDrive lets the card reach, `OD_SCLK` of `pp_od_clk_voltage`: None without
    OverDrive), `gpu_link` (the PCIe speed and width that the card trained to with its slot, `_slot_port`; the key is not there while the driver holds the link in a lower power state, whose speed is not
    the slot's: the card is idle when an arm asks, and without the lever `profile` the link may sleep), `cpu_governor`, `cpu_epp`, `cpu_max_mhz` (`scaling_max_freq`: the two clocks are what the
    levers `clock=` and `cpu=` of `scripts/gpu-stability.sh` lower, 2500 and 4300 MHz since 2026-12-20 23:38), `sched_ext` (the scheduler of the machine) and `thp` (the mode of transparent huge
    pages, the word in brackets). An arm records it before its engine starts (`MACHINE_STATE_NOT_COMPARED` are the figures that a verdict does not compare), and a verdict is "not evaluated"
    when two arms of a comparison differ in a figure that both have."""
    try:
        device = _join(root, "sys", "class", "drm", _find_card(root), "device")
    except GateError:
        device = None
    hwmon = _hwmon_dir(device) if device else None
    profile = _first_line(device, "pp_power_profile_mode") if device else None
    marked = re.search(r"(?m)^\s*\d+\s+(\S+?)\*\s*:", profile or "")
    cap = _number(os.path.join(hwmon, "power1_cap") if hwmon else None, 1e6)
    top_clock = re.search(r"(?i)OD_SCLK:\s+0:\s*\d+\s*MHz\s+1:\s*(\d+)\s*MHz", (_first_line(device, "pp_od_clk_voltage") if device else None) or "")
    port = _slot_port(device) if device else None
    speed = _first_line(port, "current_link_speed") if port else None
    width = _first_line(port, "current_link_width") if port else None
    states = _first_line(device, "pp_dpm_pcie") if device else None  # the link's power states, the lowest first, the one in use marked with a star at the end of its line
    link = {"gpu_link": "%s x%s" % (speed, width) if speed and width else None} if not states or states.endswith("*") else {}
    cpu = ("sys", "devices", "system", "cpu", "cpu0", "cpufreq")
    thp = re.search(r"\[(\w+)\]", _first_line(root, "sys", "kernel", "mm", "transparent_hugepage", "enabled") or "")
    return {"boot_id": _first_line(root, "proc", "sys", "kernel", "random", "boot_id"), "kernel": _first_line(root, "proc", "sys", "kernel", "osrelease"),
            "gpu_power_profile": marked.group(1) if marked else None,
            "gpu_dpm_level": _first_line(device, "power_dpm_force_performance_level") if device else None,
            "gpu_power_cap_w": cap, "gpu_sclk_max_mhz": int(top_clock.group(1)) if top_clock else None, **link,
            "cpu_governor": _first_line(root, *cpu, "scaling_governor"), "cpu_epp": _first_line(root, *cpu, "energy_performance_preference"),
            "cpu_max_mhz": _number(_join(root, *cpu, "scaling_max_freq"), 1e3),
            "sched_ext": _first_line(root, "sys", "kernel", "sched_ext", "root", "ops"), "thp": thp.group(1) if thp else None}


# ------------------------------------------------------------------ the CPU that other programs use

class _CpuSample(NamedTuple):
    """What the guard reads of the CPU at one moment (`_cpu_sample`). A set of CPUs is one bit for each."""
    clock: float  # monotonic seconds
    moment: float  # epoch seconds
    others: dict  # `_process_ticks` of the programs that are neither the engine's group nor this process
    ours: dict  # and of those that are
    busy: dict  # `_busy_by_cpu`
    groups: dict  # `_cpu_set_groups`
    engine: int  # the CPUs that the engine may run on
    apart: dict  # {pid: its CPUs} of the programs of `others` that a CPU set keeps off half of the engine's
    pinned: set  # those of `apart` that only their own affinity keeps there (`taskset`), and no control group


class _Held(NamedTuple):
    """A control group or a program that a CPU set kept off half of the engine's CPUs between two samples (`_held`)."""
    cpus: int  # the CPUs that it is kept on, one bit for each
    cores: float  # what it is known to have used
    whole: bool  # whether that is all that it used, its programs that ended among them


def _leaves_half(engine: int, cpus: int) -> bool:
    """Whether a program that is kept on `cpus` leaves the engine at least half of the CPUs that it may run on, `engine`."""
    return 2 * (engine & ~cpus).bit_count() >= engine.bit_count() > 0


def _cpu_sample(root: str, pgid: int) -> _CpuSample | None:
    """The CPU at this moment, for the engine of process group `pgid`; None when /proc cannot be listed. A thread of the kernel is never `apart`: nobody confined it, and it starts nothing. Most of them
    belong to one CPU or to half of them (276 of 494 on 2026-12-22), and those used 0.03 cores in all beside a load of 60. A program that ended before its CPUs were read is left out, as if it had ended
    before the sample.

    The cost is two files of each program and one reading of the control groups, 25 ms for a thousand processes, every sample of the guard."""
    ours: dict = {}
    try:
        others = _process_ticks(root, exclude_pgid=pgid, excluded=ours)
    except GateError:
        return None
    if os.getpid() in others:
        ours[os.getpid()] = others.pop(os.getpid())
    clock, moment, busy, groups = time.monotonic(), time.time(), _busy_by_cpu(root), _cpu_set_groups(root)
    engine = _allowed_cpus(root, pgid) or sum(1 << cpu for cpu in busy)
    holding = [path for path, (cpus, _) in groups.items() if _leaves_half(engine, cpus)]
    apart, pinned = {}, set()
    for pid in [pid for pid, program in others.items() if not program.kernel]:
        cpus = _allowed_cpus(root, pid)
        if cpus is None and _first_line(root, "proc", str(pid), "stat") is None:
            del others[pid]
        elif cpus is not None and _leaves_half(engine, cpus):
            apart[pid] = cpus
            if not _in_groups(root, pid, holding):
                pinned.add(pid)
    return _CpuSample(clock, moment, others, ours, busy, groups, engine, apart, pinned)


def _held(before: _CpuSample, now: _CpuSample, cores: dict) -> list[_Held]:
    """What a CPU set kept off half of the engine's CPUs between two samples: the control groups that have one, and the programs that nothing but their own affinity confines. `cores` has what each program
    that is in both samples used.

    A group keeps the time of its programs that ended, so all that it used is known, from 0 when it began since the sample before. It is not known of a group that has gone since, its counter with it, of
    one that was removed and made again (the counter went back), and of one that used more than its CPUs can have given since then: that one was there, and got its set while it ran. Of a program that only
    its own affinity confines it is known while it is in both samples and no child of it ended: those take their time with them (what the program has of it is of their whole life)."""
    seconds, held = now.clock - before.clock, []
    for path, (cpus, used) in now.groups.items():
        since = (used - before.groups.get(path, (cpus, 0))[1]) / 1e6 / seconds
        whole = since >= 0 and (path in before.groups or since <= 1.1 * cpus.bit_count())  # a tenth of room, because the counters are read after the clock
        held.append(_Held(cpus, since if whole else 0.0, whole))
    held += [_Held(cpus, 0.0, False) for path, (cpus, _) in before.groups.items() if path not in now.groups]
    for pid in now.pinned:
        held.append(_Held(now.apart[pid], cores.get(pid, 0.0), pid in before.others and now.others[pid].children == before.others[pid].children))
    held += [_Held(before.apart[pid], 0.0, False) for pid in before.pinned if pid not in now.others]
    return [each for each in held if _leaves_half(now.engine, each.cpus)]


def _cpu_of_others(before: _CpuSample, now: _CpuSample) -> tuple | None:
    """What the programs that are neither the engine's group nor this process used of the CPU between two samples, as a row of `Guard.others_cpu`; None when no program is in both.

    The figure is of the programs that may run where the engine runs. What a CPU set keeps off half of the engine's CPUs (`_held`: the machine's queue of heavy jobs runs them on one half of the processor
    while an arm runs) leaves the engine the other half, and what it used is said beside the figure. There is one such region of CPUs and not a union of them: programs held to the two halves of the
    processor leave the engine none. Of several it is the one that leaves least to the others: the one whose programs used most.

    The figure is the larger of two readings: the ticks of the programs that are in both samples, and what the CPUs worked, less the ticks of the engine and of this process (all those of a process that
    began since the sample before), less what was used in the region. A program that ended between the two samples took its ticks with it, and only the second reading has them: a build is made of such
    programs, and so is most of what the queue's jobs do. What was used in the region and is not known (`_Held.whole`) was used on the CPUs that it is held to. The second reading leaves those out then, or
    the whole region when that says more, and takes all of the engine's work off the rest: a lower bound for the programs that lived less than a sample. (Where the engine's threads worked is not a way
    out: the kernel says the last CPU of a thread, and in samples of 5 s on 2026-12-22 that put up to 1.9 of 8.5 cores on the wrong half.) What was confined and is in neither sample, because it began and
    ended between them, cannot be told from the others and is counted with them."""
    seconds = now.clock - before.clock
    cores = {pid: (program.ticks - before.others[pid].ticks) / HZ / seconds for pid, program in now.others.items() if pid in before.others}
    if not cores:
        return None
    own = sum(program.ticks - (before.ours[pid].ticks if pid in before.ours else 0) for pid, program in now.ours.items()) / HZ / seconds
    busy = {cpu: (ticks - before.busy[cpu]) / HZ / seconds for cpu, ticks in now.busy.items() if cpu in before.busy}
    held = _held(before, now, cores)

    def reading(region: int) -> tuple:
        inside = [each for each in held if not each.cpus & ~region]
        free = {pid: used for pid, used in cores.items() if pid not in now.apart or now.apart[pid] & ~region}
        busiest = max(free, key=free.get, default=None)
        unknown = functools.reduce(operator.or_, (each.cpus for each in inside if not each.whole), 0)
        worked = max(sum(used for cpu, used in busy.items() if not left >> cpu & 1) - sum(each.cores for each in inside if each.whole and each.cpus & ~left) for left in (unknown, region))
        return max(sum(free.values()), worked - own), busiest, now.others[busiest].name if free else None, free.get(busiest, 0.0), sum(each.cores for each in inside)

    regions = sorted({0, *(each.cpus for each in held)}, reverse=True)
    return before.moment, now.moment, *min(map(reading, regions), key=lambda row: row[0])


# ------------------------------------------------------------------ the memory guard

class Guard(threading.Thread):
    """Watch the memory while an engine runs and stop its process group before the machine swaps itself to a halt.

    `start()` takes a sample at once and then one every `period_s` seconds. Two rules stop the group (the first that holds, memory first), and
    the guard then sets `tripped` and `reason` (the sentence), sends SIGTERM to the group, and SIGKILL after `kill_grace_s` seconds if a member is
    still there:

    - MemAvailable below `mem_min_gib` GiB: `tripped = "mem_available"`;
    - the kernel swaps pages back in (`pswpin`, `vmstat`) at `swap_in_max_mib_s` MiB a second or more over the last `swap_in_window_s` seconds
      (`swap_in_rate`: from the newest sample that is at least the window old to the newest) while MemAvailable is below `swap_in_mem_gib` GiB:
      `tripped = "swap_in"`. Until the samples span the window the rate is not judged, so a window longer than the guard has run trips nothing. The
      swap in use that only grows is no rule: with a zram swap and `vm.swappiness` 150 the kernel moves idle pages out without any pressure, and
      the three arms that a limit on that growth stopped on 2026-12-08 had 7 to 49 GiB of MemAvailable ([PITFALLS.md], "The swap guard stopped arms
      that had memory to spare"). Pages read back in while memory is short are what thrashing is.

    `other_kfd` collects, from every sample, the processes outside the engine's group and session that hold the ROCm side of the card ({pid: command name}, `kfd_clients`: with a queue or memory of a
    GPU, so a program that only loaded the runtime enters it when it takes one of them, and not before): their compute is not in the DRM fdinfo that the quiet gate reads, so this is what shows
    that something else used the card while the arm ran.

    `series` holds one `(time, mem_available, swap_used, vram_used, gpu)` per sample, in bytes and epoch seconds, `vram_used` None when the card
    cannot be read, `gpu` the `gpu_sample` of the moment (its clocks, temperatures, power and busy share, each None when it cannot be read).

    `engine_memory` holds one `(time, engine_memory of the group's leader and of what it started)` per sample from `loaded()` on, without those in which the driver said nothing: memory that the engine asked of the card and
    that is in the PC's memory slows every use of it, and nothing in the engine's log tells.

    `drop_files` are the engine's own files: until `loaded()` is called (the engine is ready), a sample whose MemFree is under
    `DROP_BELOW_FREE_MIB` (the launcher's threshold) drops their clean page cache (`drop_model_cache`) and counts it in `drops`. A resident
    start refills that cache while it loads, and with swappiness 150 the kernel swaps the engine out instead of dropping it ([PITFALLS.md],
    "Swap bursts at resident starts"): the launcher's supervisor drops it at its samples, and so does the guard of an arm.

    The thread ends when it has tripped, when `stop()` is called, or when the group is gone (so a process group id that
    the system reuses later is never signalled). A sample that cannot be read is noted once through `log` and skipped; a /proc/vmstat that cannot
    be read is noted once too and leaves the swap-in rule unjudged for that sample, the floor still holds.
    The group must be a child's: `pgid` 0, 1, a negative number, or the caller's own group is refused, since
    `os.killpg(0, ...)` would stop overgear itself. `swap_in_window_s` must be above zero.
    """

    kill_grace_s = 5.0

    def __init__(self, pgid: int, root: str = "/", mem_min_gib: float = 3.0, swap_in_max_mib_s: float = 256.0, swap_in_window_s: float = 15.0,
                 swap_in_mem_gib: float = 6.0, period_s: float = 5.0, log: Callable[[str], object] | None = None, drop_files: list | None = None):
        if pgid <= 1 or pgid == os.getpgrp():
            raise ValueError("refusing to guard process group %d: not a child's group" % pgid)
        if swap_in_window_s <= 0:
            raise ValueError("the swap-in window must be above zero, got %g s" % swap_in_window_s)
        super().__init__(name="overgear-guard-%d" % pgid, daemon=True)
        self.pgid = pgid
        self.root = root
        self.mem_min_gib = mem_min_gib
        self.swap_in_max_mib_s = swap_in_max_mib_s
        self.swap_in_window_s = swap_in_window_s
        self.swap_in_mem_gib = swap_in_mem_gib
        self.period_s = period_s
        self.tripped: str | None = None
        self.reason: str | None = None  # the sentence of the trip ("MemAvailable 2.00 GiB is below 3.00 GiB"), set with `tripped`
        self.series: list[tuple] = []
        # (epoch seconds of the sample before, of this one, cores, pid, name, cores of that process, cores of the confined programs) of each sample after the first: the CPU that the programs other than the
        # engine and this one used between the two (`_cpu_of_others`), the busiest of them (None when there was none), and what the programs that are kept off half of the engine's CPUs used, which is
        # not in the first figure
        self.others_cpu: list[tuple] = []
        self.other_kfd: dict[int, str] = {}
        self.engine_memory: list[tuple[float, dict]] = []
        self.drop_files = list(drop_files or [])
        self.drops = 0  # samples that dropped the page cache of drop_files while the engine started
        self._loaded = threading.Event()
        self._log = log
        self._halt = threading.Event()
        self._unreadable_noted = False
        self._vmstat_noted = False
        self._swap_ins: list[tuple[float, int]] = []  # (monotonic seconds, pswpin) of the samples that `swap_in_rate` still needs: the window and the one before it
        self._cpu_before: _CpuSample | None = None

    def stop(self) -> None:
        """End the sampling; the process group is left alone."""
        self._halt.set()

    def vram_peak(self, since: float = 0.0) -> tuple[int, float] | None:
        """`(bytes, time)` of the highest VRAM in use among the samples taken at `since` (epoch seconds) or later, the earliest when two are alike; None when no such sample could
        read the card. A sample is every `period_s` seconds, so a rise that lasted less than that may fall between two: it is the peak the guard saw, not the card's own."""
        rows = [(row[3], row[0]) for row in self.series if row[0] >= since and row[3] is not None]
        return max(rows, key=lambda row: row[0]) if rows else None

    def sample_engine_memory(self) -> None:
        """Add to `engine_memory` where the engine's memory is now. An arm asks for it once more when the last answer has ended: a short one can end between two samples."""
        held = engine_memory(self.pgid, self.root)
        if held is not None:
            self.engine_memory.append((time.time(), held))

    def loaded(self) -> None:
        """The engine is ready: no sample drops its files' cache any more (it reads them only while it loads)."""
        self._loaded.set()

    def is_loaded(self) -> bool:
        return self._loaded.is_set()

    def _say(self, text: str) -> None:
        if self._log is not None:
            self._log(text)

    def _group_exists(self) -> bool:
        try:
            os.killpg(self.pgid, 0)
        except (ProcessLookupError, PermissionError):
            return False
        return True

    def _vram_used(self):
        try:
            return card(self.root)["vram_used"]
        except GateError:
            return None

    def _breach(self, memory: dict, swap_in_mib_s: float | None):
        """(reason, text) when a limit is crossed, else None. `swap_in_mib_s` is the rate of `swap_in_rate`, None when it is not judged."""
        if memory["mem_available"] < self.mem_min_gib * GIB:
            return "mem_available", "MemAvailable %.2f GiB is below %.2f GiB" % (
                memory["mem_available"] / GIB, self.mem_min_gib)
        if swap_in_mib_s is not None and swap_in_mib_s >= self.swap_in_max_mib_s and memory["mem_available"] < self.swap_in_mem_gib * GIB:
            return "swap_in", "swapped in %.0f MiB/s over the last %g s with MemAvailable %.2f GiB (limits %g MiB/s and %g GiB)" % (
                swap_in_mib_s, self.swap_in_window_s, memory["mem_available"] / GIB, self.swap_in_max_mib_s, self.swap_in_mem_gib)
        return None

    def _swap_in_rate(self) -> float | None:
        """Take the sample of `pswpin` and return the rate over the window (`swap_in_rate`), None when it is not judged: the counter cannot be read, or
        the samples do not span the window yet. The samples older than the one that anchors the window are dropped."""
        try:
            pages = vmstat(self.root)["pswpin"]
        except GateError as error:
            if not self._vmstat_noted:
                self._vmstat_noted = True
                self._say("guard: %s; the swap-in rate is not judged without it" % error)
            return None
        self._swap_ins.append((time.monotonic(), pages))
        rate = swap_in_rate(self._swap_ins, self.swap_in_window_s)
        now = self._swap_ins[-1][0]
        while len(self._swap_ins) > 2 and now - self._swap_ins[1][0] >= self.swap_in_window_s:
            del self._swap_ins[0]  # the second is old enough to anchor the window: the first is of no use any more
        return rate

    def _sample_others_cpu(self) -> None:
        """Add to `others_cpu` what the programs that are neither the engine's group nor this process (overgear's own: its client, its guard) used of the CPU since the sample before (`_cpu_of_others`). A
        burst of an agent or of a test suite during an arm slows the engine's CPU threads (a cold read computes experts on 12 of them) and nothing else records it."""
        before, now = self._cpu_before, _cpu_sample(self.root, self.pgid)
        if now is None:
            return
        self._cpu_before = now
        row = _cpu_of_others(before, now) if before is not None and now.clock > before.clock else None
        if row is not None:
            self.others_cpu.append(row)

    def _stop_group(self) -> None:
        try:
            os.killpg(self.pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.monotonic() + self.kill_grace_s
        while time.monotonic() < deadline:
            if not self._group_exists():
                return
            time.sleep(0.05)
        try:
            os.killpg(self.pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def run(self) -> None:
        # A SIGTERM sent to the process must reach the main thread, whose blocking call it interrupts (`jobs.sigterm_unwinds`): the kernel may give a signal
        # addressed to the process to any thread that does not block it, and this thread lives for the whole arm.
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        while self._group_exists():
            try:
                memory = meminfo(self.root)
            except GateError as error:
                if not self._unreadable_noted:
                    self._unreadable_noted = True
                    self._say("guard: %s; sampling goes on" % error)
            else:
                self.series.append((time.time(), memory["mem_available"], memory["swap_used"], self._vram_used(), gpu_sample(self.root)))
                self.other_kfd.update(kfd_clients(self.root, exclude_pgid=self.pgid) or {})
                self._sample_others_cpu()
                if self._loaded.is_set():
                    self.sample_engine_memory()
                breach = self._breach(memory, self._swap_in_rate())
                if not breach and self.drop_files and not self._loaded.is_set() and memory["mem_free"] < DROP_BELOW_FREE_MIB * 1024 * 1024:
                    drop_model_cache(self.drop_files)
                    self.drops += 1
                if breach:
                    self.tripped, self.reason = breach[0], breach[1]  # before the signals: whoever sees the group die can see why
                    try:
                        self._say("guard: %s: stopping process group %d" % (breach[1], self.pgid))
                    finally:
                        self._stop_group()
                    return
            if self._halt.wait(self.period_s):
                return


# ------------------------------------------------------------------ an engine that a killed run left

def _stat_fields(pid: int, root: str) -> list[str] | None:
    """The fields of /proc/<pid>/stat after the command name (the first is the state, field 3), or None when the process is not
    there. The name may hold spaces and parentheses: the fields start after the last parenthesis."""
    try:
        with open(_join(root, "proc", str(pid), "stat"), encoding="utf-8", errors="replace") as stream:
            return stream.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None


def start_ticks(pid: int, root: str = "/") -> int | None:
    """When process `pid` started, in clock ticks since boot (field 22 of /proc/<pid>/stat); None when there is no such process.
    The pid and this time name a process for good: the pid alone is used again by another process, and after a reboot."""
    fields = _stat_fields(pid, root)
    try:
        return int(fields[19]) if fields and len(fields) > 19 else None
    except ValueError:
        return None


def alive(pid: int, root: str = "/") -> bool:
    """Whether process `pid` exists and is not a zombie: a process that is dead and waits for its parent to collect it is not alive."""
    fields = _stat_fields(pid, root)
    return fields is not None and fields[0] not in ("Z", "X")


def group_alive(pgid: int, root: str = "/") -> bool:
    """Whether a process of group `pgid` is alive (not a zombie), the leader or any other member.

    `os.killpg(pgid, 0)` says whether the group has a member at all; a zombie leader that nobody has collected keeps answering yes, so
    the members are looked at one by one in `<root>/proc` (the fields after the name: the state, the parent, then the group, field 5).
    """
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    proc = _join(root, "proc")
    try:
        names = os.listdir(proc)
    except OSError as error:
        raise GateError("cannot list %s: %s" % (proc, error)) from error
    for name in names:
        if name.isdigit():
            fields = _stat_fields(int(name), root)
            if fields and len(fields) > 2 and fields[0] not in ("Z", "X") and fields[2] == str(pgid):
                return True
    return False


def _wait_group_gone(pgid: int, root: str, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while True:
        if not group_alive(pgid, root):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(STOP_POLL_S)


def _signal_group(pgid: int, number: int) -> bool:
    """Send `number` to the group; False when it is no longer there."""
    try:
        os.killpg(pgid, number)
    except ProcessLookupError:
        return False
    except PermissionError as error:
        raise GateError("cannot signal process group %d: %s" % (pgid, error)) from error
    return True


def stop_leftover(entry: dict, root: str = "/", grace_s: float = 15.0) -> str:
    """Stop the engine that an overgear killed with SIGKILL (or a reboot) left running; say what was found.

    `entry` is `{"arm": name, "pgid": process group id, "start_ticks": start time of the group's leader}`, as
    `series` records it in `progress.json` when an arm's engine starts. The engine leads a session of its own, so it survives
    its overgear and keeps the card. The result is one of:

    - `"gone"`: there is no process with that id; nothing was sent;
    - `"not ours"`: the id belongs to a process that started at another time: the system used it again. Nothing is sent to it;
    - `"stopped"`: SIGTERM went to the group, SIGKILL after `grace_s` seconds if a member was still alive, and no member is alive
      any more (the whole group is waited for, not only its leader; a zombie is dead: its parent has not collected it).

    The recorded start time is compared with the leader's before anything is sent; after that the group's id cannot be another
    group's, since it cannot be used again while a member lives.

    Raises GateError when a member is still alive `KILL_WAIT_S` seconds after SIGKILL, and ValueError for a group that is not a
    child's (0, 1, a negative number, the caller's own), since `os.killpg(0, ...)` would stop overgear itself.
    """
    pgid = entry["pgid"]
    if pgid <= 1 or pgid == os.getpgrp():
        raise ValueError("refusing to stop process group %d: not a child's group" % pgid)
    found = start_ticks(pgid, root)
    if found is None:
        return "gone"
    if found != entry["start_ticks"]:
        return "not ours"
    if not _signal_group(pgid, signal.SIGTERM):
        return "gone"
    if _wait_group_gone(pgid, root, grace_s):
        return "stopped"
    _signal_group(pgid, signal.SIGKILL)
    if not _wait_group_gone(pgid, root, KILL_WAIT_S):
        raise GateError("process group %d is still there %g s after SIGKILL" % (pgid, KILL_WAIT_S))
    return "stopped"


# ------------------------------------------------------------------ the page cache

def warm_model_cache(paths: list[str]) -> float:
    """Read every file in `paths` through, one after the other (a plain streaming read in blocks of `WARM_BLOCK_BYTES`), so that its pages are in the
    page cache when the engine starts, and return the seconds it took. The counterpart of `drop_model_cache` for an engine whose launch drops nothing:
    llama.cpp keeps some tensors on the CPU, mapped from the file, and reads them on demand while it decodes, so an arm that starts with the file
    cold decodes slower until it has touched them all (PITFALLS.md, "The first arm of a series reads the model file from the disk"); read first, every
    arm starts from the same cache state. A path named twice, or by two links, is read once. A file that cannot be read is skipped: the engine says so
    when it needs it."""
    started = time.monotonic()
    block = memoryview(bytearray(WARM_BLOCK_BYTES))
    files = {}
    for path in paths:
        files.setdefault(os.path.realpath(path), path)
    for path in files.values():
        try:
            with open(path, "rb", buffering=0) as stream:
                with contextlib.suppress(OSError):
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                while stream.readinto(block):
                    pass
        except OSError:
            continue
    return time.monotonic() - started


def drop_model_cache(paths: list[str]) -> int:
    """Drop the clean page cache of the model files in `paths` (the launcher's `drop_page_cache`: posix_fadvise
    DONTNEED, no privilege) so that every arm starts as cold as the others. Returns how many files were advised."""
    return drop_page_cache(paths)
