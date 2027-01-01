"""The load log of every GPU hold, the record of a power-off, and the stop that follows it.

The PC went off on 2026-12-19 at 11:30:44 and 22:33:35 and on 2026-12-20 at 01:05:35: no kernel message and no shutdown in the journal. The last two came 4 to 6 seconds after the card
and the CPU went from idle to full load together (card 151 and 170 W, CPU 95 and 96 C). A log of the card and the CPU, one line every 2 s and written to the disk each time, was started by hand, and it
is the only thing that showed it. The cause is not proved, and nothing here says what it is. What overgear does is see it and not walk into it again:

- **The load log.** While a job holds the GPU (`watching`, taken by `series.gpu_lock`, which every GPU hold of overgear ends in) a thread of that process writes a line every `PERIOD_S` seconds to
  `<lab>/power/<the first 8 characters of the boot id>.log`: the card's power, junction and memory temperature, shader clock and busy share, the CPU's temperature and busiest clock, and the load average
  (`Load`), each as the files of sysfs and procfs give it, `-` for one that cannot be read. It is made of a few small reads, it never raises and a log that cannot be written is said once and left
  (the hold goes on). Each line is flushed and synced when it is written: a power loss leaves the last seconds. A line that begins `# ` is a marker: `# boot` (the boot's id and kernel, once, when the
  file is made), `# begin` (a hold: when, the process, the step, the campaign, the job file, and `gate.machine_state` as it was) and `# end`. The last 30 files are kept; nothing else of the
  directory is touched.
- **A long step of the CPU is a step too.** A build, the simulator of the experts and the CPU reference of the numerics run for hours on every core with no GPU held, and a power-off there left a record
  with no step. They keep the load log under a name of their own and are refused by it as a hold is: the builds (`code.bounded_run(step=)` for a code job, the batch's base variant and an exam; `improve`'s
  build and simulator and `experts simulate` take the GPU lock, which `series.gpu_lock` keeps under their name), and the CPU reference of `numerics.run` when it runs outside the hold
  (`watching(..., gpu=False)`). A CPU step may run beside a hold of the GPU of another process, so a load log can have two holds open at its end (`parse_log`) and each has a record of its own, with the
  lines written since its own begin: the time and the last figures of a record are of the step that was under way, and never of a hold that had ended before it.
- **A power-off is told from a shutdown and a kill** by the first overgear command that looks after the boot (`examine`, called by the guard of every hold and by `scripts/overgear machine`). A hold of an old
  boot that has a `# begin` and no `# end` (`parse_log`), and a job file whose `boot_id` is not this boot's and that still says `running` or was recorded as lost (`jobs.submit` writes the boot id), say that
  something of overgear was under way when that boot ended. A kill (SIGKILL, the memory guard, the OOM killer) leaves the machine up, so the boot is the same and nothing is seen. For another boot two
  signs say how it ended (`verdict_of`): the surest is `/var/log/wtmp` (`wtmp_says`: a normal user may read it, `last -x` prints it): `systemd-update-utmp.service` writes a `shutdown` record when it is stopped,
  early in an orderly shutdown, with `/var/log` still mounted, and a power loss leaves none between that boot's `reboot` record and the next one. The second is the last lines of the boot's system journal
  (`journal_tail`: `journalctl --system`, which a normal user may run; a function that the tests replace): logind's `The system will reboot now!`, journald giving up `/var/log`, the shutdown target
  (`ended_orderly`). This machine's `/var/log` is a mount of its own, so the journal of a boot stops there (`journalctl --smart-relinquish-var`) and silence in it is no proof. Agreeing signs decide
  (a **shutdown** records nothing; a **power-off** is recorded); signs that disagree, a journal's silence alone, and no sign at all are **unknown** (`UNKNOWN_SAYS`), which is shown and never taken for a
  power-off. The records of one boot are one power-off, whatever their number (`_repeated` pairs only records of different boots).
- **The record**, `<lab>/power/OFF.jsonl`, one JSON line for each stop that was a power-off or unknown (`OFF_KEYS`): when, the campaign, the job, the step (the reason of the hold: `series s3 of <slug>`),
  the last `LOAD_LINES` lines of the load log, and the machine's settings as they were when the hold began (`gate.machine_state`: the card's power cap and profile, the governor, the kernel). Every boot that
  was looked at is written to `CHECKED.jsonl`, so that it is looked at once.
- **What it changes** (`guard`, called by `series.hold_gpu` before anything is asked of the launcher and again by `watching`, under the lock): a step whose hold is the one that was under way when the
  machine went off is not started again by a loop, a batch or a series that goes on by itself: the hold raises `PowerOffError`, whose sentence says what happened, the figures of the last line of the
  load log and the flag that lets one start go (`--after-power-off`, a word of the command line before the command, for one start: it is written to `AFTER.jsonl`, which clears the records it lets
  go). A second power-off within `REPEAT_HOURS` hours of another gives no GPU hold to any step until a person passes the flag. `improve` ends with the sentence, `batch` stops with it, a series is stopped
  with it and goes on with `series resume` and the flag. An unknown stop is shown and never blocks.
- **A clock limit that is missing** (`firemine.limits`: installed against the power-offs, and not in force since a boot) stops every step too: `LimitsError`, whose sentence is the user's, with the way
  back. No flag passes it: a PC that is known to go off without its limits is not tried again.

Every file is read from under `root` ("/" on the machine), as `overgear.gate` does, and the lab is `paths.lab_root()`, so the tests give both a temporary directory. `ACTIVE` is False in the tests of the other
modules (`tests/overgear/__init__.py`): they take holds on the machine they run on, and a record of its own power-offs must not stop them.
"""

from __future__ import annotations

import contextlib
import fcntl
import glob
import itertools
import json
import math
import os
import re
import struct
import subprocess
import threading
from collections.abc import Callable, Iterator
from datetime import datetime

from firemine import limits, notice
from overgear import gate, paths
from overgear.common import now as _now

POWER_DIR = "power"
OFF_FILE, AFTER_FILE, CHECKED_FILE, LOCK_FILE = "OFF.jsonl", "AFTER.jsonl", "CHECKED.jsonl", "LOCK"
# How many load logs stay (the newest by their time), and how often a line is written, in seconds.
KEEP_LOGS = 30
PERIOD_S = 2.0
# A hold that wrote nothing for longer than this, in seconds, when another step began had been killed: in the first real log (104 holds, 2026-12-20 to 22) the longest silence inside a hold was 32 s.
SILENT_S = 60
# How many of the last lines of the load log a record keeps, and how many of the last lines of a boot's journal are read.
LOAD_LINES = 5
JOURNAL_LINES = 1000
JOURNAL_TIMEOUT_S = 20.0
# Two power-offs this many hours apart or less are one too many: no hold is given until a person passes the flag.
REPEAT_HOURS = 24
FLAG, ENV_FLAG = "--after-power-off", "OVERGEAR_AFTER_POWER_OFF"
ENV_JOB = "OVERGEAR_JOB"  # the path of a job's own file (`overgear.campaign.ENV_JOB`: the same word, which this module cannot import)
POWER_OFF, SHUTDOWN, UNKNOWN = "power-off", "shutdown", "unknown"
UNKNOWN_SAYS = "the machine stopped or was restarted"
OFF_KEYS = ("id", "at", "at_from", "found", "boot_id", "verdict", "campaign", "job", "job_file", "command", "step", "ended", "load_log", "machine_state")
FIELDS = ("gpu_w", "junc", "mem", "sclk", "busy", "cpu_c", "cpu_mhz", "load")
# False in the tests of the other modules: see the text above.
ACTIVE = True

_LOG_NAME = re.compile(r"[0-9a-f]{8}\.log")
# The two signs that a boot ended because it was asked to, and what each says of one boot: `ORDERLY` (the sign is there) or `CUT_OFF` (it is not, in a place that would have it).
ORDERLY, CUT_OFF = "orderly", "cut off"
# The sign that a normal user can read and that is surest is the `shutdown` record of `/var/log/wtmp` (`last -x` prints it as `shutdown system down`): `systemd-update-utmp.service` writes it when
# it is stopped, which `Conflicts=shutdown.target` does before `shutdown.target`, with `/var/log` still mounted. A power loss, a hard reset and a kernel crash leave a `reboot` record with none before the
# next one: in this machine's file 60 of the 87 boots that ended have the record and 27 have not (the three power-offs of 2026-12-19 and 20 are among the 27). The file is `struct utmp` of glibc, 384 bytes a record on a 64-bit Linux: a short type, `ut_user` at 44 (32 bytes), the
# seconds of `ut_tv` at 340.
WTMP = ("var", "log", "wtmp")
UTMP_SIZE, UTMP_USER, UTMP_USER_SIZE, UTMP_SECONDS = 384, 44, 32, 340
UTMP_RUN_LVL, UTMP_BOOT_TIME = 1, 2
# How long after its `shutdown` record a boot may still have been up, in seconds: the record is written early, and what runs is given 90 s to stop.
SHUTDOWN_S = 300
# The second sign is in the last lines of the boot's system journal (systemd 262, read from this machine's binaries and units): logind's `The system will reboot now!` (also `power off`, `halt`, `kexec`)
# when the shutdown begins, journald's `Received client request to relinquish /var/log/journal/...` when `systemd-journal-flush.service` stops (it hands `/var/log`, a mount of its own here, back: what
# is written after goes to `/run` and is lost), and systemd's `Reached target System Shutdown.` (the unit descriptions are those of `systemctl cat`). **Not** `Journal stopped`: the journald of the
# initrd writes that at the start of every boot, and a boot that went off a minute after it began would read as a shutdown. The patterns are tested on fixtures; no orderly end of this machine's own
# journal was left to test them on (its three boots all ended in a power-off or are running), so they are the second sign and never the only one.
_ORDERLY = re.compile(r"systemd-logind\[\d+\]: .*The system will (?:power off|reboot|halt|kexec) now!"
                      r"|systemd-journald\[\d+\]: Received client request to relinquish /var/log/journal"
                      r"|systemd\[1\]: Reached target (?:System Shutdown|System Power Off|System Reboot|System Halt|Late Shutdown Services)\.")
# Boot ids that this process has looked after (`examine`), by the directory of the log and the id of the boot: an old boot does not change while the process lives.
_EXAMINED: set = set()


class PowerOffError(RuntimeError):
    """A hold is refused because the machine went off with that step under way (or went off twice within a day): the sentence says what happened and what to pass to go on."""


class LimitsError(PowerOffError):
    """A hold is refused because a clock limit against the power-offs is missing (`firemine.limits.sentence`, which ends with its full stop). `FLAG` does not pass it."""


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            return stream.read().strip()
    except OSError:
        return None


def boot_id(root: str = "/") -> str | None:
    """The id of the boot that this process runs in (`/proc/sys/kernel/random/boot_id`), None when it cannot be read."""
    found = _read(os.path.join(root, "proc", "sys", "kernel", "random", "boot_id"))
    return found.lower() if found else None


def short(boot: str) -> str:
    """The first eight characters of a boot id without its dashes: the name of the boot's load log."""
    return boot.replace("-", "")[:8]


def power_dir(lab: str | None = None) -> str:
    return os.path.join(lab or paths.lab_root(), POWER_DIR)


# ------------------------------------------------------------------ the line

def _figure(value, places: int = 0) -> str:
    return "-" if value is None else ("%.*f" % (places, value))


class Load:
    """What one line of the load log reads: the card through `gate.gpu_sample`, the CPU's temperature (the `k10temp` or `coretemp` sensor of `/sys/class/hwmon`), the busiest of the cores' clocks
    and the load average. The sensor and the cores are looked for once."""

    def __init__(self, root: str = "/"):
        self.root = root
        self.cpu_temp = None
        for directory in sorted(glob.glob(os.path.join(root, "sys", "class", "hwmon", "hwmon*"))):
            if _read(os.path.join(directory, "name")) in ("k10temp", "coretemp"):
                self.cpu_temp = os.path.join(directory, "temp1_input")
                break
        self.clocks = sorted(glob.glob(os.path.join(root, "sys", "devices", "system", "cpu", "cpu[0-9]*", "cpufreq", "scaling_cur_freq")))

    def _cpu(self) -> tuple:
        text = _read(self.cpu_temp) if self.cpu_temp else None
        temperature = int(text) / 1000 if text and text.lstrip("-").isdigit() else None
        clocks = [int(text) for text in (_read(path) for path in self.clocks) if text and text.isdigit()]
        return temperature, max(clocks) / 1000 if clocks else None

    def line(self, at: str | None = None) -> str:
        """`<time> gpu_w 170 junc 59 mem 70 sclk 1911 busy 99 cpu_c 96 cpu_mhz 5177 load 14.96`: the figures of this moment, the time `at` (now)."""
        card = gate.gpu_sample(self.root)
        temperature, megahertz = self._cpu()
        text = _read(os.path.join(self.root, "proc", "loadavg"))
        load = text.split()[0] if text else None
        values = (_figure(card["power_w"]), _figure(card["junction_c"]), _figure(card["mem_c"]), _figure(card["sclk_mhz"]), _figure(card["busy_pct"]), _figure(temperature),
                  _figure(megahertz), load if load and re.fullmatch(r"[0-9.]+", load) else "-")
        return " ".join([at or _now(), *("%s %s" % pair for pair in zip(FIELDS, values))])


def parse_line(text: str) -> dict | None:
    """`{"time", "gpu_w", ...}` of a line of the load log (a figure that was `-` is None), None for a marker or any text that is not a line."""
    words = text.split()
    if not words or words[0].startswith("#") or len(words) != 1 + 2 * len(FIELDS) or tuple(words[1::2]) != FIELDS:
        return None
    found: dict = {"time": words[0]}
    for name, word in zip(FIELDS, words[2::2]):
        try:
            found[name] = None if word == "-" else float(word)
        except ValueError:
            return None
    return found


# ------------------------------------------------------------------ the file

def _append(path: str, text: str) -> None:
    """Add `text` and a newline to the file, flushed and synced: what a power loss leaves is every line that returned. OSError."""
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(text + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _marker(kind: str, data: dict) -> str:
    return "# %s %s" % (kind, json.dumps(data, sort_keys=True, ensure_ascii=False))


def _read_marker(line: str) -> tuple | None:
    """(the kind, the data) of a marker line, None for a line that is not one."""
    if not line.startswith("# "):
        return None
    kind, _, rest = line[2:].partition(" ")
    try:
        data = json.loads(rest)
    except ValueError:
        return None
    return (kind, data) if isinstance(data, dict) else None


def _rotate(directory: str, own: str) -> None:
    """Keep the `KEEP_LOGS` newest load logs: those of the boots that came before this one go, the file `own` never does. Only files of the log's own names are looked at."""
    found = []
    for name in os.listdir(directory):
        if _LOG_NAME.fullmatch(name):
            with contextlib.suppress(OSError):
                found.append((os.stat(os.path.join(directory, name)).st_mtime, name))
    for _, name in sorted(found, reverse=True)[KEEP_LOGS:]:
        if name != own:
            with contextlib.suppress(OSError):
                os.unlink(os.path.join(directory, name))


class Sampler(threading.Thread):
    """Write a line of the load log every `period` seconds until `stop()`. A line that cannot be read or written ends the sampling for good, said once through `note`: the hold goes on without it."""

    def __init__(self, path: str, load: Load, period: float, note: Callable[[str], object]):
        super().__init__(name="overgear-powerlog", daemon=True)
        self.path, self.load, self.period, self.note = path, load, period, note
        self.ended = threading.Event()
        self.failed = None

    def run(self) -> None:
        while True:
            try:
                _append(self.path, self.load.line())
            except Exception as error:  # a log is advice, not a result: nothing it meets fails the job
                self.failed = "%s: %s" % (type(error).__name__, error)
                self.note("the load log stopped (%s): the hold goes on without it" % self.failed)
                return
            if self.ended.wait(self.period):
                return

    def stop(self) -> None:
        self.ended.set()
        if self.is_alive():
            self.join(self.period + 5)


def _open_log(directory: str, boot: str, root: str) -> str:
    """The path of this boot's load log, with its header written and the old logs rotated when the file is new. OSError."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, short(boot) + ".log")
    if not os.path.exists(path):
        _append(path, _marker("boot", {"boot_id": boot, "kernel": _read(os.path.join(root, "proc", "sys", "kernel", "osrelease")), "at": _now()}))
        _rotate(directory, os.path.basename(path))
    return path


@contextlib.contextmanager
def watching(step: str, campaign: str | None = None, note: Callable[[str], object] = print, *, root: str = "/", lab: str | None = None, period: float = PERIOD_S, gpu: bool = True) -> Iterator[None]:
    """Keep the load log for the body of the `with`: a `# begin` marker (the step, the campaign, the process, the job's file, the machine's settings and `gpu`), a line at once and one every `period`
    seconds, and a `# end` marker. `gpu` is True for a hold of the GPU lock, which the lock serializes, and False for a long step of the CPU that holds no GPU (a build, the CPU reference of the numerics):
    it may run beside a hold of another process, and `parse_log` keeps the two apart. The step is refused as a hold is. Nothing here raises but `PowerOffError`, from `guard`, before anything is written: a
    log that cannot be written is said through `note` once and the body runs."""
    if not ACTIVE:
        yield
        return
    guard(step, consume=True, root=root, lab=lab)
    sampler = None
    path = None
    try:
        boot = boot_id(root)
        if boot is None:
            raise OSError("the boot id cannot be read")
        path = _open_log(power_dir(lab), boot, root)
        _append(path, _marker("begin", {"at": _now(), "pid": os.getpid(), "step": step, "campaign": campaign, "job": os.environ.get(ENV_JOB), "state": gate.machine_state(root), "gpu": gpu}))
        sampler = Sampler(path, Load(root), period, note)
        sampler.start()
    except Exception as error:  # nothing here fails a job
        note("the load log cannot be written (%s: %s): the hold goes on without it" % (type(error).__name__, error))
        path = None
    try:
        yield
    finally:
        if sampler is not None:
            sampler.stop()
        if path is not None:
            with contextlib.suppress(Exception):
                _append(path, _marker("end", {"at": _now(), "pid": os.getpid()}))


# ------------------------------------------------------------------ the two signs of an orderly end

def ended_orderly(lines: list) -> bool:
    """Whether the last lines of a boot's journal hold a sign that the boot was asked to end (`_ORDERLY`): logind's shutdown message, journald giving up `/var/log`, or the shutdown target."""
    return any(_ORDERLY.search(line) for line in lines)


def journal_says(lines: list | None) -> str | None:
    """What the journal of a boot says of its end: `ORDERLY` or `CUT_OFF`, None when it could not be read."""
    return None if lines is None else ORDERLY if ended_orderly(lines) else CUT_OFF


def wtmp_records(root: str = "/") -> list | None:
    """The `reboot` and `shutdown` records of `/var/log/wtmp` in the order they were written, `[("boot" | "shutdown", seconds)]`; the other records (a runlevel, a login) are left out. None when the file cannot be
    read, is empty, or is not a whole number of records (`UTMP_SIZE`). A normal user may read it."""
    try:
        with open(os.path.join(root, *WTMP), "rb") as stream:
            data = stream.read()
    except OSError:
        return None
    if not data or len(data) % UTMP_SIZE:
        return None
    found = []
    for at in range(0, len(data), UTMP_SIZE):
        (kind,), (seconds,) = struct.unpack_from("=h", data, at), struct.unpack_from("=i", data, at + UTMP_SECONDS)
        user = data[at + UTMP_USER:at + UTMP_USER + UTMP_USER_SIZE].split(b"\0", 1)[0]
        if kind == UTMP_BOOT_TIME and user == b"reboot":
            found.append(("boot", seconds))
        elif kind == UTMP_RUN_LVL and user == b"shutdown":
            found.append(("shutdown", seconds))
    return found


def wtmp_says(moment: datetime | None, root: str = "/") -> str | None:
    """What `/var/log/wtmp` says of the end of the boot that was running at `moment` (a time at which the boot is known to have been up): `ORDERLY` when a `shutdown` record lies between its `reboot` record and
    the next one, `CUT_OFF` when none does. None when the file cannot be read, when no boot of it was up then, when it is the running boot's (it has no next one), and when two boots may have been up that did not
    end alike.

    The order of the records is the file's own; their times are not all true. After Windows the hardware clock is in local time, and the `reboot` record of the boot that follows is stamped ahead by as much as
    local time is ahead of UTC, until the clock is set right a minute later (a later record contradicts the stamp of five of this machine's boots). So a `reboot` record gives the time of its boot when the boot before was cut off and nothing
    contradicts it. When the boot before was shut down, the boot may have begun since that shutdown, by the stamp less that offset: what was up after a shutdown and before the next stamp is the next boot,
    whatever its stamp says. And when a later record of the file is earlier than the stamp, the boot began by that record's time, and whatever it wrote itself before the clock was set right is ahead too."""
    records = wtmp_records(root)
    if records is None or moment is None:
        return None
    moment = moment if moment.tzinfo is not None else moment.astimezone()
    stamp, ahead = moment.timestamp(), max(moment.utcoffset().total_seconds(), 0)
    times = [seconds for _, seconds in records]
    latest = list(itertools.accumulate(reversed(times), min))[::-1]  # the latest that each record can have been written: no later than any record after it
    boots = [at for at, (kind, _) in enumerate(records) if kind == "boot"]
    fits, by_the_shutdown = set(), set()
    for at, following in zip(boots, [*boots[1:], None]):
        last = (len(records) if following is None else following) - 1  # its `shutdown` record, or the boot's own
        orderly = records[last][0] == "shutdown"
        sign = None if following is None else ORDERLY if orderly else CUT_OFF
        end = min(latest[last] + SHUTDOWN_S if orderly else math.inf, math.inf if following is None else latest[following])
        down = latest[at - 1] if at and records[at - 1][0] == "shutdown" else -math.inf  # when the boot before was shut down
        if latest[at] < times[at] or latest[last] < times[last]:  # stamped ahead: a later record says so
            if max(down, times[at] - ahead) <= stamp < end or times[at] <= stamp < end + ahead:
                fits.add(sign)
        elif times[at] <= stamp < end:
            fits.add(sign)
        elif down > -math.inf and max(down, times[at] - ahead) <= stamp < times[at]:
            by_the_shutdown.add(sign)
    found = fits or by_the_shutdown
    return found.pop() if len(found) == 1 else None


def verdict_of(wtmp: str | None, journal: str | None, last: str | None = None) -> tuple:
    """`(verdict, ended)` of an old boot from the two signs: wtmp's (surest) and the journal's, each `ORDERLY`, `CUT_OFF` or None (could not be told). `ended` is the sentence that the record keeps.
    The signs that disagree make the stop **unknown**; so does the journal alone saying `CUT_OFF` (the journal is lost from the moment journald gives up `/var/log`, so its silence is no proof), and no
    sign at all. A sign that is there and not contradicted decides: wtmp's `shutdown` record is a shutdown, its absence between two boots is a power-off, and the journal's own shutdown lines are a shutdown.
    `last` is the time of the journal's last line, said in the sentence."""
    if ORDERLY in (wtmp, journal) and CUT_OFF in (wtmp, journal):
        return UNKNOWN, "%s (/var/log/wtmp %s and the system journal of that boot %s: the two signs disagree)" % (
            UNKNOWN_SAYS, "has a shutdown record" if wtmp == ORDERLY else "has none between that boot and the next",
            "ends in a shutdown" if journal == ORDERLY else "has no shutdown in its last lines")
    if wtmp is None and journal is None:
        return UNKNOWN, "%s (neither /var/log/wtmp nor the system journal of that boot can be read)" % UNKNOWN_SAYS
    if wtmp is None and journal == CUT_OFF:
        return UNKNOWN, "%s (/var/log/wtmp cannot be read for that boot, and a journal with no shutdown in its last lines does not say: it is lost when /var/log is given up)" % UNKNOWN_SAYS
    if ORDERLY in (wtmp, journal):
        return SHUTDOWN, "shutdown"
    return POWER_OFF, "no shutdown record in /var/log/wtmp between that boot and the next, %s" % (
        "and the system journal of that boot has no shutdown in its last lines%s" % (" (the last is at %s)" % last if last else "") if journal == CUT_OFF
        else "and the system journal of that boot cannot be read")


def journal_time(lines: list) -> str | None:
    """The time (ISO, with its offset) of the last line of a journal read with `-o short-iso`, None when there is none or it has no time."""
    if not lines:
        return None
    word = lines[-1].split(" ", 1)[0]
    try:
        datetime.fromisoformat(word)
    except ValueError:
        return None
    return word


def journal_tail(boot: str) -> list | None:
    """The last `JOURNAL_LINES` lines of the system journal of the boot `boot` (`journalctl --system`, which a normal user in the group of the journal may run), None when they cannot be read: no
    `journalctl`, no right to the system journal, a boot that the journal no longer has, no answer in `JOURNAL_TIMEOUT_S` seconds, or no line."""
    argv = ["journalctl", "--system", "--boot", boot.replace("-", ""), "--lines", str(JOURNAL_LINES), "--no-pager", "--quiet", "--output", "short-iso"]
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=JOURNAL_TIMEOUT_S, stdin=subprocess.DEVNULL, errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0 or not done.stdout.strip():
        return None
    return done.stdout.splitlines()


# ------------------------------------------------------------------ what an old boot left

def parse_log(path: str) -> dict | None:
    """What a load log says: `{"boot_id", "open", "last_time"}`: the boot's id (its `# boot` header), the holds that have no `# end` (`open`, in the order they began), and the time of the last line of
    figures of the file (any hold's: a time at which the boot was up). A hold in `open` is its `# begin` data and, of **its own lines** (those written since its begin), the last `LOAD_LINES` (`load`) and the
    time of the last (`last_time`, None when it wrote none): what a hold that had ended before it wrote is never taken for its figures. An `# end` closes the latest open hold of its process. A `# begin`
    replaces the open holds that are gone without their end, which is a kill and leaves the machine up: those of the GPU lock when it is a hold of the GPU lock too (the lock serializes them), and one of
    the same step of another process. A step of the CPU (`gpu` false) may be open beside a hold of the GPU and of another step of the CPU. None for a file that cannot be read or has no header."""
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            lines = stream.read().splitlines()
    except OSError:
        return None
    header = _read_marker(lines[0]) if lines else None
    if header is None or header[0] != "boot" or not isinstance(header[1].get("boot_id"), str):
        return None
    holds: list = []  # [begin data, the number of lines of figures there were when it began]
    samples: list = []
    for line in lines[1:]:
        found = _read_marker(line)
        if found is None:
            if parse_line(line) is not None:
                samples.append(line)
        elif found[0] == "begin":
            data = found[1]
            holds = [each for each in holds if not (data.get("gpu") is True and each[0].get("gpu") is True)
                     and not (each[0].get("step") == data.get("step") and each[0].get("pid") != data.get("pid"))]
            holds.append([data, len(samples)])
        elif found[0] == "end":
            for at in range(len(holds) - 1, -1, -1):
                if holds[at][0].get("pid") == found[1].get("pid"):
                    del holds[at]
                    break
    kept = []
    for data, since in holds:
        own = samples[since:]
        kept.append({**data, "load": own[-LOAD_LINES:], "last_time": parse_line(own[-1])["time"] if own else None})
    return {"boot_id": header[1]["boot_id"], "open": kept, "last_time": parse_line(samples[-1])["time"] if samples else None}


def _silent(since: str | None, at: str | None) -> bool:
    """Whether a hold whose last line (or begin) is of `since` had been killed when another step began at `at`: more than `SILENT_S` passed."""
    first, last = _moment(since), _moment(at)
    return first is not None and last is not None and (last - first).total_seconds() > SILENT_S


def holds(path: str) -> list:
    """Every hold of the GPU of a load log, in the order they began (`overgear.hours` counts them): the data of its `# begin`, of which `gpu` is true, with `ended`, the time of its `# end` (None for one that has none:
    it runs now, or it was killed), and `last_time`, that of its last line of figures (None when it wrote none). A line does not say which step wrote it. The lines of a hold are those from its begin to its end. Those of
    one with no end stop at the next hold's begin (the lock gives the card to one at a time), or at a step of the CPU that began after more than `SILENT_S` of silence: the hold had been killed by then. A step of the
    CPU that was running when a hold was killed, or that began within `SILENT_S` of it, lengthens the hold, and so does each step after it that began within `SILENT_S` of the last line. An `# end` closes the latest open
    step of its process, one of the CPU too. [] for a file that cannot be read or has no header."""
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            lines = stream.read().splitlines()
    except OSError:
        return []
    header = _read_marker(lines[0]) if lines else None
    if header is None or header[0] != "boot":
        return []

    def last(first: int, after: int) -> str | None:
        """The time of the last line of figures of `lines[first:after]`, None when there is none."""
        return next((figures["time"] for figures in map(parse_line, reversed(lines[first:after])) if figures is not None), None)

    begun: list = []  # (the number of its line, the step), in the order they began
    open_: list = []  # of those, the ones with no end yet
    over: dict = {}  # the number of the line of an `# end`, by that of the begin of its step
    for number, line in enumerate(lines):
        kind, data = _read_marker(line) or (None, {})
        if kind == "begin":
            begun.append((number, {**data, "ended": None, "last_time": None}))
            open_.append(begun[-1])
        elif kind == "end":
            for at in range(len(open_) - 1, -1, -1):
                if open_[at][1].get("pid") == data.get("pid"):
                    began, step = open_.pop(at)
                    step["ended"], over[began] = data.get("at"), number
                    break
    found = []
    for at, (began, hold) in enumerate(begun):
        if hold.get("gpu") is True:
            after = over.get(began)
            if after is None:  # it was killed, or it runs now: its lines stop at the next hold, or at a step of the CPU that began after a silence
                after = next((number for number, step in begun[at + 1:] if step.get("gpu") is True or _silent(last(began + 1, number) or hold.get("at"), step.get("at"))), len(lines))
            hold["last_time"] = last(began + 1, after)
            found.append(hold)
    return found


# The note that `jobs` writes for a job whose process was gone with its file still saying `running` (`jobs._lost`): it is the other way that a job of an old boot is found.
LOST_NOTE = "the process ended without recording its exit"


def job_candidates(campaigns: str, here: str | None) -> list:
    """The job files of every dossier (`paths.job_files`) whose `boot_id` is another boot's and that were under way when that boot ended: the state is still `running`, or the job
    was recorded as lost (`failed`, no exit code, `LOST_NOTE`). `[{"file", "id", "campaign" (the dossier's name), "command", "boot_id", "started"}]`. A file with no `boot_id` is one that was made before it was
    recorded and is not looked at; one of this boot is a kill, which leaves the machine up."""
    found = []
    for path in paths.job_files(campaigns):
        try:
            with open(path, encoding="utf-8") as stream:
                job = json.load(stream)
        except (OSError, ValueError):
            continue
        if not isinstance(job, dict) or not isinstance(job.get("boot_id"), str) or job["boot_id"] == here or not isinstance(job.get("argv"), list):
            continue
        lost = job.get("state") == "failed" and job.get("exit_code") is None and str(job.get("note", "")).startswith(LOST_NOTE)
        if job.get("state") == "running" or lost:
            found.append({"file": os.path.abspath(path), "id": str(job.get("id")), "campaign": os.path.basename(os.path.dirname(os.path.dirname(path))), "command": "overgear " + " ".join(map(str, job["argv"])),
                          "boot_id": job["boot_id"], "started": job.get("started")})
    return found


def _jsonl(path: str) -> list:
    """The objects of a file of JSON lines; a line that is not one is left out, and a file that cannot be read has none."""
    try:
        with open(path, encoding="utf-8") as stream:
            lines = stream.read().splitlines()
    except OSError:
        return []
    found = []
    for line in lines:
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            found.append(item)
    return found


@contextlib.contextmanager
def _locked(directory: str) -> Iterator[None]:
    """The lock of the files of the record: two processes that look after the same old boot write it once."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, LOCK_FILE), "a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _record(boot: str, number: int, verdict: str, ended: str, last: str | None, hold: dict | None, job: dict | None, found: str) -> dict:
    """One line of `OFF.jsonl` (`OFF_KEYS`) for a hold, a job, or both, of the old boot `boot`: `ended` is the sentence of `verdict_of`, `last` the time of the last line of the boot's journal. The time and
    the figures are those of the step that was under way: the last line that the **hold's own** sampler wrote (else the begin of the hold), never those of a hold that had ended before it; a job that
    had no hold open (a step that held none) has the journal's last time, else its start, and no figures."""
    if hold is not None and hold.get("last_time"):
        at, from_ = hold["last_time"], "load log"
    elif hold is not None and hold.get("at"):
        at, from_ = hold["at"], "load log"
    elif last:
        at, from_ = last, "journal"
    else:
        at, from_ = (job or {}).get("started"), "job record"
    return {"id": "%s-%d" % (short(boot), number), "at": at, "at_from": from_, "found": found, "boot_id": boot, "verdict": verdict,
            "campaign": (hold or {}).get("campaign") or (job or {}).get("campaign"), "job": (job or {}).get("id"), "job_file": (hold or {}).get("job") or (job or {}).get("file"),
            "command": (job or {}).get("command"), "step": (hold or {}).get("step"), "ended": ended, "load_log": list((hold or {}).get("load") or []),
            "machine_state": (hold or {}).get("state")}


def _alive_at(info: dict | None, jobs_: list) -> datetime | None:
    """The latest time at which the old boot is known to have been up, to find it in wtmp: the last line of its load log (any hold's), the begin of its open holds, the start of its jobs."""
    times = [_moment(text) for text in ((info or {}).get("last_time"), *((each or {}).get("at") for each in (info or {}).get("open", [])), *(job.get("started") for job in jobs_))]
    return max((each for each in times if each is not None), default=None)


def _went_off(records: list) -> str:
    """What the user reads of the power-off that `records` are of: the latest time that they give, on this machine's clock, with the day when it was found on another day, and no time when they give none. Records whose `at` is only a job's start (`at_from` `job record`) are left out: that is not when the PC went off."""
    times = [moment.astimezone() for record in records if record.get("at_from") != "job record" for moment in (_moment(record["at"]),) if moment is not None]
    if not times:
        return "Il PC si è spento da solo, mentre overgear lavorava."
    last = max(times)
    day = "" if last.date() == _moment(records[0]["found"]).astimezone().date() else "il %d/%d " % (last.day, last.month)
    return "Il PC si è spento da solo %salle %s, mentre overgear lavorava." % (day, last.strftime("%H:%M"))


def examine(lab: str | None = None, *, root: str = "/", journal: Callable[[str], list | None] | None = None, campaigns: str | None = None) -> list:
    """Look at every old boot that has not been looked at (`CHECKED.jsonl`): the load logs of boots that are not this one, and the job files of other boots that were under way. For a boot with a hold
    that had no end, or a job under way, the two signs of its end are read once (`wtmp_says`: `<root>/var/log/wtmp`; `journal_says` of `journal`, default `journal_tail`) and `verdict_of` says whether the
    stop is a **shutdown** (nothing is written), a **power-off** or **unknown** (a record in `OFF.jsonl` for each open hold, with the job that runs in it, and for each other job); every boot looked at is
    written to `CHECKED.jsonl` with its verdict (`none` when nothing was under way). The user is told on his desktop of each boot that is now recorded as a power-off, once (`_went_off`). Returns the
    records made now. Under the lock of the directory, once for each boot and process (`_EXAMINED`); [] when the log is switched off (`ACTIVE`) or this boot's id cannot be read."""
    here = boot_id(root)
    directory = power_dir(lab)
    if not ACTIVE or here is None or (directory, here) in _EXAMINED:
        return []
    campaigns = campaigns or paths.campaign_root()
    ask = journal or journal_tail
    made: list = []
    offs: list = []  # the records of each boot that went off
    try:
        with _locked(directory):
            checked = {item.get("boot_id") for item in _jsonl(os.path.join(directory, CHECKED_FILE))}
            old: dict = {}
            for name in sorted(os.listdir(directory)):
                info = parse_log(os.path.join(directory, name)) if _LOG_NAME.fullmatch(name) else None
                if info is not None and info["boot_id"] != here and info["boot_id"] not in checked:
                    old[info["boot_id"]] = {"info": info, "jobs": []}
            for job in job_candidates(campaigns, here):
                if job["boot_id"] not in checked:
                    old.setdefault(job["boot_id"], {"info": None, "jobs": []})["jobs"].append(job)
            for boot, parts in old.items():
                info, jobs_ = parts["info"], parts["jobs"]
                holds = info["open"] if info else []
                if not holds and not jobs_:
                    _append(os.path.join(directory, CHECKED_FILE), json.dumps({"boot_id": boot, "at": _now(), "verdict": "none", "records": 0}))
                    continue
                lines = ask(boot)
                last = journal_time(lines) if lines else None
                verdict, ended = verdict_of(wtmp_says(_alive_at(info, jobs_), root), journal_says(lines), last)
                records = []
                if verdict != SHUTDOWN:
                    taken: list = []
                    for hold in holds:
                        held = next((job for job in jobs_ if isinstance(hold.get("job"), str) and job["file"] == os.path.abspath(hold["job"])), None)
                        taken.append(held)
                        records.append(_record(boot, len(records) + 1, verdict, ended, last, hold, held, _now()))
                    records += [_record(boot, len(records) + 1 + position, verdict, ended, last, None, job, _now()) for position, job in enumerate(job for job in jobs_ if job not in taken)]
                for record in records:
                    _append(os.path.join(directory, OFF_FILE), json.dumps(record, ensure_ascii=False))
                _append(os.path.join(directory, CHECKED_FILE), json.dumps({"boot_id": boot, "at": _now(), "verdict": verdict, "records": len(records)}))
                made += records
                if verdict == POWER_OFF:
                    offs.append(records)
    except OSError:
        pass  # nothing here fails a job; what was not written is looked at again by the next command
    else:
        _EXAMINED.add((directory, here))
    for records in offs:
        notice.tell("overgear", _went_off(records))
    return made


# ------------------------------------------------------------------ what the record changes

def standing(lab: str | None = None) -> dict:
    """What `OFF.jsonl` and `AFTER.jsonl` say now: `{"records", "offs", "acks", "pending"}`: every record (a line that is not an object is left out), those that were power-offs, the flags that were passed
    and the power-offs that no flag has let go (`clears`)."""
    directory = power_dir(lab)
    records = [item for item in _jsonl(os.path.join(directory, OFF_FILE)) if isinstance(item.get("id"), str)]
    acks = _jsonl(os.path.join(directory, AFTER_FILE))
    cleared = {name for ack in acks if isinstance(ack.get("clears"), list) for name in ack["clears"]}
    offs = [item for item in records if item.get("verdict") == POWER_OFF]
    return {"records": records, "offs": offs, "acks": acks, "pending": [item for item in offs if item["id"] not in cleared]}


def _moment(text) -> datetime | None:
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    return moment if moment.tzinfo is not None else moment.astimezone()


def _repeated(state: dict) -> tuple | None:
    """(the older, the newer) power-off of the newest pending one and the nearest other of **another boot** that came within `REPEAT_HOURS` hours of it, None when there is no pair. The records
    of one boot (a hold and the jobs that it had under way, `examine`) are one power-off, never two."""
    for newest in reversed(state["pending"]):
        when = _moment(newest.get("at"))
        if when is None:
            continue
        near = [(abs((when - other_when).total_seconds()), other) for other in state["offs"]
                if other is not newest and other.get("boot_id") != newest.get("boot_id") and (other_when := _moment(other.get("at"))) is not None]
        near = [pair for pair in near if pair[0] <= REPEAT_HOURS * 3600]
        if near:
            other = min(near, key=lambda pair: pair[0])[1]
            return tuple(sorted((other, newest), key=lambda each: _moment(each["at"])))
    return None


def repeated(lab: str | None = None) -> tuple | None:
    """`_repeated` of what the record says now (`standing`): the two power-offs for which `guard` gives no step the GPU, None when there are not two. A program that is about to pass the flag for one of them asks
    this first, because the flag lets both go. The old boots are not looked at here (`examine`)."""
    return _repeated(standing(lab))


def figures(line: str | None) -> str:
    """The figures of a line of the load log in words, `card 170 W, junction 59 C, ...`; what the line does not have is left out."""
    found = parse_line(line or "")
    if found is None:
        return "no line of the load log"
    parts = ((("card %.0f W", "gpu_w"), ("junction %.0f C", "junc"), ("memory %.0f C", "mem"), ("shader clock %.0f MHz", "sclk"), ("busy %.0f %%", "busy"), ("CPU %.0f C", "cpu_c"),
              ("CPU clock %.0f MHz", "cpu_mhz"), ("load %g", "load")))
    return ", ".join(text % found[name] for text, name in parts if found[name] is not None) + " at " + found["time"]


def _what(record: dict) -> str:
    where = ", job %s of %s" % (record["job"], record["campaign"]) if record.get("job") and record.get("campaign") else ", %s" % record["campaign"] if record.get("campaign") else ""
    return "%s%s" % (record["step"] if record.get("step") else "no GPU hold was open", where)


def _last_figures(record: dict) -> str:
    return figures((record.get("load_log") or [None])[-1])


def sentence(record: dict, pair: tuple | None, lab: str | None = None) -> str:
    """What a refused hold says: what happened (the time, the step under way, how it was told), the figures of the last line of the load log, that nothing says why, and the flag that lets one start go."""
    path = os.path.join(power_dir(lab), OFF_FILE)
    flag = "scripts/overgear %s <the command>" % FLAG
    if pair is not None:
        older, newer = pair
        return ("the machine went off twice within %d hours, at %s (%s) and at %s (%s): no step takes the GPU now. %s The last line of the load log of the second: %s. Nothing says why it went off. "
                "A person who wants one more start passes the flag before the command (%s), which lets go both records for that start. The record is %s"
                % (REPEAT_HOURS, older["at"], _what(older), newer["at"], _what(newer), newer["ended"][0].upper() + newer["ended"][1:] + ".", _last_figures(newer), flag, path))
    return ("the machine went off at %s (by the %s) with this step under way: %s. %s. The last line of the load log: %s. Nothing says why it went off, and the same step is not started again "
            "by a loop, a batch or a series that goes on by itself. A person who wants one more start passes the flag before the command (%s). The record is %s"
            % (record["at"], record.get("at_from") or "record", _what(record), record["ended"][0].upper() + record["ended"][1:], _last_figures(record), flag, path))


def guard(step: str, *, consume: bool = False, root: str = "/", lab: str | None = None, journal: Callable[[str], list | None] | None = None, campaigns: str | None = None) -> None:
    """Refuse a hold for `step` (the reason it was asked with) when the machine went off with that step under way and no person has let it go, or when it went off twice within `REPEAT_HOURS` hours and
    no person has let both go: `PowerOffError`, with the sentence of `sentence`. It first looks at the old boots (`examine`), so that the first command after a boot is the one that sees the stop.
    A person's flag (`ENV_FLAG`, set by `--after-power-off`) lets the hold go; with `consume` (the hold that begins, under the lock) it also writes `AFTER.jsonl`, which clears the records that were
    in the way, so that the flag is for one start. A flag given to a step that nothing stops clears nothing.
    Before the records, every step is refused while a clock limit that is installed is not in force (`LimitsError`, `limits.sentence`): the flag neither passes that nor is spent on it, and limits that
    cannot be read stop nothing. Nothing at all when the log is switched off (`ACTIVE`)."""
    if not ACTIVE:
        return
    examine(lab, root=root, journal=journal, campaigns=campaigns)
    lacking = limits.sentence(root)
    if lacking:
        raise LimitsError(lacking)
    state = standing(lab)
    pair = _repeated(state)
    own = [item for item in state["pending"] if item.get("step") == step]
    if pair is None and not own:
        return
    if os.environ.get(ENV_FLAG):
        if consume:
            with contextlib.suppress(OSError):
                _append(os.path.join(power_dir(lab), AFTER_FILE), json.dumps({"at": _now(), "step": step, "clears": [item["id"] for item in state["pending"]]}, ensure_ascii=False))
        return
    raise PowerOffError(sentence(own[-1] if own else pair[1], pair, lab))


def report(lab: str | None = None, *, root: str = "/", journal: Callable[[str], list | None] | None = None, campaigns: str | None = None, limit: int = 10) -> list:
    """The lines that `scripts/overgear machine` prints about the stops that overgear has seen (the last `limit`): when, whether it was a power-off or unknown, the step, the job, the last figures,
    and whether a person let it go; [] when the log is switched off. It looks at the old boots first (`examine`)."""
    if not ACTIVE:
        return []
    examine(lab, root=root, journal=journal, campaigns=campaigns)
    state = standing(lab)
    path = os.path.join(power_dir(lab), OFF_FILE)
    if not state["records"]:
        return ["power-offs: none seen (%s)" % path]
    released = {name: ack["at"] for ack in state["acks"] if isinstance(ack.get("clears"), list) for name in ack["clears"]}
    lines = ["power-offs and stops with no shutdown that overgear has seen (%s):" % path]
    for item in state["records"][-limit:]:
        if item.get("verdict") == POWER_OFF:
            how = "let go at %s" % released[item["id"]] if item["id"] in released else "waits for a person: %s" % FLAG
            lines += ["  %s  power-off (%s): %s" % (item.get("at"), how, _what(item)), "    last line of the load log: %s" % _last_figures(item)]
        else:
            lines.append("  %s  unknown, %s: %s (it never stops a step)" % (item.get("at"), UNKNOWN_SAYS, _what(item)))
    if state["pending"]:
        lines.append("a step that was under way is not started again by itself, and after two power-offs within %d hours no step takes the GPU: pass %s before the command, for one start" % (REPEAT_HOURS, FLAG))
    return lines
