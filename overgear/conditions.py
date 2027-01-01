"""The conditions that an arm ran under, and whether they changed enough since to measure a thing again.

A recipe says of a value, of a patch or of a cure that it was slower or gave nothing, and who reads it leaves that lever alone: it is closed. The word is of the machine that it was measured on. The expert cache of a model that is
read from the disk was given up on a SATA disk, and nobody took it up again on the NVMe disk, eleven times faster, until somebody else's figures asked why (2027-01-01). So an entry keeps, beside what it closed, the conditions of
the arms that closed it (`closed_under`: `of_arms`), and whoever would leave a lever alone asks `changed` first, with the conditions of `now`.

A condition is there when the record of an arm says it, and when it matters where the weights of the model are (`MATTERS`): what is not there is not known, and then nobody claims that it changed.

- `disk`, `disk_gb_s`: the model of the disk that holds the weights (`disk_of`; `model_disk` of `arm.json`) and how fast it gave them when they were read through before the start (`warm_s`). For a model that is larger than
  the RAM alone: any other one is read from the RAM.
- `ram_free_gib`, `card_taken_mib`: the RAM that was free when the engine was about to start, and the memory of the card that other programs held (what was free is the rest of it): the median of the arms. For a model that is
  not all on the card: more room of either holds more experts.
- `copy_queue`: the queue of the card that a Vulkan engine copies with: the universal one reads the RAM at 24 GB/s, the compute one at 8.8 (docs/amd-rdna3.md).
- `build`: the pin and the patches of the launcher's build of the engine, as its build script stamped them.

`changed` has the limits. Of the room only more of it reopens a lever: with less of it, what gave nothing gives no more."""

from __future__ import annotations

import contextlib
import functools
import glob
import os
import re
import statistics
from collections.abc import Callable, Iterable

from firemine import config as firemine_config
from overgear import fsio, paths, trees

DISK, DISK_SPEED, RAM, CARD, QUEUE, BUILD = "disk", "disk_gb_s", "ram_free_gib", "card_taken_mib", "copy_queue", "build"
MATTERS = {"vram": (QUEUE, BUILD), "ram": (RAM, CARD, QUEUE, BUILD), "disk": (DISK, DISK_SPEED, RAM, CARD, QUEUE, BUILD)}  # by the memory of a recipe's key
UNIVERSAL, COMPUTE = "universal", "compute"
QUEUE_VARIABLE = "GGML_VK_ALLOW_GRAPHICS_QUEUE"  # llama.cpp asks whether it is set, not for its value
# What is enough, from the 664 arms of this PC until 2027-01-01.
TIMES_THE_DISK = 2.0  # one model was read from one disk in 27 to 39 s, from one start to the next
MORE_RAM_GIB = 8  # the free RAM of a quiet day is 54 to 56 GiB; it was 47 in the middle of a day on which other programs worked
MORE_CARD_MIB = 1024  # what other programs hold of the card goes from 27 to 1,058 MiB, by the screens and the programs that are open
OTHER_PATCHES = 5  # a judgement and no measurement: one patch is about one kernel
RECENT = 5  # the arms that say what this PC is like now: one of them may have run beside something


def disk_of(path: str, root: str = "/") -> str | None:
    """The model of the disk that holds the file `path` (`BIWIN M560 2TB`), from the mount table and sysfs below `root`; None for a file system that is on no disk of its own (a RAID, an encrypted volume, the network). The device
    number of the file does not say it: btrfs gives each subvolume one that no disk has."""
    held, source = "", None
    try:
        with open(os.path.join(root, "proc/self/mountinfo"), encoding="utf-8") as stream:
            for line in stream:
                left, _, right = line.partition(" - ")
                point = re.sub(r"\\([0-7]{3})", lambda code: chr(int(code.group(1), 8)), left.split()[4])  # a space in a name is \040
                if len(point) >= len(held) and os.path.commonpath((point, os.path.realpath(path))) == point:  # of two mounts on one place the later one is seen
                    held, source = point, right.split()[1]
        device = os.path.realpath(os.path.join(root, "sys/class/block", os.path.basename(source or "")))
        if os.path.exists(os.path.join(device, "partition")):
            device = os.path.dirname(device)
        with open(os.path.join(device, "device/model"), encoding="utf-8") as stream:
            return stream.read().strip() or None
    except (OSError, ValueError, IndexError):
        return None


def _median(figures: Iterable) -> float | None:
    known = [figure for figure in figures if figure]
    return statistics.median(known) if known else None


def _most(words: Iterable) -> str | None:
    """What most of the arms say: one of them may be there to try the other."""
    known = [word for word in words if word]
    return statistics.mode(known) if known else None


def _on_vulkan(engine: str | None) -> bool:
    return trees.LLAMA_ENGINES.get(engine, (None, None))[1] == "vulkan"


def _queue(env: dict) -> str:
    return COMPUTE if env.get(QUEUE_VARIABLE) is None else UNIVERSAL


def _build(stamps: list) -> dict | None:
    """The pin and the digest of the patches that all of these stamps have, None when one is missing or is another."""
    found = [{"pin": stamp["pin"], "patches": stamp["patches"]} if stamp else None for stamp in stamps]
    return found[0] if found and all(each == found[0] for each in found) else None


def of_arms(ran: list, memory: str, weights_bytes: int) -> dict:
    """The conditions of the arms `ran` (their `arm.json`) of a model with `weights_bytes` whose weights are in `memory`, those that are known. Arms of before 2026-12-19 do not say the free RAM, and those of before 2027 not the
    disk; an arm on an engine variant has no stamp of the launcher's build."""
    started = [arm for arm in ran if arm.get("started")]
    seconds, free, taken = _median(arm.get("warm_s") for arm in started), _median((arm.get("memory_start") or {}).get("mem_available") for arm in started), _median(arm.get("vram_before") for arm in started)
    said = {DISK: _most(arm.get("model_disk") for arm in started), DISK_SPEED: seconds and round(weights_bytes / seconds / 1e9, 1), RAM: free and round(free / 2**30), CARD: taken and round(taken / 2**20),
            QUEUE: _most(_queue(arm.get("env_set") or {}) for arm in started if _on_vulkan(arm.get("engine"))), BUILD: _build([arm.get("build_stamp") for arm in started if not arm.get("variant")])}
    return {name: said[name] for name in MATTERS[memory] if said[name] is not None}


def _recent(slug: str = "*", names: str = "*") -> list:
    """The records of the newest arms of the lab, or of the campaign `slug`, in the series and the explorations with such `names`, at most `RECENT`."""
    place, timed, found = os.path.join(glob.escape(paths.campaign_root()), slug), [], []
    for path in glob.glob(os.path.join(place, "series", names, "arms", "*", "arm.json")) + glob.glob(os.path.join(place, "explore", names, "arm.json")):
        try:
            timed.append((os.stat(path).st_mtime_ns, path))
        except OSError:
            continue  # a series was put aside while this looked
    for _, path in sorted(timed, reverse=True):
        with contextlib.suppress(OSError, ValueError):
            arm = fsio.read_json(path)
            if arm.get("started"):
                found.append(arm)
        if len(found) == RECENT:
            break
    return found


def _placed(intake: dict, engine: str) -> tuple:
    """(where the weights of the model of `intake` are on `engine`, their bytes, the campaign as a pattern); (None, 0, "") for an engine that the intake has no row for."""
    from overgear import cookbook  # here: it imports this module
    try:
        return cookbook.key_of(intake, engine)["memory"], intake["sizes"]["weights_bytes"], glob.escape(intake["slug"])
    except (cookbook.CookbookError, KeyError):
        return None, 0, ""


def of_round(intake: dict, engine: str, number: int) -> dict:
    """The conditions that the round `number` of the loop of `improve` ran its arms under; {} for a round that ran none."""
    memory, weights, mine = _placed(intake, engine)
    return of_arms(_recent(mine, "improve-r%d-*" % number), memory, weights) if memory else {}


def now(config: dict, intake: dict, engine: str) -> dict:
    """The conditions of this PC for the model of `intake` on `engine`, as its next arm would meet them: the disk of its file, the queue that the launcher's configuration gives, the build that stands there, and what the newest arms
    say of the rest, those of its own campaign for the speed of the disk and those of any for the room. The room of this moment would be wrong: a chat may be using it. {} for an engine that the intake has no row for."""
    from overgear import cookbook  # here, as above
    memory, weights, mine = _placed(intake, engine)
    if memory is None:
        return {}
    section = config
    for part in firemine_config.section_of(engine):
        section = section.get(part) or {}
    said = {DISK: disk_of(intake["model"]["path"]), DISK_SPEED: of_arms(_recent(mine), "disk", weights).get(DISK_SPEED), **{name: each for name, each in of_arms(_recent(), "ram", weights).items() if name in (RAM, CARD)},
            QUEUE: _queue(section.get("env") or {}) if _on_vulkan(engine) else None, BUILD: _build([cookbook.build_of(engine)])}
    return {name: said[name] for name in MATTERS[memory] if said.get(name) is not None}


@functools.lru_cache(maxsize=None)
def _patches_apart(one: str, other: str) -> int | None:
    """How many patches are in one only, or are another file in each, of the two sets that have these digests; None when the repository's history does not have both (`cookbook._stamp_patches`, which reads it for seconds)."""
    from overgear import cookbook  # here, as above
    before, after = cookbook._stamp_patches({"patches": one}), cookbook._stamp_patches({"patches": other})
    return None if before is None or after is None else sum(before.get(name) != after.get(name) for name in before.keys() | after.keys())


def _other_build(then: dict, here: dict) -> bool:
    return then["pin"] != here["pin"] or then["patches"] != here["patches"] and (_patches_apart(then["patches"], here["patches"]) or 0) >= OTHER_PATCHES


_ENOUGH: dict[str, Callable] = {
    DISK: lambda then, here: then != here,
    DISK_SPEED: lambda then, here: max(then, here) >= TIMES_THE_DISK * min(then, here),
    RAM: lambda then, here: here - then >= MORE_RAM_GIB,
    CARD: lambda then, here: then - here >= MORE_CARD_MIB,
    QUEUE: lambda then, here: then != here,
    BUILD: _other_build,
}


def changed(then: dict, here: dict) -> dict:
    """`{a condition: (what it was, what it is)}` of those that are another one now, by enough to matter; one that is not known on both sides is not among them."""
    return {name: (then[name], here[name]) for name in _ENOUGH if name in then and name in here and _ENOUGH[name](then[name], here[name])}


def _said(name: str, value) -> str:
    if name == BUILD:
        return "engine at pin %s with the patches %s" % (value["pin"][:12], value["patches"][:12])
    return {DISK: "disk %s", DISK_SPEED: "%s GB/s from the disk", RAM: "%s GiB of RAM free", CARD: "%s MiB of the card taken", QUEUE: "%s queue"}[name] % value


def text(under: dict) -> str:
    """Conditions in words: `54 GiB of RAM free, 37 MiB of the card taken, universal queue`."""
    return ", ".join(_said(name, value) for name, value in under.items())


def difference(changes: dict) -> str:
    """What `changed` found, in words: `compute queue then, universal queue now`."""
    return "; ".join("%d patches of the engine are new, gone or others" % _patches_apart(then["patches"], here["patches"]) if name == BUILD and then["pin"] == here["pin"] else "%s then, %s now" % (_said(name, then), _said(name, here))
                     for name, (then, here) in changes.items())
