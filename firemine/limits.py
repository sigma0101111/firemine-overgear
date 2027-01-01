"""The clock limits that were installed against the power-offs: which of them are in force now, and what the user reads when one is not.

The PC went off by itself three times at the step from an idle to a full card (docs/amd-rdna3.md). Since then the boot unit of `scripts/gpu-stability.sh` limits the clocks of the card and of the processor
(`clock=` and `cpu=`, in MHz, in the list of what is installed). Nothing says it when a boot goes without them: the card's limit needs OverDrive, a kernel parameter that another entry of the boot menu may
not have, and without it the unit ends well all the same. So what is in force is read here, from sysfs, and held against what is installed. overgear refuses the card while one is missing
(`overgear.powerlog.guard`); the launcher refuses nothing for it. Everything is read under `root`, a made-up machine in the tests.
"""
from __future__ import annotations

import contextlib
import os
import re
import shlex

from . import hardware
from .config import REPO_ROOT

# The card that the script and its limits are for: the Radeon RX 7900 XTX. The integrated one has a clock table too.
CARD_DEVICE = "0x744c"
_NAMES = {"clock": "il limite di %d MHz della scheda video", "cpu": "il limite di %d MHz del processore"}


def _text(*path: str) -> str | None:
    """What the file says, None when it is not there. Any other error rises: a file that is there and cannot be read says nothing of a limit."""
    try:
        with open(os.path.join(*path), encoding="utf-8", errors="replace") as stream:
            return stream.read()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _levers(root: str) -> list:
    """The words that `gpu-stability.sh install` was given, as it wrote them down: `LEVERS="gfxoff runpm profile clock=2500 cpu=4300"`."""
    found = re.search(r'^LEVERS="([^"]*)"', _text(root, "etc", "firemine", "gpu-stability.conf") or "", re.MULTILINE)
    return found.group(1).split() if found else []


def installed(root: str = "/") -> dict:
    """The limits that are installed, in MHz: `clock` of the card and `cpu` of the processor, each only when it is; {} on a machine where none was."""
    words = dict(word.split("=", 1) for word in _levers(root) if "=" in word)
    return {name: int(words[name]) for name in _NAMES if name in words}


def _card(root: str) -> str | None:
    """The sysfs folder of the card that the limits are for, None on a machine without it."""
    folders = (os.path.join(root, "sys", "class", "drm", card, "device") for card in hardware._card_dirs(root))
    return next((folder for folder in folders if (_text(folder, "device") or "").strip() == CARD_DEVICE), None)


def _shader_clock(root: str) -> int | None:
    """The top of the card's shader clock in OverDrive's table, None without one."""
    card = _card(root)
    table = re.search(r"OD_SCLK:\s*0:\s*\d+\s*MHz\s*1:\s*(\d+)\s*MHz", (_text(card, "pp_od_clk_voltage") if card else None) or "", re.IGNORECASE)
    return int(table.group(1)) if table else None


def _core_clock(root: str) -> int | None:
    """The highest clock that any core may go to, None when the kernel does not say."""
    cores = os.path.join(root, "sys", "devices", "system", "cpu", "cpufreq")
    policies = [name for name in os.listdir(cores) if name.startswith("policy")] if os.path.isdir(cores) else []
    clocks = [int(text) for text in (_text(cores, name, "scaling_max_freq") for name in policies) if text is not None]
    return max(clocks) // 1000 if clocks else None


def in_force(root: str = "/") -> dict:
    """The highest clocks that the machine allows itself now, in MHz: `clock` of the card and `cpu` of the processor, None for one that has no limit. One whose file is there and cannot be read is not in the answer."""
    now = {}
    for name, read in (("clock", _shader_clock), ("cpu", _core_clock)):
        with contextlib.suppress(OSError, ValueError):
            now[name] = read(root)
    return now


def _may_sleep(card: str) -> bool:
    """Whether the card may be switched off while nobody uses it, which the lever `runpm` forbids. This file can be read also while the card sleeps, when that of its clocks answers with an error."""
    with contextlib.suppress(OSError):
        return (_text(card, "power", "control") or "on").strip() != "on"
    return False


def missing(root: str = "/") -> list | None:
    """The installed limits that are not in force, `{"name", "installed", "now"}` each (`now` None: no limit at all). Each is judged by itself, and one that is lower than the installed one is in force. [] also on a machine
    with no limit installed or without the card; None when nobody can say: none is named, and one is not known."""
    try:
        levers, held, card = _levers(root), installed(root), _card(root)
    except (OSError, ValueError):
        return None
    if not held or card is None:
        return []
    now = in_force(root)
    if "clock" not in now and "runpm" in levers and _may_sleep(card):
        now["clock"] = None  # one unit applies all the levers when the PC starts: where `runpm` is not applied, the limits are not either
    lacking = [{"name": _NAMES[name] % limit, "installed": limit, "now": now[name]} for name, limit in held.items() if name in now and (now[name] is None or now[name] > limit)]
    return lacking if lacking or all(name in now for name in held) else None


def sentence(root: str = "/") -> str | None:
    """What the user reads of the limits that are missing, with the way back; None when `missing` names none."""
    lacking = missing(root)
    if not lacking:
        return None
    names = " e ".join(each["name"] for each in lacking)
    now = ", ".join("nessun limite" if each["now"] is None else "%d MHz" % each["now"] for each in lacking)
    one = len(lacking) == 1
    return ("%s, %s contro gli spegnimenti, non %s (adesso: %s). Riavvia il PC e scegli la voce normale nel menu di avvio. Se dopo il riavvio %s ancora, in un terminale: sudo %s install %s, poi riavvia di nuovo."
            % (names[0].upper() + names[1:], "messo" if one else "messi", "è attivo" if one else "sono attivi", now, "manca" if one else "mancano",
               shlex.quote(os.path.join(REPO_ROOT, "scripts", "gpu-stability.sh")), " ".join(_levers(root))))
