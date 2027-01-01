"""Room on the card for an engine: `Room.make` has the kernel move to the PC's memory what other programs hold of the card's VRAM and do not use.

A Vulkan engine that finds the card full never has it moved: its driver asks for each buffer "on the card or in the PC's memory", and the kernel then takes the PC's memory and moves nothing. A program that asks for
the card alone does: the kernel moves the buffers that were not used for the longest time until it has the room. So a helper process does that, and ends: what it moved comes back only when its owner uses it again
(docs/multi-engine.md, Making room on the card).

This file is the helper too, run by its path in a process of its own (`python3 -I cardroom.py <render node> <VRAM in all> <VRAM free>`, bytes): a call of the driver that never returns, or a crash, is that process's.
"""
from __future__ import annotations

import fcntl
import os
import re
import struct
import subprocess
import sys
import time

# DRM_IOCTL_AMDGPU_GEM_CREATE of the kernel's include/uapi/drm/amdgpu_drm.h: bo_size, alignment, domains and domain_flags, 64 bits each
GEM_CREATE = 0xC0206440
VRAM_ALONE, NO_CPU_ACCESS = 0x4, 0x2  # AMDGPU_GEM_DOMAIN_VRAM and no other domain, AMDGPU_GEM_CREATE_NO_CPU_ACCESS
CHUNK = 64 << 20
LEFT_BYTES = 384 << 20  # the helper never takes the whole card: what strata-nemochonk's own start leaves of it (`strata_nemochonk_vram_reserve_mib`)
WATCH_S = 1.0  # a program that draws in this time, with the card full of the helper's memory, uses what it holds
PUSH_S, HELPER_S, KILL_S, SETTLE_S, POLL_S = 10.0, 15.0, 5.0, 5.0, 0.2

_VRAM = re.compile(r"(?m)^drm-memory-vram:\s*(\d+)\s*KiB")


class Stuck(RuntimeError):
    """The helper does not end after its SIGKILL: a call of the driver hangs, and the card answers nobody."""


# ------------------------------------------------------------ the helper

def _take(card: int) -> None:
    """One more chunk of the card's memory for this process, freed when it ends."""
    fcntl.ioctl(card, GEM_CREATE, bytearray(struct.pack("4Q", CHUNK, 0, VRAM_ALONE, NO_CPU_ACCESS)))


def _held(card: int) -> int:
    """The bytes that this process has on the card now."""
    with open("/proc/self/fdinfo/%d" % card, encoding="utf-8") as stream:
        return int(_VRAM.search(stream.read()).group(1)) << 10


def push(node: str, total: int, free: int) -> tuple:
    """Take the card's memory until only what other programs use is left of it: (whether it got there, why it ended). First what is free, then a wait of WATCH_S: whatever is used meanwhile is then newer to the kernel than the
    helper's own chunks, so that past what lies idle the kernel moves these first, which is the sign to stop."""
    deadline = time.monotonic() + PUSH_S
    card = os.open(node, os.O_RDWR)
    asked, watched = 0, False
    while asked + CHUNK <= total - LEFT_BYTES:
        if not watched and asked + CHUNK > free:
            time.sleep(WATCH_S)
            watched = True
        try:
            _take(card)
        except OSError as error:
            return False, "the driver gave no more: %s" % error.strerror
        asked += CHUNK
        if asked - _held(card) > CHUNK // 2:
            return True, "what is left is in use"
        if time.monotonic() > deadline:
            return False, "not over after %g s" % PUSH_S
    return True, "other programs have %d MiB at most" % (LEFT_BYTES >> 20)


# ------------------------------------------------------------ the launcher's side

def _number(path: str):
    try:
        with open(path, encoding="utf-8") as stream:
            return int(stream.read())
    except (OSError, ValueError):
        return None


class Room:
    """Makes room on a card of the machine under `root`."""

    def __init__(self, root: str = "/"):
        self.root = root
        self._hangs = None  # a helper that its SIGKILL did not end

    def make(self, pci: str):
        """Have the kernel move what other programs hold of the GPU at PCI address `pci` and do not use, and return when the helper's own memory is free again: `{"done", "before_mib", "after_mib", "seconds", "ended"}`,
        whether all that nobody uses was moved, the VRAM in use before and after, and why it ended; None when the card cannot be opened or read. A helper that fails costs nothing: the caller reads the card again and
        decides on that. `Stuck` when it cannot be ended, and from then on while it is there: no second one is started on such a card."""
        if self._hangs is not None and self._hangs.poll() is None:
            raise Stuck("process %d hangs in the driver" % self._hangs.pid)
        node = os.path.join(self.root, "dev", "dri", "by-path", "pci-%s-render" % pci)
        device = os.path.join(self.root, "sys", "bus", "pci", "devices", str(pci))
        total, before = (_number(os.path.join(device, "mem_info_vram_%s" % name)) for name in ("total", "used"))
        if total is None or before is None or not os.path.exists(node):
            return None
        began = time.monotonic()
        done, ended = self._run([sys.executable, "-I", os.path.abspath(__file__), node, str(total), str(total - before)])
        after = self._settled(os.path.join(device, "mem_info_vram_used"), before)
        return {"done": done, "before_mib": before >> 20, "after_mib": after >> 20, "seconds": round(time.monotonic() - began, 1), "ended": ended}

    def _run(self, argv: list) -> tuple:
        """(whether the helper did all of it, the last line that it said or how it failed)."""
        try:
            helper = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        except OSError as error:
            return False, "the helper did not start: %s" % error.strerror
        try:
            said = helper.communicate(timeout=HELPER_S)[0]
        except subprocess.TimeoutExpired:
            helper.kill()
            try:
                helper.communicate(timeout=KILL_S)
            except subprocess.TimeoutExpired:
                self._hangs = helper
                raise Stuck("process %d hangs in the driver" % helper.pid) from None
            return False, "the helper was ended after %g s" % HELPER_S
        return helper.returncode == 0, (said.strip().splitlines() or ["the helper said nothing (exit code %s)" % helper.returncode])[-1]

    @staticmethod
    def _settled(path: str, before: int) -> int:
        """The bytes of the card in use (`path`) once they fall no more and are not over what was in use `before` the helper: the kernel wipes the memory of a process that ended before it counts it as free."""
        deadline = time.monotonic() + SETTLE_S
        used = _number(path) or 0
        while time.monotonic() < deadline:
            time.sleep(POLL_S)
            last, used = used, _number(path) or 0
            if last <= used <= before + CHUNK:
                break
        return used


if __name__ == "__main__":
    over, why = push(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    print(why)
    sys.exit(0 if over else 1)
