"""The adapter contract shared by every engine."""
from __future__ import annotations

import http.client
import json
import os
import socket
from dataclasses import dataclass, field

LOOPBACK = "127.0.0.1"
# Where speculative drafts come from, the start option `drafter` of llama.cpp (and `firemine start --drafter`; strata-q4 has the first two): the
# model's own MTP head, the default, or a drafter in a file of its own, DFlash2 or DSpark (firemine/dflash2.py)
DRAFTERS = ("mtp", "dflash2", "dspark")


@dataclass(frozen=True)
class MemoryGuard:
    """What a start that fills most of the RAM with anonymous memory must not do to the machine: the supervisor samples MemAvailable and the
    swap in use every `interval_s` while the engine is `starting` and stops it, saying why, when MemAvailable falls under `min_available_mib`
    or the swap in use grows by more than `max_swap_growth_mib` since the process was started (a burst that swaps the engine's own memory
    makes it run at the disk's speed, and the zram that takes it is RAM too)."""
    min_available_mib: int
    max_swap_growth_mib: int
    interval_s: float = 2.0


@dataclass
class LaunchSpec:
    argv: list
    env: dict
    cwd: str
    files: dict = field(default_factory=dict)  # path -> text, written before the process starts
    # the engine's own variables from the config (None: removed), recorded with the launch: unlike the whole
    # environment they are run conditions (a llama.cpp queue choice moved decode speed by 17%)
    env_set: dict = field(default_factory=dict)
    # files whose clean page cache is dropped (drop_page_cache) right before the process starts: an engine that is about to hold
    # most of the RAM as anonymous memory must not start beside tens of gigabytes of cached model files. With a memory_guard, the supervisor
    # drops them again at the guard samples whose MemFree is under supervisor.DROP_BELOW_FREE_MIB while the engine is `starting`: its own reads
    # of them refill the cache, and the kernel then swaps the engine's memory out rather than reclaim it (2026-12-06)
    drop_cache: list = field(default_factory=list)
    memory_guard: MemoryGuard | None = None
    # lines the supervisor writes to the engine's log before the start line: what the adapter left out of this start, and why
    notes: list = field(default_factory=list)


class EngineAdapter:
    """Launch and readiness rules for one engine. Engines are black-box HTTP servers that bind
    to loopback on a port the supervisor chooses."""

    name = ""
    port_base = 18000
    # option name -> type accepted from the API (anything else is refused)
    OPTIONS: dict = {}
    # the whole-number options that mean nothing as 0: a context of no tokens, a batch of none. The launch would drop the flag and the engine
    # would take its own default (llama.cpp's -c 0 is the model's context length, 1,048,576 tokens for Qwen4-35B-A3B), over the row's number
    POSITIVE = ("max_context",)

    def is_built(self) -> bool:
        raise NotImplementedError

    def needs(self) -> dict:
        """What a system update can take from under this engine (firemine/system.py looks at it): {"program": its executable, "python": the Python that runs its server,
        "requirements": the lists of that Python's packages}. None where it has none; an empty dictionary, the default, is not looked at."""
        return {}

    def build_launch(self, model: dict, options: dict, port: int) -> LaunchSpec:
        raise NotImplementedError

    def is_ready(self, port: int, timeout: float = 1.0) -> bool:
        raise NotImplementedError

    def explain(self, lines: list) -> str | None:
        """What the lines of an engine that did not run mean for the person at this PC, and what to do; None when they say nothing that is known here."""
        return None

    def describe(self) -> dict:
        return {"name": self.name, "built": self.is_built()}

    def plan_request(self, options: dict) -> dict:
        """The start options (already checked) that change what the matrix plans for this engine beyond the context and the drafter: the row
        is made again for them (`App.decide(..., request)`). None by default."""
        return {}

    def check_options(self, options: dict) -> dict:
        """Options from the API, checked against OPTIONS; raises ValueError naming the bad key."""
        out = {}
        for key, value in (options or {}).items():
            kind = self.OPTIONS.get(key)
            if kind is None:
                raise ValueError("unknown %s option %r" % (self.name, key))
            if value is None:
                continue
            minimum = 1 if key in self.POSITIVE else 0
            if kind is int and (isinstance(value, bool) or not isinstance(value, int) or value < minimum):
                raise ValueError("%s must be a whole number >= %d" % (key, minimum))
            if kind is float and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError("%s must be a number" % key)
            if kind is str and not isinstance(value, str):
                raise ValueError("%s must be a string" % key)
            if kind is bool and not isinstance(value, bool):
                raise ValueError("%s must be true or false" % key)
            out[key] = float(value) if kind is float else value
        return out


def drop_page_cache(paths) -> int:
    """Drop the clean page cache of each file in `paths` with posix_fadvise(POSIX_FADV_DONTNEED) (no privilege needed; pages that are dirty
    or mapped by a process stay). A file that cannot be opened is skipped. Returns how many files were advised."""
    advised = 0
    for path in dict.fromkeys(os.path.realpath(path) for path in paths):  # a path once, however many links lead to it
        try:
            descriptor = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
            advised += 1
        except OSError:
            pass
        finally:
            os.close(descriptor)
    return advised


def get_json(port: int, path: str, timeout: float):
    """(status, parsed body or None); (None, None) when nothing answers in time."""
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        connection.request("GET", path, headers={"Host": "%s:%d" % (LOOPBACK, port)})
        response = connection.getresponse()
        body = response.read(1 << 20)
    except (OSError, http.client.HTTPException, socket.timeout):
        return None, None
    finally:
        connection.close()
    try:
        return response.status, json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return response.status, None


def executable(path: str) -> bool:
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)
