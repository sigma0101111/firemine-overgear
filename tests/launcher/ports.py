"""The ports of the launcher tests' fake engines: a block of its own for each process that runs these tests, away from the real engines' ports.

The adapters of the engines look for a port from a base (`firemine.engines`: 18095 for Strata, 18110 for llama.cpp, 18150 for Inkling, 18160 for
strata-q4, ...) with `firemine.supervisor.free_port`, which binds a port to see that it is free and lets go of it, and the engine binds it a moment
later. A test that started a fake engine through an adapter with its default base took the port that a real engine of the same kind would take: a real
Strata keeps its port closed for the 140 to 220 s that it loads, and the fake that a test had started on it answered an arm's readiness check
(overgear's `bump-mtp-b` arm `bump1`, 2026-12-10: "ready in 10.01 s", on a fake, and the whole series came out "not evaluated"). Two test processes
that look from the same base are each given the first free port in that moment, which is one port, and the engine that binds second dies
("Address already in use") while its test talks to the other's engine.

A process takes a block when this module is imported: it holds one of the `CLAIMS` ports, a bound socket that lives as long as the process (the
kernel lets go of it when the process ends, killed or not, so nothing is left to clean up), and the block of the same number is its own. When every block is held it waits for
one, for at most `WAIT_S` (the holders are test processes that end), before it raises `NoBlock`: several suites at once ran the blocks out twice on 2026-12-19, and a module that
died at import took its whole run with it. The pool is
this suite's own, apart from `tests/overgear/ports.py`'s, so that neither suite uses up the other's blocks. Every block lies below 32768, where the
kernel starts to hand out the ports of outgoing connections and of `bind(0)`, and clear of 18000 to 18999, where the real engines are."""

from __future__ import annotations

import atexit
import socket
import sys
import time

LOOPBACK = "127.0.0.1"
CLAIM_BASE = 13900  # the ports where the processes hold their claims: one bound socket each
CLAIMS = 19  # as many blocks as claims, so as many processes at once: every block of BLOCK_SIZE ports that fits from BLOCK_BASE to the real engines' 18000
# The claim of each block. Until 2026-12-23 there were the ten blocks from 14000 on, 20 ports higher than theirs of now: they keep their claims, so that a checkout of before (another worktree, another clone: the ports are
# one for the machine) and this one never have the same ports, and the nine below them have the claims after those.
CLAIM_PORTS = [CLAIM_BASE + (number + 10) % CLAIMS for number in range(CLAIMS)]
BLOCK_BASE = 10380  # the first port of the first block; the claims lie in the last 80 ports of the ninth, which no offset reaches
BLOCK_SIZE = 400  # what a process uses of its block: the offsets of `OFFSETS`, and the 200 ports `free_port` goes through from each

# Where each engine's base lies in a block, 10 apart: an engine that is started twice in a test moves up the ports, never into its neighbour's.
OFFSETS = {"llama-vulkan": 0, "llama-hip": 10, "llama-next-vulkan": 20, "llama-next-hip": 30, "strata": 40, "strata-q4": 50, "strata-inkling": 60,
           "comfyui": 70, "sdcpp": 80, "strata-nemochonk": 90, "other": 100, "llama-fm-vulkan": 110, "llama-fm-hip": 120}

WAIT_S = 900.0  # how long the import of this module waits for a block when every one is held: the holders are test processes, which end
POLL_S = 1.0  # how often it looks again
WHO = "the launcher tests"


class NoBlock(OSError):
    """Every block is held by a process that is running these tests."""


def claim(claim_ports: list, block_base: int, block_size: int, wait_s: float = 0.0, poll_s: float = POLL_S) -> tuple:
    """(socket, base): the first of `claim_ports` that this process can bind and listen on, held by the socket for as long as it is open, and the
    first port of the block of the same number, `block_base` + number * `block_size`. When every claim is held by another process it looks again every `poll_s` seconds for at most
    `wait_s` (the processes that hold them run tests and end), and then raises `NoBlock` with how long it waited."""
    started = time.monotonic()
    said = False
    while True:
        for number, port in enumerate(claim_ports):
            held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                held.bind((LOOPBACK, port))
                held.listen(1)  # a listener refuses every other bind, with or without SO_REUSEADDR
            except OSError:
                held.close()
                continue
            return held, block_base + number * block_size
        waited = time.monotonic() - started
        if waited >= wait_s:
            raise NoBlock("every one of the %d blocks of ports is held by a process that runs %s (ports %d to %d); waited %g s for one to be given back"
                          % (len(claim_ports), WHO, claim_ports[0], claim_ports[-1], round(waited, 1)))
        if not said:
            print("waiting for a block of test ports: every one of the %d is held by a process that runs %s (up to %g s)" % (len(claim_ports), WHO, wait_s), file=sys.stderr, flush=True)
            said = True
        time.sleep(min(poll_s, wait_s - waited))


_HELD, PORT_BASE = claim(CLAIM_PORTS, BLOCK_BASE, BLOCK_SIZE, WAIT_S)  # `_HELD` stays open: the process owns the block
atexit.register(_HELD.close)  # at the very end, so that the interpreter does not warn of a socket it found open


def port_base(engine: str) -> int:
    """The port a fake `engine` (an engine name of `OFFSETS`, `other` for a port that belongs to no engine) looks for from, in this process's block."""
    return PORT_BASE + OFFSETS[engine]
