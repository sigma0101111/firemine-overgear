"""The ports of the fake engines: a block of its own for each process that runs these tests, which no other such process uses.

`firemine.supervisor.free_port` binds a port to see that it is free and lets go of it, and the engine binds it a moment later (a python
process starting up: tens of milliseconds, more on a busy machine). Two test processes that look for a port from the same base (the suites
of two worktrees, or two runs at once) are each given the first free one in that moment, which is one port: the engine that binds second
dies with "Address already in use" and its arm takes the other one's engine for its own (`is_ready` answers for whoever listens there), sends
it its requests and stops it in the middle of the other's test. The tests that failed for it were never the same two, which is why
the failures looked like a flake of the tests themselves.

A process takes a block when this module is imported: it holds one of the `CLAIMS` ports, a bound socket that lives as long as the process
(the kernel lets go of it when the process ends, killed or not, so nothing is left to clean up), and the block of the same number is its
own. When every block is held it waits for one, for at most `WAIT_S` (the holders are test processes that end), before it raises `NoBlock`: several suites at once ran the blocks
out twice on 2026-12-19, and a module that died at import took its whole run with it. They were 13 of 800 ports until
2026-12-23, and several suites still waited for each other: a process needs 320. The blocks fill the ports from `BLOCK_BASE` up to 32500. Every block lies below 32768, where the kernel starts to hand out the ports of outgoing connections and of `bind(0)`."""

from __future__ import annotations

import atexit
import socket
import sys
import time

LOOPBACK = "127.0.0.1"
CLAIM_BASE = 22000  # the ports where the processes hold their claims: one bound socket each
CLAIMS = 26  # as many blocks as claims, so as many processes at once
# The claim of each block. Until 2026-12-23 there were 13 blocks of 800 ports: the first half of each keeps the claim of the whole, so that a checkout of before (another worktree, another
# clone: the ports are one for the machine) and this one never have the same ports, and the second half, of which the older one used next to nothing, has a claim of its own.
CLAIM_PORTS = [CLAIM_BASE + number // 2 + number % 2 * 13 for number in range(CLAIMS)]
BLOCK_BASE = 22100  # the first port of the first block; the legacy ports of the engines (21110 and the 700 above it) are left alone
BLOCK_SIZE = 400  # what a process uses of its block: PORT_BASE up to `LAST_OFFSET` and the 200 ports `free_port` goes through from there
LAST_OFFSET = 120  # the highest port, from PORT_BASE, that a test looks for a free one from

WAIT_S = 900.0  # how long the import of this module waits for a block when every one is held: the holders are test processes, which end
POLL_S = 1.0  # how often it looks again
WHO = "the tests of overgear"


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
