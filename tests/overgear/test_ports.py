"""The block of ports that each process running the tests of overgear holds (`ports.py`), so that two runs at once never give two fake engines one port.

The processes here are real ones that import `ports` (the claim is a socket the kernel closes with the process); the only ports they touch
are the claim ports of the module, which a process that runs these tests holds for as long as it lives."""

from __future__ import annotations

import glob
import os
import re
import socket
import subprocess
import sys
import threading
import time
import unittest

from . import ports

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOLDER = "import sys\nfrom tests.overgear import ports\nprint(ports.PORT_BASE, flush=True)\nsys.stdin.read()\n"  # holds its block until stdin closes


def unused_ports(count: int) -> list:
    """`count` ports nothing listens on, in the kernel's own range (the ports of the module's blocks and claims are never there)."""
    found = []
    probes = [socket.socket() for _ in range(count)]
    try:
        for probe in probes:
            probe.bind((ports.LOOPBACK, 0))
            found.append(probe.getsockname()[1])
    finally:
        for probe in probes:
            probe.close()
    return found


class Holder:
    """A process of its own that imports `ports` and keeps its block until `release`."""

    def __init__(self):
        self.proc = subprocess.Popen([sys.executable, "-c", HOLDER], cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.base = int(self.proc.stdout.readline())

    def release(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=20)
        self.proc.stdout.close()


class BlockTest(unittest.TestCase):
    def test_every_block_is_below_the_ports_the_kernel_hands_out_and_clear_of_the_claims(self):
        last = ports.BLOCK_BASE + ports.CLAIMS * ports.BLOCK_SIZE
        with open("/proc/sys/net/ipv4/ip_local_port_range", encoding="ascii") as stream:
            first_ephemeral = int(stream.read().split()[0])
        self.assertLessEqual(last, first_ephemeral)  # bind(0) and the ports of outgoing connections never take a port of a block
        self.assertGreater(ports.BLOCK_BASE, ports.CLAIM_BASE + ports.CLAIMS)
        self.assertEqual(ports.PORT_BASE, ports.BLOCK_BASE + (ports.PORT_BASE - ports.BLOCK_BASE) // ports.BLOCK_SIZE * ports.BLOCK_SIZE)
        self.assertLess(ports.PORT_BASE, last)

    def test_the_blocks_fill_the_range_and_every_port_that_a_test_looks_from_leaves_free_port_its_200(self):
        with open("/proc/sys/net/ipv4/ip_local_port_range", encoding="ascii") as stream:
            first_ephemeral = min(32768, int(stream.read().split()[0]))
        self.assertGreaterEqual(ports.CLAIMS, 26)  # 13 ran out
        self.assertLess(first_ephemeral - ports.BLOCK_BASE - ports.CLAIMS * ports.BLOCK_SIZE, ports.BLOCK_SIZE)
        used = {}
        for name in glob.glob(os.path.join(REPO, "tests", "overgear", "test_*.py")):
            with open(name, encoding="utf-8") as stream:
                used.update({int(offset): os.path.basename(name) for offset in re.findall(r"\bPORT_BASE \+ (\d+)", stream.read())})
        self.assertEqual(max(used), ports.LAST_OFFSET, used[max(used)])
        self.assertLessEqual(ports.LAST_OFFSET + 200, ports.BLOCK_SIZE)

    def test_a_block_that_an_older_checkout_can_hold_has_the_claim_that_it_has_there(self):
        """13 blocks of 800 ports from the same base, claimed at 22000 to 22012: with other claims two suites had one port, and an arm found the engine of the other on it."""
        self.assertEqual(len(set(ports.CLAIM_PORTS)), ports.CLAIMS)
        self.assertLess(max(ports.CLAIM_PORTS), ports.BLOCK_BASE)
        claims = {ports.BLOCK_BASE + number * ports.BLOCK_SIZE: port for number, port in enumerate(ports.CLAIM_PORTS)}
        for number in range(13):
            self.assertEqual(claims[22100 + 800 * number], 22000 + number)

    def test_the_module_holds_its_claim_so_no_other_process_can_take_the_block(self):
        number = (ports.PORT_BASE - ports.BLOCK_BASE) // ports.BLOCK_SIZE
        with socket.socket() as other:
            with self.assertRaises(OSError):
                other.bind((ports.LOOPBACK, ports.CLAIM_PORTS[number]))

    def test_two_processes_at_once_have_blocks_of_their_own_and_none_of_this_one(self):
        first, second = Holder(), Holder()
        try:
            bases = {ports.PORT_BASE, first.base, second.base}
            self.assertEqual(len(bases), 3)
            for base in bases:
                self.assertEqual((base - ports.BLOCK_BASE) % ports.BLOCK_SIZE, 0)
                self.assertGreaterEqual(base, ports.BLOCK_BASE)
        finally:
            first.release()
            second.release()


class ClaimTest(unittest.TestCase):
    """`claim` with claim ports of its own, so that what it does when the blocks run out and when one is given back is the same every time."""

    def test_each_claim_gets_the_next_block_and_one_more_than_there_are_is_refused(self):
        claim_ports = unused_ports(2)
        first = ports.claim(claim_ports, 1000, 50)
        second = ports.claim(claim_ports, 1000, 50)
        try:
            self.assertEqual((first[1], second[1]), (1000, 1050))
            with self.assertRaisesRegex(ports.NoBlock, "every one of the 2 blocks"):
                ports.claim(claim_ports, 1000, 50)
        finally:
            first[0].close()
            second[0].close()

    def test_a_block_is_given_back_when_its_claim_is_closed(self):
        claim_ports = unused_ports(2)
        first = ports.claim(claim_ports, 1000, 50)
        second = ports.claim(claim_ports, 1000, 50)
        try:
            first[0].close()  # what the kernel does when the process ends
            again = ports.claim(claim_ports, 1000, 50)
            try:
                self.assertEqual(again[1], 1000)
            finally:
                again[0].close()
        finally:
            first[0].close()
            second[0].close()

    def test_a_claim_waits_for_a_block_that_another_process_gives_back(self):
        """The blocks ran out twice on 2026-12-19 (several fixers and the controller's suites at once) and the module that found them taken died at import, with its whole run: the
        holders are test processes that end, so the import waits for one of them to."""
        claim_ports = unused_ports(1)
        first = ports.claim(claim_ports, 1000, 50)
        timer = threading.Timer(0.4, first[0].close)  # what the kernel does when the process that holds it ends
        timer.start()
        try:
            started = time.monotonic()
            again = ports.claim(claim_ports, 1000, 50, wait_s=10.0, poll_s=0.05)
            took = time.monotonic() - started
            again[0].close()
        finally:
            timer.cancel()
            first[0].close()
        self.assertEqual(again[1], 1000)
        self.assertGreaterEqual(took, 0.3)
        self.assertLess(took, 5.0)

    def test_a_claim_that_finds_no_block_in_the_time_it_may_wait_says_how_long_it_waited(self):
        claim_ports = unused_ports(1)
        first = ports.claim(claim_ports, 1000, 50)
        try:
            started = time.monotonic()
            with self.assertRaisesRegex(ports.NoBlock, r"every one of the 1 blocks of ports is held by a process that runs .*; waited \d+(\.\d)? s for one to be given back") as caught:
                ports.claim(claim_ports, 1000, 50, wait_s=0.3, poll_s=0.05)
            passed, said = time.monotonic() - started, float(re.search(r"waited (\S+) s", str(caught.exception)).group(1))
            self.assertGreaterEqual(said, 0.3)
            self.assertLessEqual(said, passed + 0.05)  # what it waited, to a tenth of a second, however late the machine let it look
        finally:
            first[0].close()

    def test_the_import_waits_a_bounded_time_and_a_claim_with_no_time_does_not_wait(self):
        self.assertTrue(0 < ports.WAIT_S <= 3600)  # the import of the module (`WAIT_S`) waits, and not for ever
        claim_ports = unused_ports(1)
        first = ports.claim(claim_ports, 1000, 50)
        try:
            started = time.monotonic()
            with self.assertRaisesRegex(ports.NoBlock, r"waited 0 s"):
                ports.claim(claim_ports, 1000, 50)
            self.assertLess(time.monotonic() - started, 0.5)
        finally:
            first[0].close()


if __name__ == "__main__":
    unittest.main()
