"""The block of ports that each process running the launcher tests holds (`ports.py`): the fake engines never take the port of a real engine, and two
runs at once never give two fake engines one port.

The processes here are real ones that import `ports` (the claim is a socket the kernel closes with the process); the only ports they touch are the
claim ports of the module, which a process that runs these tests holds for as long as it lives."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from firemine import config

from . import fixtures, helpers, ports

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOLDER = "import sys\nfrom tests.launcher import ports\nprint(ports.PORT_BASE, flush=True)\nsys.stdin.read()\n"  # holds its block until stdin closes
TRIED = 200  # `supervisor.free_port` goes through this many ports from a base
FLAVOURS = (*fixtures.PINNED_LLAMA, *fixtures.NEXT_LLAMA, *fixtures.WRITTEN_LLAMA)  # the llama.cpp engines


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
    def test_every_block_is_below_the_ports_the_kernel_hands_out_and_clear_of_the_real_engines(self):
        last = ports.BLOCK_BASE + ports.CLAIMS * ports.BLOCK_SIZE
        with open("/proc/sys/net/ipv4/ip_local_port_range", encoding="ascii") as stream:
            first_ephemeral = int(stream.read().split()[0])
        self.assertLessEqual(last, first_ephemeral)  # bind(0) and the ports of outgoing connections never take a port of a block
        reach = max(ports.OFFSETS.values()) + TRIED
        for number in range(ports.CLAIMS):
            first = ports.BLOCK_BASE + number * ports.BLOCK_SIZE
            self.assertFalse(set(range(first, first + reach)) & set(ports.CLAIM_PORTS))
        self.assertLessEqual(last, 18000)  # the real engines' bases are 18095 to 18210, and they look through 200 ports from there
        self.assertLessEqual(ports.PORT_BASE + ports.BLOCK_SIZE, last)

    def test_the_blocks_fill_the_ports_between_the_first_and_the_real_engines(self):
        """The blocks ran out with 8 and with 10 of them: the range from `BLOCK_BASE` to 18000, where the real engines are, holds 19 of the size a process uses."""
        self.assertEqual(ports.CLAIMS, (18000 - ports.BLOCK_BASE) // ports.BLOCK_SIZE)

    def test_a_block_that_an_older_checkout_can_hold_has_the_claim_that_it_has_there(self):
        """Ten blocks from 14000 on, claimed at 13900 to 13909, of which no process used more than the first 310 ports: those of the same claims begin 20 ports lower here, and end below the next one of there."""
        self.assertEqual(len(set(ports.CLAIM_PORTS)), ports.CLAIMS)
        claims = {ports.BLOCK_BASE + number * ports.BLOCK_SIZE: port for number, port in enumerate(ports.CLAIM_PORTS)}
        for number in range(10):
            self.assertEqual(claims[13980 + 400 * number], 13900 + number)

    def test_the_launchers_blocks_are_clear_of_the_overgear_suites(self):
        """tests/overgear/ports.py holds claims at 22000 to 22025 and blocks from 22100 up to 32500; the legacy bases of its older checkouts are 21110 and 21810."""
        self.assertLess(ports.BLOCK_BASE + ports.CLAIMS * ports.BLOCK_SIZE, 21110)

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

    def test_the_offsets_of_the_engines_are_apart_and_inside_the_block(self):
        bases = sorted(ports.OFFSETS.values())
        self.assertEqual(len(set(bases)), len(bases))
        self.assertGreaterEqual(min(bases), 0)
        self.assertLessEqual(max(bases) + TRIED, ports.BLOCK_SIZE)


class ClaimTest(unittest.TestCase):
    """`claim` with claim ports of its own, so that what it does when the blocks run out is the same every time."""

    def test_each_claim_gets_the_next_block_and_one_more_than_there_are_is_refused(self):
        probes = [socket.socket() for _ in range(2)]
        try:
            for probe in probes:
                probe.bind((ports.LOOPBACK, 0))
            claim_ports = [probe.getsockname()[1] for probe in probes]
        finally:
            for probe in probes:
                probe.close()
        first = ports.claim(claim_ports, 1000, 50)
        second = ports.claim(claim_ports, 1000, 50)
        try:
            self.assertEqual((first[1], second[1]), (1000, 1050))
            with self.assertRaisesRegex(ports.NoBlock, "every one of the 2 blocks"):
                ports.claim(claim_ports, 1000, 50)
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
            with self.assertRaisesRegex(ports.NoBlock, r"every one of the 1 blocks of ports is held by a process that runs .*; waited 0\.3 s for one to be given back"):
                ports.claim(claim_ports, 1000, 50, wait_s=0.3, poll_s=0.05)
            self.assertGreaterEqual(time.monotonic() - started, 0.3)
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


class FakeEnginesTest(unittest.TestCase):
    """The adapters that the tests give the supervisor look for their port in this process's block, never from the base of the real engine of the same
    kind: a Strata that loads keeps its port closed for 140 to 220 s, and a fake that a test started there answered an arm's readiness check."""

    def real_ranges(self):
        loaded = config.load(env={}, file_path=os.path.join(self.dir, "none.json"))
        found = {}
        for name, section in [("strata", loaded["strata"]), ("strata_inkling", loaded["strata_inkling"]), ("strata_q4", loaded["strata_q4"]),
                              ("strata_nemochonk", loaded["strata_nemochonk"]), ("comfyui", loaded["comfyui"]), ("sdcpp", loaded["sdcpp"]), *loaded["llama"].items()]:
            found[name] = (section["port_base"], section["port_base"] + TRIED)
        return found

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def test_no_adapter_of_the_helpers_looks_where_a_real_engine_does(self):
        adapters = [helpers.llama_adapter(self.dir, flavour=flavour) for flavour in FLAVOURS]
        adapters += [helpers.strata_adapter(self.dir), helpers.inkling_adapter(self.dir), helpers.q4_adapter(self.dir), helpers.nemochonk_adapter(self.dir)]
        real = self.real_ranges()
        self.assertEqual(len(real), 12)  # the six engines of Strata, ComfyUI and stable-diffusion.cpp, and the six llama.cpp ones
        for adapter in adapters:
            first, last = adapter.port_base, adapter.port_base + TRIED
            self.assertGreaterEqual(first, ports.PORT_BASE, adapter.name)
            self.assertLessEqual(last, ports.PORT_BASE + ports.BLOCK_SIZE, adapter.name)
            for name, (low, high) in real.items():
                self.assertTrue(last <= low or first >= high, "%s looks from %d, which reaches the %s engine's %d" % (adapter.name, first, name, low))

    def test_the_adapters_of_the_helpers_do_not_share_a_base(self):
        adapters = [helpers.llama_adapter(self.dir, flavour=flavour) for flavour in FLAVOURS]
        adapters += [helpers.strata_adapter(self.dir), helpers.inkling_adapter(self.dir), helpers.q4_adapter(self.dir), helpers.nemochonk_adapter(self.dir)]
        bases = [adapter.port_base for adapter in adapters]
        self.assertEqual(len(set(bases)), len(bases))

    def test_the_two_engines_have_ports_of_their_own(self):
        """The engines of the architectures that overgear writes, beside every other engine of the default configuration."""
        bases = {name: first for name, (first, _) in self.real_ranges().items()}
        self.assertEqual((bases["llama-fm-vulkan"], bases["llama-fm-hip"]), (18200, 18210))
        for name in ("llama-fm-vulkan", "llama-fm-hip"):
            for other, base in bases.items():
                if other != name:
                    self.assertGreaterEqual(abs(bases[name] - base), 10, (name, other))


if __name__ == "__main__":
    unittest.main()
