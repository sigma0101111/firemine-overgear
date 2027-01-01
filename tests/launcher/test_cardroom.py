"""firemine/cardroom.py on a card that is made up: which memory the helper has moved and when it stops, and what the launcher's side does with a helper that fails, takes too long or cannot be ended."""

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from firemine import cardroom

CHUNK = cardroom.CHUNK
PCI = "0000:03:00.0"


class Card:
    """The kernel's side of `push`: buffers of one chunk in the order of their last use, the oldest first; a chunk that finds no room has the oldest moved, whosever it is."""

    def __init__(self, chunks: int, idle: int = 0, used: int = 0):
        self.chunks, self.buffers, self.moved = chunks, ["used"] * used + ["idle"] * idle, []

    def take(self, card):
        while len(self.buffers) >= self.chunks:
            self.moved.append(self.buffers.pop(0))
        self.buffers.append("helper")

    def drawn(self, seconds):
        """What a while does: the buffers of the programs that draw are the newest."""
        self.buffers.sort(key=lambda owner: owner == "used")

    def push(self, clock=lambda: 0.0, **patches):
        total = self.chunks * CHUNK
        with mock.patch.multiple(cardroom, **{"_take": self.take, "_held": lambda card: self.buffers.count("helper") * CHUNK, **patches}), \
                mock.patch.object(cardroom.time, "sleep", self.drawn), mock.patch.object(cardroom.time, "monotonic", clock):
            return cardroom.push(os.devnull, total, total - len(self.buffers) * CHUNK)


class PushTest(unittest.TestCase):
    def test_what_lies_idle_is_moved_and_what_is_drawn_with_stays(self):
        card = Card(383, idle=8, used=7)  # 24,512 MiB; the desktop's idle buffers are newer than the ones in use when the helper comes
        self.assertEqual(card.push(), (True, "what is left is in use"))
        self.assertEqual(card.moved, ["idle"] * 8 + ["helper"])  # its own first chunk is the sign
        self.assertEqual(card.buffers.count("used"), 7)

    def test_a_card_that_nobody_uses_keeps_what_an_engine_leaves_of_it(self):
        card = Card(383, idle=8)
        self.assertEqual(card.push(), (True, "other programs have 384 MiB at most"))
        self.assertEqual((card.moved, card.chunks - card.buffers.count("helper")), (["idle"] * 2, cardroom.LEFT_BYTES // CHUNK))

    def test_a_driver_that_refuses_and_a_time_that_is_over_are_said(self):
        def refuses(card):
            raise OSError(12, "Cannot allocate memory")
        self.assertEqual(Card(383).push(_take=refuses), (False, "the driver gave no more: Cannot allocate memory"))
        clock = iter(range(1000))
        self.assertEqual(Card(383).push(clock=lambda: next(clock)), (False, "not over after 10 s"))

    def test_the_call_is_the_kernels(self):
        self.assertEqual(cardroom.GEM_CREATE, 3 << 30 | 32 << 16 | ord("d") << 8 | 0x40)  # DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDGPU_GEM_CREATE, union drm_amdgpu_gem_create)
        with mock.patch.object(cardroom.fcntl, "ioctl") as call:
            cardroom._take(7)
        (card, number, request), _ = call.call_args
        self.assertEqual((card, number, struct.unpack("4Q", request)), (7, cardroom.GEM_CREATE, (64 << 20, 0, 4, 2)))  # the card's memory and no other


class RoomTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        self.device = os.path.join(self.root, "sys/bus/pci/devices", PCI)
        self.node = os.path.join(self.root, "dev/dri/by-path/pci-%s-render" % PCI)
        for path, text in ((os.path.join(self.device, "mem_info_vram_total"), str(24560 << 20)), (os.path.join(self.device, "mem_info_vram_used"), str(1058 << 20)), (self.node, "")):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as stream:
                stream.write(text)
        for name, value in (("POLL_S", 0.01), ("KILL_S", 0.2)):
            patch = mock.patch.object(cardroom, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.room = cardroom.Room(self.root)

    def used(self, mib):
        with open(os.path.join(self.device, "mem_info_vram_used"), "w") as stream:
            stream.write(str(mib << 20))

    def test_the_helper_is_given_the_card_of_that_address_and_its_room(self):
        def ran(argv):
            self.used(569)
            self.assertEqual(argv, [sys.executable, "-I", os.path.abspath(cardroom.__file__), self.node, str(24560 << 20), str((24560 - 1058) << 20)])
            return True, "what is left is in use"
        with mock.patch.object(self.room, "_run", ran):
            made = self.room.make(PCI)
        self.assertLess(made.pop("seconds"), 5)
        self.assertEqual(made, {"done": True, "before_mib": 1058, "after_mib": 569, "ended": "what is left is in use"})

    def test_the_real_helper_on_a_file_that_is_no_card_fails_and_costs_nothing(self):
        made = self.room.make(PCI)
        self.assertEqual((made["done"], made["before_mib"], made["after_mib"]), (False, 1058, 1058))
        self.assertRegex(made["ended"], "^the driver gave no more: ")

    def test_no_helper_runs_without_the_card(self):
        with mock.patch.object(cardroom.subprocess, "Popen") as started:
            for pci in ("0000:0f:00.0", None):
                self.assertIsNone(self.room.make(pci))
            os.unlink(self.node)
            self.assertIsNone(self.room.make(PCI))
        started.assert_not_called()

    def test_a_helper_that_ends_badly_or_too_late_is_no_error(self):
        run = lambda code: self.room._run([sys.executable, "-c", code])  # noqa: E731
        self.assertEqual(run("import sys; print('x'); sys.exit(1)"), (False, "x"))
        self.assertEqual(run("import os; os.abort()"), (False, "the helper said nothing (exit code -6)"))
        self.assertEqual(self.room._run([os.path.join(self.root, "nothing")]), (False, "the helper did not start: No such file or directory"))
        with mock.patch.object(cardroom, "HELPER_S", 0.2):
            self.assertEqual(run("import time; time.sleep(60)"), (False, "the helper was ended after 0.2 s"))

    def test_a_helper_that_cannot_be_ended_is_the_last_one(self):
        class Hangs:
            pid, ended, killed = 4242, None, False

            def communicate(self, timeout):
                raise subprocess.TimeoutExpired("helper", timeout)

            def kill(self):
                self.killed = True

            def poll(self):
                return self.ended

        helper = Hangs()
        with mock.patch.object(cardroom.subprocess, "Popen", return_value=helper) as started:
            for _ in range(2):
                with self.assertRaisesRegex(cardroom.Stuck, "process 4242 hangs"):
                    self.room.make(PCI)
            self.assertTrue(helper.killed)
            started.assert_called_once()  # none beside it
            helper.ended = -9
            with self.assertRaises(cardroom.Stuck):
                self.room.make(PCI)
            self.assertEqual(started.call_count, 2)  # it is gone: the card is tried again

    def test_the_memory_of_the_helper_is_waited_for(self):
        """The kernel wipes it before it counts it as free: right after the helper the card still reads full."""
        mib = [24100, 24100, 9000, 700, 569, 569, 569]
        with mock.patch.object(cardroom, "_number", side_effect=[value << 20 for value in mib]):
            self.assertEqual(cardroom.Room._settled("used", 1058 << 20) >> 20, 569)
        with mock.patch.object(cardroom, "_number", return_value=24100 << 20), mock.patch.object(cardroom, "SETTLE_S", 0.05):  # another program took it
            self.assertEqual(cardroom.Room._settled("used", 1058 << 20) >> 20, 24100)


if __name__ == "__main__":
    unittest.main()
