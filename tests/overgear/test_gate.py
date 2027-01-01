"""Tests of the machine gates against a fake sysfs/procfs tree (no GPU, no root).

The tree has the files the gates read, in the real layout: card0 is the iGPU (0x13c0, PCI 0000:0e:00.0), card1 the RX 7900 XTX
(0x744c, PCI 0000:03:00.0; each card's `device` is a link to a directory named by its PCI address, as in /sys), connector
directories such as card1-DP-1 sit beside them, card1 has the sensors of the amdgpu driver (`gpu_busy_percent`, `hwmon/hwmon0/*`), and
/proc has meminfo, vmstat, stat, diskstats, one stat file per process and, for a process that holds the GPU, its DRM file descriptors and
their fdinfo. Guard tests run real `sleep` process groups, started in their own session, and stop them with real signals.
"""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from overgear import gate

from .fast import until as wait_until
from .test_checks import blocks_sigterm

GIB = 1 << 30
HZ = os.sysconf("SC_CLK_TCK")
CARD_PCI = "0000:03:00.0"  # the RX 7900 XTX of the machine
IGPU_PCI = "0000:0e:00.0"  # the iGPU that draws the desktop


def process_state(pid: int):
    """The state letter of a real process, or None when it is gone."""
    try:
        with open("/proc/%d/stat" % pid, encoding="utf-8") as stream:
            return stream.read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return None


def has_card() -> bool:
    """Whether this machine has the RX 7900 XTX (device 0x744c) that the gates look for."""
    try:
        gate.card()
    except gate.GateError:
        return False
    return True


class FakeMachine(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.lock = os.path.join(self.root, "lock-dir", "gpu.lock")
        os.makedirs(os.path.dirname(self.lock))
        for card, pci in (("card0", IGPU_PCI), ("card1", CARD_PCI)):  # /sys/class/drm/<card>/device links to the PCI device's directory
            os.makedirs(os.path.join(self.root, "sys", "devices", "pci0000:00", pci))
            os.makedirs(os.path.join(self.root, "sys", "class", "drm", card))
            os.symlink(os.path.join(self.root, "sys", "devices", "pci0000:00", pci), os.path.join(self.root, "sys", "class", "drm", card, "device"))
        self.put("sys/class/drm/card0/device/device", "0x13c0\n")
        self.put("sys/class/drm/card0/device/mem_info_vram_used", "213127168\n")
        self.put("sys/class/drm/card0/device/mem_info_gtt_used", "61153280\n")
        self.put("sys/class/drm/card1/device/device", "0x744c\n")
        self.put("sys/class/drm/card1-DP-1/status", "connected\n")
        self.write_vram(700_000_000, gtt=241_262_592)
        self.write_gpu()
        self.write_meminfo()
        self.write_vmstat()
        self.write_stat()
        self.write_diskstats()
        self.put("proc/cpuinfo", "processor\t: 0\n")  # a non-process entry beside the numbered directories

    def put(self, relative: str, text: str) -> None:
        path = os.path.join(self.root, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(text)

    def write_vram(self, used: int, gtt: int = 1_000_000) -> None:
        self.put("sys/class/drm/card1/device/mem_info_vram_used", "%d\n" % used)
        self.put("sys/class/drm/card1/device/mem_info_gtt_used", "%d\n" % gtt)

    def write_gpu(self, busy: int = 0, sclk_hz: int = 2_480_000_000, mclk_hz: int = 1_249_000_000, edge_mc: int = 48_000,
                  junction_mc: int = 61_000, mem_mc: int = 56_000, power_uw: int = 41_000_000) -> None:
        """The amdgpu sensors of card1: `gpu_busy_percent`, and under hwmon0 the clocks in Hz, the temperatures in millidegrees (edge,
        junction, memory) and the average power in microwatts."""
        self.put("sys/class/drm/card1/device/gpu_busy_percent", "%d\n" % busy)
        for name, value in (("freq1_input", sclk_hz), ("freq2_input", mclk_hz), ("temp1_input", edge_mc), ("temp2_input", junction_mc),
                            ("temp3_input", mem_mc), ("power1_average", power_uw)):
            self.put("sys/class/drm/card1/device/hwmon/hwmon0/%s" % name, "%d\n" % value)

    def write_drm_client(self, pid: int, pgid: int, comm: str, pci: str, ns: int, client: str | None = None, fd: int = 5,
                         compute_ns: int = 0, target: str = "/dev/dri/renderD128") -> str:
        """Process `pid` of process group `pgid` holds a DRM file (descriptor `fd`, a link to `target`) of the GPU at `pci`, which has run
        `ns` nanoseconds of graphics work and `compute_ns` of compute work; the client id is `client` (default: made from the pid) and is
        returned. Called again with the same pid and fd, it writes the new figures."""
        client = client or str(pid * 10)
        self.write_proc(pid, comm, 0, pgrp=pgid)
        link = os.path.join(self.root, "proc", str(pid), "fd", str(fd))
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if os.path.lexists(link):
            os.unlink(link)
        os.symlink(target, link)  # the target is the real /dev/dri path: nobody opens it, it is only read as a link
        self.put("proc/%d/fdinfo/%d" % (pid, fd),
                 "pos:\t0\nflags:\t02100002\nmnt_id:\t25\nino:\t421\ndrm-driver:\tamdgpu\ndrm-client-id:\t%s\ndrm-pdev:\t%s\n"
                 "drm-engine-gfx:\t%d ns\ndrm-engine-compute:\t%d ns\ndrm-engine-dec:\t99999999 ns\ndrm-memory-vram:\t1024 KiB\n"
                 % (client, pci, ns, compute_ns))
        return client

    def write_meminfo(self, avail_kb: int = 40 * 1024 * 1024, swap_used_kb: int = 0,
                      swap_total_kb: int = 8 * 1024 * 1024, free_kb: int = 100000):
        self.put("proc/meminfo", "MemTotal:       65536000 kB\nMemFree:        %d kB\nMemAvailable:   %d kB\n"
                                 "Cached:          4194304 kB\nSwapTotal:      %d kB\nSwapFree:       %d kB\n"
                 % (free_kb, avail_kb, swap_total_kb, swap_total_kb - swap_used_kb))

    def write_vmstat(self, pswpin: int = 0, pswpout: int = 0) -> None:
        """/proc/vmstat with the two swap counters, in pages, among the others a real one has (some of them named like them). Written through a
        rename, so that a guard that reads while a test feeds the counters never meets a half-written file."""
        path = os.path.join(self.root, "proc", "vmstat")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".new", "w", encoding="utf-8") as stream:
            stream.write("nr_free_pages 12345\nswap_ra 7\nswap_ra_hit 3\npswpin %d\npswpout %d\nthp_swpout 5\npgpgin 99\n" % (pswpin, pswpout))
        os.replace(path + ".new", path)

    def feed_swap_ins(self, mib_s: float) -> None:
        """From now on the fake machine swaps `mib_s` MiB in every second: `pswpin` follows the clock (a file written every few milliseconds) until
        the end of the test."""
        started, stop = time.monotonic(), threading.Event()

        def feed():
            while not stop.is_set():
                self.write_vmstat(pswpin=int((time.monotonic() - started) * mib_s * 256))  # 256 pages of 4 KiB to the MiB
                stop.wait(0.005)

        thread = threading.Thread(target=feed, daemon=True)
        thread.start()
        self.addCleanup(lambda: (stop.set(), thread.join(5)))

    def write_stat(self, user=0, nice=0, system=0, idle=100000, iowait=0, irq=0, softirq=0, steal=0, guest=0,
                   guest_nice=0):
        line = "%d %d %d %d %d %d %d %d %d %d" % (user, nice, system, idle, iowait, irq, softirq, steal, guest,
                                                    guest_nice)
        self.put("proc/stat", "cpu  %s\ncpu0 %s\nintr 1\n" % (line, line))

    def write_diskstats(self, disk: str = "sda", sectors_read: int = 0, sectors_written: int = 0):
        self.put("proc/diskstats", "   8       0 sdb 5 0 99999 1 5 0 99999 1 0 1 1 0 0 0 0 0 0\n"
                                   "   8       0 %s 100 0 %d 10 100 0 %d 10 0 10 20 0 0 0 0 0 0\n"
                 % (disk, sectors_read, sectors_written))

    def write_disks(self, **sectors: int) -> None:
        """/proc/diskstats with the given devices (`name=sectors read`; a partition such as `sda1` is a device too), and the lines of a loop device and of the zram swap that a
        real one has among them."""
        lines = ["   7       0 loop0 1 0 8 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n", " 253       0 zram0 9 0 999999 0 9 0 999999 0 0 0 0 0 0 0 0 0 0\n"]
        lines += ["   8       0 %s 100 0 %d 10 100 0 0 10 0 10 20 0 0 0 0 0 0\n" % (name, count) for name, count in sectors.items()]
        self.put("proc/diskstats", "".join(lines))

    def write_engine_memory(self, pid: int, there: int, asked: int, pci: str = CARD_PCI, client: str = "77", fd: int = 5, evicted: int = 0) -> None:
        """What amdgpu writes of a descriptor that the engine `pid` has open on the GPU at `pci`, in KiB: `there` of the memory that it `asked` of the card are on it. A Vulkan program's buffers may be on the card or in the
        PC's memory, so the driver counts none of those that found no room as evicted."""
        self.write_drm_client(pid, pid, "llama-server", pci, 0, client, fd)
        self.put("proc/%d/status" % pid, "Name:\tllama-server\nPPid:\t1\n")
        self.put("proc/%d/fdinfo/%d" % (pid, fd), "drm-driver:\tamdgpu\ndrm-client-id:\t%s\ndrm-pdev:\t%s\ndrm-memory-vram:\t%d KiB\namd-evicted-vram:\t%d KiB\namd-requested-vram:\t%d KiB\n"
                 % (client, pci, there, evicted, asked))

    def write_proc(self, pid: int, comm: str, ticks: int, stime: int = 0, start: int = 100, pgrp: int = 1, state: str = "S", session: int = 1, children: int = 0, flags: int = 4194304) -> None:
        # pid (comm) state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime stime cutime cstime priority nice
        # threads itrealvalue starttime ... Written through a rename, as `write_vmstat` is: a guard that reads while a test feeds the ticks never meets a half-written file.
        self.put("proc/%d/stat.new" % pid, "%d (%s) %s 1 %d %d 0 -1 %d 0 0 0 0 %d %d %d 0 20 0 1 0 %d 0 0\n"
                 % (pid, comm, state, pgrp, session, flags, ticks, stime, children, start))
        os.replace(os.path.join(self.root, "proc", str(pid), "stat.new"), os.path.join(self.root, "proc", str(pid), "stat"))
        self.put("proc/%d/comm" % pid, comm + "\n")

    def write_kfd_client(self, pid: int, comm: str, pgrp: int | None = None, session: int | None = None, evicted_ms: dict | None = None,
                         queues: int = 3, vram: int = 21_148_176_384, igpu_vram: int = 0) -> None:
        """Process `pid` has /dev/kfd open: the amdkfd driver's directory of it, with the entries read on this machine on 2026-12-22 (4672 is the RX 7900 XTX, 25146 the integrated GPU), and its /proc entry.
        By default it is a ComfyUI that generates: `queues` queues on the card (the third one an SDMA queue) and `vram` bytes of its memory. A program that only imported torch has every one of these
        entries too, with `queues=0, vram=0`. `evicted_ms` ({gpu: ms}) goes into the `stats_<gpu>` directories."""
        self.write_proc(pid, comm, 0, pgrp=pid if pgrp is None else pgrp, session=pid if session is None else session)
        base = "sys/class/kfd/kfd/proc/%d" % pid
        self.put(base + "/pasid", "0\n")
        for gpu, used in (("4672", vram), ("25146", igpu_vram)):
            self.put("%s/vram_%s" % (base, gpu), "%d\n" % used)
            self.put("%s/sdma_%s" % (base, gpu), "0\n")  # 0 beside two SDMA queues as well: it says nothing
            self.put("%s/counters_%s/faults" % (base, gpu), "0\n")
        shutil.rmtree(os.path.join(self.root, base, "queues"), ignore_errors=True)
        os.makedirs(os.path.join(self.root, base, "queues"))
        for number in range(queues):
            for name, value in (("gpuid", 4672), ("type", int(number == 2)), ("size", 8388608 if number == 2 else 1048576)):
                self.put("%s/queues/%d/%s" % (base, number, name), "%d\n" % value)
        for gpu, milliseconds in (evicted_ms or {}).items():
            self.put("%s/stats_%s/evicted_ms" % (base, gpu), "%d\n" % milliseconds)

    def spawn(self, *argv: str, **kwargs) -> subprocess.Popen:
        """A process of its own process group; stopped and reaped at the end of the test."""
        proc = subprocess.Popen(argv or ["sleep", "30"], start_new_session=True, **kwargs)

        def cleanup():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            if proc.stdout:
                proc.stdout.close()

        self.addCleanup(cleanup)
        return proc


class GpuLockTest(FakeMachine):
    def take(self, notes: list, waited: list) -> None:
        with gate.gpu_lock(self.lock, wait_note=notes.append) as seconds:
            waited.append(seconds)

    def test_gpu_lock_waits_and_notes(self):
        notes, waited = [], []
        with open(self.lock, "a", encoding="utf-8") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            thread = threading.Thread(target=self.take, args=(notes, waited))
            thread.start()
            time.sleep(0.3)
            self.assertEqual(notes, ["waiting for the GPU lock"])
            self.assertTrue(thread.is_alive())
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(notes, ["waiting for the GPU lock"])  # once, not again at the grant
        self.assertGreaterEqual(waited[0], 0.25)  # the time it waited is what the caller gets

    def test_free_lock_is_taken_at_once_without_a_note(self):
        notes, waited = [], []
        self.take(notes, waited)
        self.assertEqual(notes, [])
        self.assertIsInstance(waited[0], float)
        self.assertLess(waited[0], 0.2)

    def test_a_busy_lock_without_a_note_function_just_waits(self):
        result = []

        def take():
            with gate.gpu_lock(self.lock):
                result.append("got it")

        with open(self.lock, "a", encoding="utf-8") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            thread = threading.Thread(target=take)
            thread.start()
            time.sleep(0.2)
            self.assertEqual(result, [])
        thread.join(5)
        self.assertEqual(result, ["got it"])

    def assert_lock_is_free(self):
        with open(self.lock, "a", encoding="utf-8") as probe:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises BlockingIOError when someone holds it

    def test_lock_is_released_at_the_end_and_on_an_exception(self):
        with gate.gpu_lock(self.lock):
            with open(self.lock, "a", encoding="utf-8") as probe, self.assertRaises(BlockingIOError):
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assert_lock_is_free()
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with gate.gpu_lock(self.lock):
                raise RuntimeError("boom")
        self.assert_lock_is_free()

    def test_lock_directory_is_created(self):
        path = os.path.join(self.root, "not", "yet", "gpu.lock")
        with gate.gpu_lock(path):
            self.assertTrue(os.path.isfile(path))

    @unittest.skipUnless(shutil.which("flock"), "util-linux flock is not installed")
    def test_lock_excludes_the_flock_command(self):
        """Every other GPU job runs as `flock <lock file> <command>` (docs/agent-guide.md section 6): the same lock."""
        with gate.gpu_lock(self.lock):
            busy = subprocess.run(["flock", "-n", self.lock, "true"], check=False).returncode
        free = subprocess.run(["flock", "-n", self.lock, "true"], check=False).returncode
        self.assertEqual((busy, free), (1, 0))


class CardTest(FakeMachine):
    def test_card_reads_the_7900xtx_only(self):
        found = gate.card(self.root)
        self.assertEqual(found, {"card": "card1", "vram_used": 700_000_000, "gtt_used": 241_262_592})

    def test_card_free_threshold(self):
        self.write_vram(1_400_000_000)
        self.assertTrue(gate.card_free(self.root))
        self.write_vram(1_600_000_000)
        self.assertFalse(gate.card_free(self.root))

    def test_card_free_is_strictly_below_the_limit_to_the_byte(self):
        self.write_vram(1_499_999_999)
        self.assertTrue(gate.card_free(self.root))
        self.write_vram(1_500_000_000)
        self.assertFalse(gate.card_free(self.root))
        self.assertTrue(gate.card_free(self.root, limit=2e9))

    def test_the_igpu_use_does_not_count(self):
        self.put("sys/class/drm/card0/device/mem_info_vram_used", "%d\n" % 20_000_000_000)
        self.assertTrue(gate.card_free(self.root))

    def test_the_lowest_numbered_card_wins_when_two_match(self):
        self.put("sys/class/drm/card2/device/device", "0x744c\n")
        self.put("sys/class/drm/card2/device/mem_info_vram_used", "9\n")
        self.put("sys/class/drm/card2/device/mem_info_gtt_used", "9\n")
        self.assertEqual(gate.card(self.root)["card"], "card1")

    def test_no_such_card_is_an_error_not_a_free_card(self):
        self.put("sys/class/drm/card1/device/device", "0x7551\n")
        with self.assertRaisesRegex(gate.GateError, "0x744c"):
            gate.card(self.root)
        with self.assertRaises(gate.GateError):
            gate.card_free(self.root)
        with self.assertRaises(gate.GateError):
            gate.card(os.path.join(self.root, "empty"))

    def test_unreadable_memory_use_is_an_error(self):
        self.put("sys/class/drm/card1/device/mem_info_vram_used", "not a number\n")
        with self.assertRaisesRegex(gate.GateError, "card1"):
            gate.card(self.root)


class GpuSampleTest(FakeMachine):
    def test_pci_address_is_the_name_of_the_directory_the_card_links_to(self):
        self.assertEqual(gate.pci_address(os.path.join(self.root, "sys/class/drm/card1")), CARD_PCI)
        self.assertEqual(gate.pci_address(os.path.join(self.root, "sys/class/drm/card0")), IGPU_PCI)

    def test_gpu_sample_converts_units(self):
        self.write_gpu(busy=37, sclk_hz=2_483_000_000, mclk_hz=1_249_000_000, edge_mc=48_000, junction_mc=71_500, mem_mc=64_000,
                       power_uw=262_000_000)
        self.assertEqual(gate.gpu_sample(self.root), {"busy_pct": 37, "sclk_mhz": 2483.0, "mclk_mhz": 1249.0, "junction_c": 71.5, "mem_c": 64.0,
                                                      "power_w": 262.0})

    def test_the_sample_is_the_campaigns_card_and_not_the_igpu(self):
        self.put("sys/class/drm/card0/device/gpu_busy_percent", "99\n")
        self.put("sys/class/drm/card0/device/hwmon/hwmon0/freq1_input", "100000000\n")
        self.write_gpu(busy=3)
        found = gate.gpu_sample(self.root)
        self.assertEqual((found["busy_pct"], found["sclk_mhz"]), (3, 2480.0))

    def test_a_file_that_cannot_be_read_is_none_and_the_others_are_not(self):
        os.unlink(os.path.join(self.root, "sys/class/drm/card1/device/gpu_busy_percent"))
        self.put("sys/class/drm/card1/device/hwmon/hwmon0/freq2_input", "not a number\n")
        os.unlink(os.path.join(self.root, "sys/class/drm/card1/device/hwmon/hwmon0/power1_average"))
        found = gate.gpu_sample(self.root)
        self.assertEqual((found["busy_pct"], found["mclk_mhz"], found["power_w"]), (None, None, None))
        self.assertEqual((found["sclk_mhz"], found["junction_c"], found["mem_c"]), (2480.0, 61.0, 56.0))

    def test_without_a_hwmon_directory_the_sensors_are_none(self):
        shutil.rmtree(os.path.join(self.root, "sys/class/drm/card1/device/hwmon"))
        self.write_gpu(busy=12)
        shutil.rmtree(os.path.join(self.root, "sys/class/drm/card1/device/hwmon"))
        self.assertEqual(gate.gpu_sample(self.root), {"busy_pct": 12, "sclk_mhz": None, "mclk_mhz": None, "junction_c": None, "mem_c": None,
                                                      "power_w": None})

    def test_without_the_card_every_figure_is_none(self):
        self.put("sys/class/drm/card1/device/device", "0x7551\n")
        self.assertEqual(set(gate.gpu_sample(self.root).values()), {None})
        self.assertEqual(set(gate.gpu_sample(os.path.join(self.root, "empty")).values()), {None})

    def test_the_real_machine_reads(self):
        found = gate.gpu_sample()
        self.assertEqual(sorted(found), ["busy_pct", "junction_c", "mclk_mhz", "mem_c", "power_w", "sclk_mhz"])


class GpuClientsTest(FakeMachine):
    def test_a_client_is_its_graphics_and_compute_time_in_nanoseconds_on_the_campaigns_card(self):
        client = self.write_drm_client(500, 500, "game", CARD_PCI, 3_000_000, client="77", compute_ns=1_000_000)
        self.write_drm_client(501, 501, "kwin", IGPU_PCI, 9_000_000, client="78")  # the desktop draws on the iGPU: not this card
        self.assertEqual((client, gate.gpu_clients(self.root)), ("77", {"77": 4_000_000}))  # the decoder's time (drm-engine-dec) is not counted

    def test_the_pci_address_can_be_given(self):
        self.write_drm_client(500, 500, "game", CARD_PCI, 3_000_000, client="77")
        self.write_drm_client(501, 501, "kwin", IGPU_PCI, 9_000_000, client="78")
        self.assertEqual(gate.gpu_clients(self.root, pci=IGPU_PCI), {"78": 9_000_000})

    def test_gpu_clients_leave_out_the_engine_group(self):
        self.write_drm_client(700, 700, "llama-server", CARD_PCI, 5_000_000, client="1")
        self.write_drm_client(701, 700, "llama-server", CARD_PCI, 6_000_000, client="2", fd=9)  # a member of the group
        self.write_drm_client(800, 800, "firefox", CARD_PCI, 7_000_000, client="3")
        self.assertEqual(gate.gpu_clients(self.root, exclude_pgid=700), {"3": 7_000_000})
        self.assertEqual(sorted(gate.gpu_clients(self.root)), ["1", "2", "3"])

    def test_gpu_clients_leave_out_an_engine_that_took_a_process_group_of_its_own_inside_the_servers_session(self):
        """The finding: Strata's server starts its engine with `os.setpgid(0, 0)`, another group but the same session, so the engine was never the one that the rule excludes."""
        self.write_drm_client(700, 700, "python3", CARD_PCI, 5_000_000, client="1")  # the server, leader of the group and of the session 700
        self.write_proc(701, "strata-engine", 0, pgrp=701, session=700)
        self.write_drm_client(701, 701, "strata-engine", CARD_PCI, 6_000_000, client="2")
        self.write_proc(701, "strata-engine", 0, pgrp=701, session=700)
        self.write_drm_client(800, 800, "firefox", CARD_PCI, 7_000_000, client="3")
        self.assertEqual(gate.gpu_clients(self.root, exclude_pgid=700), {"3": 7_000_000})

    def test_gpu_clients_count_a_client_once(self):
        self.write_drm_client(500, 500, "game", CARD_PCI, 3_000_000, client="77", fd=5)
        self.write_drm_client(500, 500, "game", CARD_PCI, 3_000_000, client="77", fd=6)  # a second descriptor of the same open file
        self.write_drm_client(501, 500, "game", CARD_PCI, 3_000_000, client="77", fd=5)  # inherited by a child
        self.assertEqual(gate.gpu_clients(self.root), {"77": 3_000_000})

    def test_a_descriptor_that_is_not_a_dri_file_is_left_out(self):
        self.write_drm_client(500, 500, "game", CARD_PCI, 3_000_000, client="77", target="/dev/null")
        self.assertEqual(gate.gpu_clients(self.root), {})
        self.write_drm_client(500, 500, "game", CARD_PCI, 3_000_000, client="77", target="/dev/dri/card1")  # the primary node counts too
        self.assertEqual(gate.gpu_clients(self.root), {"77": 3_000_000})

    def test_a_process_that_cannot_be_read_is_skipped(self):
        self.write_drm_client(500, 500, "game", CARD_PCI, 3_000_000, client="77")
        self.write_drm_client(501, 501, "gone", CARD_PCI, 8_000_000, client="78")
        os.unlink(os.path.join(self.root, "proc", "501", "fdinfo", "5"))  # it closed the file between the listing and the read
        self.put("proc/503/fdinfo/5", "no such keys here\n")  # a fdinfo of another kind of file
        os.makedirs(os.path.join(self.root, "proc", "503", "fd"))
        os.symlink("/dev/dri/renderD128", os.path.join(self.root, "proc", "503", "fd", "5"))
        self.assertEqual(gate.gpu_clients(self.root), {"77": 3_000_000})
        self.write_drm_client(502, 502, "nostat", CARD_PCI, 8_000_000, client="79")
        os.unlink(os.path.join(self.root, "proc", "502", "stat"))
        self.assertEqual(gate.gpu_clients(self.root), {"77": 3_000_000, "79": 8_000_000})
        self.assertEqual(gate.gpu_clients(self.root, exclude_pgid=999), {"77": 3_000_000})  # its group is not known: it cannot be told from the engine's

    def test_without_the_card_there_is_no_answer(self):
        self.put("sys/class/drm/card1/device/device", "0x7551\n")
        with self.assertRaisesRegex(gate.GateError, "0x744c"):
            gate.gpu_clients(self.root)
        self.assertEqual(gate.gpu_clients(self.root, pci=CARD_PCI), {})  # asked for a given device, it does not need the card

    def test_without_a_proc_directory_it_is_an_error(self):
        shutil.rmtree(os.path.join(self.root, "proc"))
        with self.assertRaises(gate.GateError):
            gate.gpu_clients(self.root)

    def test_the_others_time_is_the_growth_of_each_client_and_all_of_a_new_one(self):
        before = {"1": 10_000_000, "2": 5_000_000, "3": 1_000_000}
        after = {"1": 12_500_000, "2": 5_000_000, "4": 3_000_000}  # 3 closed its file: its time is not known
        self.assertEqual(gate.gpu_others_ms(before, after), 5.5)
        self.assertEqual(gate.gpu_others_ms({}, {}), 0.0)

    @unittest.skipUnless(has_card(), "this machine has no card with device id 0x744c")
    def test_the_real_machine_reads(self):
        for name, nanoseconds in gate.gpu_clients().items():
            self.assertIsInstance(name, str)
            self.assertGreaterEqual(nanoseconds, 0)


class KfdClientsTest(FakeMachine):
    def test_the_processes_that_hold_the_rocm_side_are_named_by_their_command(self):
        self.write_kfd_client(900, "strata-nemochon")
        self.write_kfd_client(901, "python3")
        self.assertEqual(gate.kfd_clients(self.root), {900: "strata-nemochon", 901: "python3"})

    def test_the_engines_group_and_the_session_it_leads_are_left_out(self):
        self.write_kfd_client(700, "server", pgrp=700, session=700)
        self.write_kfd_client(701, "strata-engine", pgrp=701, session=700)  # its own group, the server's session
        self.write_kfd_client(702, "member", pgrp=700, session=700)
        self.write_kfd_client(800, "ComfyUI", pgrp=800, session=800)
        self.assertEqual(gate.kfd_clients(self.root, exclude_pgid=700), {800: "ComfyUI"})
        self.assertEqual(sorted(gate.kfd_clients(self.root)), [700, 701, 702, 800])

    def test_a_program_that_only_loaded_the_runtime_holds_nothing(self):
        """The finding: `import torch` opens /dev/kfd, and the driver then lists the process with every entry of a real holder's. On 2026-12-22 the machine's queue ran some twenty such programs in
        seven minutes, each with no queue and 0 bytes: beside them no wait for a quiet machine ended quiet, and every arm was DISTURBED."""
        self.write_kfd_client(900, "python", queues=0, vram=0)
        self.write_kfd_client(901, "ComfyUI")
        self.assertEqual(gate.kfd_clients(self.root), {901: "ComfyUI"})

    def test_a_queue_or_memory_of_a_gpu_makes_a_holder(self):
        """The shapes read on the machine: a ComfyUI that starts has 2 MiB a moment before its first queue, and one that was stopped keeps its 20 GB for a while after its last queue has gone."""
        for what, shape in (("a queue", {"queues": 1, "vram": 0}), ("memory before the first queue", {"queues": 0, "vram": 2_097_152}),
                            ("the memory of one that ends", {"queues": 0, "vram": 20_718_260_224}), ("memory of the integrated GPU", {"queues": 0, "vram": 0, "igpu_vram": 4096})):
            with self.subTest(what):
                self.write_kfd_client(900, "python", **shape)
                self.assertEqual(gate.kfd_clients(self.root), {900: "python"})

    def test_a_process_that_has_gone_is_skipped(self):
        self.write_kfd_client(900, "gone")
        shutil.rmtree(os.path.join(self.root, "proc", "900"))  # the directory of the driver is still listed, the process is not
        self.put("sys/class/kfd/kfd/proc/notapid", "x\n")
        os.makedirs(os.path.join(self.root, "sys", "class", "kfd", "kfd", "proc", "901"))  # and one whose directory the driver is taking away
        self.write_proc(901, "going", 0)
        self.assertEqual(gate.kfd_clients(self.root), {})

    def test_without_the_driver_nobody_holds_it_and_an_unreadable_directory_is_not_known(self):
        self.assertEqual(gate.kfd_clients(self.root), {})
        self.put("sys/class/kfd/kfd/proc", "a file, not a directory\n")
        self.assertIsNone(gate.kfd_clients(self.root))

    def test_the_real_machine_reads(self):
        found = gate.kfd_clients()
        for pid, command in (found or {}).items():
            self.assertIsInstance(pid, int)
            self.assertIsInstance(command, str)


class KfdEvictedTest(FakeMachine):
    def test_the_time_the_driver_kept_the_queues_evicted_is_summed_over_the_pids_by_gpu(self):
        self.write_kfd_client(900, "a", evicted_ms={"25146": 100, "4672": 130})
        self.write_kfd_client(901, "b", evicted_ms={"25146": 5})
        self.assertEqual(gate.kfd_evicted_ms(self.root, [900]), {"25146": 100, "4672": 130})
        self.assertEqual(gate.kfd_evicted_ms(self.root, [900, 901]), {"25146": 105, "4672": 130})

    def test_a_process_without_the_files_has_no_figure(self):
        self.write_kfd_client(900, "a")
        self.assertIsNone(gate.kfd_evicted_ms(self.root, [900, 12345]))
        self.put("sys/class/kfd/kfd/proc/901/stats_1/evicted_ms", "many\n")
        self.assertIsNone(gate.kfd_evicted_ms(self.root, [901]))

    def test_the_growth_over_a_request_is_the_pause_that_hit_it(self):
        self.write_kfd_client(900, "engine", evicted_ms={"1": 1000})
        before = gate.kfd_evicted_ms(self.root, [900])
        self.write_kfd_client(900, "engine", evicted_ms={"1": 1300})
        after = gate.kfd_evicted_ms(self.root, [900])
        self.assertEqual({gpu: after[gpu] - before[gpu] for gpu in after}, {"1": 300})


class ThreadsKernelTest(FakeMachine):
    def stat(self, pid: int, thread: int, ticks: int, name: str = "llama-server") -> None:
        self.put(f"proc/{pid}/task/{thread}/stat", f"{thread} ({name}) R 1 {pid} {pid} 0 -1 4194304 10 0 0 0 5000 {ticks} 0 0 20 0 17 0 100 0 0\n")

    def test_the_kernel_time_of_each_thread_is_read_in_milliseconds(self):
        self.stat(900, 900, 250)
        self.stat(900, 901, 3, name="a) b (c 1 2 3")  # a name may hold spaces and brackets
        self.assertEqual(gate.threads_kernel_ms(900, self.root), {900: 250 * 1000 // gate.HZ, 901: 3 * 1000 // gate.HZ})

    def test_a_thread_that_ended_is_left_out_and_a_process_that_did_has_no_figure(self):
        self.stat(900, 900, 250)
        self.put("proc/900/task/902/stat", "")
        self.assertEqual(list(gate.threads_kernel_ms(900, self.root)), [900])
        self.assertIsNone(gate.threads_kernel_ms(901, self.root))
        os.makedirs(os.path.join(self.root, "proc", "902", "task"))
        self.assertIsNone(gate.threads_kernel_ms(902, self.root))

    def test_the_figure_of_this_very_process_is_there(self):
        self.assertIn(os.getpid(), gate.threads_kernel_ms(os.getpid()))


class MachineStateTest(FakeMachine):
    def setUp(self):
        super().setUp()
        device = "sys/class/drm/card1/device/"
        self.put(device + "pp_power_profile_mode", "PROFILE_INDEX(NAME) CLOCK_TYPE(NAME) FPS\n 0 BOOTUP_DEFAULT :\n                    0(       GFXCLK)       0\n"
                                                    " 1 3D_FULL_SCREEN :\n                    0(       GFXCLK)       0\n  5      COMPUTE*:\n                    0(       GFXCLK)       0\n")
        self.put(device + "power_dpm_force_performance_level", "manual\n")
        self.put(device + "current_link_speed", "16.0 GT/s PCIe\n")
        self.put(device + "current_link_width", "16\n")
        self.put(device + "hwmon/hwmon0/power1_cap", "305000000\n")
        self.put(device + "pp_od_clk_voltage", self.overdrive(2500))
        self.put("sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "performance\n")
        self.put("sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference", "balance_performance\n")
        self.put("sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "4300000\n")
        self.put("sys/kernel/sched_ext/root/ops", "bpfland_1.1.3\n")
        self.put("sys/kernel/mm/transparent_hugepage/enabled", "[always] madvise never\n")
        self.put("proc/sys/kernel/random/boot_id", "b0070003-0000-4000-8000-000000000000\n")
        self.put("proc/sys/kernel/osrelease", "7.2.9-2-cachyos\n")

    @staticmethod
    def overdrive(sclk_max: int) -> str:
        """The card's `pp_od_clk_voltage` as this machine's RX 7900 XTX gives it with OverDrive on, its highest shader clock held to `sclk_max` MHz."""
        return ("OD_SCLK:\n0: 500Mhz\n1: %dMhz\nOD_MCLK:\n0: 97Mhz\n1: 1250MHz\nOD_RANGE:\nSCLK:     500Mhz       5000Mhz\nMCLK:      97Mhz       1500Mhz\n"
                "VDDGFX_OFFSET:    -450mv          0mv\nOD_VDDGFX_OFFSET:\n0mV\n" % sclk_max)

    def test_the_state_is_what_the_kernel_says(self):
        self.assertEqual(gate.machine_state(self.root), {
            "boot_id": "b0070003-0000-4000-8000-000000000000", "kernel": "7.2.9-2-cachyos", "gpu_power_profile": "COMPUTE", "gpu_dpm_level": "manual", "gpu_power_cap_w": 305.0,
            "gpu_sclk_max_mhz": 2500, "gpu_link": "16.0 GT/s PCIe x16", "cpu_governor": "performance", "cpu_epp": "balance_performance", "cpu_max_mhz": 4300.0,
            "sched_ext": "bpfland_1.1.3", "thp": "always"})

    def test_the_two_clock_limits_of_the_stability_levers_are_part_of_the_state(self):
        """`scripts/gpu-stability.sh` holds the card to 2500 MHz and the processor to 4300 MHz since 2026-12-20 23:38; two arms from before and after it had the same state, with median shader clocks
        of 2644 and 2429 MHz."""
        limited = gate.machine_state(self.root)
        self.put("sys/class/drm/card1/device/pp_od_clk_voltage", self.overdrive(3200))
        self.put("sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "5998320\n")
        free = gate.machine_state(self.root)
        self.assertEqual((free["gpu_sclk_max_mhz"], free["cpu_max_mhz"]), (3200, 5998.32))
        self.assertEqual({key for key in free if free[key] != limited[key]}, {"gpu_sclk_max_mhz", "cpu_max_mhz"})

    def test_a_card_without_overdrive_has_no_limit_of_its_own_to_say(self):
        os.unlink(os.path.join(self.root, "sys/class/drm/card1/device/pp_od_clk_voltage"))
        self.assertIsNone(gate.machine_state(self.root)["gpu_sclk_max_mhz"])
        self.put("sys/class/drm/card1/device/pp_od_clk_voltage", "OD_SCLK_OFFSET:\n0Mhz\nOD_MCLK:\n0: 97Mhz\n1: 1250MHz\n")  # a card whose driver takes an offset and no limit: not the memory's clock
        self.assertIsNone(gate.machine_state(self.root)["gpu_sclk_max_mhz"])

    def behind_its_switch(self, slot: tuple, inner: tuple = ("16.0 GT/s PCIe", "16")) -> None:
        """The card where it is on this machine: a function behind the two ports of the switch soldered on the card (0x1002, class 0x0604), which hangs from the root port of the
        processor (0x1022, the same class). `slot` is the (speed, width) of the switch's upper port, whose link is the one to the slot, `inner` that of the two others."""
        tree = "sys/devices/pci0000:00/"
        for path, vendor, class_, (speed, width) in (("0000:00:01.1", "0x1022", "0x060400", slot), ("0000:00:01.1/0000:01:00.0", "0x1002", "0x060400", slot),
                                                     ("0000:00:01.1/0000:01:00.0/0000:02:00.0", "0x1002", "0x060400", inner),
                                                     ("0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:00.0", "0x1002", "0x030000", inner)):
            for name, text in (("vendor", vendor), ("class", class_), ("current_link_speed", speed), ("current_link_width", width)):
                self.put(tree + path + "/" + name, text + "\n")
        card = os.path.join(self.root, tree, "0000:00:01.1", "0000:01:00.0", "0000:02:00.0", CARD_PCI)
        self.put(os.path.relpath(card, self.root) + "/device", "0x744c\n")
        link = os.path.join(self.root, "sys/class/drm/card1/device")
        os.unlink(link)
        os.symlink(card, link)

    def test_the_link_is_the_one_to_the_slot_and_not_the_one_inside_the_card(self):
        """The card's own function talks to a switch on the same board, always at 16.0 GT/s x16: a slot that trained at x8 after a power-off, or beside a new disk that shares its lanes, showed nowhere."""
        self.behind_its_switch(("16.0 GT/s PCIe", "8"))
        self.assertEqual(gate.machine_state(self.root)["gpu_link"], "16.0 GT/s PCIe x8")
        self.behind_its_switch(("8.0 GT/s PCIe", "16"))
        self.assertEqual(gate.machine_state(self.root)["gpu_link"], "8.0 GT/s PCIe x16")

    def test_a_link_that_sleeps_says_nothing_of_the_slot(self):
        """The driver may lower the link of an idle card (its power states go down to 2.5 GT/s x1), and an arm asks when the card is idle: that is no slot that trained slower."""
        self.behind_its_switch(("16.0 GT/s PCIe", "16"))
        states = "sys/class/drm/card1/device/pp_dpm_pcie"
        self.put(states, "0: 2.5GT/s, x1 78Mhz \n1: 5.0GT/s, x4 156Mhz \n2: 16.0GT/s, x16 623Mhz *\n")
        self.assertEqual(gate.machine_state(self.root)["gpu_link"], "16.0 GT/s PCIe x16")
        self.behind_its_switch(("2.5 GT/s PCIe", "1"))
        self.put(states, "0: 2.5GT/s, x1 78Mhz *\n1: 5.0GT/s, x4 156Mhz \n2: 16.0GT/s, x16 623Mhz \n")
        self.assertNotIn("gpu_link", gate.machine_state(self.root))

    def test_a_card_with_no_switch_of_its_own_gives_its_own_link(self):
        self.assertEqual(gate.machine_state(self.root)["gpu_link"], "16.0 GT/s PCIe x16")  # the tree of the other tests: the function hangs from the root of the bus
        self.behind_its_switch(("16.0 GT/s PCIe", "8"))
        self.put("sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/vendor", "0x1022\n")  # a port of somebody else right above the card: its link is not the card's to read
        self.assertEqual(gate.machine_state(self.root)["gpu_link"], "16.0 GT/s PCIe x16")

    def test_the_profile_is_the_one_marked_and_a_change_of_it_shows(self):
        self.put("sys/class/drm/card1/device/pp_power_profile_mode", " 1 3D_FULL_SCREEN*:\n  5      COMPUTE :\n")
        self.assertEqual(gate.machine_state(self.root)["gpu_power_profile"], "3D_FULL_SCREEN")

    def test_a_setting_that_cannot_be_read_is_none_and_the_others_are_not(self):
        os.unlink(os.path.join(self.root, "sys/kernel/sched_ext/root/ops"))  # a kernel without sched_ext
        os.unlink(os.path.join(self.root, "sys/class/drm/card1/device/pp_power_profile_mode"))
        found = gate.machine_state(self.root)
        self.assertEqual((found["sched_ext"], found["gpu_power_profile"], found["thp"]), (None, None, "always"))
        self.put("sys/class/drm/card1/device/device", "0x7551\n")  # no card at all
        found = gate.machine_state(self.root)
        self.assertEqual((found["gpu_power_cap_w"], found["gpu_link"], found["gpu_dpm_level"], found["kernel"]), (None, None, None, "7.2.9-2-cachyos"))

    def test_the_real_machine_reads(self):
        found = gate.machine_state()
        self.assertEqual(sorted(found), sorted(["boot_id", "kernel", "gpu_power_profile", "gpu_dpm_level", "gpu_power_cap_w", "gpu_sclk_max_mhz", "gpu_link", "cpu_governor", "cpu_epp",
                                                "cpu_max_mhz", "sched_ext", "thp"]))
        self.assertTrue(found["boot_id"])


class MeminfoTest(FakeMachine):
    def test_values_are_bytes(self):
        self.write_meminfo(avail_kb=2_000_000, swap_used_kb=1500, swap_total_kb=8_000_000)
        self.assertEqual(gate.meminfo(self.root), {"mem_available": 2_000_000 * 1024, "mem_total": 65_536_000 * 1024, "swap_used": 1500 * 1024,
                                                   "mem_free": 100000 * 1024})

    def test_a_missing_field_is_named(self):
        self.put("proc/meminfo", "MemTotal: 1 kB\nSwapTotal: 1 kB\nSwapFree: 1 kB\n")
        with self.assertRaisesRegex(gate.GateError, "MemAvailable"):
            gate.meminfo(self.root)
        self.put("proc/meminfo", "MemAvailable: 1 kB\nSwapTotal: 1 kB\nSwapFree: 1 kB\n")
        with self.assertRaisesRegex(gate.GateError, "MemTotal"):
            gate.meminfo(self.root)

    def test_a_missing_file_is_a_gate_error(self):
        os.unlink(os.path.join(self.root, "proc", "meminfo"))
        with self.assertRaises(gate.GateError):
            gate.meminfo(self.root)

    def test_the_real_machine_reads(self):
        found = gate.meminfo()
        self.assertGreater(found["mem_available"], 0)
        self.assertGreaterEqual(found["mem_total"], found["mem_available"])
        self.assertGreaterEqual(found["swap_used"], 0)


class VmstatTest(FakeMachine):
    def test_the_counters_are_pages(self):
        self.write_vmstat(pswpin=1234, pswpout=5678)
        self.assertEqual(gate.vmstat(self.root), {"pswpin": 1234, "pswpout": 5678})  # not swap_ra, thp_swpout or any other line

    def test_the_counters_of_memory_being_moved_around_come_with_them_when_the_kernel_has_them(self):
        self.put("proc/vmstat", "nr_free_pages 1\ncompact_stall 661773\nthp_collapse_alloc 17\npgscan_direct 5\npgscan_kswapd 6\npgmigrate_success 128700000\n"
                                "pgmigrate_fail 3\npswpin 4\npswpout 8\n")
        self.assertEqual(gate.vmstat(self.root), {"compact_stall": 661773, "thp_collapse_alloc": 17, "pgscan_direct": 5, "pgscan_kswapd": 6, "pgmigrate_success": 128700000,
                                                  "pswpin": 4, "pswpout": 8})
        self.put("proc/vmstat", "pswpin 4\npswpout 8\ncompact_stall many\n")
        with self.assertRaisesRegex(gate.GateError, "compact_stall"):
            gate.vmstat(self.root)

    def test_a_missing_counter_is_named(self):
        self.put("proc/vmstat", "nr_free_pages 1\npswpin 4\n")
        with self.assertRaisesRegex(gate.GateError, "pswpout"):
            gate.vmstat(self.root)
        self.put("proc/vmstat", "nr_free_pages 1\npswpout 4\n")
        with self.assertRaisesRegex(gate.GateError, "pswpin"):
            gate.vmstat(self.root)

    def test_a_counter_that_is_not_a_number_is_a_gate_error(self):
        self.put("proc/vmstat", "pswpin many\npswpout 4\n")
        with self.assertRaisesRegex(gate.GateError, "pswpin"):
            gate.vmstat(self.root)

    def test_a_missing_file_is_a_gate_error(self):
        os.unlink(os.path.join(self.root, "proc", "vmstat"))
        with self.assertRaises(gate.GateError):
            gate.vmstat(self.root)

    def test_the_real_machine_reads(self):
        found = gate.vmstat()
        self.assertGreaterEqual(found["pswpin"], 0)
        self.assertGreaterEqual(found["pswpout"], 0)


class SwapInRateTest(unittest.TestCase):
    """`swap_in_rate`: MiB a second between the newest sample and the newest one that is at least the window older."""

    PAGES_PER_MIB = 256  # pages of 4 KiB

    def test_a_window_is_judged_once_the_samples_span_it(self):
        for samples in ([], [(100.0, 0)], [(100.0, 0), (114.9, 99999)]):
            with self.subTest(samples=samples):
                self.assertIsNone(gate.swap_in_rate(samples, 15))  # not judged: nothing, one sample, or less than the window
        self.assertEqual(gate.swap_in_rate([(100.0, 0), (115.0, 480 * self.PAGES_PER_MIB)], 15), 32.0)  # exactly the window

    def test_the_rate_is_of_the_newest_sample_that_is_old_enough(self):
        samples = [(0.0, 0), (5.0, 1000), (10.0, 2000), (15.0, 3000), (20.0, 3000 + 150 * self.PAGES_PER_MIB)]
        # the anchor is the sample at 5 s (15 s before the last); what was swapped in before it does not count
        self.assertEqual(gate.swap_in_rate(samples, 15), (3000 - 1000 + 150 * self.PAGES_PER_MIB) / self.PAGES_PER_MIB / 15)
        self.assertEqual(gate.swap_in_rate(samples, 4), 150 / 5)  # a shorter window: the sample 5 s back

    def test_a_longer_span_than_the_window_is_divided_by_its_own_length(self):
        self.assertEqual(gate.swap_in_rate([(0.0, 0), (20.0, 200 * self.PAGES_PER_MIB)], 15), 10.0)

    def test_a_counter_that_went_back_is_no_swap_in(self):
        self.assertEqual(gate.swap_in_rate([(0.0, 5000), (15.0, 4000)], 15), 0.0)  # a reboot between two samples, or a counter that was reset


class QuietTest(FakeMachine):
    def run_quiet(self, during, elapsed: float = 2.0, **kwargs) -> dict:
        """quiet() with the sleep replaced by `during` (it changes the fake files) and a clock that says `elapsed`
        seconds passed."""
        with mock.patch.object(gate, "_sleep", lambda seconds: during()), \
                mock.patch.object(gate, "_clock", side_effect=[100.0, 100.0 + elapsed]):
            return gate.quiet(self.root, **kwargs)

    def test_quiet_reports_top_process(self):
        self.write_proc(300, "busy proc", 0)
        self.write_proc(301, "half", 0)
        self.write_proc(302, "idle", 5)

        def during():
            self.write_stat(user=3 * HZ)
            self.write_proc(300, "busy proc", 2 * HZ)  # one core over 2 s
            self.write_proc(301, "half", HZ // 2, stime=HZ // 2)  # user plus system time: half a core
            self.write_proc(302, "idle", 5)

        found = self.run_quiet(during)
        self.assertFalse(found["ok"])
        self.assertAlmostEqual(found["busy_cores"], 1.5)
        self.assertEqual([(pid, comm) for pid, comm, _ in found["top"]], [(300, "busy proc"), (301, "half")])
        self.assertAlmostEqual(found["top"][0][2], 1.0)
        self.assertAlmostEqual(found["top"][1][2], 0.5)
        self.assertEqual(found["disk_kbps"], 0.0)

    def test_quiet_with_the_real_clock(self):
        found = gate.quiet(self.root, seconds=0.01)
        self.assertTrue(found["ok"])
        self.assertEqual(found["top"], [])
        self.assertEqual(sorted(found), ["busy_cores", "disk_kbps", "disks", "gpu_busy_pct", "gpu_others_ms", "kfd_clients", "ok", "top", "why"])
        self.assertEqual((found["gpu_busy_pct"], found["gpu_others_ms"], found["why"], found["kfd_clients"]), (0, 0.0, [], []))

    def test_only_work_counts_as_busy(self):
        """user, nice, system, irq, softirq and steal are work; idle and iowait are not, guest time is inside user."""
        def during():
            self.write_stat(user=HZ, nice=HZ, system=HZ, idle=100000 + 10 * HZ, iowait=10 * HZ, irq=HZ, softirq=HZ,
                            steal=HZ, guest=HZ, guest_nice=HZ)

        found = self.run_quiet(during, elapsed=6.0, busy_cores=100)
        self.assertAlmostEqual(found["busy_cores"], 1.0)  # 6 core-seconds in 6 seconds

    def test_cpu_limit_is_strict(self):
        def during():
            self.write_stat(user=HZ)

        self.assertTrue(self.run_quiet(during, elapsed=4.0, busy_cores=0.5)["ok"])  # 0.25 cores
        self.write_stat()
        self.assertFalse(self.run_quiet(during, elapsed=2.0, busy_cores=0.5)["ok"])  # exactly 0.5 cores

    def test_disk_traffic_makes_it_not_quiet(self):
        def during():
            self.write_diskstats(sectors_read=8192, sectors_written=0)  # 4096 KiB in 2 s

        found = self.run_quiet(during)
        self.assertAlmostEqual(found["disk_kbps"], 2048.0)
        self.assertFalse(found["ok"])  # the limit 2048 is strict
        self.assertEqual(found["busy_cores"], 0.0)

    def test_disk_reads_and_writes_both_count_and_a_limit_can_be_given(self):
        def during():
            self.write_diskstats(sectors_read=1024, sectors_written=1024)  # 1024 KiB in 2 s

        found = self.run_quiet(during, disk_kbps=600)
        self.assertAlmostEqual(found["disk_kbps"], 512.0)
        self.assertTrue(found["ok"])
        self.write_diskstats()
        self.assertFalse(self.run_quiet(during, disk_kbps=500)["ok"])

    def test_every_whole_disk_counts_and_the_traffic_is_their_sum(self):
        """The finding: the gate watched `sda` by name, so the traffic of any other disk, the one an NVMe holds the model on from the day it is installed, was never seen."""
        self.write_disks(sda=0, nvme1n1=0)
        found = self.run_quiet(lambda: self.write_disks(sda=1024, nvme1n1=8192))  # 512 KiB and 4096 KiB in 2 s
        self.assertEqual(found["disks"], {"nvme1n1": 4096 / 2, "sda": 512 / 2})
        self.assertAlmostEqual(found["disk_kbps"], 2048 + 256)
        self.assertFalse(found["ok"])
        self.assertEqual(found["why"], ["disk 2304 KiB/s, nvme1n1 2048 (limit 2048)"])

    def test_traffic_on_a_disk_that_is_not_named_sda_is_not_quiet_even_when_sda_is_idle(self):
        self.write_disks(nvme1n1=0)
        found = self.run_quiet(lambda: self.write_disks(nvme1n1=2_097_152))  # 1 GiB read in 2 s, on a machine that has no sda at all
        self.assertFalse(found["ok"])
        self.assertEqual(sorted(found["disks"]), ["nvme1n1"])

    def test_a_partition_a_loop_device_and_the_zram_swap_are_not_counted_with_their_disk(self):
        self.write_disks(sda=0, sda1=0, nvme0n1=0, nvme0n1p1=0, mmcblk0=0, mmcblk0p1=0)
        found = self.run_quiet(lambda: self.write_disks(sda=100, sda1=100, nvme0n1=200, nvme0n1p1=200, mmcblk0=300, mmcblk0p1=300))
        self.assertEqual(sorted(found["disks"]), ["mmcblk0", "nvme0n1", "sda"])  # the zram0 line of the fake file moves by 999999 sectors and is not a disk
        self.assertAlmostEqual(found["disk_kbps"], (100 + 200 + 300) / 2 / 2)

    def test_a_machine_with_no_whole_disk_leaves_the_disk_undecided_and_the_other_rules_decide(self):
        self.put("proc/diskstats", "   7       0 loop0 1 0 8 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n")
        found = self.run_quiet(lambda: None)
        self.assertEqual((found["disk_kbps"], found["disks"], found["ok"]), (None, {}, True))
        found = self.run_quiet(lambda: self.write_stat(user=3 * HZ))
        self.assertFalse(found["ok"])  # the CPU still says no
        self.assertEqual(found["why"], ["CPU 1.50 cores (limit 0.5)"])
        os.unlink(os.path.join(self.root, "proc", "diskstats"))  # unreadable: the same
        self.write_stat()
        self.assertEqual(self.run_quiet(lambda: None)["disk_kbps"], None)

    def test_what_a_sample_broke_is_said_with_the_figure_and_the_limit(self):
        self.write_proc(300, "make", 0)
        self.write_drm_client(500, 500, "firefox", CARD_PCI, 0, client="77")
        self.write_kfd_client(900, "python3")

        def during():
            self.write_stat(user=3 * HZ)
            self.write_diskstats(sectors_read=8192)
            self.write_gpu(busy=50)
            self.write_drm_client(500, 500, "firefox", CARD_PCI, 100_000_000, client="77")

        found = self.run_quiet(during)
        self.assertEqual(found["why"], ["CPU 1.50 cores (limit 0.5)", "disk 2048 KiB/s, sda 2048 (limit 2048)", "GPU busy 50 % (limit 10)",
                                        "other processes ran 50 ms of GPU work a second (limit 20)", "a ROCm process holds the card: python3 (900)"])
        self.assertFalse(found["ok"])

    def test_a_rocm_process_holding_the_card_is_not_quiet_though_drm_fdinfo_shows_nothing_of_it(self):
        """The finding: a HIP engine's compute is in no DRM fdinfo, so the others' rule read 0 ms a second while a lab run drew 260 W; the amdkfd directory sees it."""
        self.write_kfd_client(900, "strata-nemochon")
        found = self.run_quiet(lambda: None)
        self.assertEqual((found["ok"], found["gpu_others_ms"], found["kfd_clients"]), (False, 0.0, [(900, "strata-nemochon")]))
        self.assertEqual(found["why"], ["a ROCm process holds the card: strata-nemochon (900)"])

    def test_a_program_that_only_imported_torch_leaves_the_machine_quiet(self):
        """A job of the machine's queue that the queue froze while an arm waits: it computes nothing, holds nothing of the card, and its directory stays as long as it is frozen."""
        self.write_kfd_client(900, "python", queues=0, vram=0)
        found = self.run_quiet(lambda: None)
        self.assertEqual((found["ok"], found["why"], found["kfd_clients"]), (True, [], []))

    def test_a_rocm_process_that_starts_or_ends_inside_the_sample_is_seen_too(self):
        self.write_kfd_client(900, "starts")
        shutil.rmtree(os.path.join(self.root, "sys", "class", "kfd", "kfd", "proc", "900"))
        found = self.run_quiet(lambda: self.write_kfd_client(901, "arrives"))
        self.assertEqual(found["kfd_clients"], [(901, "arrives")])
        self.write_kfd_client(902, "leaves")
        found = self.run_quiet(lambda: shutil.rmtree(os.path.join(self.root, "sys", "class", "kfd", "kfd", "proc", "902")))
        self.assertEqual(found["kfd_clients"], [(901, "arrives"), (902, "leaves")])  # 901 is still there: it was never removed
        self.assertFalse(found["ok"])

    def test_a_machine_without_the_amdkfd_driver_has_nobody_holding_it(self):
        found = self.run_quiet(lambda: None)
        self.assertEqual((found["ok"], found["kfd_clients"]), (True, []))

    def test_processes_that_come_and_go_are_ignored(self):
        self.write_proc(400, "leaves", 10)
        self.put("proc/401/notastat", "x\n")  # a directory with no stat file

        def during():
            shutil.rmtree(os.path.join(self.root, "proc", "400"))
            self.write_proc(402, "arrives", 7 * HZ)  # not in the first reading: no rate can be told

        found = self.run_quiet(during)
        self.assertEqual(found["top"], [])

    def test_a_command_name_with_spaces_and_parentheses(self):
        self.write_proc(500, "a (b) c", 0)

        def during():
            self.write_proc(500, "a (b) c", HZ)

        found = self.run_quiet(during, elapsed=1.0)
        self.assertEqual(found["top"], [(500, "a (b) c", 1.0)])

    def test_the_top_list_has_the_busiest_few(self):
        for pid in range(600, 610):
            self.write_proc(pid, "p%d" % pid, 0)

        def during():
            for pid in range(600, 610):
                self.write_proc(pid, "p%d" % pid, (pid - 599) * HZ // 10)

        found = self.run_quiet(during, elapsed=1.0)
        self.assertEqual([pid for pid, _, _ in found["top"]], [609, 608, 607, 606, 605])

    def test_seconds_must_be_positive(self):
        with self.assertRaises(ValueError):
            gate.quiet(self.root, seconds=0)

    def test_quiet_is_not_ok_while_the_gpu_is_busy(self):
        def during():
            self.write_gpu(busy=50)

        found = self.run_quiet(during)
        self.assertEqual(found["gpu_busy_pct"], 50)
        self.assertFalse(found["ok"])
        self.assertEqual(found["busy_cores"], 0.0)  # the CPU and the disk are quiet: the GPU alone says no

    def test_the_gpu_limit_is_strict_and_the_highest_sample_of_the_window_counts(self):
        self.assertEqual((gate.QUIET_GPU_BUSY_PCT, gate.QUIET_GPU_OTHERS_MS_PER_S), (10, 20))
        for start, end, busy, ok in ((9, 9, 9, True), (10, 0, 10, False), (0, 10, 10, False), (40, 0, 40, False), (0, 0, 0, True)):
            with self.subTest(start=start, end=end):
                self.write_gpu(busy=start)
                found = self.run_quiet(lambda: self.write_gpu(busy=end))
                self.assertEqual((found["gpu_busy_pct"], found["ok"]), (busy, ok))

    def test_quiet_counts_other_gpu_clients(self):
        self.write_drm_client(500, 500, "firefox", CARD_PCI, 1_000_000_000, client="77")

        def during():
            self.write_drm_client(500, 500, "firefox", CARD_PCI, 1_100_000_000, client="77")  # 100 ms of GPU time in a 2 s window

        found = self.run_quiet(during)
        self.assertAlmostEqual(found["gpu_others_ms"], 100.0)
        self.assertFalse(found["ok"])  # 50 ms per second, the limit is 20

    def test_the_others_limit_is_per_second_of_the_window_and_strict(self):
        self.write_drm_client(500, 500, "firefox", CARD_PCI, 1_000_000_000, client="77")
        for grown_ms, elapsed, ok in ((39, 2.0, True), (40, 2.0, False), (79, 4.0, True), (80, 4.0, False)):
            with self.subTest(grown_ms=grown_ms, elapsed=elapsed):
                self.write_drm_client(500, 500, "firefox", CARD_PCI, 1_000_000_000, client="77")
                found = self.run_quiet(lambda: self.write_drm_client(500, 500, "firefox", CARD_PCI, 1_000_000_000 + grown_ms * 1_000_000, client="77"),
                                       elapsed=elapsed)
                self.assertEqual((found["gpu_others_ms"], found["ok"]), (float(grown_ms), ok))

    def test_a_client_that_opens_the_gpu_during_the_window_counts_all_its_time(self):
        found = self.run_quiet(lambda: self.write_drm_client(600, 600, "vlc", CARD_PCI, 60_000_000, client="88"))
        self.assertEqual((found["gpu_others_ms"], found["ok"]), (60.0, False))

    def test_the_desktop_on_the_igpu_does_not_disturb(self):
        self.write_drm_client(500, 500, "kwin", IGPU_PCI, 1_000_000_000, client="77")
        found = self.run_quiet(lambda: self.write_drm_client(500, 500, "kwin", IGPU_PCI, 5_000_000_000, client="77"))
        self.assertEqual((found["gpu_others_ms"], found["ok"]), (0.0, True))

    def test_the_limits_are_arguments(self):
        self.write_gpu(busy=30)
        self.assertTrue(self.run_quiet(lambda: None, gpu_busy_pct=31)["ok"])
        self.write_drm_client(500, 500, "firefox", CARD_PCI, 0, client="77")
        self.assertTrue(self.run_quiet(lambda: self.write_drm_client(500, 500, "firefox", CARD_PCI, 100_000_000, client="77"),
                                       gpu_busy_pct=100, gpu_others_ms_per_s=51)["ok"])

    def test_unreadable_gpu_files_do_not_decide_quiet(self):
        os.unlink(os.path.join(self.root, "sys/class/drm/card1/device/gpu_busy_percent"))
        found = self.run_quiet(lambda: None)
        self.assertEqual((found["gpu_busy_pct"], found["gpu_others_ms"], found["ok"]), (None, 0.0, True))
        self.put("sys/class/drm/card1/device/device", "0x7551\n")  # no card at all: neither figure can be had
        found = self.run_quiet(lambda: None)
        self.assertEqual((found["gpu_busy_pct"], found["gpu_others_ms"], found["ok"]), (None, None, True))
        self.write_stat()
        self.assertFalse(self.run_quiet(lambda: self.write_stat(user=3 * HZ))["ok"])  # the CPU still decides

    def test_the_real_machine_reads(self):
        found = gate.quiet(seconds=0.2)
        self.assertGreaterEqual(found["busy_cores"], 0.0)
        for pid, comm, cores in found["top"]:
            self.assertIsInstance(pid, int)
            self.assertIsInstance(comm, str)
            self.assertGreater(cores, 0.0)


class GuardTest(FakeMachine):
    PERIOD = 0.02

    def guard(self, proc, **kwargs) -> gate.Guard:
        kwargs.setdefault("period_s", self.PERIOD)
        guard = gate.Guard(os.getpgid(proc.pid), root=self.root, **kwargs)
        guard.kill_grace_s = 0.3
        self.addCleanup(lambda: (guard.stop(), guard.join(5) if guard.is_alive() else None))
        return guard

    def samples(self, guard, count: int) -> bool:
        return wait_until(lambda: len(guard.series) >= count)

    def test_the_guard_leaves_sigterm_to_the_main_thread(self):
        """It lives for the whole arm: a SIGTERM sent to the process must not be given to it, because it would not interrupt the main thread's blocking
        call (`jobs.sigterm_unwinds`)."""
        proc = self.spawn()
        guard = self.guard(proc)
        guard.start()
        self.assertTrue(self.samples(guard, 1))
        self.assertTrue(blocks_sigterm(guard))
        self.assertFalse(blocks_sigterm(threading.main_thread()))

    def test_the_guard_collects_the_processes_outside_the_engine_that_hold_the_rocm_side(self):
        """The engine's own compute is in no DRM fdinfo, so the guard's other source of "something else used the card" is the amdkfd directory, outside the engine's group and session."""
        proc = self.spawn()
        pgid = os.getpgid(proc.pid)
        self.write_kfd_client(proc.pid, "strata-engine", pgrp=pgid, session=pgid)  # the engine: left out
        self.write_kfd_client(31000, "ComfyUI", pgrp=31000, session=31000)
        guard = self.guard(proc)
        guard.start()
        self.assertTrue(self.samples(guard, 2))
        self.assertEqual(guard.other_kfd, {31000: "ComfyUI"})
        self.write_kfd_client(31001, "late", pgrp=31001, session=31001)
        self.assertTrue(wait_until(lambda: 31001 in guard.other_kfd))
        shutil.rmtree(os.path.join(self.root, "sys", "class", "kfd", "kfd", "proc", "31000"))
        self.assertEqual(sorted(guard.other_kfd), [31000, 31001])  # what was seen once is kept

    def test_the_guard_samples_where_the_engines_memory_is_once_it_is_ready(self):
        proc = self.spawn()
        self.write_vram(21 << 30)
        self.put("sys/class/drm/card1/device/mem_info_vram_total", "%d\n" % (24 << 30))
        self.write_engine_memory(proc.pid, 20 << 20, 21 << 20)
        guard = self.guard(proc)
        guard.start()
        self.assertTrue(self.samples(guard, 2))
        self.assertEqual(guard.engine_memory, [])  # it still loads: what it asks for and gets changes
        guard.loaded()
        self.assertTrue(wait_until(lambda: guard.engine_memory))
        self.assertEqual(guard.engine_memory[0][1], {"requested": 21 << 30, "vram": 20 << 30, "gtt": 0, "evicted": 0, "short": 1 << 30, "free": 3 << 30})
        guard.stop()
        guard.join(5)
        taken = len(guard.engine_memory)
        guard.sample_engine_memory()  # one that is asked for
        self.assertEqual(len(guard.engine_memory), taken + 1)
        os.unlink(os.path.join(self.root, "sys/class/drm/card1/device/mem_info_vram_total"))
        self.assertIsNone(gate.engine_memory(proc.pid, self.root)["free"])
        self.assertIsNone(gate.engine_memory(proc.pid + 1, self.root))
        os.unlink(os.path.join(self.root, "sys/class/drm/card1/device/mem_info_vram_used"))
        self.assertIsNone(gate.engine_memory(proc.pid, self.root))  # a card that cannot be read

    def test_the_programs_that_hold_the_card(self):
        self.write_drm_client(4001, 4001, "cosmic-comp", CARD_PCI, 0, "20", 5)
        self.put("proc/4001/fdinfo/5", "drm-driver:\tamdgpu\ndrm-client-id:\t20\ndrm-pdev:\t%s\ndrm-memory-vram:\t%d KiB\n" % (CARD_PCI, 500 << 10))
        self.assertEqual([holder for holder in gate.card_holders(self.root) if holder["name"] == "cosmic-comp"], [{"name": "cosmic-comp", "vram_mib": 500}])

    def test_a_program_that_only_loaded_the_runtime_is_collected_once_it_uses_a_gpu(self):
        proc = self.spawn()
        self.write_kfd_client(31000, "python", queues=0, vram=0)
        guard = self.guard(proc)
        guard.start()
        self.assertTrue(self.samples(guard, 3))
        self.assertEqual(guard.other_kfd, {})
        self.write_kfd_client(31000, "python", queues=1, vram=0)
        self.assertTrue(wait_until(lambda: guard.other_kfd == {31000: "python"}))

    def feed_cpu(self, **cores) -> None:
        """From now on the fake machine's processes `pid=(name, pgrp, cores)` use that many cores: their ticks follow the clock (a file written every few milliseconds) until the end of the test."""
        started, stop = time.monotonic(), threading.Event()

        def feed():
            while not stop.is_set():
                for pid, (name, pgrp, used) in cores.items():
                    self.write_proc(int(pid.removeprefix("p")), name, int((time.monotonic() - started) * gate.HZ * used), pgrp=pgrp)
                stop.wait(0.005)

        thread = threading.Thread(target=feed, daemon=True)
        thread.start()
        self.addCleanup(lambda: (stop.set(), thread.join(5)))

    def test_the_guard_records_the_cpu_that_other_processes_used_and_not_the_engines_or_its_own(self):
        """Review3 M2: the cold read computes experts on 12 CPU threads, and an agent or a test suite that works meanwhile slows one arm. Nothing recorded it: the guard now says, at each sample,
        what the processes outside the engine's group and outside overgear used, and the busiest of them."""
        proc = self.spawn()
        pgid = os.getpgid(proc.pid)
        self.feed_cpu(**{"p%d" % proc.pid: ("strata-engine", pgid, 8.0), "p4001": ("pytest", 4001, 2.0), "p4002": ("claude", 4002, 0.5), "p%d" % os.getpid(): ("overgear", 1, 5.0)})
        guard = self.guard(proc, period_s=0.15)
        guard.start()
        self.assertTrue(wait_until(lambda: len(guard.others_cpu) >= 3))
        rows = list(guard.others_cpu)
        self.assertEqual([row[0] for row in rows[1:]], [row[1] for row in rows[:-1]])  # each figure is of the time from the sample before to its own
        for _, _, total, pid, name, top, confined in rows:
            self.assertAlmostEqual(total, 2.5, delta=0.8)  # the engine's 8 cores and overgear's 5 are not among them
            self.assertEqual((pid, name), (4001, "pytest"))
            self.assertAlmostEqual(top, 2.0, delta=0.7)
            self.assertEqual(confined, 0)

    def two_samples(self, before, after, seconds: float = 5.0) -> tuple:
        """The one row that the guard keeps of two samples `seconds` apart, without the time of the first one: `before()` and `after()` write the fake machine that each one reads. The engine is process
        4000, group 4000."""
        proc = self.spawn()
        guard = self.guard(proc)
        guard.pgid = 4000
        before()
        with mock.patch.object(gate.time, "monotonic", return_value=100.0), mock.patch.object(gate.time, "time", return_value=5000.0):
            guard._sample_others_cpu()
        after()
        with mock.patch.object(gate.time, "monotonic", return_value=100.0 + seconds), mock.patch.object(gate.time, "time", return_value=5000.0 + seconds):
            guard._sample_others_cpu()
        self.assertEqual([row[:2] for row in guard.others_cpu], [(5000.0, 5000.0 + seconds)])
        return guard.others_cpu[0][1:]

    def write_program(self, pid: int, name: str, cores: float, seconds: float = 5.0, cpus: str = "0-31", group: int | None = None, control: str = "user.slice/app.slice", children: float = 0.0) -> None:
        """Process `pid` with the ticks of `cores` cores over `seconds`, which may run on `cpus` and is in the control group `control`; its children that ended used `children` cores over that time, and it
        waited for them."""
        self.write_proc(pid, name, int(cores * seconds * gate.HZ), pgrp=group or pid, session=group or pid, children=int(children * seconds * gate.HZ))
        self.write_status(pid, name, cpus)
        self.put("proc/%d/cgroup" % pid, "0::/%s\n" % control)

    def write_status(self, pid: int, name: str, cpus: str, kernel: bool = False) -> None:
        ends = [part.split("-") for part in cpus.split(",")]
        mask = sum(1 << cpu for part in ends for cpu in range(int(part[0]), int(part[-1]) + 1))
        self.put("proc/%d/status" % pid, "Name:\t%s\nKthread:\t%d\nCpus_allowed:\t%08x\nCpus_allowed_list:\t%s\nMems_allowed:\t00000001\n" % (name, kernel, mask, cpus))

    def write_kernel_thread(self, pid: int, name: str, cores: float, cpus: str, seconds: float = 5.0) -> None:
        """A thread of the kernel that belongs to `cpus`, as it is in /proc on this machine."""
        self.write_proc(pid, name, 0, stime=int(cores * seconds * gate.HZ), pgrp=0, session=0, state="I", flags=69238880)
        self.write_status(pid, name, cpus, kernel=True)
        self.put("proc/%d/cgroup" % pid, "0::/\n")

    def write_group(self, group: str, cpus: str, used: float, granted: str | None = None) -> None:
        """The control group `group` with the CPU set `cpus` ("" for none of its own: it has the CPUs `granted` of the groups above it), whose programs used `used` seconds of CPU, those that ended too."""
        self.put("sys/fs/cgroup/%s/cpuset.cpus" % group, cpus + "\n")
        self.put("sys/fs/cgroup/%s/cpuset.cpus.effective" % group, (granted or cpus) + "\n")
        self.put("sys/fs/cgroup/%s/cpu.stat" % group, "usage_usec %d\nuser_usec 0\nsystem_usec 0\n" % (used * 1e6))

    def write_queue(self, cores: float, seconds: float = 5.0, cpus: str | None = None) -> None:
        """The control group of the machine's queue (`QUEUE`), which keeps its jobs on `cpus` (default: `HALF`) and whose programs used `cores` cores over `seconds`, those that ended too: the kernel counts
        them in the group and in every one above it. The groups around it have no CPU set of their own, and the group of one job, below it, has one."""
        for group, own, granted in (("user.slice", "", "0-31"), ("user.slice/app.slice", "", "0-31"), (self.QUEUE, cpus or self.HALF, cpus or self.HALF), (self.JOB, "2-15,18-31", cpus or self.HALF)):
            self.write_group(group, own, 1000 + cores * seconds, granted)

    def write_cpus(self, busy: dict, seconds: float = 5.0) -> None:
        """/proc/stat of a machine of 32 CPUs, of which `busy` ({cpu: share}) worked that share of `seconds`."""
        lines = ["cpu%d %d 0 0 1000 0 0 0 0 0 0\n" % (cpu, int(busy.get(cpu, 0) * seconds * gate.HZ)) for cpu in range(32)]
        self.put("proc/stat", "cpu  %d 0 0 32000 0 0 0 0 0 0\n%sintr 1\n" % (sum(int(share * seconds * gate.HZ) for share in busy.values()), "".join(lines)))

    HALF = "8-15,24-31"  # the CPUs that the machine's queue of heavy jobs keeps them on: one of the processor's two halves
    QUEUE, JOB = "user.slice/queue.slice", "user.slice/queue.slice/queue-job1.scope"  # the control groups of the queue and of one of its jobs
    SCOPE = "user.slice/app.slice/run-p1324745-i13768301.scope"  # the one that `systemd-run --user --scope -p AllowedCPUs=...` makes for a command, and removes when it ends
    ENGINES_HALF, QUEUES_HALF = (*range(8), *range(16, 24)), (*range(8, 16), *range(24, 32))

    def test_a_program_that_is_kept_off_half_of_the_engines_cpus_is_counted_apart(self):
        """Since 2026-12-22 a queue runs the other jobs of the machine while an arm runs, on half of the processor: the engine has the other half. What such a program uses is said beside what
        the programs that may run anywhere use, and not added to it."""
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "ffmpeg", 9.0 * run, cpus=self.HALF)
            self.write_program(5002, "python3", 2.5 * run, cpus="24-31")
            self.write_program(6001, "code", 0.5 * run)
            self.write_program(6002, "taskset", 0.25 * run, cpus="0-27")  # held to most of the processor is not held off half of it
        _, cores, pid, name, busiest, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 0.75)
        self.assertEqual((pid, name, round(busiest, 2)), (6001, "code", 0.5))
        self.assertAlmostEqual(confined, 11.5)

    def test_programs_on_the_two_halves_leave_the_engine_none_and_those_of_one_half_are_counted(self):
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "ffmpeg", 9.0 * run, cpus=self.HALF)
            self.write_program(5002, "cc1plus", 8.0 * run, cpus="0-7,16-23")
        _, cores, _, name, _, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertEqual((round(cores, 2), name, round(confined, 2)), (8.0, "cc1plus", 9.0))

    def test_a_kernel_thread_of_one_cpu_does_not_undo_the_confinement_of_the_others(self):
        """The first version took the union of the sets that leave the engine half of its CPUs: a kernel thread that belongs to CPU 3 made it one CPU too many, and on the real machine the 16 cores of the
        queue's half were read as a burst for two samples of six."""
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "ffmpeg", 9.0 * run, cpus=self.HALF)
            self.write_program(5002, "node", 3.0 * run, cpus="8-11")
            self.write_program(60, "kworker/3:1-events", 0.25 * run, cpus="3")
        _, cores, _, name, _, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertEqual((round(cores, 2), name, round(confined, 2)), (0.25, "kworker/3:1-events", 12.0))

    def test_an_engine_that_has_half_of_the_processor_shares_it_with_a_program_on_the_same_half(self):
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run, cpus=self.HALF)
            self.write_program(5001, "ffmpeg", 9.0 * run, cpus=self.HALF)
            self.write_program(5002, "node", 3.0 * run, cpus="0-7,16-23")
        _, cores, _, name, _, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 9.0)
        self.assertEqual((name, round(confined, 2)), ("ffmpeg", 3.0))

    def test_a_burst_of_programs_that_end_between_two_samples_shows_in_the_cpus_own_counters(self):
        """A build of many short compilations: none of them is there at two samples, and its ticks go with it. On the night of 2026-12-22 a third of what the other jobs used was of that kind."""
        def machine(run: float):
            self.write_program(4000, "llama-server", 2.0 * run)
            self.write_program(os.getpid(), "overgear", 1.0 * run)
            self.write_program(6001, "code", 0.25 * run)
            self.write_cpus({cpu: run for cpu in range(20)})  # 20 cores were busy: the engine's 2, overgear's 1 and 17 of other programs
        _, cores, _, name, busiest, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 17.0)
        self.assertEqual((name, busiest, confined), ("code", 0.25, 0))  # the busiest of those that were there at both samples

    def test_what_the_confined_programs_children_used_on_their_half_is_not_put_on_the_others(self):
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "ninja", 2.0 * run, cpus=self.HALF, children=14.0 * run)
            self.write_program(6001, "code", 0.25 * run)
            self.write_cpus({**{cpu: run for cpu in (*range(8, 16), *range(24, 32))}, 0: run, 1: 0.5 * run})  # the whole half of the queue, and a core and a half of the engine's
        _, cores, _, _, _, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 0.5)  # CPUs 0 and 1 worked for 1.5 cores, 1 of them the engine's
        self.assertAlmostEqual(confined, 2.0)

    def test_an_engine_that_computes_on_both_halves_hides_no_burst_beside_a_job_of_the_queue(self):
        """The CPUs outside the queue's half were read alone, and all of the engine's work was taken off them, that of the other half too: 8 cores of short compilations beside an engine whose experts are
        computed on 12 cores read 2.25 while the queue ran, and 8.25 without it. The queue's control group says what its jobs used, so every CPU can be read."""
        def machine(run: float):
            self.write_program(4000, "strata-engine", 12.0 * run)
            self.write_program(5001, "blender", 6.2 * run, cpus=self.HALF, control=self.JOB)
            self.write_program(6001, "code", 0.25 * run)
            self.write_queue(6.2 * run)
            self.write_cpus({**{cpu: run * (6 + 8 + 0.25) / 16 for cpu in self.ENGINES_HALF}, **{cpu: run * (6 + 6.2) / 16 for cpu in self.QUEUES_HALF}})
        _, cores, _, name, _, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 8.25, delta=0.05)
        self.assertEqual((name, round(confined, 2)), ("code", 6.2))

    def test_a_burst_that_runs_on_the_queues_half_too_is_counted_whole(self):
        """Seven and a half cores of short programs on every CPU, beside an engine of the card: 3.4 were read as soon as a job of the queue had used a fiftieth of a core."""
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "sh", 0.02 * run, cpus=self.HALF, control=self.JOB)
            self.write_program(6001, "code", 0.25 * run)
            self.write_queue(0.02 * run)
            self.write_cpus({cpu: run * (1.0 + 0.02 + 0.25 + 7.5) / 32 for cpu in range(32)})
        _, cores, *_ = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 7.75, delta=0.05)

    def test_what_the_programs_of_the_queue_that_ended_used_is_the_queues(self):
        """Real figures of 2026-12-22, over 5 s: the queue's jobs used 17.15 cores, of which the programs that were there at both samples had 2.77. The other 14 are no burst of others."""
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "python3", 2.77 * run, cpus=self.HALF, control=self.JOB)
            self.write_program(6001, "code", 0.25 * run)
            self.write_queue(15.2 * run)
            self.write_cpus({**{cpu: run * (1.0 + 0.25) / 16 for cpu in self.ENGINES_HALF}, **{cpu: run * 0.95 for cpu in self.QUEUES_HALF}})
        _, cores, _, _, _, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 0.25, delta=0.05)
        self.assertAlmostEqual(confined, 15.2)

    def test_a_job_of_the_queue_that_only_waits_for_its_children_is_the_queues_too(self):
        """A shell that starts one short program after the other uses no tick itself: no program that is there at both samples says where the work was done, and the queue's group does."""
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "sh", 0.0, cpus=self.HALF, control=self.JOB)
            self.write_program(6001, "code", 0.25 * run)
            self.write_queue(9.6 * run)
            self.write_cpus({0: run, 1: 0.25 * run, **{cpu: run * 0.6 for cpu in self.QUEUES_HALF}})
        _, cores, _, _, _, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 0.25, delta=0.05)
        self.assertAlmostEqual(confined, 9.6)

    def test_a_program_that_its_own_affinity_keeps_on_the_queues_half_is_beside_the_queues_and_not_among_the_others(self):
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "blender", 6.0 * run, cpus=self.HALF, control=self.JOB)
            self.write_program(5002, "node", 5.0 * run, cpus="24-31")  # `taskset`, in a control group that has no CPU set
            self.write_queue(6.0 * run)
            self.write_cpus({0: run, **{cpu: run * 11.0 / 16 for cpu in self.QUEUES_HALF}})
        _, cores, _, _, _, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 0.0, delta=0.05)
        self.assertAlmostEqual(confined, 11.0)

    def beside_the_queue(self, before, after, apart: float = 0.0, burst: float = 0.0, queue: float | None = 0.02) -> tuple:
        """The row of `two_samples` for 5 s in which the engine used 1 core, a program that may run anywhere 0.25 and a job of the queue `queue` (None: there is no queue). `before()` and `after()` write
        what else each sample sees: it used `apart` cores on the queue's half. Programs that lived less than a sample and may run anywhere used `burst`."""
        if queue is None:
            self.end("proc", "5001")
            self.end("sys/fs/cgroup", self.QUEUE)

        def machine(run: float, others) -> None:
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(6001, "code", 0.25 * run)
            if queue is not None:
                self.write_program(5001, "sh", queue * run, cpus=self.HALF, control=self.JOB)
                self.write_queue(queue * run)
            anywhere = run * (1.0 + 0.25 + burst) / 32
            self.write_cpus({**{cpu: anywhere for cpu in self.ENGINES_HALF}, **{cpu: anywhere + run * ((queue or 0) + apart) / 16 for cpu in self.QUEUES_HALF}})
            others()
        return self.two_samples(lambda: machine(0, before), lambda: machine(1, after))

    def end(self, *where: str) -> None:
        """A process or a control group of the fake machine is there no more."""
        shutil.rmtree(os.path.join(self.root, *where), ignore_errors=True)

    def test_a_scope_that_began_since_the_sample_before_is_counted_apart_from_its_first_second(self):
        """A build of 10 cores that starts 1 s after a sample, in a scope of its own with the queue's CPUs, as PROCEDURE.md tells people to run one: its control group is in the second sample only, and its
        40 seconds of CPU were read as a burst of 8.26 cores. The group says them all, so a burst of the others beside it is still counted whole."""
        for burst in (0.0, 7.5):
            with self.subTest(burst=burst):
                _, cores, _, name, _, confined = self.beside_the_queue(lambda: None, lambda: self.write_group(self.SCOPE, self.HALF, 40), apart=8.0, burst=burst)
                self.assertAlmostEqual(cores, 0.25 + burst, delta=0.1)
                self.assertEqual((name, round(confined, 2)), ("code", 8.02))
                self.end("sys/fs/cgroup", self.SCOPE)

    def test_a_scope_that_ended_since_the_sample_before_is_not_put_on_the_others(self):
        """It worked for 3 s more, and the kernel removed its group with the time that it had counted: 6.28 cores were read, over the limit of 4."""
        for queue in (0.02, None):
            with self.subTest(queue=queue):
                _, cores, *_ = self.beside_the_queue(lambda: self.write_group(self.SCOPE, self.HALF, 100), lambda: self.end("sys/fs/cgroup", self.SCOPE), apart=6.0, queue=queue)
                self.assertAlmostEqual(cores, 0.25, delta=0.05)

    def test_a_group_whose_time_since_the_sample_before_is_not_known_is_not_put_on_the_others(self):
        """One that got its CPU set while it ran has the time of its whole life, and one that was made again under the same name has less than before."""
        for case, before, after in (("it got its set", ("", 5000, "0-31"), (self.HALF, 5040)), ("it was made again", (self.HALF, 100), (self.HALF, 30))):
            with self.subTest(case):
                _, cores, _, _, _, confined = self.beside_the_queue(lambda: self.write_group(self.SCOPE, *before), lambda: self.write_group(self.SCOPE, *after), apart=8.0)
                self.assertAlmostEqual(cores, 0.25, delta=0.05)
                self.assertAlmostEqual(confined, 0.02)  # the queue's: nobody says how much of the group's time is of these 5 s

    def test_what_the_ended_children_of_a_taskset_program_used_is_not_put_on_the_others_beside_the_queue(self):
        """A `taskset` build has no control group of its own, and the work of its compilers goes with them. A fiftieth of a core in the queue was enough to have every CPU read, and the build was a burst of
        10.2 cores in every sample. A shell that starts them uses no tick itself: what it has of its children says that some ended."""
        ninja = lambda own, children: lambda: self.write_program(5002, "ninja", own, cpus=self.HALF, children=children)  # noqa: E731
        shell = lambda children: lambda: self.write_program(5002, "sh", 0.0, cpus=self.HALF, children=children)  # noqa: E731
        for case, before, after in (("it goes on", ninja(0, 100), ninja(0.05, 110)), ("a shell", shell(100), shell(110)), ("it began", lambda: None, ninja(0.05, 9)),
                                    ("it ended", ninja(0, 100), lambda: self.end("proc", "5002"))):
            for queue in (0.02, None):
                with self.subTest(case, queue=queue):
                    _, cores, *_ = self.beside_the_queue(before, after, apart=10.0, queue=queue)
                    self.assertAlmostEqual(cores, 0.25, delta=0.05)
                    self.end("proc", "5002")

    def test_what_starts_nothing_on_the_queues_half_does_not_hide_a_burst(self):
        """Every CPU is read while all that was confined is known. 276 of the machine's 494 kernel threads belong to one CPU or to half of them, and none is a program that somebody confined: beside no job
        of the queue their CPUs were left out, half of the processor in one of eight samples on 2026-12-22. A `taskset` program that sleeps used nothing, and one that ended no child used its own ticks."""
        def machine(run: float):
            self.write_kernel_thread(60, "rcub/9", 0.02 * run, "9")
            self.write_kernel_thread(61, "rcu_exp_par_gp_kthread_worker/2", 0.04 * run, "16-31")
            self.write_program(5002, "sleep", 0.0, cpus=self.HALF)
            self.write_program(5003, "node", 0.5 * run, cpus="24-31", children=3.0)
        for queue in (0.02, None):
            with self.subTest(queue=queue):
                _, cores, _, name, _, confined = self.beside_the_queue(lambda: machine(0), lambda: machine(1), apart=0.5, burst=7.5, queue=queue)
                self.assertAlmostEqual(cores, 7.75, delta=0.1)
                self.assertEqual((name, round(confined, 2)), ("code", 0.5 + (queue or 0)))

    def test_what_is_not_known_costs_the_reading_no_more_than_the_cpus_that_it_was_held_to(self):
        """A program that holds itself to one CPU (a helper of an agent does: 0.4 cores of CPU 31 on 2026-12-22) and whose children end: the rest of the queue's half is read, and not left out with it."""
        helper = lambda own, children: lambda: self.write_program(5002, "claude", own, cpus="31", children=children)  # noqa: E731
        _, cores, _, _, _, confined = self.beside_the_queue(helper(0, 1), helper(0.4, 1.2), apart=0.6, burst=7.5, queue=6.0)
        self.assertTrue(7.0 < cores <= 7.75, cores)
        self.assertAlmostEqual(confined, 6.4)

    def test_of_two_regions_the_one_that_leaves_least_to_the_others_is_apart(self):
        """A build on the other half of the processor, whose compilers ended, is more than what the queue used, and nothing says so but the CPUs."""
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "blender", 0.5 * run, cpus=self.HALF, control=self.JOB)
            self.write_program(5002, "ninja", 0.05 * run, cpus="0-7,16-23", children=10.0 * run)
            self.write_queue(0.5 * run)
            self.write_cpus({**{cpu: 0.7 * run for cpu in self.ENGINES_HALF}, **{cpu: 0.5 * run / 16 for cpu in self.QUEUES_HALF}})
        _, cores, _, name, *_ = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 0.5, delta=0.05)
        self.assertEqual(name, "blender")

    def test_a_program_that_ends_while_the_sample_is_taken_is_not_one_that_may_run_anywhere(self):
        """Its ticks were read and its CPUs could not be: an encoder of the queue that ended in those 20 ms was read as a burst of its 9 cores, with nothing that said where it ran."""
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "ffmpeg", 9.0 * run, cpus=self.HALF, control=self.JOB)
            self.write_program(6001, "code", 0.25 * run)
            self.write_queue(9.0 * run)
            self.write_cpus({0: run, 1: 0.25 * run, **{cpu: run * 9.0 / 16 for cpu in self.QUEUES_HALF}})

        def after():
            machine(1)
            read = gate._busy_by_cpu
            ends = lambda root: (self.end("proc", "5001"), read(root))[1]  # noqa: E731
            patched = mock.patch.object(gate, "_busy_by_cpu", side_effect=ends)
            patched.start()
            self.addCleanup(patched.stop)
        _, cores, _, name, _, confined = self.two_samples(lambda: machine(0), after)
        self.assertAlmostEqual(cores, 0.25, delta=0.05)
        self.assertEqual((name, round(confined, 2)), ("code", 9.0))

    def test_a_queue_that_leaves_the_engine_less_than_half_of_its_cpus_is_counted(self):
        def machine(run: float):
            self.write_program(4000, "llama-server", 1.0 * run)
            self.write_program(5001, "blender", 6.0 * run, cpus="4-15,20-31", control=self.JOB)
            self.write_queue(9.0 * run, cpus="4-15,20-31")
            self.write_cpus({0: run, **{cpu: run * 9.0 / 24 for cpu in (*range(4, 16), *range(20, 32))}})
        _, cores, _, name, _, confined = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 9.0, delta=0.05)
        self.assertEqual((name, confined), ("blender", 0))

    def test_a_child_that_the_engines_server_started_since_the_sample_before_is_the_engines(self):
        """An engine that is ready before the second sample (strata-inkling took 3.0 to 4.5 s) was started by its server after the first one: what it had used was read as a burst of other programs."""
        def machine(run: float):
            self.write_program(4000, "python3", 0.5 * run)
            self.write_program(6001, "code", 0.1 * run)
            if run:
                self.write_program(4010, "strata-inkling", 5.0, group=4000)
            self.write_cpus({cpu: run for cpu in range(5)} | {5: 0.6 * run})
        _, cores, _, name, *_ = self.two_samples(lambda: machine(0), lambda: machine(1))
        self.assertAlmostEqual(cores, 0.1, delta=0.05)
        self.assertEqual(name, "code")

    def test_a_process_that_ended_or_began_between_two_samples_has_no_rate(self):
        proc = self.spawn()
        self.write_proc(4001, "late", 0, pgrp=4001)
        guard = self.guard(proc)
        guard._sample_others_cpu()
        self.write_proc(4002, "newer", 900, pgrp=4002)
        os.unlink(os.path.join(self.root, "proc", "4001", "stat"))
        guard._sample_others_cpu()
        self.assertEqual(guard.others_cpu, [])  # no process is in both samples: nothing is said

    def test_the_ticks_of_a_process_group_can_be_left_out(self):
        self.write_proc(4001, "engine", 10, pgrp=4000)
        self.write_proc(4002, "other", 20, pgrp=4002)
        self.write_proc(4003, "strata-nemochon", 30, pgrp=4003, session=4000)  # the engine that the server started: a group of its own in the server's session
        self.assertEqual(sorted(gate._process_ticks(self.root)), [4001, 4002, 4003])
        self.assertEqual(gate._process_ticks(self.root, exclude_pgid=4000), {4002: ("other", 20, 0, False)})

    def test_guard_trips_on_low_memory(self):
        proc = self.spawn()
        pgid = os.getpgid(proc.pid)
        lines = []
        guard = self.guard(proc, log=lines.append)
        self.write_meminfo(avail_kb=2 * 1024 * 1024)
        guard.start()
        proc.wait(5)
        self.assertEqual(guard.tripped, "mem_available")  # set before the signal: whoever sees the group die sees why
        self.assertEqual(proc.returncode, -signal.SIGTERM)
        guard.join(5)
        self.assertFalse(guard.is_alive())
        self.assertEqual(len(lines), 1)
        self.assertIn("MemAvailable", lines[0])
        self.assertIn(str(pgid), lines[0])
        self.assertEqual(guard.reason, "MemAvailable 2.00 GiB is below 3.00 GiB")  # the sentence of the log line, kept for whoever reports the trip

    def test_guard_has_no_reason_until_it_trips_and_says_the_swap_in_when_it_does(self):
        proc = self.spawn()
        guard = self.guard(proc, swap_in_window_s=0.2)
        self.assertIsNone(guard.reason)
        self.write_meminfo(avail_kb=4 * 1024 * 1024)
        guard.start()
        self.assertTrue(self.samples(guard, 3))
        self.assertIsNone(guard.reason)
        self.feed_swap_ins(512)
        proc.wait(5)
        guard.join(5)
        self.assertEqual(guard.tripped, "swap_in")
        self.assertRegex(guard.reason, r"^swapped in \d+ MiB/s over the last 0\.2 s with MemAvailable 4\.00 GiB \(limits 256 MiB/s and 6 GiB\)$")
        self.assertGreaterEqual(int(re.match(r"swapped in (\d+) MiB/s", guard.reason).group(1)), 256)

    def test_guard_drops_the_engines_files_while_free_memory_is_low_until_it_is_loaded(self):
        # a resident start refills the page cache with its own files and, with swappiness 150, the kernel swaps the engine out
        # instead of dropping that cache (PITFALLS, "Swap bursts at resident starts"): the launcher's supervisor drops it, so does the guard
        proc = self.spawn()
        self.write_meminfo(free_kb=(gate.DROP_BELOW_FREE_MIB - 1) * 1024)
        with mock.patch.object(gate, "drop_model_cache", return_value=2) as drop:
            guard = self.guard(proc, drop_files=["/m/a.gguf", "/m/b.gguf"])
            guard.start()
            self.assertTrue(wait_until(lambda: guard.drops >= 2))
            drop.assert_called_with(["/m/a.gguf", "/m/b.gguf"])
            guard.loaded()
            count = guard.drops
            self.assertTrue(self.samples(guard, len(guard.series) + 3))
            self.assertEqual(guard.drops, count)  # a loaded engine keeps its cache: only a start drops
            self.assertEqual(drop.call_count, count)
        self.assertIsNone(guard.tripped)

    def test_guard_drops_nothing_with_free_memory_or_without_files(self):
        proc = self.spawn()
        self.write_meminfo(free_kb=gate.DROP_BELOW_FREE_MIB * 1024)  # at the threshold: not under it
        with mock.patch.object(gate, "drop_model_cache") as drop:
            guard = self.guard(proc, drop_files=["/m/a.gguf"])
            guard.start()
            self.assertTrue(self.samples(guard, 3))
            self.write_meminfo(free_kb=1024)
            other = self.guard(self.spawn(), drop_files=[])
            other.start()
            self.assertTrue(self.samples(other, 3))
            self.assertTrue(wait_until(lambda: guard.drops >= 1))
        self.assertEqual(other.drops, 0)
        self.assertEqual(drop.call_args_list, [mock.call(["/m/a.gguf"])] * guard.drops)

    def test_guard_trips_on_swap_in_with_low_memory(self):
        proc = self.spawn()
        pgid = os.getpgid(proc.pid)
        lines = []
        guard = self.guard(proc, log=lines.append, swap_in_window_s=0.2)
        self.write_meminfo(avail_kb=4 * 1024 * 1024)  # 4 GiB: above the floor of 3, below the 6 that makes a swap-in matter
        self.feed_swap_ins(512)  # twice the limit of 256 MiB/s
        guard.start()
        proc.wait(5)
        self.assertEqual(guard.tripped, "swap_in")  # set before the signal: whoever sees the group die sees why
        self.assertEqual(proc.returncode, -signal.SIGTERM)
        guard.join(5)
        self.assertEqual(len(lines), 1)
        self.assertIn("swapped in", lines[0])
        self.assertIn(str(pgid), lines[0])

    def test_guard_ignores_swap_in_with_memory_to_spare(self):
        proc = self.spawn()
        guard = self.guard(proc, swap_in_window_s=0.2)
        self.write_meminfo(avail_kb=20 * 1024 * 1024)  # 20 GiB: swapping idle pages in does no harm
        self.feed_swap_ins(512)
        guard.start()
        self.assertTrue(self.samples(guard, 40))  # twenty windows
        self.assertIsNone(guard.tripped)
        self.assertIsNone(proc.poll())

    def test_guard_ignores_low_memory_above_the_floor_without_swap_in(self):
        proc = self.spawn()
        guard = self.guard(proc, swap_in_window_s=0.2)
        self.write_meminfo(avail_kb=4 * 1024 * 1024)  # pswpin does not move: nothing is swapped back in
        guard.start()
        self.assertTrue(self.samples(guard, 40))
        self.assertIsNone(guard.tripped)
        self.assertIsNone(proc.poll())

    def test_guard_ignores_swap_growth_without_swap_in(self):
        # 2026-12-08: three arms were stopped by a swap in use that grew 3.7 to 6.4 GiB (zram, swappiness 150: the kernel swaps idle pages
        # without any pressure) with MemAvailable at 9.1, 7.0 and 49.2 GiB. Nothing was swapped back in.
        proc = self.spawn()
        guard = self.guard(proc, swap_in_window_s=0.2)
        self.write_meminfo(avail_kb=int(9.1 * 1024 * 1024), swap_used_kb=0)
        guard.start()
        self.assertTrue(self.samples(guard, 3))
        self.write_meminfo(avail_kb=int(9.1 * 1024 * 1024), swap_used_kb=int(6.4 * 1024 * 1024))
        count = len(guard.series)
        self.assertTrue(self.samples(guard, count + 40))
        self.assertIsNone(guard.tripped)
        self.assertIsNone(proc.poll())
        self.assertEqual(guard.series[-1][2], int(6.4 * 1024 * 1024) * 1024)  # the growth was seen and recorded

    def test_guard_floor_still_trips(self):
        proc = self.spawn()
        lines = []
        guard = self.guard(proc, log=lines.append)
        self.write_meminfo(avail_kb=int(2.5 * 1024 * 1024))
        guard.start()
        proc.wait(5)
        self.assertEqual(guard.tripped, "mem_available")  # at once, without a window of samples and with pswpin flat
        self.assertEqual(guard.reason, "MemAvailable 2.50 GiB is below 3.00 GiB")

    def test_the_rate_is_not_judged_until_the_samples_span_the_window(self):
        proc = self.spawn()
        guard = self.guard(proc)  # the default window of 15 s: far longer than this test
        self.write_meminfo(avail_kb=4 * 1024 * 1024)
        self.feed_swap_ins(5120)  # twenty times the limit
        guard.start()
        self.assertTrue(self.samples(guard, 40))
        self.assertIsNone(guard.tripped)
        self.assertIsNone(proc.poll())

    def test_the_limits_are_exact(self):
        proc = self.spawn()
        guard = self.guard(proc)
        self.write_meminfo(avail_kb=3 * 1024 * 1024)  # exactly 3 GiB available
        guard.start()
        self.assertTrue(self.samples(guard, 3))
        count = len(guard.series)
        self.assertTrue(self.samples(guard, count + 3))
        self.assertIsNone(guard.tripped)
        self.assertIsNone(proc.poll())
        self.write_meminfo(avail_kb=3 * 1024 * 1024 - 1)  # one kB below the floor
        proc.wait(5)
        self.assertEqual(guard.tripped, "mem_available")

    def test_the_swap_in_rule_is_at_or_over_the_rate_and_below_the_memory(self):
        guard = gate.Guard(os.getpgid(self.spawn().pid), root=self.root)
        six = {"mem_available": 6 * GIB}
        self.assertEqual(guard._breach({"mem_available": 6 * GIB - 1}, 256.0)[0], "swap_in")  # the rate at the limit trips, one byte under the bound
        self.assertIsNone(guard._breach({"mem_available": 6 * GIB - 1}, 255.99))
        self.assertIsNone(guard._breach(six, 1000.0))  # exactly the bound: not below it
        self.assertIsNone(guard._breach({"mem_available": 6 * GIB - 1}, None))  # a rate that is not judged trips nothing

    def test_memory_wins_when_both_limits_are_crossed(self):
        guard = gate.Guard(os.getpgid(self.spawn().pid), root=self.root)
        self.assertEqual(guard._breach({"mem_available": 2 * GIB}, 500.0), ("mem_available", "MemAvailable 2.00 GiB is below 3.00 GiB"))

    def test_limits_are_arguments(self):
        proc = self.spawn()
        guard = self.guard(proc, mem_min_gib=50.0)  # 40 GiB is available in the fake tree
        guard.start()
        proc.wait(5)
        self.assertEqual(guard.tripped, "mem_available")

    def test_the_swap_in_limits_are_arguments(self):
        self.write_meminfo(avail_kb=4 * 1024 * 1024)
        self.feed_swap_ins(512)
        quiet = [self.guard(self.spawn(), swap_in_window_s=0.2, swap_in_max_mib_s=1000.0),  # a rate that never comes
                 self.guard(self.spawn(), swap_in_window_s=0.2, swap_in_mem_gib=3.5)]  # a bound that 4 GiB is above
        proc = self.spawn()
        trip = self.guard(proc, swap_in_window_s=0.2, swap_in_max_mib_s=10.0, swap_in_mem_gib=4.5)
        for guard in quiet + [trip]:
            guard.start()
        proc.wait(5)
        self.assertEqual(trip.tripped, "swap_in")
        self.assertRegex(trip.reason, r"over the last 0\.2 s with MemAvailable 4\.00 GiB \(limits 10 MiB/s and 4\.5 GiB\)$")
        self.assertTrue(self.samples(quiet[0], 40) and self.samples(quiet[1], 40))
        self.assertEqual([guard.tripped for guard in quiet], [None, None])

    def test_a_window_that_is_not_positive_is_refused(self):
        for window in (0, -1):
            with self.assertRaises(ValueError, msg=str(window)):
                gate.Guard(os.getpgid(self.spawn().pid), root=self.root, swap_in_window_s=window)

    def test_guard_escalates_to_sigkill(self):
        proc = self.spawn(sys.executable, "-c",
                          "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                          "print('ready', flush=True)\ntime.sleep(30)", stdout=subprocess.PIPE, text=True)
        self.assertEqual(proc.stdout.readline().strip(), "ready")  # the handler is in place
        guard = self.guard(proc)
        self.write_meminfo(avail_kb=1024)
        guard.start()
        proc.wait(10)
        self.assertEqual(proc.returncode, -signal.SIGKILL)
        self.assertEqual(guard.tripped, "mem_available")

    def test_guard_kills_the_children_in_the_group(self):
        proc = self.spawn("sh", "-c", "sleep 30 & echo $!; wait", stdout=subprocess.PIPE, text=True)
        child = int(proc.stdout.readline())
        guard = self.guard(proc)
        self.write_meminfo(avail_kb=1024)
        guard.start()
        proc.wait(5)
        self.assertTrue(wait_until(lambda: process_state(child) in (None, "Z")))  # gone, or dead and not yet reaped

    def test_series_has_time_memory_swap_vram_and_the_gpu_sample(self):
        proc = self.spawn()
        guard = self.guard(proc)
        self.write_meminfo(avail_kb=30_000_000, swap_used_kb=1234)
        self.write_vram(5_000_000_000)
        self.write_gpu(busy=64, sclk_hz=2_300_000_000, junction_mc=88_000)
        before = time.time()
        guard.start()
        self.assertTrue(self.samples(guard, 3))
        guard.stop()
        guard.join(5)
        t, available, swap, vram, gpu = guard.series[0]
        self.assertEqual(gpu, gate.gpu_sample(self.root))  # the figures of `gpu_sample`, at the time of the sample
        self.assertEqual((gpu["busy_pct"], gpu["sclk_mhz"], gpu["junction_c"]), (64, 2300.0, 88.0))
        self.assertGreaterEqual(t, before)
        self.assertLessEqual(t, time.time())
        self.assertEqual((available, swap, vram), (30_000_000 * 1024, 1234 * 1024, 5_000_000_000))
        self.assertEqual(sorted(entry[0] for entry in guard.series), [entry[0] for entry in guard.series])
        self.assertIsNone(guard.tripped)
        self.assertIsNone(proc.poll())  # a healthy machine: the process is left alone

    def test_series_follows_the_machine(self):
        proc = self.spawn()
        guard = self.guard(proc)
        guard.start()
        self.assertTrue(self.samples(guard, 2))
        self.write_vram(9_000_000_000)
        self.write_gpu(sclk_hz=1_000_000_000)
        self.assertTrue(wait_until(lambda: guard.series[-1][3] == 9_000_000_000))
        self.assertTrue(wait_until(lambda: guard.series[-1][4]["sclk_mhz"] == 1000.0))

    def test_the_gpu_figures_are_none_when_they_cannot_be_read_and_the_guard_goes_on(self):
        proc = self.spawn()
        guard = self.guard(proc)
        self.put("sys/class/drm/card1/device/device", "0x7551\n")  # no such card: nothing of it can be read
        guard.start()
        self.assertTrue(self.samples(guard, 2))
        self.assertEqual(set(guard.series[0][4].values()), {None})
        self.assertIsNone(guard.tripped)

    def test_vram_is_none_when_the_card_cannot_be_read(self):
        proc = self.spawn()
        guard = self.guard(proc)
        self.put("sys/class/drm/card1/device/device", "0x7551\n")
        guard.start()
        self.assertTrue(self.samples(guard, 2))
        self.assertIsNone(guard.series[0][3])
        self.assertIsNone(guard.tripped)

    def test_guard_stops_on_request_and_leaves_the_process(self):
        proc = self.spawn()
        guard = self.guard(proc, period_s=60)
        guard.start()
        self.assertTrue(self.samples(guard, 1))
        guard.stop()
        guard.join(5)
        self.assertFalse(guard.is_alive())
        self.assertIsNone(proc.poll())

    def test_guard_ends_when_the_group_is_gone_and_never_signals_again(self):
        proc = self.spawn()
        pgid = os.getpgid(proc.pid)
        proc.kill()
        proc.wait()
        self.write_meminfo(avail_kb=1024)  # a breach, but there is nobody left to stop
        guard = gate.Guard(pgid, root=self.root, period_s=self.PERIOD)
        with mock.patch.object(os, "killpg", wraps=os.killpg) as killpg:
            guard.start()
            guard.join(5)
        self.assertFalse(guard.is_alive())
        self.assertIsNone(guard.tripped)
        self.assertEqual([call.args[1] for call in killpg.call_args_list], [0])  # only the existence check

    def test_unreadable_meminfo_is_noted_once_and_the_guard_goes_on(self):
        proc = self.spawn()
        lines = []
        guard = self.guard(proc, log=lines.append)
        os.unlink(os.path.join(self.root, "proc", "meminfo"))
        guard.start()
        time.sleep(0.2)
        self.assertEqual(guard.series, [])
        self.assertEqual(len(lines), 1)
        self.assertIn("meminfo", lines[0])
        self.write_meminfo(avail_kb=1024)
        proc.wait(5)  # it recovered and stopped the process
        self.assertEqual(guard.tripped, "mem_available")

    def test_unreadable_vmstat_is_noted_once_and_the_floor_still_stops(self):
        proc = self.spawn()
        lines = []
        guard = self.guard(proc, log=lines.append, swap_in_window_s=0.2)
        os.unlink(os.path.join(self.root, "proc", "vmstat"))
        self.write_meminfo(avail_kb=4 * 1024 * 1024)
        guard.start()
        self.assertTrue(self.samples(guard, 40))
        self.assertIsNone(guard.tripped)  # the swap-in rate is not judged without the counter, and the samples go on
        self.assertEqual(len(lines), 1)
        self.assertIn("vmstat", lines[0])
        self.write_meminfo(avail_kb=1024)
        proc.wait(5)
        self.assertEqual(guard.tripped, "mem_available")

    def test_a_failing_log_does_not_stop_the_kill(self):
        proc = self.spawn()

        def broken(_text):
            raise OSError("log closed")

        guard = self.guard(proc, log=broken)
        self.write_meminfo(avail_kb=1024)
        with mock.patch.object(threading, "excepthook"):  # the thread's traceback is not the point
            guard.start()
            proc.wait(5)
            guard.join(5)
        self.assertEqual(proc.returncode, -signal.SIGTERM)
        self.assertEqual(guard.tripped, "mem_available")

    def test_guard_is_a_daemon_thread(self):
        proc = self.spawn()
        self.assertTrue(self.guard(proc).daemon)

    def test_guard_refuses_a_group_that_could_be_its_own(self):
        for pgid in (0, 1, -5, os.getpgrp()):
            with self.assertRaises(ValueError, msg=str(pgid)):
                gate.Guard(pgid, root=self.root)


class WarmModelCacheTest(FakeMachine):
    def files(self, *sizes: int) -> list:
        paths = []
        for number, size in enumerate(sizes):
            path = os.path.join(self.root, "model-%d.gguf" % number)
            with open(path, "wb") as stream:
                stream.write(os.urandom(size))
            paths.append(path)
        return paths

    @staticmethod
    def bytes_read() -> int:
        """The bytes this process has asked the kernel to read, from /proc/self/io (`rchar`: counted for a page-cache hit too)."""
        with open("/proc/self/io", encoding="utf-8") as stream:
            return int(next(line for line in stream if line.startswith("rchar:")).split()[1])

    def test_every_file_is_read_through_and_the_seconds_are_returned(self):
        paths = self.files(3 * 1024 * 1024 + 17, 1, 2 * 1024 * 1024)
        total = sum(os.path.getsize(path) for path in paths)
        before = self.bytes_read()
        seconds = gate.warm_model_cache(paths)
        self.assertGreaterEqual(self.bytes_read() - before, total)
        self.assertIsInstance(seconds, float)
        self.assertGreaterEqual(seconds, 0.0)

    def test_the_seconds_are_the_time_it_took(self):
        paths = self.files(10)
        with mock.patch.object(gate.time, "monotonic", side_effect=[50.0, 53.25]):
            self.assertEqual(gate.warm_model_cache(paths), 3.25)

    def test_files_are_read_one_after_the_other_in_the_order_given_and_once(self):
        paths = self.files(5, 5, 5)
        opened = []
        real_open = open

        def spy(path, *args, **kwargs):
            opened.append(path)
            return real_open(path, *args, **kwargs)

        with mock.patch("builtins.open", spy):
            gate.warm_model_cache([paths[2], paths[0], paths[2], paths[1]])
        self.assertEqual(opened, [paths[2], paths[0], paths[1]])  # a path named twice, or by two links, is read once

    def test_a_file_larger_than_one_block_is_read_to_its_end_in_large_blocks(self):
        self.assertGreaterEqual(gate.WARM_BLOCK_BYTES, 1 << 20)  # a plain streaming read in a large buffer
        paths = self.files(gate.WARM_BLOCK_BYTES * 2 + 5)
        before = self.bytes_read()
        gate.warm_model_cache(paths)
        self.assertGreaterEqual(self.bytes_read() - before, gate.WARM_BLOCK_BYTES * 2 + 5)

    def test_a_file_that_cannot_be_opened_is_skipped_and_the_others_are_read(self):
        paths = self.files(4 * 1024 * 1024)
        before = self.bytes_read()
        gate.warm_model_cache([os.path.join(self.root, "no-such.gguf"), paths[0]])
        self.assertGreaterEqual(self.bytes_read() - before, 4 * 1024 * 1024)

    def test_no_files_take_no_time(self):
        self.assertLess(gate.warm_model_cache([]), 0.1)


class LeftoverTest(FakeMachine):
    """`start_ticks` names a process for good with its pid; `stop_leftover` stops the process group a killed run left, and only when
    that pid still is the process that was recorded."""

    def test_start_ticks_reads_field_22_after_the_name(self):
        self.write_proc(4242, "a b) c", ticks=0, stime=0, start=777)  # a name with ") " in it: the fields start after the last parenthesis
        self.assertEqual(gate.start_ticks(4242, root=self.root), 777)

    def test_start_ticks_of_a_process_that_is_not_there_is_none(self):
        self.assertIsNone(gate.start_ticks(4242, root=self.root))

    def test_start_ticks_of_a_file_that_is_not_a_stat_line_is_none(self):
        self.put("proc/4243/stat", "4243 no closing parenthesis S 1\n")
        self.put("proc/4244/stat", "4244 (short) S 1 1\n")
        self.assertIsNone(gate.start_ticks(4243, root=self.root))
        self.assertIsNone(gate.start_ticks(4244, root=self.root))

    def test_start_ticks_of_a_real_process_is_its_own_number_and_does_not_change(self):
        proc = self.spawn()
        first = gate.start_ticks(proc.pid)
        self.assertGreater(first, 0)
        self.assertEqual(gate.start_ticks(proc.pid), first)
        self.assertNotEqual(gate.start_ticks(os.getpid()), first)

    def test_alive_is_true_for_a_process_that_runs_and_false_for_one_that_is_gone_or_a_zombie(self):
        self.write_proc(4242, "engine", ticks=0)
        self.write_proc(4243, "dead", ticks=0, state="Z")
        self.write_proc(4244, "dying", ticks=0, state="X")
        self.assertTrue(gate.alive(4242, root=self.root))
        self.assertFalse(gate.alive(4243, root=self.root))
        self.assertFalse(gate.alive(4244, root=self.root))
        self.assertFalse(gate.alive(4245, root=self.root))
        proc = self.spawn()
        self.assertTrue(gate.alive(proc.pid))
        os.killpg(proc.pid, signal.SIGKILL)
        self.assertTrue(wait_until(lambda: not gate.alive(proc.pid)))  # dead, though nobody has collected it yet
        self.assertEqual(process_state(proc.pid), "Z")

    def test_group_alive_looks_at_every_member_and_not_at_zombies(self):
        with mock.patch.object(os, "killpg") as killpg:  # the group "exists"; what lives in it is told by the fake /proc
            self.assertFalse(gate.group_alive(4242, root=self.root))  # nobody in it
            self.write_proc(4242, "leader", ticks=0, pgrp=4242, state="Z")
            self.write_proc(4250, "member", ticks=0, pgrp=4242, state="Z")
            self.write_proc(4251, "other group", ticks=0, pgrp=999)
            self.assertFalse(gate.group_alive(4242, root=self.root))  # dead leader and dead member, a live process of another group
            self.write_proc(4250, "member", ticks=0, pgrp=4242)
            self.assertTrue(gate.group_alive(4242, root=self.root))  # the leader is gone but a member lives
        killpg.assert_called_with(4242, 0)  # only ever asked, never signalled
        with mock.patch.object(os, "killpg", side_effect=ProcessLookupError):
            self.assertFalse(gate.group_alive(4242, root=self.root))  # no member at all, whatever the fake /proc says

    def test_group_alive_of_a_real_group_ends_with_its_last_process(self):
        proc = self.spawn("sh", "-c", "sleep 30 & echo $!; wait", stdout=subprocess.PIPE, text=True)
        child = int(proc.stdout.readline())
        self.assertTrue(gate.group_alive(proc.pid))
        os.kill(proc.pid, signal.SIGKILL)
        self.assertTrue(wait_until(lambda: process_state(proc.pid) == "Z"))
        self.assertTrue(gate.group_alive(proc.pid))  # the leader is dead and waits to be collected; the child lives
        os.kill(child, signal.SIGKILL)
        self.assertTrue(wait_until(lambda: not gate.group_alive(proc.pid)))

    def test_stop_leftover_says_gone_for_a_process_that_is_not_there_and_sends_nothing(self):
        with mock.patch.object(os, "killpg") as killpg:
            self.assertEqual(gate.stop_leftover({"arm": "a1", "pgid": 4242, "start_ticks": 777}, root=self.root), "gone")
        killpg.assert_not_called()

    def test_stop_leftover_sends_nothing_when_the_start_time_differs(self):
        self.write_proc(4242, "engine", ticks=0, start=778)
        with mock.patch.object(os, "killpg") as killpg:
            self.assertEqual(gate.stop_leftover({"arm": "a1", "pgid": 4242, "start_ticks": 777}, root=self.root), "not ours")
        killpg.assert_not_called()

    def test_stop_leftover_leaves_a_reused_process_group_alone(self):
        proc = self.spawn("sleep", "30")
        entry = {"arm": "a1", "pgid": proc.pid, "start_ticks": gate.start_ticks(proc.pid) + 1}
        self.assertEqual(gate.stop_leftover(entry), "not ours")
        self.assertIsNone(proc.poll())

    def test_stop_leftover_stops_the_recorded_group(self):
        proc = self.spawn("sleep", "30")
        self.assertEqual(gate.stop_leftover({"arm": "a1", "pgid": proc.pid, "start_ticks": gate.start_ticks(proc.pid)}), "stopped")
        self.assertIsNotNone(proc.wait(timeout=5))
        self.assertEqual(proc.returncode, -signal.SIGTERM)  # asked, not killed

    def test_stop_leftover_stops_the_members_of_the_group_too(self):
        proc = self.spawn("sh", "-c", "sleep 30 & echo $!; wait", stdout=subprocess.PIPE, text=True)
        child = int(proc.stdout.readline())
        self.assertEqual(gate.stop_leftover({"arm": "a1", "pgid": proc.pid, "start_ticks": gate.start_ticks(proc.pid)}), "stopped")
        self.assertTrue(wait_until(lambda: process_state(child) in (None, "Z")))  # gone, or dead and not yet reaped

    def test_stop_leftover_kills_a_group_that_ignores_sigterm_after_the_grace(self):
        proc = self.spawn(sys.executable, "-c",
                          "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                          "print('ready', flush=True)\ntime.sleep(30)", stdout=subprocess.PIPE, text=True)
        self.assertEqual(proc.stdout.readline().strip(), "ready")  # the handler is in place
        started = time.monotonic()
        self.assertEqual(gate.stop_leftover({"arm": "a1", "pgid": proc.pid, "start_ticks": gate.start_ticks(proc.pid)}, grace_s=0.3),
                         "stopped")
        self.assertGreaterEqual(time.monotonic() - started, 0.3)  # it was given its grace
        proc.wait(5)
        self.assertEqual(proc.returncode, -signal.SIGKILL)

    def test_stop_leftover_waits_for_the_whole_group_not_only_for_the_leader(self):
        code = ("import os, signal, time\npid = os.fork()\n"
                "if pid == 0:\n    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n    print('member', os.getpid(), flush=True)\n"
                "    time.sleep(30)\nelse:\n    time.sleep(30)\n")  # the leader ends at SIGTERM, its member does not
        proc = self.spawn(sys.executable, "-c", code, stdout=subprocess.PIPE, text=True)
        member = int(proc.stdout.readline().split()[1])  # the handler is in place
        started = time.monotonic()
        self.assertEqual(gate.stop_leftover({"arm": "a1", "pgid": proc.pid, "start_ticks": gate.start_ticks(proc.pid)}, grace_s=0.4),
                         "stopped")
        self.assertGreaterEqual(time.monotonic() - started, 0.4)  # the leader was gone at once: it was the member that was waited for
        self.assertEqual(proc.wait(5), -signal.SIGTERM)  # the leader died of the asking
        self.assertTrue(wait_until(lambda: process_state(member) in (None, "Z")))  # the member of the group did not survive
        self.assertFalse(gate.group_alive(proc.pid))

    def test_stop_leftover_refuses_a_group_that_could_be_its_own(self):
        with mock.patch.object(os, "killpg") as killpg:
            for pgid in (0, 1, -5, os.getpgrp()):
                with self.assertRaises(ValueError, msg=str(pgid)):
                    gate.stop_leftover({"arm": "a1", "pgid": pgid, "start_ticks": 1})
        killpg.assert_not_called()

    def test_stop_leftover_says_so_when_the_group_does_not_end(self):
        self.write_proc(4242, "stuck", ticks=0, start=777, pgrp=4242)  # a fake process that no signal can end
        with mock.patch.object(os, "killpg") as killpg, mock.patch.object(gate, "KILL_WAIT_S", 0.2):
            with self.assertRaisesRegex(gate.GateError, "process group 4242 is still there"):
                gate.stop_leftover({"arm": "a1", "pgid": 4242, "start_ticks": 777}, root=self.root, grace_s=0.1)
        self.assertEqual([call.args for call in killpg.call_args_list if call.args[1] != 0],  # the 0s only ask whether the group is there
                         [(4242, signal.SIGTERM), (4242, signal.SIGKILL)])


class DropModelCacheTest(FakeMachine):
    def test_counts_the_files_advised(self):
        paths = []
        for index in range(2):
            path = os.path.join(self.root, "m%d.gguf" % index)
            with open(path, "wb") as stream:
                stream.write(b"x" * 4096)
            paths.append(path)
        self.assertEqual(gate.drop_model_cache(paths + [os.path.join(self.root, "missing.gguf")]), 2)

    def test_delegates_to_the_launchers_function(self):
        with mock.patch.object(gate, "drop_page_cache", return_value=7) as launcher:
            self.assertEqual(gate.drop_model_cache(["/a", "/b"]), 7)
        launcher.assert_called_once_with(["/a", "/b"])
        from firemine.engines import base
        self.assertIs(gate.drop_page_cache, base.drop_page_cache)


if __name__ == "__main__":
    unittest.main()
