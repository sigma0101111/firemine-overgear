"""Tests of `overgear.powerlog`: the load log that every GPU hold keeps, the record of a power-off, and the stop that follows it.

No GPU, no journal and no launcher: the card, the CPU and the boot are a fake sysfs and procfs under a temporary directory (`root`), the journal of an old boot is a function that
gives its last lines, and the lab is a temporary directory. Nothing of the real machine is read."""

from __future__ import annotations

import datetime
import json
import os
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

from firemine import limits
from overgear import paths, powerlog

BOOT = "b0070004-0000-4000-8000-000000000000"
OLD = "b0070002-0000-4000-8000-000000000000"
OLDER = "b0070005-0000-4000-8000-000000000000"
NOW = "2026-12-20T09:50:00+01:00"


def write(path: str, text: str, mode: str = "w") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode, encoding="utf-8") as stream:
        stream.write(text)


class FakeBox(unittest.TestCase):
    """A fake machine (`self.root`) with the card's and the CPU's files, a boot id, and a lab (`self.lab`)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.root = os.path.join(self.tmp, "root")
        self.lab = os.path.join(self.tmp, "lab")
        self.campaigns = os.path.join(self.tmp, "campaigns")
        os.makedirs(self.lab)
        os.makedirs(self.campaigns)
        self.put("proc/sys/kernel/random/boot_id", BOOT + "\n")
        self.put("proc/sys/kernel/osrelease", "7.2.9-2-cachyos\n")
        self.put("proc/loadavg", "14.96 13.00 9.10 3/900 12345\n")
        self.put("sys/class/drm/card1/device/device", "0x744c\n")
        hw = "sys/class/drm/card1/device/hwmon/hwmon3/"
        for name, value in (("power1_average", "170000000"), ("temp2_input", "59000"), ("temp3_input", "70000"), ("freq1_input", "1911000000"), ("freq2_input", "1249000000"),
                            ("power1_cap", "305000000")):
            self.put(hw + name, value + "\n")
        self.put("sys/class/drm/card1/device/gpu_busy_percent", "99\n")
        self.put("sys/class/hwmon/hwmon1/name", "nvme\n")
        self.put("sys/class/hwmon/hwmon1/temp1_input", "41000\n")
        self.put("sys/class/hwmon/hwmon2/name", "k10temp\n")
        self.put("sys/class/hwmon/hwmon2/temp1_input", "96000\n")
        for cpu, khz in ((0, 5177000), (1, 4500000), (2, 3000000)):
            self.put("sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq" % cpu, "%d\n" % khz)
        self.power = os.path.join(self.lab, "power")

    def put(self, relative: str, text: str) -> None:
        write(os.path.join(self.root, relative), text)

    def log_path(self, boot: str = BOOT) -> str:
        return os.path.join(self.power, powerlog.short(boot) + ".log")


class LineTest(FakeBox):
    def test_a_line_has_the_time_and_the_figures_in_the_order_of_the_owners_own_log(self):
        line = powerlog.Load(self.root).line("2026-12-20T01:05:35+01:00")
        self.assertEqual(line, "2026-12-20T01:05:35+01:00 gpu_w 170 junc 59 mem 70 sclk 1911 busy 99 cpu_c 96 cpu_mhz 5177 load 14.96")

    def test_a_figure_that_cannot_be_read_is_a_dash_and_the_others_are_kept(self):
        os.unlink(os.path.join(self.root, "sys/class/drm/card1/device/hwmon/hwmon3/power1_average"))
        os.unlink(os.path.join(self.root, "sys/class/hwmon/hwmon2/temp1_input"))
        found = powerlog.parse_line(powerlog.Load(self.root).line(NOW))
        self.assertEqual((found["gpu_w"], found["cpu_c"], found["junc"], found["sclk"]), (None, None, 59.0, 1911.0))

    def test_without_a_card_or_a_cpu_sensor_every_figure_is_a_dash_and_nothing_raises(self):
        empty = os.path.join(self.tmp, "empty")
        os.makedirs(empty)
        line = powerlog.Load(empty).line(NOW)
        self.assertEqual(line, NOW + " gpu_w - junc - mem - sclk - busy - cpu_c - cpu_mhz - load -")

    def test_the_busiest_clock_is_the_largest_of_the_cores(self):
        self.assertEqual(powerlog.parse_line(powerlog.Load(self.root).line(NOW))["cpu_mhz"], 5177.0)

    def test_a_line_is_read_back_into_its_time_and_figures(self):
        found = powerlog.parse_line("2026-12-20T01:05:35+01:00 gpu_w 170 junc 59 mem 70 sclk 1911 busy - cpu_c 96 cpu_mhz 5177 load 14.96")
        self.assertEqual(found, {"time": "2026-12-20T01:05:35+01:00", "gpu_w": 170.0, "junc": 59.0, "mem": 70.0, "sclk": 1911.0, "busy": None, "cpu_c": 96.0, "cpu_mhz": 5177.0, "load": 14.96})
        self.assertIsNone(powerlog.parse_line("# begin {}"))
        self.assertIsNone(powerlog.parse_line("garbage"))

    def test_the_boot_is_named_by_the_first_eight_characters_of_its_id(self):
        self.assertEqual(powerlog.boot_id(self.root), BOOT)
        self.assertEqual(powerlog.short(BOOT), "b0070004")
        self.assertIsNone(powerlog.boot_id(os.path.join(self.tmp, "nothing")))


class WatchingTest(FakeBox):
    def watch(self, step="series s1 of nano", campaign="nano", period=0.01, **more):
        return powerlog.watching(step, campaign, note=self.notes.append, root=self.root, lab=self.lab, period=period, **more)

    def setUp(self):
        super().setUp()
        self.notes = []
        patch = mock.patch.object(powerlog, "ACTIVE", True)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(powerlog._EXAMINED.clear)

    def lines(self, boot: str = BOOT) -> list:
        with open(self.log_path(boot), encoding="utf-8") as stream:
            return stream.read().splitlines()

    def test_a_hold_writes_the_boot_header_a_begin_a_line_a_second_and_an_end(self):
        with self.watch():
            deadline = time.monotonic() + 5
            while sum(not line.startswith("#") for line in self.lines()) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
        lines = self.lines()
        self.assertTrue(lines[0].startswith("# boot "))
        self.assertEqual(json.loads(lines[0][len("# boot "):])["boot_id"], BOOT)
        self.assertTrue(lines[1].startswith("# begin "))
        begin = json.loads(lines[1][len("# begin "):])
        self.assertEqual((begin["step"], begin["campaign"], begin["pid"]), ("series s1 of nano", "nano", os.getpid()))
        self.assertEqual(begin["state"]["boot_id"], BOOT)  # the machine's settings, as they were when the hold began
        samples = [powerlog.parse_line(line) for line in lines if not line.startswith("#")]
        self.assertGreaterEqual(len(samples), 3)
        self.assertEqual(samples[0]["gpu_w"], 170.0)
        self.assertTrue(lines[-1].startswith("# end "))

    def test_the_first_line_is_written_at_once_and_each_line_is_on_the_disk_when_it_is_written(self):
        with mock.patch.object(os, "fsync", wraps=os.fsync) as sync:
            with self.watch(period=60):
                deadline = time.monotonic() + 5
                while not any(not line.startswith("#") for line in self.lines()) and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(any(not line.startswith("#") for line in self.lines()))
        self.assertGreaterEqual(sync.call_count, 3)  # the header, the begin and the first line, at least

    def test_a_second_hold_of_the_same_boot_goes_on_in_the_same_file_with_no_second_header(self):
        for _ in range(2):
            with self.watch(period=60):
                pass
        lines = self.lines()
        self.assertEqual(sum(line.startswith("# boot ") for line in lines), 1)
        self.assertEqual(sum(line.startswith("# begin ") for line in lines), 2)
        self.assertEqual(sum(line.startswith("# end ") for line in lines), 2)

    def test_the_sampler_ends_with_the_hold(self):
        before = threading.active_count()
        with self.watch():
            pass
        self.assertEqual(threading.active_count(), before)

    def test_a_log_that_cannot_be_written_never_fails_the_hold(self):
        write(self.power, "a file where the directory should be\n")
        with self.watch():
            pass
        self.assertTrue(any("the load log" in note for note in self.notes))

    def test_a_failing_sample_ends_the_sampling_and_says_so_once_and_the_body_runs_on(self):
        ran = []
        with mock.patch.object(powerlog.Load, "line", side_effect=RuntimeError("boom")):
            with self.watch():
                time.sleep(0.1)
                ran.append(True)
        self.assertEqual(ran, [True])
        self.assertEqual(sum("the load log" in note for note in self.notes), 1)

    def test_an_exception_of_the_body_still_ends_the_log(self):
        with self.assertRaises(KeyError):
            with self.watch(period=60):
                raise KeyError("x")
        self.assertTrue(self.lines()[-1].startswith("# end "))

    def test_nothing_is_written_when_the_log_is_switched_off(self):
        with mock.patch.object(powerlog, "ACTIVE", False):
            with self.watch():
                pass
        self.assertFalse(os.path.exists(self.power))

    def test_a_step_of_the_cpu_says_so_in_its_begin_and_a_hold_of_the_gpu_by_default(self):
        with self.watch(step="build of x", period=60, gpu=False):
            pass
        with self.watch(period=60):
            pass
        begins = [json.loads(line[len("# begin "):]) for line in self.lines() if line.startswith("# begin ")]
        self.assertEqual([(each["step"], each["gpu"]) for each in begins], [("build of x", False), ("series s1 of nano", True)])

    def test_a_step_of_the_cpu_that_the_machine_went_off_with_is_refused_by_its_name_as_a_hold_is(self):
        """Review 8, finding 4: a build or a CPU reference that was under way at a power-off is not started again by itself."""
        write(os.path.join(self.power, powerlog.OFF_FILE), json.dumps({"id": "b0070004-1", "at": "2026-12-20T01:05:35+01:00", "verdict": "power-off", "step": "build of x", "ended": "e", "load_log": [],
                                                                       "boot_id": OLD}) + "\n")
        with self.assertRaises(powerlog.PowerOffError):
            with self.watch(step="build of x", gpu=False):
                self.fail("the body ran")
        self.assertFalse(os.path.exists(self.log_path()))
        with self.watch(step="build of y", gpu=False, period=60):  # another step is given
            pass

    def test_the_hold_names_its_job_when_it_runs_in_one(self):
        job = os.path.join(self.campaigns, "nano", "jobs", "j12.json")
        with mock.patch.dict(os.environ, {"OVERGEAR_JOB": job}):
            with self.watch(period=60):
                pass
        self.assertEqual(json.loads(self.lines()[1][len("# begin "):])["job"], job)


class RotationTest(FakeBox):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(powerlog, "ACTIVE", True)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(powerlog._EXAMINED.clear)

    def old_file(self, name: str, age: int) -> str:
        path = os.path.join(self.power, name)
        write(path, "# boot {}\n")
        stamp = time.time() - age
        os.utime(path, (stamp, stamp))
        return path

    def test_the_last_thirty_logs_stay_and_only_files_of_its_own_names_go(self):
        names = ["%08x.log" % number for number in range(1, 36)]
        for number, name in enumerate(names):
            self.old_file(name, 100000 - number)  # name i is newer than name i-1
        keep = [self.old_file(name, 1) for name in ("OFF.jsonl", "notes.txt", "ABCDEF12.log", "short.log", "0123456789.log")]
        with powerlog.watching("s", None, note=print, root=self.root, lab=self.lab, period=60):
            pass
        left = sorted(name for name in os.listdir(self.power) if powerlog._LOG_NAME.fullmatch(name))
        self.assertEqual(len(left), powerlog.KEEP_LOGS)
        self.assertIn(powerlog.short(BOOT) + ".log", left)  # the file of this boot is one of the thirty
        self.assertNotIn("00000001.log", left)
        self.assertIn("%08x.log" % 35, left)
        for path in keep:
            self.assertTrue(os.path.exists(path), path)


# The last lines of a journal, as `journalctl --system -o short-iso` prints them. The first three are the real end of the boot of 2026-12-20 00:16 to 01:03 (the PC went off two minutes later: no shutdown
# in it); the others are what logind, journald and systemd write on this machine (systemd 262) when a boot ends because it was asked to: the texts are those of its binaries and units (`strings`,
# `systemctl cat`), not of a journal of an orderly end, which this machine's journal has none of.
CUT_OFF = [
    "2026-12-20T01:03:33+01:00 host mtp-probe[150297]: checking bus 6, device 71: \"/sys/devices/pci0000:00/0000:00:02.1/0000:05:00.0/0000:06:0c.0/0000:0c:00.0/usb6/6-12\"",
    "2026-12-20T01:03:33+01:00 host mtp-probe[150297]: bus: 6, device: 71 was not an MTP device",
    "2026-12-20T01:03:35+01:00 host systemd[1610]: run-p149556-i134968.scope: Consumed 14min 17.323s CPU time over 3min 31.179s wall clock time, 54.9G memory peak.",
]
LOGIND_REBOOT = CUT_OFF + ["2026-12-20T01:04:01+01:00 host systemd-logind[780]: The system will reboot now!"]
LOGIND_POWER_OFF = CUT_OFF + ["2026-12-20T01:04:01+01:00 host systemd-logind[780]: The system will power off now!"]
RELINQUISHED = CUT_OFF + ["2026-12-20T01:04:09+01:00 host systemd-journald[420]: Received client request to relinquish /var/log/journal/00000000000000000000000000000000 access."]
SHUT_DOWN = CUT_OFF + ["2026-12-20T01:04:10+01:00 host systemd[1]: Reached target System Shutdown."]
SHUT_DOWN_LATE = CUT_OFF + ["2026-12-20T01:04:10+01:00 host systemd[1]: Reached target Late Shutdown Services."]
# What the journald of the initrd writes at the start of every boot (the real first lines of the boot of 2026-12-20 01:07), and a shutdown that was only planned.
INITRD = ["2026-12-20T01:07:41+01:00 cachyos systemd-journald[319]: Journal stopped", "2026-12-20T01:07:41+01:00 cachyos systemd-journald[420]: Journal started"]
PLANNED = CUT_OFF + ["2026-12-20T01:03:50+01:00 host systemd-logind[780]: The system will reboot at Sun 2026-12-20 03:00:00 CET!"]
# What an earlier version of this module looked for, from systemd's usual wording and not from this machine's units: none of it is written here.
NOT_HERE = CUT_OFF + ["2026-12-20T01:04:10+01:00 host systemd[1]: Reached target Shutdown.", "2026-12-20T01:04:10+01:00 host systemd[1]: Reached target Final Step.",
                      "2026-12-20T01:04:12+01:00 host kernel: reboot: Restarting system"]


class JournalTest(unittest.TestCase):
    def test_a_journal_with_the_shutdown_message_of_logind_the_relinquish_of_journald_or_the_shutdown_target_is_orderly(self):
        for lines in (LOGIND_REBOOT, LOGIND_POWER_OFF, RELINQUISHED, SHUT_DOWN, SHUT_DOWN_LATE):
            self.assertTrue(powerlog.ended_orderly(lines), lines[-1])
            self.assertEqual(powerlog.journal_says(lines), powerlog.ORDERLY)

    def test_the_end_of_the_boot_in_which_the_pc_went_off_is_not(self):
        self.assertFalse(powerlog.ended_orderly(CUT_OFF))
        self.assertFalse(powerlog.ended_orderly([]))
        self.assertEqual(powerlog.journal_says(CUT_OFF), powerlog.CUT_OFF)
        self.assertIsNone(powerlog.journal_says(None))

    def test_the_stop_of_the_journal_of_the_initrd_is_no_shutdown_and_neither_is_a_planned_one(self):
        """The first lines of every boot hold `Journal stopped`: a boot that went off a minute after it began must not read as a shutdown."""
        for lines in (INITRD, CUT_OFF + INITRD, PLANNED, NOT_HERE):
            self.assertFalse(powerlog.ended_orderly(lines), lines)

    def test_the_last_line_of_a_journal_gives_its_time(self):
        self.assertEqual(powerlog.journal_time(CUT_OFF), "2026-12-20T01:03:35+01:00")
        self.assertIsNone(powerlog.journal_time(["no time here"]))
        self.assertIsNone(powerlog.journal_time([]))

    def test_the_journal_is_read_with_journalctl_for_the_system_and_the_boot_and_its_lines_are_given(self):
        done = mock.Mock(returncode=0, stdout="\n".join(CUT_OFF) + "\n")
        with mock.patch.object(subprocess, "run", return_value=done) as run:
            self.assertEqual(powerlog.journal_tail(OLD), CUT_OFF)
        argv = run.call_args.args[0]
        self.assertEqual(argv[0], "journalctl")
        self.assertIn("--system", argv)
        self.assertEqual(argv[argv.index("--boot") + 1], OLD.replace("-", ""))
        self.assertEqual(argv[argv.index("--lines") + 1], str(powerlog.JOURNAL_LINES))
        self.assertGreaterEqual(powerlog.JOURNAL_LINES, 500)  # the shutdown begins hundreds of lines (a stop of every unit) before journald hands /var/log back

    def test_a_journal_that_cannot_be_read_is_none_whatever_the_reason(self):
        for failing in (mock.Mock(returncode=1, stdout=""), mock.Mock(returncode=0, stdout="  \n")):
            with mock.patch.object(subprocess, "run", return_value=failing):
                self.assertIsNone(powerlog.journal_tail(OLD))
        for error in (FileNotFoundError("journalctl"), subprocess.TimeoutExpired("journalctl", 20)):
            with mock.patch.object(subprocess, "run", side_effect=error):
                self.assertIsNone(powerlog.journal_tail(OLD))


FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
# Records in the order that a real machine had them: an orderly end, a shutdown that ended the boot of 2026-12-03 18:00, and three boots that a power-off ended (8 Dec 09:00, 12 Dec 09:00 and 12 Dec 20:00): each
# of these is followed by the next boot with no shutdown record between. The times are made up.
RECORDS = (("boot", "2026-12-01T10:00:00+01:00"), ("shutdown", "2026-12-01T10:05:00+01:00"), ("boot", "2026-12-01T20:00:00+01:00"), ("boot", "2026-12-02T09:00:00+01:00"), ("boot", "2026-12-03T09:00:00+01:00"),
           ("boot", "2026-12-03T18:00:00+01:00"), ("shutdown", "2026-12-05T18:00:00+01:00"), ("boot", "2026-12-07T09:00:00+01:00"), ("boot", "2026-12-08T09:00:00+01:00"), ("boot", "2026-12-12T09:00:00+01:00"),
           ("boot", "2026-12-12T20:00:00+01:00"), ("boot", "2026-12-13T01:00:00+01:00"))


def utmp(kind: str, when: str) -> bytes:
    """One record of wtmp as glibc writes it (384 bytes): a `reboot` (BOOT_TIME), a `shutdown` or a `runlevel` (RUN_LVL), at `when` (ISO)."""
    number, user = {"boot": (2, b"reboot"), "shutdown": (1, b"shutdown"), "runlevel": (1, b"runlevel"), "login": (7, b"user")}[kind]
    line = b"~" if kind != "login" else b"pts/0"
    return struct.pack("=h2xi32s4s32s256s2hiii16s20s", number, 0, line, b"~~", user, b"7.2.9-2-cachyos", 0, 0, 0, int(datetime.datetime.fromisoformat(when).timestamp()), 0, b"", b"")


def at(text: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(text)


class WtmpTest(FakeBox):
    def write_wtmp(self, *records: bytes) -> None:
        path = os.path.join(self.root, "var", "log", "wtmp")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as stream:
            stream.write(b"".join(records))

    def real(self) -> None:
        self.write_wtmp(*(utmp(kind, when) for kind, when in RECORDS))

    def test_a_record_is_384_bytes_and_the_builder_makes_what_glibc_does(self):
        self.assertEqual(len(utmp("boot", "2026-12-20T00:16:37+01:00")), powerlog.UTMP_SIZE)

    def test_the_records_are_read_in_their_order(self):
        self.real()
        records = powerlog.wtmp_records(self.root)
        self.assertEqual([kind for kind, _ in records], ["boot", "shutdown", "boot", "boot", "boot", "boot", "shutdown", "boot", "boot", "boot", "boot", "boot"])
        self.assertEqual(records[-1][1], int(at("2026-12-13T01:00:00+01:00").timestamp()))

    def test_each_of_three_power_offs_is_a_boot_that_ended_with_no_shutdown_record(self):
        self.real()
        for moment in ("2026-12-12T08:00:00+01:00", "2026-12-12T19:00:00+01:00", "2026-12-13T00:30:00+01:00"):
            self.assertEqual(powerlog.wtmp_says(at(moment), self.root), powerlog.CUT_OFF, moment)
            self.assertEqual(powerlog.verdict_of(powerlog.wtmp_says(at(moment), self.root), powerlog.CUT_OFF)[0], powerlog.POWER_OFF)  # with the journal that has the boot
            self.assertEqual(powerlog.verdict_of(powerlog.wtmp_says(at(moment), self.root), None)[0], powerlog.POWER_OFF)  # and without it: the journal of the first one is gone

    def test_the_orderly_ends_that_the_file_still_has_are_shutdowns(self):
        self.real()
        for moment in ("2026-12-01T10:03:00+01:00", "2026-12-04T12:00:00+01:00", "2026-12-05T17:00:00+01:00"):
            self.assertEqual(powerlog.wtmp_says(at(moment), self.root), powerlog.ORDERLY, moment)
            self.assertEqual(powerlog.verdict_of(powerlog.wtmp_says(at(moment), self.root), powerlog.ORDERLY)[0], powerlog.SHUTDOWN)

    def test_the_running_boot_a_time_before_the_file_and_a_missing_or_cut_file_say_nothing(self):
        self.real()
        self.assertIsNone(powerlog.wtmp_says(at("2026-12-13T09:00:00+01:00"), self.root))  # the boot that is running has no next one
        self.assertIsNone(powerlog.wtmp_says(at("2026-11-01T00:00:00+01:00"), self.root))  # no boot began before it in what is left of the file
        self.assertIsNone(powerlog.wtmp_says(None, self.root))
        self.assertIsNone(powerlog.wtmp_says(at("2026-12-04T12:00:00+01:00"), os.path.join(self.tmp, "nothing")))
        with open(os.path.join(self.root, "var", "log", "wtmp"), "ab") as stream:
            stream.write(b"half a record")
        self.assertIsNone(powerlog.wtmp_says(at("2026-12-04T12:00:00+01:00"), self.root))
        self.write_wtmp()
        self.assertIsNone(powerlog.wtmp_records(self.root))

    def test_a_shutdown_record_after_the_next_boot_or_before_the_boot_is_not_the_boots(self):
        self.write_wtmp(utmp("shutdown", "2026-12-20T00:10:00+01:00"), utmp("boot", "2026-12-20T00:16:37+01:00"), utmp("boot", "2026-12-20T01:07:41+01:00"), utmp("shutdown", "2026-12-20T02:00:00+01:00"),
                        utmp("boot", "2026-12-20T02:01:00+01:00"))
        self.assertEqual(powerlog.wtmp_says(at("2026-12-20T01:05:14+01:00"), self.root), powerlog.CUT_OFF)
        self.assertEqual(powerlog.wtmp_says(at("2026-12-20T01:30:00+01:00"), self.root), powerlog.ORDERLY)

    def test_other_records_between_the_boots_are_left_out_and_a_runlevel_is_no_shutdown(self):
        self.write_wtmp(utmp("boot", "2026-12-20T00:16:37+01:00"), utmp("login", "2026-12-20T00:20:00+01:00"), utmp("runlevel", "2026-12-20T00:30:00+01:00"), utmp("boot", "2026-12-20T01:07:41+01:00"))
        self.assertEqual(powerlog.wtmp_says(at("2026-12-20T01:05:14+01:00"), self.root), powerlog.CUT_OFF)
        self.assertEqual([kind for kind, _ in powerlog.wtmp_records(self.root)], ["boot", "boot"])

    def test_a_shutdown_record_stamped_before_its_own_boot_still_belongs_to_it(self):
        """The order of the file is what counts, not the times: this machine's file has a `shutdown` stamped 14:14 after a `reboot` stamped 16:10 (2026-10-24, the clock was stepped)."""
        self.write_wtmp(utmp("boot", "2026-10-24T10:00:00+02:00"), utmp("shutdown", "2026-10-24T09:00:00+02:00"), utmp("boot", "2026-10-24T12:00:00+02:00"), utmp("boot", "2026-10-26T21:28:59+01:00"))
        self.assertEqual(powerlog.wtmp_says(at("2026-10-24T10:30:00+02:00"), self.root), powerlog.ORDERLY)
        self.assertEqual(powerlog.wtmp_says(at("2026-10-24T12:30:00+02:00"), self.root), powerlog.CUT_OFF)


    # Records of 2026-11-19 to 25 of a PC that has Windows beside Linux: the PC was shut down on the 20th, started on the 24th after Windows, which keeps the hardware clock in local time, so that the record is stamped an hour
    # ahead (19:37:10 for 18:37:10), went off, and was started again at 19:05:54.
    AFTER_WINDOWS = (utmp("boot", "2026-11-19T20:20:42+01:00"), utmp("shutdown", "2026-11-20T17:32:54+01:00"), utmp("boot", "2026-11-24T19:37:10+01:00"), utmp("boot", "2026-11-24T19:05:54+01:00"),
                     utmp("boot", "2026-11-25T19:57:36+01:00"))

    def test_a_boot_whose_record_is_stamped_ahead_is_not_taken_for_the_boot_before_it(self):
        """The moment came before the record's stamp, so the last boot that had begun by then was the one of the 19th, which ended in a shutdown: the power-off read as a shutdown and nothing was recorded."""
        self.write_wtmp(*self.AFTER_WINDOWS)
        for moment in ("2026-11-24T18:50:00+01:00", "2026-11-24T19:00:00+01:00", "2026-11-24T19:30:00+01:00", "2026-11-24T19:45:00+01:00"):
            self.assertEqual(powerlog.wtmp_says(at(moment), self.root), powerlog.CUT_OFF, moment)
            self.assertEqual(powerlog.verdict_of(powerlog.wtmp_says(at(moment), self.root), None)[0], powerlog.POWER_OFF, moment)
        self.assertEqual(powerlog.wtmp_says(at("2026-11-20T12:00:00+01:00"), self.root), powerlog.ORDERLY)
        self.assertEqual(powerlog.wtmp_says(at("2026-11-20T17:33:40+01:00"), self.root), powerlog.ORDERLY)  # a job goes on for some seconds after the record of the shutdown that ends it
        self.assertIsNone(powerlog.wtmp_says(at("2026-11-24T18:30:00+01:00"), self.root))  # more than an hour before the stamp: no boot of the file was up
        self.assertIsNone(powerlog.wtmp_says(at("2026-11-22T12:00:00+01:00"), self.root))

    def test_a_boot_stamped_ahead_is_found_though_no_later_record_contradicts_its_stamp(self):
        """The PC went off at 03:00, forty-five minutes after a boot stamped 03:15 for 02:15, and stayed off until the morning: every stamp of the file is in order."""
        self.write_wtmp(utmp("boot", "2026-12-01T10:00:00+01:00"), utmp("shutdown", "2026-12-01T20:00:00+01:00"), utmp("boot", "2026-12-02T03:15:00+01:00"), utmp("boot", "2026-12-02T09:00:00+01:00"))
        self.assertEqual(powerlog.wtmp_says(at("2026-12-02T03:00:00+01:00"), self.root), powerlog.CUT_OFF)
        self.assertIsNone(powerlog.wtmp_says(at("2026-12-02T01:30:00+01:00"), self.root))  # a clock in local time is an hour ahead in winter, and not two

    def test_a_shutdown_that_comes_before_the_stamp_of_its_boot_ends_that_boot(self):
        """2026-10-24, summer time: a boot stamped 16:10:58 for 14:10:58, its shutdown at 14:14:58 by the clock that had been set right, and the next boot."""
        self.write_wtmp(utmp("boot", "2026-10-19T16:47:31+02:00"), utmp("shutdown", "2026-10-19T16:47:50+02:00"), utmp("boot", "2026-10-24T16:10:58+02:00"), utmp("shutdown", "2026-10-24T14:14:58+02:00"),
                        utmp("boot", "2026-10-24T14:27:23+02:00"), utmp("boot", "2026-10-26T21:28:59+01:00"))
        self.assertEqual(powerlog.wtmp_says(at("2026-10-24T14:12:00+02:00"), self.root), powerlog.ORDERLY)
        self.assertEqual(powerlog.wtmp_says(at("2026-10-24T14:40:00+02:00"), self.root), powerlog.CUT_OFF)

    def test_two_boots_that_may_both_have_been_up_and_ended_differently_say_nothing(self):
        """A boot that was cut off, one stamped an hour ahead that was shut down, and a moment between: the first may have run until then, and the second may have begun by then."""
        self.write_wtmp(utmp("boot", "2026-12-01T10:00:00+01:00"), utmp("boot", "2026-12-01T13:00:00+01:00"), utmp("shutdown", "2026-12-01T12:40:00+01:00"), utmp("boot", "2026-12-01T12:45:00+01:00"))
        self.assertIsNone(powerlog.wtmp_says(at("2026-12-01T12:20:00+01:00"), self.root))
        self.assertEqual(powerlog.verdict_of(None, None)[0], powerlog.UNKNOWN)
        self.assertEqual(powerlog.wtmp_says(at("2026-12-01T11:30:00+01:00"), self.root), powerlog.CUT_OFF)  # an hour and a half before the stamp: only the first


class VerdictTest(unittest.TestCase):
    """The two signs together: the surest one decides, and signs that disagree are unknown."""

    def verdict(self, wtmp, journal) -> str:
        return powerlog.verdict_of(wtmp, journal)[0]

    def test_an_orderly_reboot_reads_as_a_shutdown_with_either_sign_or_both(self):
        for wtmp, journal in ((powerlog.ORDERLY, powerlog.ORDERLY), (powerlog.ORDERLY, None), (None, powerlog.ORDERLY)):
            self.assertEqual(self.verdict(wtmp, journal), powerlog.SHUTDOWN, (wtmp, journal))

    def test_a_boot_with_no_shutdown_record_and_no_shutdown_in_its_journal_is_a_power_off_and_so_is_one_with_no_journal(self):
        self.assertEqual(self.verdict(powerlog.CUT_OFF, powerlog.CUT_OFF), powerlog.POWER_OFF)
        self.assertEqual(self.verdict(powerlog.CUT_OFF, None), powerlog.POWER_OFF)

    def test_signs_that_disagree_are_unknown_and_say_which_is_which(self):
        found = powerlog.verdict_of(powerlog.ORDERLY, powerlog.CUT_OFF)
        self.assertEqual(found[0], powerlog.UNKNOWN)
        self.assertIn("disagree", found[1])
        self.assertIn("has a shutdown record", found[1])
        found = powerlog.verdict_of(powerlog.CUT_OFF, powerlog.ORDERLY)
        self.assertEqual(found[0], powerlog.UNKNOWN)
        self.assertIn("has none between that boot and the next", found[1])
        self.assertIn("ends in a shutdown", found[1])

    def test_a_journal_alone_that_has_no_shutdown_and_no_sign_at_all_are_unknown(self):
        self.assertEqual(self.verdict(None, powerlog.CUT_OFF), powerlog.UNKNOWN)  # the journal is lost once journald gives up /var/log: its silence proves nothing
        found = powerlog.verdict_of(None, None)
        self.assertEqual(found[0], powerlog.UNKNOWN)
        self.assertIn("neither /var/log/wtmp nor the system journal", found[1])
        for wtmp, journal in ((None, powerlog.CUT_OFF), (None, None), (powerlog.ORDERLY, powerlog.CUT_OFF)):
            self.assertTrue(powerlog.verdict_of(wtmp, journal)[1].startswith(powerlog.UNKNOWN_SAYS))

    def test_the_sentence_of_a_power_off_says_what_was_looked_at_and_when_the_journal_ended(self):
        text = powerlog.verdict_of(powerlog.CUT_OFF, powerlog.CUT_OFF, "2026-12-20T01:03:35+01:00")[1]
        self.assertIn("no shutdown record in /var/log/wtmp", text)
        self.assertIn("no shutdown in its last lines (the last is at 2026-12-20T01:03:35+01:00)", text)
        self.assertIn("cannot be read", powerlog.verdict_of(powerlog.CUT_OFF, None)[1])


class OldBoot(FakeBox):
    """The files that an old boot left, and the examination of them."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(powerlog, "ACTIVE", True)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(powerlog._EXAMINED.clear)
        self.asked = []
        self.put_wtmp(shutdown=False)  # the boot of the old logs began at 00:16:37 and the next one at 01:07:41, with no shutdown record between, as on the real machine

    def put_wtmp(self, shutdown: bool | None) -> None:
        """The fake machine's /var/log/wtmp: the boot of the old logs and the next one, with a shutdown record between when `shutdown`; no file when it is None."""
        path = os.path.join(self.root, "var", "log", "wtmp")
        if shutdown is None:
            if os.path.exists(path):
                os.unlink(path)
            return
        records = [utmp("boot", "2026-12-20T00:16:37+01:00")] + ([utmp("shutdown", "2026-12-20T01:05:30+01:00")] if shutdown else []) + [utmp("boot", "2026-12-20T01:07:41+01:00")]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as stream:
            stream.write(b"".join(records))

    STATE = {"boot_id": OLD, "kernel": "7.2.9-2-cachyos", "gpu_power_cap_w": 305.0, "gpu_power_profile": "COMPUTE"}

    BEGAN = datetime.datetime.fromisoformat("2026-12-20T01:00:00+01:00")  # the second 0 of `samples`

    def samples(self, start: int, count: int, watts: int = 170) -> list:
        return ["%s gpu_w %d junc 59 mem 70 sclk 1911 busy 99 cpu_c 96 cpu_mhz 5177 load 14.96" % ((self.BEGAN + datetime.timedelta(seconds=second)).isoformat(), watts) for second in range(start, start + 2 * count, 2)]

    def old_log(self, boot: str = OLD, step: str | None = "series s3 of nano", ended: bool = False, job: str | None = None, lines: int = 8, campaign: str | None = "nano") -> str:
        """A load log of `boot`: a hold of `step` (none: no hold at all) that has an end when `ended`."""
        text = [powerlog._marker("boot", {"boot_id": boot, "kernel": "7.2.9-2-cachyos", "at": "2026-12-20T00:16:36+01:00"})]
        if step is not None:
            text.append(powerlog._marker("begin", {"at": "2026-12-20T01:04:58+01:00", "pid": 4242, "step": step, "campaign": campaign, "job": job, "state": {**self.STATE, "boot_id": boot}, "gpu": True}))
        text += self.samples(300, lines)
        if step is not None and ended:
            text.append(powerlog._marker("end", {"at": "2026-12-20T01:06:00+01:00", "pid": 4242}))
        path = os.path.join(self.power, powerlog.short(boot) + ".log")
        write(path, "\n".join(text) + "\n")
        return path

    def journal(self, tails: dict):
        def read(boot):
            self.asked.append(boot)
            return tails.get(boot)
        return read

    def examine(self, tails=None, **more) -> list:
        return powerlog.examine(self.lab, root=self.root, journal=self.journal({OLD: CUT_OFF} if tails is None else tails), campaigns=self.campaigns, **more)

    def job_file(self, dossier: str = "nano", job_id: str = "j12", boot: str | None = OLD, state: str = "running", argv=("series", "run", "nano", "s3"), **more) -> str:
        record = {"id": job_id, "argv": list(argv), "pid": 4242, "pid_start": 1, "pgid": 4242, "scope": None, "state": state, "started": "2026-12-20T01:00:00+01:00", "log": "x", "status": "arm A1 (1 of 4)", **more}
        if boot is not None:
            record["boot_id"] = boot
        path = os.path.join(self.campaigns, dossier, "jobs", job_id + ".json")
        write(path, json.dumps(record))
        return path

    def offs(self) -> list:
        path = os.path.join(self.power, powerlog.OFF_FILE)
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as stream:
            return [json.loads(line) for line in stream.read().splitlines()]


class ParseLogTest(OldBoot):
    def line_block(self, start: int, count: int) -> list:
        return self.samples(start, count)

    def time_of(self, second: int) -> str:
        """The time of the line of the second `second`."""
        return powerlog.parse_line(self.samples(second, 1)[0])["time"]

    def log_of(self, *parts, boot: str = OLD) -> str:
        """A load log of `boot` made of `parts`: ("begin", data), ("end", pid) or ("lines", start second, count)."""
        text = [powerlog._marker("boot", {"boot_id": boot, "kernel": "7.2.9-2-cachyos", "at": "2026-12-20T00:16:36+01:00"})]
        for part in parts:
            if part[0] == "begin":
                text.append(powerlog._marker("begin", {"at": part[1].pop("at", "2026-12-20T01:04:58+01:00"), "pid": 1, "step": "a", "campaign": "nano", "job": None, "state": {}, "gpu": True, **part[1]}))
            elif part[0] == "end":
                text.append(powerlog._marker("end", {"at": "2026-12-20T01:06:00+01:00", "pid": part[1]}))
            else:
                text += self.samples(part[1], part[2])
        path = os.path.join(self.power, powerlog.short(boot) + ".log")
        write(path, "\n".join(text) + "\n")
        return path

    def test_a_log_with_a_hold_that_has_no_end_says_which_hold_and_keeps_its_last_five_lines(self):
        found = powerlog.parse_log(self.old_log())
        self.assertEqual(found["boot_id"], OLD)
        [hold] = found["open"]
        self.assertEqual(hold["step"], "series s3 of nano")
        self.assertEqual(hold["load"], self.samples(300, 8)[-5:])
        self.assertEqual((hold["last_time"], found["last_time"]), ("2026-12-20T01:05:14+01:00", "2026-12-20T01:05:14+01:00"))

    def test_a_hold_that_ended_is_not_under_way_and_neither_is_a_log_with_no_hold(self):
        self.assertEqual(powerlog.parse_log(self.old_log(ended=True))["open"], [])
        self.assertEqual(powerlog.parse_log(self.old_log(step=None))["open"], [])

    def test_a_hold_that_died_without_its_end_is_replaced_by_the_next_one_of_the_lock_that_began(self):
        path = self.old_log(ended=False)
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(powerlog._marker("begin", {"at": "x", "pid": 99, "step": "later", "campaign": None, "job": None, "state": {}, "gpu": True}) + "\n")
            stream.write(powerlog._marker("end", {"at": "y", "pid": 99}) + "\n")
        self.assertEqual(powerlog.parse_log(path)["open"], [])

    def test_a_file_that_is_not_a_log_is_none(self):
        write(os.path.join(self.power, "12345678.log"), "no header\n" + "\n".join(self.samples(0, 3)) + "\n")
        self.assertIsNone(powerlog.parse_log(os.path.join(self.power, "12345678.log")))
        self.assertIsNone(powerlog.parse_log(os.path.join(self.power, "missing.log")))

    def test_the_figures_of_a_hold_are_its_own_lines_and_never_those_of_one_that_had_ended_before_it(self):
        """A hold that began and went off before its first line has none of its own: the lines above it are of a hold of hours before (review 8, finding 4)."""
        path = self.log_of(("begin", {"step": "first", "pid": 1, "at": "2026-12-19T20:00:00+01:00"}), ("lines", 100, 5), ("end", 1), ("begin", {"step": "second", "pid": 2}))
        [hold] = powerlog.parse_log(path)["open"]
        self.assertEqual((hold["step"], hold["load"], hold["last_time"]), ("second", [], None))
        path = self.log_of(("begin", {"step": "first", "pid": 1}), ("lines", 100, 5), ("end", 1), ("begin", {"step": "second", "pid": 2}), ("lines", 300, 2))
        [hold] = powerlog.parse_log(path)["open"]
        self.assertEqual(hold["load"], self.samples(300, 2))

    def test_a_step_of_the_cpu_stays_open_beside_a_hold_of_the_gpu_that_began_and_ended_after_it(self):
        path = self.log_of(("begin", {"step": "build", "pid": 1, "gpu": False}), ("lines", 0, 3), ("begin", {"step": "series", "pid": 2}), ("lines", 6, 3), ("end", 2), ("lines", 12, 2))
        [hold] = powerlog.parse_log(path)["open"]
        self.assertEqual((hold["step"], hold["gpu"]), ("build", False))
        self.assertEqual(hold["load"], (self.samples(0, 3) + self.samples(6, 3) + self.samples(12, 2))[-5:])  # the card and the CPU are the machine's: every line since its begin is its own

    def test_two_steps_that_are_open_at_the_end_are_both_kept_in_the_order_they_began(self):
        path = self.log_of(("begin", {"step": "build", "pid": 1, "gpu": False}), ("begin", {"step": "series", "pid": 2}), ("lines", 6, 2))
        self.assertEqual([hold["step"] for hold in powerlog.parse_log(path)["open"]], ["build", "series"])

    def test_the_lock_serializes_the_holds_of_the_gpu_so_a_later_one_replaces_one_that_has_no_end(self):
        path = self.log_of(("begin", {"step": "killed", "pid": 1}), ("begin", {"step": "next", "pid": 2}), ("lines", 6, 2))
        self.assertEqual([hold["step"] for hold in powerlog.parse_log(path)["open"]], ["next"])

    def test_a_step_of_the_cpu_that_began_again_in_another_process_replaces_the_one_that_has_no_end(self):
        path = self.log_of(("begin", {"step": "build x", "pid": 1, "gpu": False}), ("begin", {"step": "build x", "pid": 2, "gpu": False}), ("lines", 6, 2))
        self.assertEqual([hold["pid"] for hold in powerlog.parse_log(path)["open"]], [2])
        path = self.log_of(("begin", {"step": "build x", "pid": 1, "gpu": False}), ("begin", {"step": "build y", "pid": 2, "gpu": False}), ("lines", 6, 2))
        self.assertEqual([hold["step"] for hold in powerlog.parse_log(path)["open"]], ["build x", "build y"])

    def test_an_end_closes_the_hold_of_its_own_process_and_a_nested_one_in_turn(self):
        path = self.log_of(("begin", {"step": "outer", "pid": 1, "gpu": False}), ("begin", {"step": "inner", "pid": 1, "gpu": False}), ("end", 1), ("lines", 6, 2))
        self.assertEqual([hold["step"] for hold in powerlog.parse_log(path)["open"]], ["outer"])

    def test_every_hold_of_the_gpu_is_given_with_its_end_and_a_step_of_the_cpu_is_none(self):
        path = self.log_of(("begin", {"step": "first", "pid": 1, "at": "2026-12-20T00:20:00+01:00"}), ("lines", 0, 3), ("end", 1), ("begin", {"step": "build", "pid": 2, "gpu": False}), ("lines", 10, 2),
                           ("begin", {"step": "second", "pid": 3, "campaign": None}), ("end", 3))
        first, second = powerlog.holds(path)
        self.assertEqual(first, {"at": "2026-12-20T00:20:00+01:00", "pid": 1, "step": "first", "campaign": "nano", "job": None, "state": {}, "gpu": True, "ended": "2026-12-20T01:06:00+01:00",
                                 "last_time": self.time_of(4)})  # not a line of the build after it
        self.assertEqual((second["step"], second["campaign"], second["ended"], second["last_time"]), ("second", None, "2026-12-20T01:06:00+01:00", None))

    def test_a_hold_that_was_killed_has_no_end_and_the_time_of_its_own_last_line(self):
        path = self.log_of(("begin", {"step": "killed", "pid": 1, "at": self.time_of(0)}), ("lines", 0, 3), ("begin", {"step": "next", "pid": 1, "at": self.time_of(6)}), ("lines", 6, 2), ("end", 1), ("begin", {"step": "last", "pid": 2}))
        self.assertEqual([(hold["step"], hold["ended"], hold["last_time"]) for hold in powerlog.holds(path)],
                         [("killed", None, self.time_of(4)), ("next", "2026-12-20T01:06:00+01:00", self.time_of(8)), ("last", None, None)])  # the next began 2 s after its last line

    def test_a_step_of_the_cpu_that_began_long_after_a_hold_was_killed_is_not_the_holds(self):
        """A build or a CPU reference writes its figures in the same log, hours after the kill too: the hold ends at its own last line, whatever comes after that step."""
        for what, after in {"nothing": [], "another hold": [("begin", {"step": "next", "pid": 3, "at": self.time_of(700)}), ("lines", 700, 2), ("end", 3)]}.items():
            with self.subTest(after=what):
                path = self.log_of(("begin", {"step": "killed", "pid": 1, "at": self.time_of(0)}), ("lines", 0, 3), ("begin", {"step": "reference", "pid": 2, "gpu": False, "at": self.time_of(600)}), ("lines", 600, 3), ("end", 2),
                                   *after)
                killed, *others = powerlog.holds(path)
                self.assertEqual((killed["step"], killed["ended"], killed["last_time"]), ("killed", None, self.time_of(4)))
                self.assertEqual([(hold["step"], hold["last_time"]) for hold in others], [("next", self.time_of(702))] if after else [])

    def test_a_hold_that_was_killed_before_its_first_line_is_silent_from_its_begin(self):
        path = self.log_of(("begin", {"step": "killed", "pid": 1, "at": self.time_of(0)}), ("begin", {"step": "build", "pid": 2, "gpu": False, "at": self.time_of(600)}), ("lines", 600, 3))
        self.assertEqual([hold["last_time"] for hold in powerlog.holds(path)], [None])

    def test_a_step_of_the_cpu_that_began_within_a_minute_or_was_running_cannot_be_told_from_the_hold(self):
        """What the log does not say: a line has no owner. The longest silence of a hold that lived was 32 s in the first real log, so a step that began up to `SILENT_S` after the last line may have begun beside
        the hold."""
        for seconds, last in ((32, self.time_of(200)), (powerlog.SILENT_S, self.time_of(200)), (powerlog.SILENT_S + 1, self.time_of(4))):
            with self.subTest(began_after=seconds):
                path = self.log_of(("begin", {"step": "killed", "pid": 1, "at": self.time_of(0)}), ("lines", 0, 3), ("begin", {"step": "build", "pid": 2, "gpu": False, "at": self.time_of(4 + seconds)}), ("lines", 200, 1), ("end", 2))
                self.assertEqual([hold["last_time"] for hold in powerlog.holds(path)], [last])
        path = self.log_of(("begin", {"step": "killed", "pid": 1, "at": self.time_of(0)}), ("begin", {"step": "build", "pid": 2, "gpu": False, "at": self.time_of(2)}), ("lines", 0, 300), ("end", 2))
        self.assertEqual([hold["last_time"] for hold in powerlog.holds(path)], [self.time_of(598)])  # the build was running at the kill: the hold ends with it
        for later in (1200, 7200):
            with self.subTest(the_second_began_at=later):
                path = self.log_of(("begin", {"step": "killed", "pid": 1, "at": self.time_of(0)}), ("begin", {"step": "build a", "pid": 2, "gpu": False, "at": self.time_of(2)}), ("lines", 0, 150), ("end", 2),
                                   ("begin", {"step": "build b", "pid": 3, "gpu": False, "at": self.time_of(later)}), ("lines", later, 900), ("end", 3))
                self.assertEqual([hold["last_time"] for hold in powerlog.holds(path)], [self.time_of(298)])  # every later step is asked, not the first one alone: the second began after a silence

    def test_the_lines_of_a_hold_that_ended_stop_at_its_end(self):
        path = self.log_of(("begin", {"step": "first", "pid": 1, "at": self.time_of(0)}), ("lines", 0, 3), ("end", 1), ("begin", {"step": "reference", "pid": 2, "gpu": False, "at": self.time_of(6)}), ("lines", 6, 3), ("end", 2))
        self.assertEqual([hold["last_time"] for hold in powerlog.holds(path)], [self.time_of(4)])

    def test_the_end_of_a_step_of_the_cpu_that_a_hold_made_does_not_end_the_hold(self):
        path = self.log_of(("begin", {"step": "series", "pid": 1}), ("begin", {"step": "build", "pid": 1, "gpu": False}), ("end", 1), ("lines", 6, 1))
        self.assertEqual([(hold["step"], hold["ended"], hold["last_time"]) for hold in powerlog.holds(path)], [("series", None, self.time_of(6))])

    def test_the_line_that_a_power_off_cut_in_two_is_no_line_of_a_hold(self):
        path = self.log_of(("begin", {"step": "series", "pid": 1}), ("lines", 6, 2))
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(self.samples(10, 1)[0][:40])
        self.assertEqual([hold["last_time"] for hold in powerlog.holds(path)], [self.time_of(8)])

    def test_a_file_that_is_no_load_log_has_no_hold(self):
        write(os.path.join(self.power, "12345678.log"), powerlog._marker("begin", {"at": NOW, "pid": 1, "step": "a", "gpu": True}) + "\n")
        self.assertEqual(powerlog.holds(os.path.join(self.power, "12345678.log")), [])
        self.assertEqual(powerlog.holds(os.path.join(self.power, "missing.log")), [])


class ExamineTest(OldBoot):
    def test_a_hold_under_way_in_a_boot_whose_journal_has_no_shutdown_is_a_power_off_with_its_record(self):
        self.old_log(job=os.path.join(self.campaigns, "nano", "jobs", "j12.json"))
        self.job_file(state="failed", exit_code=None, note="the process ended without recording its exit (killed?)")
        found = self.examine()
        self.assertEqual(len(found), 1)
        record = self.offs()[0]
        self.assertEqual(tuple(record), powerlog.OFF_KEYS)
        self.assertEqual((record["verdict"], record["campaign"], record["job"], record["step"], record["boot_id"]), ("power-off", "nano", "j12", "series s3 of nano", OLD))
        self.assertEqual((record["at"], record["at_from"]), ("2026-12-20T01:05:14+01:00", "load log"))
        self.assertEqual(record["load_log"], self.samples(300, 8)[-5:])
        self.assertEqual(record["machine_state"], {**self.STATE})
        self.assertEqual(record["command"], "overgear series run nano s3")
        self.assertIn("no shutdown record in /var/log/wtmp", record["ended"])
        self.assertIn("no shutdown in its last lines", record["ended"])
        self.assertEqual(record["id"], powerlog.short(OLD) + "-1")
        self.assertEqual(found, [record])

    def test_a_boot_that_ended_in_a_shutdown_leaves_no_record_and_is_not_looked_at_again(self):
        self.old_log()
        self.put_wtmp(shutdown=True)
        self.assertEqual(self.examine({OLD: LOGIND_REBOOT}), [])
        self.assertEqual(self.offs(), [])
        self.examine({OLD: CUT_OFF})  # a journal that would say otherwise is not asked: the boot was looked at
        self.assertEqual((self.offs(), self.asked), ([], [OLD]))

    def test_an_orderly_reboot_with_a_job_that_was_killed_by_it_is_no_power_off_and_blocks_nothing(self):
        """The user reboots with a hold or a job that did not unwind in time (the shutdown killed it): its hold has no end and its file says `running`."""
        self.old_log(job=self.job_file())
        self.put_wtmp(shutdown=True)
        self.assertEqual(self.examine({OLD: RELINQUISHED}), [])
        self.assertEqual(self.offs(), [])
        self.assertEqual(powerlog.standing(self.lab)["pending"], [])

    def test_the_shutdown_record_alone_or_the_journal_alone_is_enough_when_the_other_cannot_tell(self):
        self.old_log()
        self.put_wtmp(shutdown=True)
        self.assertEqual(self.examine({OLD: None}), [])  # the journal of the boot is gone, wtmp says it ended on request
        self.old_log(boot=OLDER)
        self.put_wtmp(shutdown=None)
        powerlog._EXAMINED.clear()
        self.assertEqual(self.examine({OLD: None, OLDER: SHUT_DOWN}), [])  # wtmp cannot be read, the journal says it

    def test_a_boot_with_no_shutdown_record_is_a_power_off_when_its_journal_is_gone_too(self):
        """The real case of 2026-12-19 11:30: the journal of that boot is no longer there, wtmp has the boot and the next with nothing between."""
        self.old_log()
        found = self.examine({OLD: None})
        self.assertEqual([record["verdict"] for record in found], ["power-off"])
        self.assertIn("the system journal of that boot cannot be read", found[0]["ended"])

    def test_a_power_off_soon_after_a_boot_that_was_stamped_ahead_is_recorded_and_the_step_waits_for_a_person(self):
        """The boot of the hold began at 00:16:37, after Windows, and its record says 01:16:37; it went off at 01:05, the boot before it had ended in a shutdown, and its journal is gone. The shutdown of the
        boot before was taken for its end: nothing was recorded and the same step began again by itself."""
        self.old_log()
        path = os.path.join(self.root, "var", "log", "wtmp")
        with open(path, "wb") as stream:
            stream.write(b"".join((utmp("boot", "2026-12-19T15:25:00+01:00"), utmp("shutdown", "2026-12-19T23:40:00+01:00"), utmp("boot", "2026-12-20T01:16:37+01:00"), utmp("boot", "2026-12-20T01:07:41+01:00"))))
        self.assertEqual([record["verdict"] for record in self.examine({OLD: None})], ["power-off"])
        self.assertEqual([record["step"] for record in powerlog.standing(self.lab)["pending"]], ["series s3 of nano"])

    def test_signs_that_disagree_and_no_sign_are_an_unknown_stop_that_says_so_and_is_no_power_off(self):
        self.old_log()
        self.put_wtmp(shutdown=True)
        found = self.examine({OLD: CUT_OFF})  # wtmp says it ended on request and its journal has nothing of it
        self.assertEqual([record["verdict"] for record in found], ["unknown"])
        self.assertIn("the machine stopped or was restarted", found[0]["ended"])
        self.assertIn("disagree", found[0]["ended"])
        self.assertNotIn("power-off", found[0]["ended"])
        self.old_log(boot=OLDER)
        self.put_wtmp(shutdown=None)
        powerlog._EXAMINED.clear()
        found = self.examine({OLD: CUT_OFF, OLDER: None})  # no wtmp and no journal
        self.assertEqual([record["verdict"] for record in found], ["unknown"])
        self.assertIn("neither /var/log/wtmp nor the system journal", found[0]["ended"])

    def test_a_journal_with_no_shutdown_is_not_a_power_off_by_itself(self):
        self.old_log()
        self.put_wtmp(shutdown=None)
        self.assertEqual([record["verdict"] for record in self.examine({OLD: CUT_OFF})], ["unknown"])

    def test_a_hold_that_ended_and_a_log_with_none_ask_nothing_of_the_journal(self):
        self.old_log(ended=True)
        self.old_log(boot=OLDER, step=None)
        self.assertEqual(self.examine(), [])
        self.assertEqual(self.asked, [])
        with open(os.path.join(self.power, powerlog.CHECKED_FILE), encoding="utf-8") as stream:
            checked = [json.loads(line) for line in stream.read().splitlines()]
        self.assertEqual(sorted((each["boot_id"], each["verdict"]) for each in checked), sorted([(OLD, "none"), (OLDER, "none")]))

    def test_the_log_of_this_boot_is_not_examined(self):
        self.old_log(boot=BOOT)
        self.assertEqual(self.examine({BOOT: CUT_OFF}), [])
        self.assertEqual(self.asked, [])

    def test_a_job_of_an_old_boot_that_was_under_way_is_a_stop_with_no_step_when_no_hold_was_open(self):
        self.job_file()  # still says running
        found = self.examine()
        self.assertEqual((found[0]["verdict"], found[0]["step"], found[0]["job"], found[0]["campaign"], found[0]["at_from"]), ("power-off", None, "j12", "nano", "journal"))
        self.assertEqual(found[0]["at"], "2026-12-20T01:03:35+01:00")

    def test_a_job_with_no_hold_open_has_the_time_of_the_journal_and_no_figures_of_a_hold_that_had_ended(self):
        """A step that held no GPU (a build, a CPU reference) was under way when the machine went off, and the load log has the lines of a hold that had ended before it (review 8, finding 4)."""
        self.old_log(ended=True)  # a series that ended at 01:06:00, with its lines up to 01:05:14
        self.job_file()  # the job that was running: no hold open
        record = self.examine()[0]
        self.assertEqual((record["step"], record["load_log"], record["at"], record["at_from"]), (None, [], "2026-12-20T01:03:35+01:00", "journal"))

    def test_a_hold_that_went_off_before_its_first_line_has_its_own_begin_for_its_time_and_no_lines_of_the_hold_before(self):
        path = self.old_log(ended=True, lines=8)
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(powerlog._marker("begin", {"at": "2026-12-20T01:06:30+01:00", "pid": 77, "step": "numerics of nano", "campaign": "nano", "job": None, "state": self.STATE, "gpu": True}) + "\n")
        record = self.examine()[0]
        self.assertEqual((record["step"], record["at"], record["at_from"], record["load_log"]), ("numerics of nano", "2026-12-20T01:06:30+01:00", "load log", []))

    def test_two_steps_that_were_open_are_two_records_of_one_power_off_and_each_is_refused_by_its_own_name(self):
        path = self.old_log(step="series s3 of nano")
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(powerlog._marker("begin", {"at": "2026-12-20T01:05:00+01:00", "pid": 78, "step": "build of base variant b1", "campaign": None, "job": None, "state": self.STATE, "gpu": False}) + "\n")
            stream.write("\n".join(self.samples(310, 2)) + "\n")
        found = self.examine()
        self.assertEqual(sorted(record["step"] for record in found), ["build of base variant b1", "series s3 of nano"])
        self.assertEqual({record["boot_id"] for record in found}, {OLD})
        by = {record["step"]: record for record in found}
        self.assertEqual(by["build of base variant b1"]["load_log"], self.samples(310, 2))  # its own lines
        self.assertEqual(by["series s3 of nano"]["load_log"], (self.samples(300, 8) + self.samples(310, 2))[-5:])  # the machine's lines since its begin
        with mock.patch.dict(os.environ):
            os.environ.pop(powerlog.ENV_FLAG, None)
            for step in ("build of base variant b1", "series s3 of nano"):
                with self.assertRaises(powerlog.PowerOffError) as raised:
                    powerlog.guard(step, root=self.root, lab=self.lab, journal=self.journal({}), campaigns=self.campaigns)
                self.assertNotIn("twice", str(raised.exception))
            powerlog.guard("series s4 of nano", root=self.root, lab=self.lab, journal=self.journal({}), campaigns=self.campaigns)

    def test_a_job_of_this_boot_a_finished_job_and_a_job_with_no_boot_id_are_nothing(self):
        self.job_file(job_id="j1", boot=BOOT)  # killed in this boot: the machine stayed up
        self.job_file(job_id="j2", state="done", exit_code=0)
        self.job_file(job_id="j3", state="failed", exit_code=5)
        self.job_file(job_id="j4", boot=None)  # made before the boot id was recorded
        self.job_file(job_id="j5", state="failed", exit_code=None, note="cannot start: x")
        self.assertEqual(self.examine(), [])
        self.assertEqual(self.asked, [])

    def test_a_hold_and_its_job_are_one_record_and_another_job_of_that_boot_is_a_second(self):
        self.old_log(job=self.job_file())
        self.job_file(dossier="other", job_id="j7", argv=("explore-run", "other", "x"))
        records = self.examine()
        self.assertEqual(sorted((each["campaign"], each["job"], each["step"]) for each in records), [("nano", "j12", "series s3 of nano"), ("other", "j7", None)])
        self.assertEqual([each["id"] for each in records], [powerlog.short(OLD) + "-1", powerlog.short(OLD) + "-2"])
        self.assertEqual(self.asked, [OLD])  # one boot is one question to the journal

    def told(self, tails=None) -> list:
        """What an examination tells on the desktop, on a clock that is an hour ahead of Greenwich as that of the log is."""
        self.addCleanup(time.tzset)  # after the environment is the machine's again
        with mock.patch.dict(os.environ, {"TZ": "CET-1"}), mock.patch.object(powerlog.notice, "tell") as tell:
            time.tzset()
            self.examine(tails)
        return [call.args for call in tell.call_args_list]

    def test_a_power_off_is_told_once(self):
        self.old_log(job=self.job_file())
        self.job_file(dossier="other", job_id="j7", argv=("explore-run", "other", "x"))
        self.assertEqual(self.told(), [("overgear", "Il PC si è spento da solo il 20/12 alle 01:05, mentre overgear lavorava.")])
        self.assertEqual([record["at"][11:16] for record in self.offs()], ["01:05", "01:03"])  # two records of one stop: the later time is the nearer to it
        powerlog._EXAMINED.clear()  # another process
        self.assertEqual(self.told(), [])

    def test_a_power_off_with_only_a_job_and_no_journal_tells_no_hour(self):
        """A job with no hold and no journal gives only its start (`at_from` `job record`), which is not when the PC went off: the notice has no hour."""
        self.job_file()  # no hold open, started 01:00
        self.assertEqual(self.told({}), [("overgear", "Il PC si è spento da solo, mentre overgear lavorava.")])

    def test_a_shutdown_tells_nothing(self):
        self.old_log()
        self.put_wtmp(shutdown=True)
        self.assertEqual(self.told({OLD: LOGIND_REBOOT}), [])
        self.old_log(boot=OLDER)
        self.put_wtmp(shutdown=None)
        powerlog._EXAMINED.clear()
        self.assertEqual(self.told({OLDER: None}), [])  # nor does a stop that nothing says the kind of
        self.assertEqual([record["verdict"] for record in self.offs()], ["unknown"])

    def test_a_power_off_of_today_has_no_date_and_one_with_no_time_no_hour(self):
        self.old_log()
        with mock.patch.object(powerlog, "_now", return_value=NOW):
            self.assertEqual(self.told(), [("overgear", "Il PC si è spento da solo alle 01:05, mentre overgear lavorava.")])
        with open(self.old_log(boot=OLDER, ended=True), "a", encoding="utf-8") as stream:  # a hold with no line yet, whose begin says no time
            stream.write(powerlog._marker("begin", {"at": "?", "pid": 77, "step": "numerics of nano", "campaign": "nano", "job": None, "state": self.STATE, "gpu": True}) + "\n")
        powerlog._EXAMINED.clear()
        self.assertEqual(self.told({OLDER: None}), [("overgear", "Il PC si è spento da solo, mentre overgear lavorava.")])

    def test_every_kind_of_dossier_has_job_files(self):
        dossiers = [os.path.join("duels", "t9"), os.path.join("lab", "mend")]
        dossiers += [os.path.join("lab", kind, name) for kind, name in (("batches", "b1"), ("bumps", "p2"), ("finds", "f3"), ("upgrades", "u4"), ("brains", "r5"))]
        for number, dossier in enumerate(dossiers):
            self.job_file(dossier=dossier, job_id="j%d" % number)
        self.job_file(dossier=os.path.join("lab", "code", "c6"), job_id="j9")  # a code job is no dossier: it has no job file of its own
        self.assertEqual(sorted(each["campaign"] for each in self.examine()), ["b1", "f3", "mend", "p2", "r5", "t9", "u4"])
        self.assertEqual(len(paths.job_files(self.campaigns)), len(dossiers))

    def test_the_job_files_are_found_under_a_root_with_the_signs_of_a_pattern(self):
        root = os.path.join(self.campaigns, "a[1]*")
        os.makedirs(os.path.join(root, "nano", "jobs"))
        with open(os.path.join(root, "nano", "jobs", "j1.json"), "w") as stream:
            stream.write("{}")
        self.assertEqual(paths.job_files(root), [os.path.join(root, "nano", "jobs", "j1.json")])

    def test_a_foreground_hold_has_no_job_and_a_record_all_the_same(self):
        self.old_log(job=None)
        record = self.examine()[0]
        self.assertEqual((record["job"], record["job_file"], record["campaign"], record["step"]), (None, None, "nano", "series s3 of nano"))

    def test_the_examination_is_made_once_a_process_and_once_for_ever_in_the_files(self):
        self.old_log()
        self.assertEqual(len(self.examine()), 1)
        self.assertEqual(self.examine(), [])
        powerlog._EXAMINED.clear()
        self.assertEqual(self.examine(), [])  # in another process: CHECKED.jsonl says so
        self.assertEqual(len(self.offs()), 1)
        self.assertEqual(self.asked, [OLD])

    def test_two_old_boots_are_two_questions_and_two_records_with_their_own_figures(self):
        self.old_log()
        self.old_log(boot=OLDER, step="numerics of nano", lines=4)
        found = self.examine({OLD: CUT_OFF, OLDER: CUT_OFF})
        self.assertEqual(sorted(each["step"] for each in found), ["numerics of nano", "series s3 of nano"])
        self.assertEqual(sorted(self.asked), sorted([OLD, OLDER]))

    def test_nothing_is_examined_when_the_log_is_switched_off(self):
        self.old_log()
        with mock.patch.object(powerlog, "ACTIVE", False):
            self.assertEqual(self.examine(), [])
        self.assertEqual(self.offs(), [])


class Recorded(OldBoot):
    """Records of `OFF.jsonl` made by hand, and the guard as a command asks it."""

    def guard(self, step="series s3 of nano", consume=False, flag=False):
        env = {powerlog.ENV_FLAG: "1"} if flag else {}
        with mock.patch.dict(os.environ, env, clear=False):
            if not flag:
                os.environ.pop(powerlog.ENV_FLAG, None)
            return powerlog.guard(step, consume=consume, root=self.root, lab=self.lab, journal=self.journal({OLD: CUT_OFF, OLDER: CUT_OFF}), campaigns=self.campaigns)

    def record(self, at: str, boot: str, step: str | None = "series s3 of nano", verdict: str = "power-off", number: int = 1) -> dict:
        item = {"id": "%s-%d" % (powerlog.short(boot), number), "at": at, "at_from": "load log", "found": at, "boot_id": boot, "verdict": verdict, "campaign": "nano", "job": "j12",
                "job_file": None, "command": "overgear series run nano s3", "step": step, "ended": "the system journal of that boot has no shutdown in its last lines",
                "load_log": self.samples(300, 5), "machine_state": self.STATE}
        write(os.path.join(self.power, powerlog.OFF_FILE), json.dumps(item) + "\n", "a")
        return item


class GuardTest(Recorded):
    """What a record of a power-off changes: the step is not started again, a second power-off in a day stops every step, and a person's flag lets one start go."""

    def test_the_step_that_was_under_way_is_not_started_again_and_the_sentence_says_what_happened_the_figures_and_the_flag(self):
        self.record("2026-12-20T01:05:35+01:00", OLD)
        with self.assertRaises(powerlog.PowerOffError) as raised:
            self.guard()
        text = str(raised.exception)
        for part in ("2026-12-20T01:05:35", "series s3 of nano", "job j12 of nano", "no shutdown", "card 170 W", "CPU 96 C", "--after-power-off", os.path.join(self.power, "OFF.jsonl")):
            self.assertIn(part, text)
        for word in ("power supply", "PSU", "power delivery"):
            self.assertNotIn(word.lower(), text.replace(self.tmp, "").lower())  # nothing says what the cause is: nobody knows (the folder's random name can have "psu")

    def test_another_step_is_given_its_hold_and_the_record_stays_for_the_one_that_was_stopped(self):
        self.record("2026-12-20T01:05:35+01:00", OLD)
        self.guard("series s4 of nano")
        self.guard("batch b1")
        with self.assertRaises(powerlog.PowerOffError):
            self.guard("series s3 of nano")

    def test_a_stop_that_is_unknown_blocks_nothing(self):
        self.record("2026-12-20T01:05:35+01:00", OLD, verdict="unknown")
        self.record("2026-12-20T01:15:35+01:00", OLDER, verdict="unknown")
        self.guard()

    def test_a_record_with_no_step_blocks_no_step(self):
        self.record("2026-12-20T01:05:35+01:00", OLD, step=None)
        self.guard()

    def test_the_flag_lets_one_start_go_and_only_a_hold_that_begins_writes_the_word_down(self):
        self.record("2026-12-20T01:05:35+01:00", OLD)
        self.guard(flag=True)  # the guard that comes before the launcher is asked
        self.assertFalse(os.path.exists(os.path.join(self.power, powerlog.AFTER_FILE)))
        with self.assertRaises(powerlog.PowerOffError):
            self.guard()  # the word was not used: the next command without it is stopped
        self.guard(consume=True, flag=True)  # the hold begins
        with open(os.path.join(self.power, powerlog.AFTER_FILE), encoding="utf-8") as stream:
            [ack] = [json.loads(line) for line in stream.read().splitlines()]
        self.assertEqual((ack["clears"], ack["step"]), ([powerlog.short(OLD) + "-1"], "series s3 of nano"))
        self.guard()  # one start was let go: the step is a step like another until it goes off again

    def test_the_flag_given_to_another_step_lets_nothing_go_and_writes_nothing(self):
        self.record("2026-12-20T01:05:35+01:00", OLD)
        self.guard("series s4 of nano", consume=True, flag=True)
        self.assertFalse(os.path.exists(os.path.join(self.power, powerlog.AFTER_FILE)))
        with self.assertRaises(powerlog.PowerOffError):
            self.guard()

    def test_a_second_power_off_within_a_day_stops_every_step_until_the_flag_and_names_both(self):
        self.record("2026-12-19T22:33:35+01:00", OLDER, step="numerics of nano")
        self.record("2026-12-20T01:05:35+01:00", OLD)
        for step in ("series s3 of nano", "batch b1", "overgear machine"):
            with self.assertRaises(powerlog.PowerOffError) as raised:
                self.guard(step)
            self.assertIn("twice within 24 hours", str(raised.exception))
            self.assertIn("2026-12-19T22:33:35", str(raised.exception))
            self.assertIn("2026-12-20T01:05:35", str(raised.exception))
        self.guard("batch b1", consume=True, flag=True)
        self.guard("batch b1")  # both records are let go by the word
        self.guard("series s3 of nano")

    def test_two_power_offs_in_a_day_are_told_to_who_asks(self):
        """A program that means to pass the flag for one power-off asks first whether there were two: the flag lets both go."""
        older = self.record("2026-12-19T22:33:35+01:00", OLDER, step="numerics of nano")
        self.assertIsNone(powerlog.repeated(self.lab))
        newer = self.record("2026-12-20T01:05:35+01:00", OLD)
        self.assertEqual(powerlog.repeated(self.lab), (older, newer))
        with mock.patch.object(powerlog.paths, "lab_root", return_value=self.lab):
            self.assertEqual(powerlog.repeated(), (older, newer))  # the lab's own, when none is named
        self.guard(consume=True, flag=True)
        self.assertIsNone(powerlog.repeated(self.lab))  # a person let both go

    def test_two_power_offs_more_than_a_day_apart_stop_only_the_step_that_went_off(self):
        self.record("2026-12-18T22:33:35+01:00", OLDER, step="numerics of nano")
        self.record("2026-12-20T01:05:35+01:00", OLD)
        self.guard("batch b1")
        with self.assertRaises(powerlog.PowerOffError):
            self.guard("series s3 of nano")

    def test_the_records_of_one_boot_are_one_power_off_and_stop_no_step_that_was_not_under_way(self):
        """A hold and a second job that the same boot had under way are two records of one power-off (review 8, finding 3): not "twice within a day"."""
        self.old_log(job=self.job_file())
        self.job_file(dossier="other", job_id="j7", argv=("explore-run", "other", "x"))
        self.guard("batch b1")  # the guard looks at the old boot, writes its two records and gives the hold
        self.assertEqual(len(self.offs()), 2)
        self.guard("series s4 of nano")
        with self.assertRaises(powerlog.PowerOffError) as raised:
            self.guard("series s3 of nano")  # the step that was under way is stopped, as one power-off
        self.assertNotIn("twice", str(raised.exception))

    def test_two_records_of_one_boot_made_by_hand_are_not_a_pair_but_one_of_another_boot_is(self):
        self.record("2026-12-20T01:05:14+01:00", OLD)
        self.record("2026-12-20T01:05:14+01:00", OLD, step=None, number=2)
        self.guard("batch b1")
        self.record("2026-12-20T09:00:00+01:00", OLDER)
        with self.assertRaises(powerlog.PowerOffError) as raised:
            self.guard("batch b1")
        self.assertIn("twice within 24 hours", str(raised.exception))

    def test_a_power_off_after_a_flag_is_a_new_record_and_waits_for_the_flag_again(self):
        self.record("2026-12-20T01:05:35+01:00", OLD)
        self.guard(consume=True, flag=True)
        self.record("2026-12-20T09:00:00+01:00", OLDER, number=1)
        with self.assertRaises(powerlog.PowerOffError):
            self.guard("batch b1")  # within a day of the first: every step

    def test_the_guard_reads_the_old_boot_itself_and_the_first_command_after_the_boot_is_the_one_that_sees_it(self):
        self.old_log(job=None)
        with self.assertRaises(powerlog.PowerOffError):
            self.guard()
        self.assertEqual(len(self.offs()), 1)

    def test_a_hold_that_is_refused_writes_no_load_log_and_asks_for_no_lock(self):
        self.record("2026-12-20T01:05:35+01:00", OLD)
        with self.assertRaises(powerlog.PowerOffError):
            with powerlog.watching("series s3 of nano", "nano", note=print, root=self.root, lab=self.lab, period=60):
                self.fail("the body ran")
        self.assertFalse(os.path.exists(self.log_path()))

    def test_a_hold_of_the_stopped_step_that_a_person_let_go_runs_and_clears_the_record(self):
        self.record("2026-12-20T01:05:35+01:00", OLD)
        with mock.patch.dict(os.environ, {powerlog.ENV_FLAG: "1"}):
            with powerlog.watching("series s3 of nano", "nano", note=print, root=self.root, lab=self.lab, period=60):
                pass
        self.guard()

    def test_the_guard_does_nothing_when_the_log_is_switched_off(self):
        self.record("2026-12-20T01:05:35+01:00", OLD)
        self.boot_without_overdrive()
        with mock.patch.object(powerlog, "ACTIVE", False):
            self.guard()

    CLOCKS = "sys/class/drm/card1/device/pp_od_clk_voltage"

    def boot_without_overdrive(self) -> str:
        """The limit of the card's clock is installed on the fake machine and is not in force, as after a boot without the kernel parameter: the sentence that says so."""
        self.put("etc/firemine/gpu-stability.conf", 'LEVERS="gfxoff runpm profile clock=2500"\n')
        return limits.sentence(self.root)

    def test_no_step_takes_the_card_while_a_limit_is_missing(self):
        lacking = self.boot_without_overdrive()
        self.assertIn("Il limite di 2500 MHz della scheda video, messo contro gli spegnimenti, non è attivo", lacking)
        for step in ("series s3 of nano", "batch b1"):
            with self.assertRaises(powerlog.LimitsError) as raised:
                self.guard(step)
            self.assertEqual(str(raised.exception), lacking)
        with self.assertRaises(powerlog.LimitsError):
            with powerlog.watching("build of x", "nano", note=print, root=self.root, lab=self.lab, period=60, gpu=False):  # hours of every core are what the PC went off under too
                self.fail("the body ran")
        self.put(self.CLOCKS, "OD_SCLK:\n0: 500Mhz\n1: 2500Mhz\n")
        self.guard()  # the next boot has it again

    def test_the_flag_of_a_power_off_does_not_let_a_missing_limit_go(self):
        self.record("2026-12-20T01:05:35+01:00", OLD)
        lacking = self.boot_without_overdrive()
        with self.assertRaises(powerlog.LimitsError) as raised:
            self.guard(consume=True, flag=True)
        self.assertEqual(str(raised.exception), lacking)
        self.assertFalse(os.path.exists(os.path.join(self.power, powerlog.AFTER_FILE)))
        self.put(self.CLOCKS, "OD_SCLK:\n0: 500Mhz\n1: 2500Mhz\n")
        self.guard(consume=True, flag=True)  # the word was not spent: it still lets the one start go
        self.assertTrue(os.path.exists(os.path.join(self.power, powerlog.AFTER_FILE)))

    def test_a_power_off_is_recorded_also_while_a_limit_is_missing(self):
        self.old_log(job=None)
        self.boot_without_overdrive()
        with self.assertRaises(powerlog.LimitsError):
            self.guard("batch b1")
        self.assertEqual([record["step"] for record in self.offs()], ["series s3 of nano"])

    def test_a_limit_that_nobody_can_read_stops_nothing(self):
        self.boot_without_overdrive()
        os.makedirs(os.path.join(self.root, self.CLOCKS))  # there, and the read answers with an error, as that of a card that sleeps does
        self.guard()


class ReportTest(Recorded):
    def test_nothing_seen_is_said(self):
        self.assertEqual(powerlog.report(self.lab, root=self.root, journal=self.journal({}), campaigns=self.campaigns), ["power-offs: none seen (%s)" % os.path.join(self.power, "OFF.jsonl")])

    def test_the_list_says_each_stop_with_its_step_its_figures_and_whether_a_person_let_it_go(self):
        self.record("2026-12-19T22:33:35+01:00", OLDER, step="numerics of nano")
        self.record("2026-12-20T01:05:35+01:00", OLD)
        self.record("2026-12-20T02:00:00+01:00", "aaaaaaaa-0000-4000-8000-000000000000", step=None, verdict="unknown")
        write(os.path.join(self.power, powerlog.AFTER_FILE), json.dumps({"at": "2026-12-20T08:00:00+01:00", "step": "numerics of nano", "clears": [powerlog.short(OLDER) + "-1"]}) + "\n")
        text = "\n".join(powerlog.report(self.lab, root=self.root, journal=self.journal({}), campaigns=self.campaigns))
        for part in ("2026-12-19T22:33:35", "numerics of nano", "let go at 2026-12-20T08:00:00", "2026-12-20T01:05:35", "series s3 of nano", "waits for a person", "card 170 W", "unknown",
                     "the machine stopped or was restarted", "--after-power-off"):
            self.assertIn(part, text)
        self.assertNotIn("power supply", text.lower())

    def test_the_list_is_empty_when_the_log_is_switched_off(self):
        with mock.patch.object(powerlog, "ACTIVE", False):
            self.assertEqual(powerlog.report(self.lab, root=self.root, journal=self.journal({}), campaigns=self.campaigns), [])


if __name__ == "__main__":
    unittest.main()
