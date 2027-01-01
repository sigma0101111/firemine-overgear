"""`overgear.confine`: the user's programs on one half of the processors while an arm runs. A made-up `systemctl` writes down what it is asked, and a made-up folder stands for the control groups: nothing
here touches a real unit."""

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from overgear import confine, gate


class ConfineTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch, self.calls = scratch.name, os.path.join(scratch.name, "calls")
        self.groups = os.path.join(self.scratch, "app.slice")
        tool = os.path.join(self.scratch, "bin", "systemctl")
        os.makedirs(os.path.dirname(tool))
        with open(tool, "w", encoding="utf-8") as stream:
            stream.write("#!/bin/bash\necho \"$*\" >> %s\n[[ $4 != *refused* ]] || { echo 'Access denied' >&2; exit 1; }\n" % self.calls)
        os.chmod(tool, os.stat(tool).st_mode | stat.S_IXUSR)
        env = mock.patch.dict(os.environ, {"PATH": os.path.dirname(tool) + os.pathsep + os.environ["PATH"], "XDG_CACHE_HOME": os.path.join(self.scratch, "cache")})
        env.start()
        self.addCleanup(env.stop)
        self.notes: list = []

    def group(self, name: str, cpus: str = "") -> None:
        os.makedirs(os.path.join(self.groups, name))
        with open(os.path.join(self.groups, name, "cpuset.cpus"), "w", encoding="utf-8") as stream:
            stream.write(cpus + "\n")

    def machine(self, dies: list) -> str:
        """A root whose processors share their last-level cache as `dies` says: `[range, ...]`, in the words of the kernel."""
        root = os.path.join(self.scratch, "root%d" % len(dies))
        for words, cpus in dies:
            for cpu in cpus:
                os.makedirs(os.path.join(root, "sys/devices/system/cpu/cpu%d/cache/index3" % cpu))
                with open(os.path.join(root, "sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list" % cpu), "w", encoding="utf-8") as stream:
                    stream.write(words + "\n")
        return root

    def asked(self) -> list:
        try:
            with open(self.calls, encoding="utf-8") as stream:
                return [line.removeprefix("--user set-property --runtime ").rstrip("\n") for line in stream]
        except FileNotFoundError:
            return []

    def freed(self, unit: str) -> list:
        """What gives the processors back: a set of all of them, which reaches the processes, and then none. With none alone the kernel leaves every process of the unit where it was."""
        with open("/sys/devices/system/cpu/online", encoding="utf-8") as stream:
            return ["%s AllowedCPUs=%s" % (unit, stream.read().strip()), "%s AllowedCPUs=" % unit]

    def on_two_dies(self):
        """`confined` with this test's groups, seen from a program that is in none of them, on a machine of two dies."""
        listed = confine.programs
        return mock.patch.multiple(confine, other_half=lambda: "8-15,24-31", programs=lambda: listed(self.groups, "/user.slice/app.slice/overgear-x-j1-1.scope"))

    def test_the_half_is_the_last_of_the_dies_and_there_is_none_with_one_die(self):
        ryzen = [("0-7,16-23", [*range(8), *range(16, 24)]), ("8-15,24-31", [*range(8, 16), *range(24, 32)])]
        self.assertEqual(confine.other_half(self.machine(ryzen)), "8-15,24-31")
        self.assertIsNone(confine.other_half(self.machine(ryzen[:1])))
        self.assertIsNone(confine.other_half(os.path.join(self.scratch, "nothing")))
        self.assertEqual(confine.other_half(self.machine([("%d-%d" % (at, at + 3), range(at, at + 4)) for at in (0, 4, 8)])), "8-11")  # a third, for two thirds are more than a half

    def test_every_program_of_the_desktop_is_confined_for_the_time_of_the_arm_and_then_free(self):
        for name in ("app-code-12.scope", "app-firefox-13.scope", "cosmic-osd.scope", "overgear-x-j1-1.scope", "app-org.gnome.x@1.service"):
            self.group(name)
        with self.on_two_dies(), confine.confined(self.notes.append) as units:
            self.assertEqual(units, ["app-code-12.scope", "app-firefox-13.scope"])
            self.assertEqual(self.asked(), ["app-code-12.scope AllowedCPUs=8-15,24-31", "app-firefox-13.scope AllowedCPUs=8-15,24-31"])
        self.assertEqual(self.asked()[2:], [*self.freed("app-code-12.scope"), *self.freed("app-firefox-13.scope")])
        self.assertFalse(os.path.exists(confine._record()))
        self.assertEqual(self.notes, ["kept on the processors 8-15,24-31 while the arm runs: app-code-12.scope, app-firefox-13.scope"])

    def test_the_group_of_this_process_and_one_with_a_cpu_set_are_left_alone(self):
        self.group("app-term-1.scope")
        self.group("app-game-2.scope", "0-3")
        self.group("app-code-3.scope")
        self.assertEqual(confine.programs(self.groups, "/user.slice/user@1000.service/app.slice/app-term-1.scope/below"), ["app-code-3.scope"])

    def test_the_processors_come_back_when_the_arm_raises_or_is_told_to_stop(self):
        self.group("app-code-12.scope")
        for error in (gate.GateError("the card"), SystemExit(143)):
            with self.on_two_dies(), self.assertRaises(type(error)), confine.confined(self.notes.append):
                raise error
        self.assertEqual(self.asked(), ["app-code-12.scope AllowedCPUs=8-15,24-31", *self.freed("app-code-12.scope")] * 2)

    def test_what_a_killed_arm_confined_is_given_back_by_whoever_looks_next(self):
        gone = subprocess.Popen([sys.executable, "-c", ""])
        gone.wait()
        os.makedirs(os.path.dirname(confine._record()), exist_ok=True)

        def record(pid: int, start: int) -> None:
            with open(confine._record(), "w", encoding="utf-8") as stream:
                json.dump({"pid": pid, "pid_start": start, "units": ["app-code-12.scope"], "cpus": "8-15"}, stream)

        record(os.getpid(), gate.start_ticks(os.getpid()))
        self.assertEqual(confine.give_back(), [])  # its process runs: the arm is under way
        self.assertEqual(self.asked(), [])
        for pid, start in ((gone.pid, 1), (os.getpid(), 1)):  # the second: its number is another process now
            record(pid, start)
            self.assertEqual(confine.give_back(), ["app-code-12.scope"])
            self.assertFalse(os.path.exists(confine._record()))
        self.assertEqual(self.asked(), self.freed("app-code-12.scope") * 2)

    def test_a_refusal_is_said_and_the_arm_runs(self):
        self.group("app-refused-1.scope")
        with self.on_two_dies(), confine.confined(self.notes.append) as units:
            self.assertEqual(units, [])
        self.assertEqual(self.notes, ["app-refused-1.scope cannot be kept off the engine's processors: Access denied"])
        self.assertFalse(os.path.exists(confine._record()))

    def test_nothing_is_done_on_a_made_up_machine_or_with_nothing_to_confine(self):
        with self.on_two_dies():
            with confine.confined(self.notes.append):
                pass
            self.group("app-code-12.scope")
            with confine.confined(self.notes.append, root=self.scratch) as units:
                self.assertEqual(units, [])
        self.assertEqual((self.asked(), self.notes), ([], []))


class WholeProcessorTest(unittest.TestCase):
    def test_a_command_that_a_confined_program_starts_has_every_processor(self):
        """A job is in a control group of its own, but it inherits the processors of the terminal that started it: the engine of the series s4 of ds41-iq1s (2026-12-31) ran on half of them, at 4.2 tok/s in place of 10.7."""
        every = sorted(os.sched_getaffinity(0))
        if len(every) < 2:
            self.skipTest("one processor")
        script = "import os, sys; os.sched_setaffinity(0, {%d}); from overgear import cli; cli.main([]); print(sorted(os.sched_getaffinity(0)), file=sys.stderr)" % every[0]
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(json.loads(done.stderr), every)


if __name__ == "__main__":
    unittest.main()
