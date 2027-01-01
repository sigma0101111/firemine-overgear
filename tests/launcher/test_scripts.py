"""scripts/firemine-open: it opens the Control Center and starts the launcher first when none answers.

The script runs for real with fake `curl`, `systemctl`, `setsid` and `xdg-open` first on PATH that append their arguments to a log: nothing is started, no browser opens, and
`HOME` and the state directory are a temporary one. When nobody answers it runs the `scripts/firemine-rescue` of this checkout, for real too, which would take commits of it back: so the fake `systemctl` never
says that the service has failed, and the port, which that program asks by itself, is one of the tests where nobody listens (what it does is in test_rescue.py)."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from . import helpers, ports

REPO = Path(__file__).resolve().parents[2]
OPEN = REPO / "scripts" / "firemine-open"

# One program under every name: it logs [name, *argv] and answers as the case says (`FAKE_ANSWERS`: name or "name argv0" to its exit code).
FAKE = r'''#!/usr/bin/env python3
import json, os, sys

name = os.path.basename(sys.argv[0])
argv = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps([name, *argv]) + "\n")
answers = json.loads(os.environ.get("FAKE_ANSWERS", "{}"))
if name == "curl":  # the launcher answers from the call number FAKE_UP_AT on (1: always)
    marker = os.environ["FAKE_LOG"] + ".curl"
    count = int(open(marker).read()) + 1 if os.path.exists(marker) else 1
    open(marker, "w").write(str(count))
    sys.exit(0 if count >= int(os.environ.get("FAKE_UP_AT", "1")) else 7)
key = " ".join([name, *argv[:2]])
sys.exit(answers.get(key, answers.get(name, 0)))
'''


class FiremineOpenTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        for name in ("curl", "systemctl", "setsid", "xdg-open"):
            path = self.bin / name
            path.write_text(FAKE)
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        (self.bin / "sleep").write_text("#!/bin/sh\n")  # the ten seconds that the script gives the launcher
        (self.bin / "sleep").chmod(0o755)
        self.log = self.tmp / "calls.log"

    def run_script(self, answers: dict | None = None, up_at: int = 1, starts: bool = False, script: Path = OPEN, said: str = "") -> list:
        """The calls that the script made, in order, as [name, *argv]. With `starts` once the launcher's start is logged too: the script starts it in the
        background (`setsid ... &`) and may end before the fake `setsid`, a Python program, has written its line on a loaded machine. `said` is in what it wrote as an error, "" for nothing."""
        env = {**os.environ, "PATH": "%s:%s" % (self.bin, os.environ["PATH"]), "HOME": str(self.tmp), "XDG_STATE_HOME": str(self.tmp / "state"), "FIREMINE_PORT": str(ports.port_base("other")),
               "FAKE_LOG": str(self.log), "FAKE_ANSWERS": json.dumps(answers or {}), "FAKE_UP_AT": str(up_at)}
        done = subprocess.run([str(script)], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=helpers.patient(60))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertRegex(done.stderr, re.escape(said) if said else r"\A\Z")
        if starts:
            self.assertTrue(helpers.wait_until(lambda: self.log.exists() and '["setsid"' in self.log.read_text(), 10))
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    @staticmethod
    def names(calls: list) -> list:
        return [call[0] for call in calls]

    def test_a_launcher_that_answers_is_not_started_again(self):
        calls = self.run_script()
        self.assertEqual(self.names(calls), ["curl", "xdg-open"])

    def test_with_the_user_service_installed_the_service_starts_the_launcher_and_the_script_starts_nothing_itself(self):
        """The service restarts on failure and at boot, and has the environment of the unit: a launcher that the desktop icon started has the environment of the icon."""
        calls = self.run_script(up_at=2)  # the first look finds nobody, the one after the start finds the launcher
        self.assertIn(["systemctl", "--user", "cat", "firemine-serve.service"], calls)
        self.assertIn(["systemctl", "--user", "start", "firemine-serve"], calls)
        self.assertNotIn("setsid", self.names(calls))
        self.assertEqual(self.names(calls)[-1], "xdg-open")

    def test_without_the_service_the_script_starts_the_launcher_as_it_always_did(self):
        calls = self.run_script({"systemctl": 1}, up_at=2, starts=True)
        self.assertNotIn(["systemctl", "--user", "start", "firemine-serve"], calls)
        started = [call for call in calls if call[0] == "setsid"]
        self.assertEqual(len(started), 1)
        self.assertEqual(started[0][1:], ["nohup", str(REPO / "scripts" / "firemine"), "serve"])
        self.assertTrue((self.tmp / "state" / "firemine" / "serve.log").exists())

    def test_a_service_that_does_not_start_is_not_the_end_of_it(self):
        calls = self.run_script({"systemctl --user start": 1}, up_at=2, starts=True)
        self.assertIn(["systemctl", "--user", "start", "firemine-serve"], calls)
        self.assertEqual(self.names(calls).count("setsid"), 1)
        self.assertEqual([name for name in self.names(calls) if name != "setsid"][-1], "xdg-open")  # the start runs in the background

    NEVER = 1000  # a look that the script does not come to

    def asked(self, calls: list) -> list:
        """The places of the calls in which the rescue asks for the state of the service."""
        return [place for place, call in enumerate(calls) if call[:4] == ["systemctl", "--user", "show", "firemine-serve.service"]]

    def test_the_icon_asks_the_rescue_when_nobody_answers(self):
        """The icon that he presses when the page does not connect is the remedy too. The page opens after it, as it always did."""
        self.assertEqual(self.asked(self.run_script(up_at=2)), [])  # the launcher answers once it is started
        self.log.unlink()
        calls = self.run_script(up_at=self.NEVER)
        names = self.names(calls)
        [asked] = self.asked(calls)
        self.assertGreater(asked, max(place for place, name in enumerate(names) if name == "curl"))
        self.assertEqual(names[asked:], ["systemctl", "xdg-open"])
        self.assertFalse((self.tmp / "state" / "firemine" / "answered.json").exists())

    def test_the_page_opens_also_when_the_rescue_cannot_run(self):
        copy = self.tmp / "scripts" / "firemine-open"  # with no `firemine-rescue` beside it
        copy.parent.mkdir()
        shutil.copy(OPEN, copy)
        self.assertEqual(self.names(self.run_script(up_at=self.NEVER, script=copy, said="firemine-rescue"))[-1], "xdg-open")


if __name__ == "__main__":
    unittest.main()
