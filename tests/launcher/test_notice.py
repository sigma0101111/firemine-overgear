"""Tests of `firemine.notice`: a notice is shown on the desktop, or kept until it can be.

`notify-send` is a program that the test writes, in the only folder of the path: the machine's own is never reached. The program is a real process, on a machine that may have a load of 60, so
only the test of one that hangs has a short time for it."""
from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import sys
import tempfile
import threading
import unittest
from datetime import datetime
from unittest import mock

from firemine import cli, notice
from firemine.jsonstore import JsonStore

from .helpers import wait_until

# Writes its words as a line of JSON in `calls`, then does what the test asks.
PROGRAM = """#!%s -IS
import json, sys, time
with open(%r, "a") as calls:
    calls.write(json.dumps(sys.argv[1:]) + "\\n")
%s
"""


class NoticeTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = scratch.name
        self.bin, self.calls = os.path.join(self.scratch, "bin"), os.path.join(self.scratch, "calls")
        self.state = os.path.join(self.scratch, "state")  # not there yet
        self.file = os.path.join(self.state, "notices.json")
        os.mkdir(self.bin)
        for patch in (mock.patch.dict(os.environ, {"PATH": self.bin}), mock.patch.object(notice, "TIMEOUT_S", 600.0)):
            patch.start()
            self.addCleanup(patch.stop)
        del os.environ["FIREMINE_NOTICES"]  # the switch of tests/launcher/__init__.py, which the end of the patch puts back

    def program(self, does: str = "sys.exit(0)") -> None:
        """Put a `notify-send` that does `does` on the path, in the place of the one that is there."""
        path = os.path.join(self.bin, "notify-send")
        with open(path + ".new", "w", encoding="utf-8") as stream:
            stream.write(PROGRAM % (sys.executable, self.calls, does))
        os.chmod(path + ".new", 0o755)
        os.replace(path + ".new", path)

    def shown(self) -> list:
        """The words of each start of the program."""
        if not os.path.exists(self.calls):
            return []
        with open(self.calls, encoding="utf-8") as stream:
            return [json.loads(line) for line in stream.read().splitlines()]

    def store(self) -> JsonStore:
        return JsonStore(self.file, 1, {"notices": []})

    def kept(self) -> list:
        return self.store().read()["notices"]

    def keep(self, count: int) -> None:
        """`count` notices are kept, one an hour from 01:05."""
        with self.store().update() as data:
            data["notices"] = [{"at": "2026-12-22T%02d:05:09+01:00" % hour, "title": "overgear", "text": "fine %d" % hour} for hour in range(1, count + 1)]

    def test_the_text_is_one_word_of_the_command(self):
        self.program()
        self.assertIs(notice.tell("overgear", "a; rm -rf ~", self.state), True)
        self.assertEqual(self.shown(), [["--app-name=firemine", "--", "overgear", "a; rm -rf ~"]])
        self.assertFalse(os.path.exists(self.file))

    def test_a_missing_a_failing_and_a_hanging_program_keep_the_notice(self):
        for name, does, seconds in (("missing", None, 600.0), ("failing", "sys.exit(1)", 600.0), ("hanging", "time.sleep(600)", 0.2)):
            with self.subTest(name), mock.patch.object(notice, "TIMEOUT_S", seconds):
                if does is not None:
                    self.program(does)
                self.assertIs(notice.tell("overgear", name, self.state), False)
                [kept] = self.kept()
                self.assertEqual(kept, {"at": kept["at"], "title": "overgear", "text": name})
                self.assertIsNotNone(datetime.fromisoformat(kept["at"]).tzinfo)
                os.remove(self.file)

    def test_what_was_kept_is_shown_as_one_notice(self):
        self.program()
        self.keep(7)
        self.assertIs(notice.deliver(self.state), True)
        text = "03:05 fine 3\n04:05 fine 4\n05:05 fine 5\n06:05 fine 6\n07:05 fine 7\ne altri 2"
        self.assertEqual(self.shown(), [["--app-name=firemine", "--", "firemine: mentre non c'eri", text]])
        self.assertEqual(self.kept(), [])
        self.assertIs(notice.deliver(self.state), False)  # nothing is kept: nothing is started
        self.assertEqual(len(self.shown()), 1)

    def test_five_that_were_kept_are_all_there_is_to_say(self):
        self.program()
        self.keep(5)
        self.assertIs(notice.deliver(self.state), True)
        self.assertEqual(self.shown()[0][-1].splitlines(), ["0%d:05 fine %d" % (hour, hour) for hour in range(1, 6)])

    def test_a_delivery_that_fails_keeps_everything(self):
        self.program("sys.exit(1)")
        self.keep(7)
        before = self.kept()
        self.assertIs(notice.deliver(self.state), False)
        self.assertEqual(len(self.shown()), 1)
        self.assertEqual(self.kept(), before)

    def test_a_notice_that_is_kept_during_a_delivery_stays(self):
        self.keep(2)

        def show(title, text):
            with self.store().update() as data:  # another process, while notify-send runs
                data["notices"].append({"at": "2026-12-22T09:05:09+01:00", "title": "overgear", "text": "later"})
            return True

        with mock.patch.object(notice, "_show", side_effect=show):
            self.assertIs(notice.deliver(self.state), True)
        self.assertEqual([each["text"] for each in self.kept()], ["later"])

    def test_the_oldest_of_more_than_twenty_goes(self):
        for number in range(22):
            notice.tell("overgear", "fine %d" % number, self.state)
        self.assertEqual([each["text"] for each in self.kept()], ["fine %d" % number for number in range(2, 22)])

    def test_two_writers_lose_nothing(self):
        together = threading.Barrier(2)

        def write(name):
            together.wait(600)
            for number in range(10):
                notice.tell("overgear", "%s %d" % (name, number), self.state)

        writers = [threading.Thread(target=write, args=(name,)) for name in "ab"]
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join()
        self.assertEqual(sorted(each["text"] for each in self.kept()), ["%s %d" % (name, number) for name in "ab" for number in range(10)])

    def test_a_file_that_is_damaged_is_set_aside_and_silences_nothing(self):
        os.mkdir(self.state)
        with open(self.file, "w", encoding="utf-8") as stream:
            stream.write("{")
        self.assertIs(notice.tell("overgear", "fine", self.state), False)
        self.assertEqual([each["text"] for each in self.kept()], ["fine"])
        with open(self.file + ".bad", encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "{")

    def test_with_no_folder_given_it_is_kept_in_the_configurations_or_its_default(self):
        config_file, home = os.path.join(self.scratch, "config.json"), os.path.join(self.scratch, "home")
        for text, folder in ((json.dumps({"state_dir": self.state}), self.state), ("{", os.path.join(home, "firemine"))):
            with self.subTest(text), mock.patch.dict(os.environ, {"FIREMINE_CONFIG": config_file, "XDG_STATE_HOME": home}):
                os.environ.pop("FIREMINE_STATE_DIR", None)
                with open(config_file, "w", encoding="utf-8") as stream:
                    stream.write(text)
                self.assertIs(notice.tell("overgear", "fine"), False)
                self.assertTrue(os.path.exists(os.path.join(folder, "notices.json")))

    def test_a_notice_that_cannot_be_kept_raises_nothing(self):
        open(self.state, "w").close()  # a file where the folder should be
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertIs(notice.tell("overgear", "fine", self.state), False)
        self.assertRegex(err.getvalue(), r"\Afiremine: a notice is lost \(fine\): .*\n\Z")

    def test_it_is_tried_again_until_it_is_shown(self):
        self.program("sys.exit(1)")
        self.keep(1)
        stop = threading.Event()
        self.addCleanup(stop.set)
        with mock.patch.object(notice, "RETRY_S", 0.01):
            thread = threading.Thread(target=notice.keep_trying, args=(self.state, stop), daemon=True)
            thread.start()
            self.assertTrue(wait_until(lambda: len(self.shown()) > 1))  # nobody listens, and it asks again
            self.program()
            self.assertTrue(wait_until(lambda: not self.kept()))
            shown = len(self.shown())
            self.keep(2)  # hours later: the launcher still runs
            self.assertTrue(wait_until(lambda: not self.kept()))
            self.assertEqual(len(self.shown()), shown + 1)  # nothing was started while nothing was kept
            stop.set()
            thread.join(600)
        self.assertFalse(thread.is_alive())

    def test_a_write_that_fails_once_and_then_works_still_delivers(self):
        """One failed write ends no round: the thread goes on, prints one line, and the notice is delivered."""
        self.program()
        self.keep(1)
        real_update = JsonStore.update
        failed = []

        def update_once_failing(self, *args, **kwargs):
            if not failed:
                failed.append(True)
                raise OSError("disk full")
            return real_update(self, *args, **kwargs)

        stop = threading.Event()
        self.addCleanup(stop.set)
        err = io.StringIO()
        with mock.patch.object(notice, "RETRY_S", 0.01), mock.patch.object(JsonStore, "update", update_once_failing), contextlib.redirect_stderr(err):
            thread = threading.Thread(target=notice.keep_trying, args=(self.state, stop), daemon=True)
            thread.start()
            self.assertTrue(wait_until(lambda: not self.kept()))
            stop.set()
            thread.join(600)
        self.assertEqual(len(self.shown()), 1)
        self.assertEqual(len(err.getvalue().splitlines()), 1)

    def test_a_notice_that_was_shown_is_not_shown_twice_when_it_cannot_be_taken_out(self):
        """Shown but not taken out of the file (the write always fails): remembered in memory, not shown again every minute."""
        self.program()
        self.keep(1)

        def update_always_failing(self, *args, **kwargs):
            raise OSError("disk full")

        stop = threading.Event()
        self.addCleanup(stop.set)
        with mock.patch.object(notice, "RETRY_S", 0.01), mock.patch.object(JsonStore, "update", update_always_failing), contextlib.redirect_stderr(io.StringIO()):
            thread = threading.Thread(target=notice.keep_trying, args=(self.state, stop), daemon=True)
            thread.start()
            self.assertTrue(wait_until(lambda: len(self.shown()) >= 1))
            self.assertFalse(wait_until(lambda: len(self.shown()) > 1, timeout=0.3))
            stop.set()
            thread.join(600)
        self.assertEqual(len(self.shown()), 1)

    def test_what_was_only_counted_is_not_shown_a_round_later(self):
        """More notices than lines: those that the notice only counts ("e altri 3") were told too, and leave the file with the others."""
        self.program()
        self.keep(notice.MAX_LINES + 3)
        shown: set = set()
        self.assertTrue(notice.deliver(self.state, shown))
        self.assertEqual(self.kept(), [])
        self.assertFalse(notice.deliver(self.state, shown))
        self.assertEqual(len(self.shown()), 1)

    def test_the_switch_starts_and_keeps_nothing(self):
        self.program()
        with mock.patch.dict(os.environ, {"FIREMINE_NOTICES": "off"}):
            self.assertIs(notice.tell("overgear", "fine", self.state), False)
            self.assertFalse(os.path.exists(self.state))
            self.keep(1)
            self.assertIs(notice.deliver(self.state), False)
        self.assertEqual(self.shown(), [])
        self.assertEqual(len(self.kept()), 1)

    def test_the_launcher_shows_what_was_kept_and_stops_trying_when_it_stops(self):
        self.program()
        self.keep(1)
        config_file = os.path.join(self.scratch, "config.json")
        with open(config_file, "w", encoding="utf-8") as stream:
            json.dump({"claude_code": {"web": False}}, stream)

        def trying() -> list:
            return [thread for thread in threading.enumerate() if thread.name == "notices"]

        class Server:
            """The launcher's HTTP server, which serves until the notice was shown."""

            def serve_forever(server):
                self.assertTrue(wait_until(lambda: not self.kept()))
                self.assertEqual(len(trying()), 1)

            def server_close(server):
                pass

        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        with mock.patch.object(cli.httpd, "make_server", return_value=Server()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["--config", config_file, "--data-dir", os.path.join(self.scratch, "data"), "--state-dir", self.state, "serve", "--port", "1"]), 0)
        self.assertEqual(self.shown(), [["--app-name=firemine", "--", "firemine: mentre non c'eri", "01:05 fine 1"]])
        self.assertTrue(wait_until(lambda: not trying()))


if __name__ == "__main__":
    unittest.main()
