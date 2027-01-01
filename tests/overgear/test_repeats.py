"""overgear.repeats: a session that makes the same call again and again is stopped.

The entries are those of a transcript of Claude Code. The session of `WaitTest` is a Python script that writes its transcript where Claude Code does, in a home of the test's."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from overgear import arms, code, handoff, repeats

from . import fast

START = datetime(2026, 12, 23, 23, tzinfo=timezone.utc)
STATUS = {"command": "scripts/overgear status"}
WAIT = {"command": "cd /repo && scripts/overgear wait brain-q8 j4"}
# A session of the works check, a review, a job and `exec`: it writes the same call for as long as it lives, or `calls` of them and ends with the exit code 3.
SESSION = r'''
import json, os, sys, time
session = sys.argv[sys.argv.index("--session-id") + 1]
folder = os.path.join(os.environ["HOME"], ".claude", "projects", "-the-directory")
os.makedirs(folder, exist_ok=True)
calls = int(sys.argv[1])
print("begun", flush=True)
with open(os.path.join(folder, session + ".jsonl"), "w") as stream:
    for n in range(calls or 9):
        entry = {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t%d" % n, "name": "Read", "input": {"file_path": "/a.py"}}]}}
        text = json.dumps(entry) + "\n"
        stream.write(text[:20]); stream.flush()
        stream.write(text[20:]); stream.flush()
if calls:
    sys.exit(3)
time.sleep(3600)
'''


def called(tool, given, n=0, at=START):
    return {"type": "assistant", "timestamp": at.isoformat(), "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": "I read it."}, {"type": "tool_use", "id": "t%d" % n, "name": tool, "input": given}]}}


def answered(text, n=0, at=START):
    return {"type": "user", "timestamp": at.isoformat(), "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t%d" % n, "content": text}]}}


def seen(calls) -> tuple | None:
    """(how many of `calls` were made, the repetition) when the watch stopped them, None when it let all of them pass. A call is (tool, input, answer) or (tool, input, answer, how many seconds it took)."""
    watch, at = repeats.Watch(), START
    for n, (tool, given, answer, *took) in enumerate(calls):
        try:
            watch.see(called(tool, given, n, at))
            at += timedelta(seconds=took[0] if took else 0.2)
            watch.see(answered(answer, n, at))
        except repeats.Repeats as error:
            return n + 1, error
        at += timedelta(seconds=20)
    return None


class WatchTest(unittest.TestCase):
    def test_five_calls_in_a_row_with_one_input_are_a_repetition(self):
        calls = [("Edit", {"file_path": "/a.py", "old_string": "è"}, "ok")] + [("Read", {"limit": 9, "file_path": "/a.py"}, "x = 1")] * 178
        made, found = seen(calls)
        self.assertEqual((made, found.tool, found.times, str(found)), (6, "Read", 5, 'the same call 5 times in a row: Read {"file_path": "/a.py", "limit": 9}'))
        self.assertEqual(found.italian, 'ha ripetuto 5 volte di fila la stessa azione (Read {"file_path": "/a.py", "limit": 9})')
        self.assertIsNone(seen(calls[:5]))

    def test_the_order_of_the_words_of_an_input_and_another_answer_change_nothing(self):
        self.assertEqual(seen([("Read", {"file_path": "/a.py", "limit": 9}, "1"), ("Read", {"limit": 9, "file_path": "/a.py"}, "2")] * 3)[0], 5)

    def test_another_call_or_another_input_begins_again(self):
        again = ("Read", {"file_path": "/a.py"}, "x = 1")
        self.assertIsNone(seen(([again] * 4 + [("Read", {"file_path": "/b.py"}, "x = 1")]) * 5))
        self.assertIsNone(seen(([again] * 4 + [("Grep", {"file_path": "/a.py"}, "x = 1")]) * 5))

    def test_ids_that_a_server_gives_twice_hide_nothing(self):
        watch = repeats.Watch()
        with self.assertRaises(repeats.Repeats):
            for _ in range(5):
                watch.see(called("Read", {"file_path": "/a.py"}))

    def test_a_job_that_goes_on_is_read_as_often_as_one_likes(self):
        for what, call in (("its answer changes", lambda n: ("Bash", WAIT, "step %d" % n)), ("the call waited", lambda n: ("Bash", WAIT, "still running", 300)),
                           ("a command left in the background", lambda n: ("TaskOutput", {"task_id": "b1"}, "running", 30)), ("a log that grows", lambda n: ("Read", {"file_path": "/v/build.log"}, "[%d/900]" % n))):
            with self.subTest(what):
                self.assertIsNone(seen([call(n) for n in range(100)]))

    def test_a_job_that_answers_the_same_at_once_is_read_thirty_times(self):
        for tool, given in (("Bash", WAIT), ("Bash", {"command": "/r/scripts/overgear batch show b4"}), ("Bash", {"command": "scripts/overgear status brain-q8"}), ("Bash", {"command": "scripts/overgear next brain-q8"}),
                            ("BashOutput", {"bash_id": "b1"}), ("Read", {"file_path": "/v/build.log"})):
            with self.subTest(tool=tool, given=given):
                self.assertEqual(seen([(tool, given, "job j4 is over")] * 178)[0], 30)

    def test_what_is_no_read_of_a_job_has_no_exception(self):
        """The works check asks for `status` once, and names no job; a build that is made again with nothing changed is no wait, however long it takes."""
        for given in (STATUS, {"command": "/r/scripts/overgear code build c5"}, {"command": "/r/scripts/overgear code diff c5"}, {"command": "sleep 60"}, {}):
            with self.subTest(given):
                self.assertEqual(seen([("Bash", given, "same", 300)] * 9)[0], 5)

    def test_what_the_next_session_is_told_takes_the_place_of_what_the_last_one_was(self):
        first, second = (seen([("Read", {"file_path": path}, "")] * 5)[1] for path in ("/a.py", "/b" * 900))
        told = repeats.with_told("The task.\n", first)
        self.assertTrue(told.startswith("The task.\n\n## A session before you repeated itself\n\nIt made this same call 5 times in a row"))
        self.assertIn('\n````\nRead {"file_path": "/a.py"}\n````\n', told)
        again = repeats.with_told(told, second)
        self.assertEqual((again.count(repeats.HEADING), "/a.py" in again, again.startswith("The task.\n\n## ")), (1, False, True))
        self.assertLess(len(again), 1000)  # the input of a `Write` is a whole file


class WaitTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = folder.name
        for patch in (mock.patch.object(repeats, "POLL_S", 0.05), mock.patch.object(arms, "KILL_GRACE_S", 1.0), mock.patch.dict(os.environ, {"HOME": self.home})):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("CLAUDE_CONFIG_DIR", None)
        self.log = os.path.join(self.home, "session.log")

    @contextlib.contextmanager
    def started(self):
        """The processes that are started meanwhile."""
        real, made = subprocess.Popen, []

        def start(*args, **kwargs):
            made.append(real(*args, **kwargs))
            return made[-1]

        with mock.patch.object(subprocess, "Popen", start):
            yield made

    def session(self, calls: int) -> list[str]:
        return [sys.executable, "-c", SESSION, str(calls), "-p", "the task"]

    def test_a_session_of_a_code_job_is_stopped(self):
        with self.started() as made, self.assertRaises(repeats.Repeats) as caught:
            code._run_session(self.session(0), dict(os.environ), self.home, self.log, timeout_s=fast.HANG_S)
        self.assertEqual((caught.exception.times, len(made), made[0].poll() is None), (5, 1, False))

    def test_an_executor_is_stopped(self):
        with self.started() as made, open(self.log, "w", encoding="utf-8") as stdout, self.assertRaises(repeats.Repeats):
            handoff.run_process(self.session(0), stdout, self.home)
        self.assertEqual((len(made), made[0].poll() is None), (1, False))

    def test_a_session_that_ends_has_its_exit_code(self):
        self.assertEqual(code._run_session(self.session(4), dict(os.environ), self.home, self.log), 3)

    def test_the_transcript_is_looked_for_where_the_environment_puts_it(self):
        given = {**os.environ, "HOME": "/nowhere", "CLAUDE_CONFIG_DIR": os.path.join(self.home, ".claude")}
        os.makedirs(os.path.join(self.home, ".claude", "projects", "x"))
        with open(os.path.join(self.home, ".claude", "projects", "x", "s1.jsonl"), "w", encoding="utf-8") as stream:
            stream.write(json.dumps(called("Read", {})) + "\nnot json\n[1]\n" + json.dumps(called("Read", {}))[:30])
            stream.flush()
            found = repeats._Transcript("s1", given)
            self.assertEqual([len(found.entries()), len(found.entries())], [1, 0])
            stream.write(json.dumps(called("Read", {}))[30:] + "\n")
            stream.flush()
            self.assertEqual(found.entries(), [called("Read", {})])

    def test_a_session_without_a_transcript_ends_at_its_time(self):
        argv = repeats.named([sys.executable, "-c", "import time; time.sleep(3600)", "-p", "x"])
        process = subprocess.Popen(argv)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        with self.assertRaises(subprocess.TimeoutExpired):
            repeats.wait(process, argv, dict(os.environ), 0.3)

    def test_only_a_headless_session_gets_an_id(self):
        argv = repeats.named(["claude", "-p", "x"])
        self.assertRegex(argv[-1], "^[0-9a-f]{8}-[0-9a-f-]{27}$")
        self.assertEqual((argv[:-1], repeats.named(argv)), (["claude", "-p", "x", "--session-id"], argv))
        self.assertEqual(repeats.named(["bash", "build.sh"]), ["bash", "build.sh"])


if __name__ == "__main__":
    unittest.main()
