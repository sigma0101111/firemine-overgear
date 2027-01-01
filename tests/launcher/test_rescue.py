"""scripts/firemine-rescue: a repair of overgear's with which the launcher does not start is taken back.

The program takes commits back in the repository in which it lies and starts a service of systemd, so no test runs it from this checkout: a copy runs in a small repository in a temporary folder, with a
`systemctl` and a `notify-send` that the test writes. Its environment is made from nothing and its PATH is one folder, so the programs, the desktop, the state folder and the repositories of the machine are
out of its reach. The launcher is a server of the test, which answers while that `systemctl` says so; its `start` imports the `firemine/` of the small repository, as the launcher would."""
from __future__ import annotations

import ast
import contextlib
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from firemine import notice

from . import helpers

REPO = Path(__file__).resolve().parents[2]
RESCUE = REPO / "scripts" / "firemine-rescue"

ONE = "Una mia riparazione non lasciava partire firemine: l'ho tolta."
MORE = "Le mie ultime riparazioni non lasciavano partire firemine: le ho tolte."
NOT_ENOUGH = "firemine non parte: ho tolto le mie ultime riparazioni e non è bastato. Serve una persona."
A_PERSON = "firemine non parte, e da solo non riesco a rimediare: serve una persona."

GOOD, BAD = "value = 0\n", 'raise ImportError("no launcher starts with this")\n'
HOUR = 3600
SHOW = ["--user", "show", "firemine-serve.service", "--timestamp=unix", "-p", "LoadState", "-p", "ActiveState", "-p", "ExecMainStartTimestamp", "-p", "WorkingDirectory"]
RESET, START = ["--user", "reset-failed", "firemine-serve.service"], ["--user", "start", "firemine-serve.service"]

# A look finds [the state of the service, whether somebody answers]. These are the looks after a start: systemd says "active" as soon as the process is there. It answers a moment later, or never, or it ends, and
# after five tries systemd gives up.
STARTS, SILENT, FAILS = [["active", False], ["active", True]], [["active", False]], [["active", False], ["activating", False], ["failed", False]]

# The one unit that `unit.json` describes: `looks` has what each look from now on finds, the last one for good.
SYSTEMCTL = """#!%s -IS
import json, os, subprocess, sys, time

folder, repo = %r, %r
with open(os.path.join(folder, "systemctl.calls"), "a") as calls:
    calls.write(json.dumps(sys.argv[1:]) + "\\n")
with open(os.path.join(folder, "unit.json")) as stream:
    unit = json.load(stream)
if sys.argv[2] == "show":
    state, answers = unit["looks"].pop(0) if len(unit["looks"]) > 1 else unit["looks"][0]
    up = os.path.join(folder, "up")
    if answers:
        open(up, "w").close()
    elif os.path.exists(up):
        os.remove(up)
    print("LoadState=%%s\\nActiveState=%%s\\nExecMainStartTimestamp=@%%d\\nWorkingDirectory=%%s" %% (unit["load"], state, unit["started"], unit["runs"]))
elif sys.argv[2] == "reset-failed":
    unit.update(tired=False, looks=[["inactive", False]])
elif sys.argv[2] == "start":
    if unit["tired"]:
        sys.exit("Start request repeated too quickly.")
    unit["started"] = int(time.time())
    starts = subprocess.run([sys.executable, "-B", "-c", "import firemine"], cwd=repo, stderr=subprocess.DEVNULL).returncode == 0
    unit.update(tired=not starts, looks=unit["starts" if starts else "fails"])
with open(os.path.join(folder, "unit.json"), "w") as stream:
    json.dump(unit, stream)
"""
NOTIFY_SEND = """#!%s -IS
import json, os, sys

folder = %r
with open(os.path.join(folder, "notify-send.calls"), "a") as calls:
    calls.write(json.dumps(sys.argv[1:]) + "\\n")
sys.exit(0 if os.path.exists(os.path.join(folder, "desktop")) else 1)
"""


class Machine:
    """A small repository with the program in it, and what a PC has around it: the launcher's service, its state folder, a desktop. `wait_s` stands in the copy for the minute that the program waits: as many as
    a busy machine needs, or few where the minute has to end."""

    def __init__(self, test: unittest.TestCase, wait_s: float = helpers.patient(60)):
        scratch = tempfile.TemporaryDirectory()
        test.addCleanup(scratch.cleanup)
        self.test, self.folder = test, Path(scratch.name)
        self.repo, self.state, programs = self.folder / "firemine", self.folder / "state" / "firemine", self.folder / "bin"
        for folder in (self.repo / "scripts", self.state, programs, self.folder / "home"):
            folder.mkdir(parents=True)
        for name, text in (("systemctl", SYSTEMCTL % (sys.executable, str(self.folder), str(self.repo))), ("notify-send", NOTIFY_SEND % (sys.executable, str(self.folder)))):
            (programs / name).write_text(text)
            (programs / name).chmod(0o755)
        for name, program in (("git", shutil.which("git")), ("python3", sys.executable)):
            (programs / name).symlink_to(program)
        text = RESCUE.read_text(encoding="utf-8")
        test.assertEqual(text.count("\nWAIT_S = 60\n"), 1)
        self.program = self.repo / "scripts" / "firemine-rescue"
        self.program.write_text(text.replace("\nWAIT_S = 60\n", "\nWAIT_S = %d\n" % wait_s), encoding="utf-8")
        self.program.chmod(RESCUE.stat().st_mode & 0o777)
        self.env = {"PATH": str(programs), "HOME": str(self.folder / "home"), "XDG_STATE_HOME": str(self.folder / "state"), "FIREMINE_PORT": str(self.launcher()), "LC_ALL": "C.UTF-8",
                    "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CEILING_DIRECTORIES": str(self.folder),
                    **{"GIT_%s_%s" % (role, what): value for role in ("AUTHOR", "COMMITTER") for what, value in (("NAME", "una persona"), ("EMAIL", "persona@localhost"))}}
        self.desktop(True)
        self.git("init", "-q", "-b", "main")
        self.commit("feat: the first commit", {"firemine/__init__.py": "from . import gate, pages, words\n", "firemine/gate.py": GOOD, "firemine/pages.py": GOOD, "firemine/words.py": GOOD,
                                               "overgear/lab.py": GOOD}, ago=9 * HOUR)

    def launcher(self) -> int:
        """The port of a server that answers while the file `up` is there. Without it the connection ends with no answer."""
        up = self.folder / "up"

        class Answer(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if up.exists():
                    self.send_error(404)  # whatever it answers is an answer, as for the `curl` of the icon

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
        self.test.addCleanup(server.server_close)
        self.test.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return server.server_port

    # ------------------------------------------------------------ the repository

    def git(self, *args: str, code: int = 0, **env: str) -> str:
        done = subprocess.run(["git", "-C", str(self.repo), *args], env={**self.env, **env}, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        self.test.assertEqual(done.returncode, code, done.stdout + done.stderr)
        return done.stdout.strip()

    def commit(self, subject: str, files: dict, ago: int) -> str:
        """A commit of `files` that was made `ago` seconds ago."""
        for name, text in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        date = "@%d +0000" % (int(time.time()) - ago)
        self.git("add", "--all")
        self.git("commit", "-q", "-m", subject, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
        return self.git("rev-parse", "HEAD")

    def land(self, clue: str, files: dict, ago: int, of: str = "launcher") -> str:
        """A repair as `scripts/overgear clues land` commits it, and the lesson of its clue in a commit of its own."""
        sha = self.commit("fix(%s): close clue %s\n\novergear-fix, job c31: every check passed" % (of, clue), files, ago)
        self.commit("docs(overgear): the lesson of clue %s" % clue, {"overgear/clues/lessons.json": clue + "\n"}, ago)
        return sha

    def head(self) -> str:
        return self.git("rev-parse", "HEAD")

    def subjects(self) -> list:
        """Of the commits in the history of HEAD, the newest first."""
        return self.git("log", "--topo-order", "--format=%s").splitlines()

    def picture(self) -> tuple:
        """What a repository that nobody touched keeps: HEAD, what is not committed, the files, and what git has in its folder (the marks of an operation that is under way, the message of the next commit). The one
        name that a revert leaves there when it is given up says where HEAD was."""
        files = {str(path.relative_to(self.repo)): path.read_text() for path in sorted(self.repo.rglob("*.py"))}
        return self.head(), self.git("status", "--porcelain"), files, sorted(path.name for path in (self.repo / ".git").iterdir() if path.name != "ORIG_HEAD")

    # ------------------------------------------------------------ the service, the state folder, the desktop

    def service(self, *looks: list, load: str = "loaded", ago: int = HOUR, runs: str | None = None, starts: list = STARTS, fails: list = FAILS) -> None:
        """What `systemctl` finds from now on: `looks`, and a process that was started `ago` seconds ago. After five starts that failed it refuses another one. Once it is started it finds `starts`, or `fails` when
        `firemine/` cannot be imported."""
        (self.folder / "unit.json").write_text(json.dumps({"load": load, "started": int(time.time()) - ago, "looks": looks, "tired": True, "runs": runs or str(self.repo), "starts": starts, "fails": fails}))

    def answered(self, ago: int) -> None:
        """`answered.json` says that the launcher that was started `ago` seconds ago answered."""
        (self.state / "answered.json").write_text(json.dumps({"schema": 1, "started": int(time.time()) - ago}))

    def noted(self) -> dict | None:
        path = self.state / "answered.json"
        return json.loads(path.read_text()) if path.exists() else None

    def desktop(self, listens: bool) -> None:
        (self.folder / "desktop").touch() if listens else (self.folder / "desktop").unlink(missing_ok=True)

    def calls(self, program: str) -> list:
        """The words of each start of `systemctl` or `notify-send`, in order."""
        path = self.folder / (program + ".calls")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def acts(self) -> list:
        """What `systemctl` was asked to do, in order: its calls without the looks."""
        return [call for call in self.calls("systemctl") if call != SHOW]

    def told(self) -> list:
        """The sentences that the desktop was given."""
        for call in self.calls("notify-send"):
            self.test.assertEqual(call[:-1], ["--app-name=firemine", "--", "firemine"])
        return [call[-1] for call in self.calls("notify-send")]

    def rescue(self, **env: str) -> None:
        """Run the program, with no error of its own."""
        done = subprocess.run([str(self.program)], env={**self.env, **env}, cwd=self.folder, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=helpers.patient(100))
        self.test.assertEqual(done.returncode, 0, done.stderr)
        self.test.assertNotIn("Traceback", done.stderr)


class RescueTest(unittest.TestCase):
    def test_a_repair_with_which_the_launcher_does_not_start_is_taken_back(self):
        """Two repairs since the launcher answered, with a person's commit between them: the newest goes first, and nothing goes after the one that was at fault."""
        for name, faulty, gone, sentence in (("the newer one is at fault", "newer", ["newer"], ONE), ("the older one is", "older", ["newer", "older"], MORE),
                                             ("the older one is, and the newer one was taken back before", "older", ["older"], ONE)):
            with self.subTest(name):
                pc = Machine(self)
                pc.answered(ago=HOUR)
                shas = {"older": pc.land("older", {"firemine/gate.py": BAD if faulty == "older" else "value = 1\n"}, ago=1800)}
                pc.commit("fix(launcher): the page opens again", {"firemine/pages.py": "value = 2\n"}, ago=1500)
                shas["newer"] = pc.land("newer", {"firemine/words.py": BAD if faulty == "newer" else "value = 3\n", "overgear/lab.py": "value = 3\n"}, ago=1200, of="overgear")
                if "newer" not in gone:
                    pc.git("revert", "--no-edit", shas["newer"])
                before = pc.subjects()
                # None of his settings changes the commit: there is no gpg here, the hook refuses every commit, and the message has the whole name of what is taken back. Nor does the shell that starts the
                # program choose the repository.
                for key in ("commit.gpgSign", "revert.reference"):
                    pc.git("config", key, "true")
                hook = pc.repo / ".git" / "hooks" / "prepare-commit-msg"
                hook.parent.mkdir(exist_ok=True)
                hook.write_text("#!/bin/sh\nexit 1\n")
                hook.chmod(0o755)
                (pc.repo / "firemine/pages.py").write_text("value = 2  # somebody writes here\n")
                pc.service(["failed", False])
                began = int(time.time())
                pc.rescue(GIT_DIR=str(pc.folder / "another repository"))
                self.assertEqual(pc.subjects(), ['Revert "fix(%s): close clue %s"' % ("overgear" if clue == "newer" else "launcher", clue) for clue in reversed(gone)] + before)
                self.assertEqual(pc.git("log", "-1", "--format=%an <%ae>|%cn <%ce>|%b"), "overgear <overgear@localhost>|overgear <overgear@localhost>|This reverts commit %s." % shas[gone[-1]])
                files = pc.picture()[2]
                self.assertEqual({name: files["firemine/%s.py" % name] for name in ("gate", "pages", "words")},
                                 {"gate": GOOD if "older" in gone else "value = 1\n", "pages": "value = 2  # somebody writes here\n", "words": GOOD})
                self.assertEqual(files["overgear/lab.py"], GOOD)  # a repair goes whole
                self.assertEqual(pc.git("status", "--porcelain"), "M firemine/pages.py")  # what is not committed in another file stays as it is
                self.assertEqual(pc.told(), [sentence])
                self.assertFalse((pc.state / "notices.json").exists())  # once: what the desktop took is not kept too
                self.assertEqual(pc.acts(), [RESET, START] * (1 + len(gone)))  # once more before anything is taken back
                self.assertGreaterEqual(pc.noted()["started"], began)  # what is left has been started now, and is not doubted again

    def test_a_launcher_that_starts_at_the_second_try_costs_no_repair(self):
        """What stopped it may have passed (a card that was not ready when the PC started, a port that another process held): the repair that came before is innocent, and there is nothing to tell. With none in the
        history it is started all the same."""
        for name, starts, proved, ago in (("the service answers", STARTS, True, 600),
                                          ("the one that his icon started by hand does, and holds the card: the service fails beside it", [["active", False], ["activating", True]], False, 600),
                                          ("there is nothing to take back", STARTS, True, 2 * HOUR)):
            with self.subTest(name):
                pc = Machine(self)
                pc.answered(ago=HOUR)
                pc.land("one", {"firemine/gate.py": "value = 15\n"}, ago=ago)
                before, noted, began = pc.picture(), pc.noted(), int(time.time())
                pc.service(["failed", False], starts=starts)
                pc.rescue()
                self.assertEqual(pc.picture(), before)
                self.assertEqual((pc.acts(), pc.told()), ([RESET, START], []))
                self.assertGreaterEqual(pc.noted()["started"], began) if proved else self.assertEqual(pc.noted(), noted)

    def test_a_launcher_that_did_not_start_again_since_a_landing_proves_nothing(self):
        pc = Machine(self)
        pc.service(["active", True], ago=HOUR)
        started = json.loads((pc.folder / "unit.json").read_text())["started"]
        pc.land("late", {"firemine/gate.py": BAD}, ago=600)
        head = pc.head()
        pc.rescue()
        self.assertEqual(pc.noted(), {"schema": 1, "started": started})  # when the process that answers was started: it has not read what was committed since
        self.assertEqual((pc.head(), pc.told()), (head, []))
        pc.service(["failed", False], ago=20)  # the next start
        pc.rescue()
        self.assertEqual(pc.subjects()[0], 'Revert "fix(launcher): close clue late"')
        self.assertEqual(pc.told(), [ONE])

    def test_a_repair_of_the_second_in_which_the_launcher_was_started_is_not_proved(self):
        """git and systemd say whole seconds: that process may have read the files before the repair came. One that was started a second later has read it."""
        for later, gone, told in ((0, ['Revert "fix(launcher): close clue one"'], ONE), (1, [], A_PERSON)):
            with self.subTest(later):
                pc = Machine(self)
                made = int(pc.git("log", "-1", "--format=%ct", pc.land("one", {"firemine/gate.py": BAD}, ago=600)))
                (pc.state / "answered.json").write_text(json.dumps({"schema": 1, "started": made + later}))
                before = pc.subjects()
                pc.service(["failed", False])
                pc.rescue()
                self.assertEqual((pc.subjects(), pc.told()), (gone + before, [told]))

    def test_a_launcher_that_is_down_for_another_reason_loses_no_commit(self):
        """With a repair that no start has proved in each of them but the last four."""
        def one(pc):
            pc.answered(ago=HOUR)
            return pc.land("one", {"firemine/gate.py": BAD}, ago=600)

        def of_before(pc):
            pc.answered(ago=HOUR)
            pc.land("before", {"firemine/gate.py": BAD}, ago=2 * HOUR)

        def never_answered(pc):
            pc.land("one", {"firemine/gate.py": BAD}, ago=600)

        def gone_already(pc):
            pc.git("revert", "--no-edit", one(pc))
            pc.commit("feat: something that does not start", {"firemine/pages.py": BAD}, ago=60)

        def of_a_person(pc):
            pc.answered(ago=HOUR)
            pc.commit("fix(launcher): close clue one by hand, and tidy the page", {"firemine/pages.py": BAD}, ago=60)

        for name, history, looks, others, told in (
                ("stopped by hand", one, [["inactive", False]], {}, []),
                ("not installed", one, [["inactive", False]], {"load": "not-found"}, []),
                ("failed, and its file is gone", one, [["failed", False]], {"load": "not-found"}, []),
                ("the service runs the launcher of another folder", one, [["failed", False]], {"runs": "/somewhere/else"}, []),
                ("silent", one, [["active", False]], {}, []),
                ("it runs without the service", one, [["failed", True]], {"ago": 60}, []),
                ("no repair since it answered", of_before, [["failed", False]], {}, [A_PERSON]),
                ("it never answered", never_answered, [["failed", False]], {}, [A_PERSON]),
                ("the repair was taken back already", gone_already, [["failed", False]], {}, [A_PERSON]),
                ("a person's commit", of_a_person, [["failed", False]], {}, [A_PERSON])):
            with self.subTest(name):
                pc = Machine(self)
                history(pc)
                before, noted = pc.picture(), pc.noted()
                pc.service(*looks, **others)
                pc.rescue()
                self.assertEqual(pc.picture(), before)
                self.assertEqual(pc.acts(), [RESET, START] if told else [])  # a start is all that is tried, and only for one that failed
                self.assertEqual(pc.calls("systemctl").count(SHOW), 1 + (len(FAILS) if told else 0))  # one look is enough for the others
                self.assertEqual(pc.told(), told)
                self.assertEqual(pc.noted(), noted)

    def test_a_repair_that_stops_nothing_of_the_launcher_is_left_alone(self):
        pc = Machine(self)
        pc.answered(ago=HOUR)
        pc.land("lab", {"overgear/lab.py": BAD}, ago=600, of="overgear")
        pc.commit("feat: something that does not start", {"firemine/pages.py": BAD}, ago=300)
        before = pc.picture()
        pc.service(["failed", False])
        pc.rescue()
        self.assertEqual(pc.picture(), before)
        self.assertEqual((pc.acts(), pc.told()), ([RESET, START], [A_PERSON]))

    def test_a_starting_launcher_is_waited_for(self):
        """Between its five tries the service is `activating`, and `active` from the first moment of each: neither is an end."""
        for name, looks, told in (("it answers", [["activating", False], ["active", False], ["activating", False], ["active", True]], []),
                                  ("it gives up", [["active", False], ["activating", False], ["failed", False]], [ONE])):
            with self.subTest(name):
                pc = Machine(self)
                pc.answered(ago=HOUR)
                pc.land("one", {"firemine/gate.py": BAD}, ago=600)
                head, began = pc.head(), int(time.time())
                pc.service(*looks, ago=0)
                pc.rescue()
                self.assertEqual(pc.told(), told)
                self.assertEqual(pc.head() == head, not told)
                self.assertGreaterEqual(pc.noted()["started"], began)
        with self.subTest("a minute at most"):
            pc = Machine(self, wait_s=1)
            pc.answered(ago=HOUR)
            pc.land("one", {"firemine/gate.py": BAD}, ago=600)
            before = pc.picture()
            pc.service(["activating", False], ago=0)
            pc.rescue()
            self.assertEqual((pc.picture(), pc.told()), (before, []))

    def test_a_revert_that_does_not_apply_leaves_the_repository_as_it_was(self):
        def later_commit(pc):
            pc.commit("feat: the same line", {"firemine/gate.py": BAD.replace("this", "that")}, ago=300)
            (pc.repo / "firemine/pages.py").write_text("value = 6  # somebody writes here\n")

        def undone_by_hand(pc):
            pc.commit("fix(launcher): the line of before", {"firemine/gate.py": GOOD, "firemine/pages.py": BAD}, ago=300)

        def not_committed(pc):
            (pc.repo / "firemine/gate.py").write_text(BAD + "# somebody writes here\n")

        def staged(pc):
            (pc.repo / "firemine/pages.py").write_text("value = 6\n")
            pc.git("add", "firemine/pages.py")

        for name, change in (("later commits changed the same lines", later_commit), ("somebody has undone it by hand", undone_by_hand), ("a file has changes that are not committed", not_committed),
                             ("something is staged", staged)):
            with self.subTest(name):
                pc = Machine(self)
                pc.answered(ago=HOUR)
                pc.land("older", {"firemine/words.py": "value = 7\n"}, ago=1200)
                pc.land("newer", {"firemine/gate.py": BAD}, ago=600)
                change(pc)
                before = pc.picture()
                pc.service(["failed", False])
                pc.rescue()
                self.assertEqual(pc.picture(), before)
                self.assertEqual((pc.acts(), pc.told()), ([RESET, START], [A_PERSON]))  # it ends there: the older one may be harmless

    def test_a_merge_that_a_person_has_under_way_is_never_aborted(self):
        """Nor anything else that git has begun for somebody: a revert would be mixed with it, and end some of them."""
        def merge(pc):
            pc.git("merge", "other", code=1)

        def cherry_pick(pc):
            pc.git("cherry-pick", "other", code=1)

        def cherry_picks(pc):  # the first of two is committed by hand, and the second one waits: nothing but `sequencer` says so
            pc.git("cherry-pick", "other", "other~1", code=1)
            pc.commit("feat: both", {"firemine/pages.py": "value = 8\n"}, ago=60)

        def revert(pc):
            pc.git("revert", "--no-edit", "HEAD~1", code=1)

        def rebase(pc):
            pc.git("rebase", "other", code=1)

        def mail(pc):
            patch = pc.folder / "other.patch"
            patch.write_text(pc.git("format-patch", "-1", "--stdout", "other") + "\n")
            pc.git("am", str(patch), code=128)

        for name, begin, mark in (("a merge", merge, "MERGE_HEAD"), ("a cherry-pick", cherry_pick, "CHERRY_PICK_HEAD"), ("two cherry-picks", cherry_picks, "sequencer"), ("a revert", revert, "REVERT_HEAD"),
                                  ("a rebase", rebase, "rebase-merge"), ("patches of a mail", mail, "rebase-apply")):
            with self.subTest(name):
                pc = Machine(self)
                pc.answered(ago=HOUR)
                pc.land("one", {"firemine/gate.py": BAD}, ago=900)
                pc.git("switch", "-q", "-c", "other")
                pc.commit("feat: a new file", {"firemine/more.py": GOOD}, ago=800)
                pc.commit("feat: one side", {"firemine/pages.py": "value = 9\n"}, ago=700)
                pc.git("switch", "-q", "main")
                pc.commit("feat: a line", {"firemine/pages.py": "value = 10\n"}, ago=600)
                pc.commit("feat: the other side", {"firemine/pages.py": "value = 11\n"}, ago=500)
                begin(pc)
                before = pc.picture()
                self.assertIn(mark, before[3])
                pc.service(["failed", False])
                pc.rescue()
                self.assertEqual(pc.picture(), before)
                self.assertEqual((pc.acts(), pc.told()), ([RESET, START], [A_PERSON]))

    def test_a_taking_back_that_was_not_enough_says_so(self):
        """What did not help stays taken back: while nothing starts, nobody can say that it is harmless."""
        pc = Machine(self)
        pc.answered(ago=HOUR)
        pc.land("older", {"firemine/gate.py": "value = 12\n"}, ago=1200)
        pc.commit("feat: something that does not start", {"firemine/pages.py": BAD}, ago=900)
        pc.land("newer", {"firemine/words.py": "value = 13\n"}, ago=600)
        noted, before = pc.noted(), pc.subjects()
        pc.service(["failed", False])
        pc.rescue()
        self.assertEqual(pc.subjects(), ['Revert "fix(launcher): close clue older"', 'Revert "fix(launcher): close clue newer"'] + before)
        self.assertEqual((pc.told(), pc.noted()), ([NOT_ENOUGH], noted))
        self.assertEqual(pc.acts(), [RESET, START] * 3)
        pc.rescue()  # his icon, once more
        self.assertEqual((len(pc.subjects()), pc.told()), (len(before) + 2, [NOT_ENOUGH, A_PERSON]))

    def test_only_a_start_that_failed_blames_a_repair(self):
        """A launcher that runs and is silent for the whole minute says nothing of the repairs that are left: they stay, and a person is asked."""
        for name, newer, gone in (("at the second try", "value = 13\n", []), ("after a taking back", BAD, ['Revert "fix(launcher): close clue newer"'])):
            with self.subTest(name):
                pc = Machine(self, wait_s=1)
                pc.answered(ago=HOUR)
                pc.land("older", {"firemine/gate.py": "value = 12\n"}, ago=1200)
                pc.land("newer", {"firemine/words.py": newer}, ago=600)
                before = pc.subjects()
                pc.service(["failed", False], starts=SILENT, fails=[["failed", False]])  # a busy machine may not look three times in this short minute
                pc.rescue()
                self.assertEqual((pc.subjects(), pc.told()), (gone + before, [A_PERSON]))

    def test_two_that_run_at_once_take_back_no_more_than_one(self):
        """The daily service and his icon ask at the same time: the second one looks when the first has ended."""
        pc = Machine(self)
        pc.answered(ago=HOUR)
        pc.land("older", {"firemine/gate.py": "value = 14\n"}, ago=1200)
        pc.land("newer", {"firemine/words.py": BAD}, ago=600)
        before = pc.subjects()
        pc.service(["failed", False])
        both = [subprocess.Popen([str(pc.program)], env=pc.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(2)]
        for one in both:
            self.addCleanup(one.kill)
        for one in both:
            said = one.communicate(timeout=helpers.patient(100))[0]
            self.assertEqual(one.returncode, 0, said)
        self.assertEqual(pc.subjects(), ['Revert "fix(launcher): close clue newer"'] + before)
        self.assertEqual(pc.told(), [ONE])

    def test_a_notice_that_no_desktop_takes_is_kept_for_the_launcher(self):
        @contextlib.contextmanager
        def desktop_of(pc):
            """The desktop of the test is that of `firemine.notice` too, whose switch the tests of this package turn off."""
            with mock.patch.dict(os.environ, {"PATH": pc.env["PATH"]}):
                del os.environ[notice.SWITCH]
                yield

        pc = Machine(self)
        pc.commit("feat: something that does not start", {"firemine/pages.py": BAD}, ago=HOUR)
        pc.desktop(False)
        pc.service(["failed", False], fails=[["failed", False]])
        with desktop_of(pc):
            self.assertIs(notice.tell("overgear", "Una prova è finita.", str(pc.state)), False)  # what the launcher keeps stays, and the form is the same
        pc.rescue()
        kept = json.loads((pc.state / "notices.json").read_text())
        self.assertEqual([(each["title"], each["text"]) for each in kept["notices"]], [("overgear", "Una prova è finita."), ("firemine", A_PERSON)])
        pc.desktop(True)
        with desktop_of(pc):
            self.assertIs(notice.deliver(str(pc.state)), True)
        [title, text] = pc.calls("notify-send")[-1][-2:]
        self.assertEqual(title, "firemine: mentre non c'eri")
        self.assertEqual([re.sub(r"\A\d\d:\d\d ", "", line) for line in text.splitlines()], ["Una prova è finita.", A_PERSON])
        with self.subTest("a damaged file silences nothing"):
            pc.desktop(False)
            for damaged in ("{", "[]", '{"schema_version": 2, "notices": []}'):
                (pc.state / "notices.json").write_text(damaged)
                pc.rescue()
                self.assertEqual((pc.state / "notices.json.bad").read_text(), damaged)
                with desktop_of(pc):
                    self.assertEqual([each["text"] for each in notice._store(str(pc.state)).read()["notices"]], [A_PERSON])
        with self.subTest("it waits while another program writes there"):
            with notice._store(str(pc.state)).update() as data:  # as `tell` does, in the launcher and in overgear
                rescue = subprocess.Popen([str(pc.program)], env=pc.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                self.addCleanup(rescue.kill)
                waits = re.compile(r"-> FLOCK .* %d " % rescue.pid)
                self.assertTrue(helpers.wait_until(lambda: waits.search(Path("/proc/locks").read_text()) or rescue.poll() is not None, 60))
                self.assertEqual([each["text"] for each in notice._store(str(pc.state)).read()["notices"]], [A_PERSON])
                data["notices"].append({"at": "2026-12-22T09:05:09+01:00", "title": "overgear", "text": "Una serie è finita."})
            said = rescue.communicate(timeout=helpers.patient(100))[0]
            self.assertEqual(rescue.returncode, 0, said)
            self.assertEqual([each["text"] for each in notice._store(str(pc.state)).read()["notices"]], [A_PERSON, "Una serie è finita.", A_PERSON])  # neither writer lost the other's
        with self.subTest("the oldest of more than twenty goes"):
            with desktop_of(pc):
                for number in range(notice.MAX_KEPT):
                    notice.tell("overgear", "fine %d" % number, str(pc.state))
            pc.rescue()
            texts = [each["text"] for each in json.loads((pc.state / "notices.json").read_text())["notices"]]
            self.assertEqual((len(texts), texts[0], texts[-1]), (notice.MAX_KEPT, "fine 1", A_PERSON))
        with self.subTest("the switch of the notices"):
            shown, kept = pc.calls("notify-send"), (pc.state / "notices.json").read_text()
            pc.rescue(**{notice.SWITCH: "off"})
            self.assertEqual((pc.calls("notify-send"), (pc.state / "notices.json").read_text()), (shown, kept))

    def test_the_rescue_imports_nothing_of_ours(self):
        """A `firemine/` that cannot be imported is what it is for, and no command of overgear runs then."""
        imports = [node for node in ast.walk(ast.parse(RESCUE.read_text(encoding="utf-8"))) if isinstance(node, (ast.Import, ast.ImportFrom))]
        names = {alias.name for node in imports if isinstance(node, ast.Import) for alias in node.names} | {"." * node.level + (node.module or "") for node in imports if isinstance(node, ast.ImportFrom)}
        self.assertEqual({name.split(".")[0] for name in names} - set(sys.stdlib_module_names), set())
        pc = Machine(self)
        pc.answered(ago=HOUR)
        pc.land("one", {"firemine/__init__.py": BAD, "overgear/__init__.py": BAD}, ago=600)
        pc.service(["failed", False])
        pc.rescue()
        self.assertEqual(pc.told(), [ONE])

    def test_whatever_goes_wrong_the_page_opens_and_the_day_goes_on(self):
        """The exit code is 0 also where nothing works: the icon opens the page after it, and the daily service has other lines."""
        for name, spoil in (("no systemd", lambda pc: (pc.folder / "bin" / "systemctl").unlink()), ("no state folder", lambda pc: (shutil.rmtree(pc.state.parent), pc.state.parent.touch()))):
            with self.subTest(name):
                pc = Machine(self)
                pc.answered(ago=HOUR)
                pc.land("one", {"firemine/gate.py": BAD}, ago=600)
                before = pc.picture()
                pc.service(["failed", False])
                spoil(pc)
                done = subprocess.run([str(pc.program)], env=pc.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=helpers.patient(100))
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertNotEqual(done.stderr, "")
                self.assertEqual((pc.picture(), pc.told()), (before, []))


if __name__ == "__main__":
    unittest.main()
