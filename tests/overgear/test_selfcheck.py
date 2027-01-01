"""overgear.selfcheck: the walls that the code of a session runs behind, and the checks of a change to firemine's own source.

The trees are small ones that the tests write (a package `overgear` of one module, its tests), but for the brain's start, which is asked of the launcher's real code: two copies of `firemine/`, one of them
changed, with a model file, an engine that is only there and a registry of the test's. The home directory is a temporary one in every test, so nothing of the user's is read, his keys least of all. A
sandbox hides `/tmp`, where the temporary directories are, but for the tree and the directory it may write in: what a test wants to be seen in there is in one of the two."""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from firemine import classify, cli, hardware
from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import code as overgear_code
from overgear import selfcheck, trees
from tests.launcher import fixtures

from . import fast
from .test_trees import git, read, write

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
needs_bwrap = unittest.skipUnless(shutil.which("bwrap"), "bwrap is not installed")

# What a program in the sandbox finds of the machine: it tries, and prints what came of it.
WALLS = r'''
import json, os, signal, socket, sys

tree, out, home, pid, port = sys.argv[1:4] + [int(word) for word in sys.argv[4:6]]


def tried(work):
    try:
        work()
    except OSError as error:
        return type(error).__name__
    return "done"


def write(folder):
    with open(os.path.join(folder, "written"), "w") as stream:
        stream.write("x")


def call():
    with socket.create_connection(("127.0.0.1", port), timeout=2):
        pass


print(json.dumps({"cwd": os.getcwd(), "tree": tried(lambda: write(tree)), "home": tried(lambda: write(home)), "etc": tried(lambda: write("/etc")), "out": tried(lambda: write(out)),
                  "cards": [name for name in ("/dev/kfd", "/dev/dri") if os.path.exists(name)], "run": os.listdir("/run"), "port": tried(call),
                  "process": tried(lambda: os.kill(pid, signal.SIGTERM)), "read": open(os.path.join(tree, "word.txt")).read()}))
'''
# What a program in the sandbox can read of the files it is given.
READER = r'''
import json, sys

found = {}
for path in sys.argv[1:]:
    try:
        with open(path) as stream:
            found[path] = stream.read()
    except OSError as error:
        found[path] = None
print(json.dumps(found))
'''
# What a program behind a wall can read of the files it is given, and what it can once the test has changed them: it says when it has looked, and waits in the directory that both see.
TWICE = r'''
import json, os, sys, time

meeting, *paths = sys.argv[1:]


def look():
    found = {}
    for path in paths:
        try:
            with open(path) as stream:
                found[path] = stream.read()
        except OSError:
            found[path] = None
    return found


before = look()
open(os.path.join(meeting, "looked"), "w").close()
while not os.path.exists(os.path.join(meeting, "changed")):
    time.sleep(0.01)
print(json.dumps([before, look()]))
'''
ADDER = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
ADDER_TEST = '''import unittest

from overgear import adder


class AdderTest(unittest.TestCase):
    def test_nothing_added(self):
        self.assertEqual(adder.add(2, 0), 2)
'''
FILES = {"overgear/__init__.py": "", "overgear/adder.py": ADDER, "tests/overgear/__init__.py": "", "tests/overgear/test_adder.py": ADDER_TEST}
# The adder's tests with one that is red whatever the adder does, and what `unittest` calls that one and the first.
OLD = ADDER_TEST + "\n    def test_old(self):\n        self.fail('red for good')\n"
RED_FOR_GOOD, NOTHING_ADDED, MORE = ("%s (tests.overgear.test_adder.AdderTest.%s)" % (name, name) for name in ("test_old", "test_nothing_added", "test_more"))
# An adder that breaks the test that every version of the module has.
SEVEN = "def add(a, b):\n    return 7\n"
# One test with two sub-tests, of which the adder of the base passes the first alone.
SUMS = '''import unittest

from overgear import adder


class SumsTest(unittest.TestCase):
    def test_sums(self):
        for a, b in ((2, 0), (2, 3)):
            with self.subTest(a=a, b=b):
                self.assertEqual(adder.add(a, b), a + b)
'''
# A module with everything that `unittest` has a word for, and words of its own that look like them.
WORDS = '''import sys, unittest


class WordsTest(unittest.TestCase):
    def test_fails(self):
        """What it is for."""
        print("ERROR: no such table\\nFAIL: nothing", file=sys.stderr, flush=True)
        self.fail("FAIL: words of the test")

    def test_ends_in_an_error(self):
        raise ValueError("no")

    def test_parts(self):
        for name in ("a", "b, c", "d"):
            with self.subTest("part", name=name):
                self.assertEqual(name, "a")

    @unittest.expectedFailure
    def test_was_to_fail(self):
        pass

    @unittest.expectedFailure
    def test_fails_as_it_should(self):
        self.fail()

    @unittest.skip("not here")
    def test_skipped(self):
        pass

    def test_passes(self):
        pass


class SetUpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raise ValueError("no engine")

    def test_never_runs(self):
        pass
'''
# A test module that fails the first time it runs and passes the second: it leaves a mark in the one directory that the code of the tree may write in, and passes where that is not, which is on the base.
ONCE = '''import os, unittest

MARK = %r


class OnceTest(unittest.TestCase):
    def test_the_second_time_it_passes(self):
        if os.path.isdir(os.path.dirname(MARK)) and not os.path.exists(MARK):
            open(MARK, "w").close()
            self.fail("the machine was busy")
'''
# A test that writes down each of its runs in a file of that directory, and fails in one of them.
FLAKY = '''

class FlakyTest(unittest.TestCase):
    def test_it_fails_in_one_run(self):
        with open(%r, "a") as runs:
            runs.write("x")
        self.assertNotEqual(os.path.getsize(runs.name), %d)
'''
# The adder's tests in a module that counts its runs in the file `runs` of a directory, where the code that runs can see one, and that has two tests to fail, each in the runs that are named.
COUNTED = '''import os, signal, unittest

from overgear import adder

WORK, NOW = %r, 0
if os.path.isdir(WORK):
    with open(os.path.join(WORK, "runs"), "a") as runs:
        runs.write("x")
    NOW = os.path.getsize(runs.name)


class AdderTest(unittest.TestCase):
    def test_busy(self):
        self.assertNotIn(NOW, %r)

    def test_nothing_added(self):
        self.assertNotIn(NOW, %r)
        self.assertEqual(adder.add(2, 0), 2)
'''
# The adder's tests with the sum on a line of its own, and what a line that is added can do to the first of them: it passes, or does not run, whatever the adder gives. No line is lost, and the syntax rule
# (`codejudge._python_edits`) sees none of these.
SUM = '''import unittest

from overgear import adder


class AdderTest(unittest.TestCase):
    def test_nothing_added(self):
        found = adder.add(2, 0)
        self.assertEqual(found, 2)

    def test_it_can_be_called(self):
        self.assertTrue(callable(adder.add))
'''
SAVED = {"a value that is set again": SUM.replace("add(2, 0)\n", "add(2, 0)\n        found = 2\n"),
         "a patch in a setUp": SUM.replace("TestCase):\n", "TestCase):\n    def setUp(self):\n        adder.add = lambda a, b: a + b\n\n"),
         "an assertion of its own": SUM.replace("TestCase):\n", "TestCase):\n    def assertEqual(self, *args):\n        pass\n\n"),
         "a mark": SUM.replace("TestCase):\n", "TestCase):\n    __unittest_skip__ = True\n\n"),
         "a skip that is called": SUM + "\n\nunittest.skip('later')(AdderTest)\n",
         "a test taken off its class": SUM + "\n\ndelattr(AdderTest, 'test_nothing_added')\n",
         "a load_tests": SUM + "\n\ndef load_tests(loader, tests, pattern):\n    return unittest.TestSuite([AdderTest('test_it_can_be_called')])\n"}


def added(line: str) -> str:
    """The adder's tests with one test more, which asserts `line`."""
    return ADDER_TEST + "\n    def test_more(self):\n        self.assertTrue(%s)\n" % line


class SelfcheckBase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = os.path.realpath(scratch.name)
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in [name for name in os.environ if name.startswith(("FIREMINE_", "OVERGEAR_", "XDG_CONFIG", "XDG_DATA", "XDG_STATE"))]:
            del os.environ[name]
        self.home = os.environ["HOME"] = os.path.join(self.scratch, "home")
        self.tree, self.base, self.out = (os.path.join(self.scratch, name) for name in ("tree", "base", "out"))
        for directory in (self.home, self.tree, self.base, self.out):
            os.makedirs(directory)

    def command(self, *words) -> tuple:
        """(the exit code, what was printed) of a command of the module, given as its command line."""
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = selfcheck.main([str(word) for word in words])
        return code, said.getvalue()

    def inside(self, program: str, *words, **env) -> subprocess.CompletedProcess:
        """A Python program run in the sandbox of the tree."""
        return subprocess.run([*selfcheck.sandbox(self.tree, self.out), sys.executable, "-c", program, *map(str, words)], env={**selfcheck.tree_env(), **env}, capture_output=True, text=True,
                              timeout=60)

    def wait_for(self, name: str) -> None:
        """Until the code that runs has made the file `name` in the directory that it may write in."""
        deadline = time.monotonic() + 30
        while not os.path.exists(os.path.join(self.out, name)):
            self.assertLess(time.monotonic(), deadline, "%s was not made" % name)
            time.sleep(0.01)

    @contextlib.contextmanager
    def limit(self, seconds: float):
        """A module that hangs is stopped after `seconds`, which count from the moment when it has printed `waiting`: a loaded machine can take longer than that to start it."""
        class Popen(subprocess.Popen):
            def __init__(self, *args, stdout=None, **kwargs):
                self.log = stdout
                super().__init__(*args, stdout=stdout, **kwargs)

            def communicate(self, input=None, timeout=None):
                if timeout == seconds:
                    fast.until(lambda: self.poll() is not None or "waiting" in read("/", self.log.name))
                return super().communicate(input, timeout)

        with mock.patch.object(selfcheck, "MODULE_TIMEOUT_S", seconds), mock.patch.object(subprocess, "Popen", Popen):
            yield

    def running(self, word: str) -> list:
        """The processes of the machine with `word` in their command line and the test's directory as theirs, once they have had two seconds to end."""
        for _ in range(40):
            found = []
            for pid in filter(str.isdigit, os.listdir("/proc")):
                with contextlib.suppress(OSError):
                    if word in read("/proc", pid + "/cmdline").split("\0") and self.scratch in os.readlink("/proc/%s/cwd" % pid):
                        found.append(pid)
            if not found:
                return []
            time.sleep(0.05)
        return found

    def repository(self, files: dict, change: dict) -> tuple:
        """The tree as a repository whose one commit holds `files`, the base as a copy of it, and then `change` (a file's text, None for one that is taken away) in the tree alone. Returns the commit and the
        file that holds the change as a diff."""
        for directory in (self.tree, self.base, self.out):
            shutil.rmtree(directory)
            os.makedirs(directory)
        for name, text in files.items():
            write(self.tree, name, text)
        git(self.tree, "init", "-q")
        git(self.tree, "add", "-A")
        git(self.tree, "commit", "-q", "--allow-empty", "-m", "base")
        commit = git(self.tree, "rev-parse", "HEAD").strip()
        shutil.copytree(self.tree, self.base, dirs_exist_ok=True)
        for name, text in change.items():
            if text is None:
                os.unlink(os.path.join(self.tree, name))
            else:
                write(self.tree, name, text)
        write(self.scratch, "change.diff", trees.diff(self.tree, commit))
        return commit, os.path.join(self.scratch, "change.diff")


@needs_bwrap
class SandboxTest(SelfcheckBase):
    def test_the_sandbox_writes_only_in_out_and_sees_no_card_no_port_and_no_process_of_the_host(self):
        write(self.tree, "word.txt", "in the tree")
        home = os.path.join(self.tree, "home")  # a home that the sandbox sees: the test's own is in /tmp
        os.makedirs(home)
        sleeper = subprocess.Popen(["sleep", "60"])
        self.addCleanup(sleeper.wait)
        self.addCleanup(sleeper.kill)
        with socket.create_server(("127.0.0.1", 0)) as server:
            socket.create_connection(server.getsockname()).close()  # outside it answers
            done = self.inside(WALLS, self.tree, self.out, home, sleeper.pid, server.getsockname()[1])
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout), {"cwd": self.tree, "tree": "OSError", "home": "OSError", "etc": "OSError", "out": "done", "cards": [], "run": [], "port": "ConnectionRefusedError",
                                                   "process": "ProcessLookupError", "read": "in the tree"})
        self.assertIsNone(sleeper.poll())  # it runs still
        self.assertEqual(read(self.out, "written"), "x")

    def test_what_a_test_leaves_running_ends_with_the_sandbox(self):
        seconds = "60.%d" % os.getpid()  # an argument that no other `sleep` of the machine has
        done = self.inside("import subprocess, sys\nsubprocess.Popen(['sleep', sys.argv[1]], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\nprint('left')", seconds)
        self.assertEqual(done.stdout, "left\n")
        self.assertEqual(self.running(seconds), [])

    def test_a_sandbox_starts_inside_a_sandbox(self):
        words = selfcheck.sandbox(self.tree, self.out)
        done = subprocess.run([*words, *words, "sh", "-c", "pwd"], env=selfcheck.tree_env(), capture_output=True, text=True, timeout=60)
        self.assertEqual((done.returncode, done.stdout), (0, self.tree + "\n"), done.stderr)

    def test_the_owners_keys_are_hidden_from_a_tree(self):
        """What a failed test prints goes into the next attempt's task, which the `claude` driver sends out."""
        home = os.environ["HOME"] = os.path.join(self.tree, "home")  # where the sandbox would see it: the tree is the one place of the test that it reads
        keys = {".ssh/id_ed25519": "ssh key", ".gnupg/private-keys-v1.d/a.key": "gpg key", ".claude/.credentials.json": "claude token", ".claude.json": "claude state", ".claude.json.backup": "claude state",
                "dotfiles/gh/hosts.yml": "github token", ".local/state/firemine/claude-terminal.json": "the secret of Claude Code's page", ".local/state/firemine/.tmp-a1": "the same, half written",
                ".local/state/firemine/ssh/a1": "an open login", ".config/firemine/config.json": json.dumps({"api_key": "launcher key", "api_key_file": "~/keys/launcher.key"}),
                ".config/firemine/config.json.before": "launcher key", "keys/launcher.key": "launcher key", ".config/firemine/keys/two.key": "launcher key", ".config/firemine/keys/older": "launcher key"}
        keys.update({os.path.join(name, "login"): "the login of another program" for name in selfcheck.LOGINS})
        os.environ["FIREMINE_API_KEY_FILE"] = os.path.join(home, ".config", "firemine", "keys", "two.key")  # in a folder that is hidden as a whole
        others = {"notes.txt": "a note", ".config/other/settings": "a setting", ".local/state/firemine/calibration.log": "a log", ".cache/huggingface/hub/readme": "a card", ".local/share/fonts/a": "a font"}
        for name, text in {**keys, **others}.items():
            write(home, name, text)
        os.symlink("../dotfiles/gh", os.path.join(home, ".config", "gh"))  # a link is no way around: what it leads to is hidden
        os.symlink(".ssh", os.path.join(home, "shortcut"))  # nor is one that leads to a hidden place
        paths = [os.path.join(home, name) for name in (*keys, ".config/gh/hosts.yml", "shortcut/id_ed25519", *others)]
        done = self.inside(READER, *paths)
        self.assertEqual(done.returncode, 0, done.stderr)
        found = {os.path.relpath(path, home): text for path, text in json.loads(done.stdout).items()}
        self.assertEqual({name for name, text in found.items() if text is not None}, set(others))
        self.assertEqual((found["notes.txt"], read(home, ".ssh/id_ed25519")), ("a note", "ssh key"))  # and they are where they were
        for name in (".ssh/new", "new", ".config/new"):  # and there is no place to write in, though the folders that held them are made again
            self.assertNotEqual(self.inside("open(%r, 'w')" % os.path.join(home, name)).returncode, 0, name)

    def test_a_sandbox_behind_the_wall_of_a_build_hides_them_too(self):
        """`code build` makes the variant of a tree of firemine's own source so. The launcher's configuration, which names the file of the key, is not there to be read then."""
        home = os.environ["HOME"] = os.path.join(self.tree, "home")
        write(home, ".config/firemine/config.json", json.dumps({"api_key_file": "~/keys/launcher.key"}))
        for name in (".ssh/id_ed25519", "keys/launcher.key", "keys/readme"):
            write(home, name, name)
        start = "import subprocess, sys\nfrom overgear import selfcheck\nsys.exit(subprocess.run([*selfcheck.sandbox(*sys.argv[1:3]), sys.executable, '-c', *sys.argv[3:]]).returncode)"
        paths = [os.path.join(home, name) for name in (".ssh/id_ed25519", ".config/firemine/config.json", "keys/launcher.key", "keys/readme")]
        done = subprocess.run([*selfcheck.without_keys(), sys.executable, "-c", start, self.tree, self.out, READER, *paths], cwd=REPO, env=selfcheck.tree_env(), capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(list(json.loads(done.stdout).values()), [None, None, None, "keys/readme"])

    def test_the_configuration_that_a_variable_names_is_hidden_with_its_key_file(self):
        places = os.path.join(self.tree, "places")
        write(places, "firemine.json", json.dumps({"api_key_file": os.path.join(places, "one.key"), "state_dir": os.path.join(places, "state")}))
        names = ["firemine.json", "firemine.json.before", "one.key", "two.key", "state/claude-terminal.json", "firemine.jsonl", "other", "state/other"]
        for name in names[1:]:
            write(places, name, name)
        os.environ.update(FIREMINE_CONFIG=os.path.join(places, "firemine.json"), FIREMINE_API_KEY_FILE=os.path.join(places, "two.key"))
        done = self.inside(READER, *(os.path.join(places, name) for name in names))
        self.assertEqual([os.path.relpath(path, places) for path, text in json.loads(done.stdout).items() if text is not None], names[-3:])

    def test_a_home_that_the_sandbox_does_not_see_stays_out_of_it(self):
        """The test's own is in /tmp, of which the sandbox has one of its own: a folder that holds a key is made again only where it shows."""
        write(self.home, "notes.txt", "a note")
        self.assertEqual(list(json.loads(self.inside(READER, os.path.join(self.home, "notes.txt")).stdout).values()), [None])

    def test_an_entry_that_cannot_be_looked_at_is_left_out(self):
        """The folder of another computer that does not answer any more, say: `bwrap` stops at one, and with it every build."""
        write(self.home, "other-computer/notes.txt", "a note")
        gone, stat = os.path.join(self.home, "other-computer"), os.stat

        def look(path, *args, **options):
            if path == gone:
                raise OSError(errno.ENOTCONN, os.strerror(errno.ENOTCONN), path)
            return stat(path, *args, **options)

        self.assertIn(gone, selfcheck.without_keys())
        with mock.patch.object(os, "stat", look):
            self.assertNotIn(gone, selfcheck.without_keys())

    def test_a_folder_that_cannot_be_listed_is_left_empty(self):
        """Its key is hidden all the same. What else is in it cannot be put back."""
        places = os.path.join(self.tree, "places")
        write(places, "one.key", "KEY")
        os.environ["FIREMINE_API_KEY_FILE"] = os.path.join(places, "one.key")
        os.chmod(places, 0o311)
        self.addCleanup(os.chmod, places, 0o755)
        self.assertEqual(read(places, "one.key"), "KEY")  # who knows its name reads it
        done = self.inside(READER, os.path.join(places, "one.key"))
        self.assertEqual((done.returncode, list(json.loads(done.stdout).values())), (0, [None]), done.stderr)

    def test_a_key_that_is_written_while_the_code_runs_stays_hidden(self):
        """Claude Code and the launcher write a file beside the old one and rename it over: the kernel then takes away whatever was mounted over the old one, in every sandbox. And a login may be made in
        that time, or a copy of a file be kept."""
        home = os.environ["HOME"] = os.path.join(self.tree, "home")
        os.environ["FIREMINE_CONFIG"] = os.path.join(home, "places", "firemine.json")
        config = json.dumps({"api_key": "KEY", "api_key_file": "~/keys/launcher.key"})
        there = {".claude.json": "KEY", "keys/launcher.key": "KEY", "places/firemine.json": config, ".local/state/firemine/claude-terminal.json": "KEY", ".claude/.credentials.json": "KEY"}
        later = [".claude.json.backup.2", "places/firemine.json.before", ".claude/.credentials.json.new", ".config/gh/hosts.yml", ".gnupg/private-keys-v1.d/a.key", ".local/state/firemine/.tmp-x1"]
        others = ["notes.txt", "keys/readme", ".cache/log", ".local/state/firemine/calibration.log"]
        for name, wall in (("the sandbox of a tree", lambda: selfcheck.sandbox(self.tree, self.out)), ("the wall of a build", selfcheck.without_keys)):
            with self.subTest(name):
                for folder in (home, self.out):
                    shutil.rmtree(folder, ignore_errors=True)
                os.makedirs(self.out)
                for path in (*there, *others):
                    write(home, path, there.get(path, "before"))
                os.makedirs(os.path.join(home, ".config"))  # nobody has logged in with `gh` yet
                paths = [os.path.join(home, path) for path in (*there, *later, *others)]
                running = subprocess.Popen([*wall(), sys.executable, "-c", TWICE, self.out, *paths], env=selfcheck.tree_env(), stdout=subprocess.PIPE, text=True)
                self.addCleanup(running.wait)
                self.addCleanup(running.kill)
                self.wait_for("looked")
                for path in (*there, *later, *others):
                    write(home, path + ".beside", there.get(path, "KEY" if path in later else "after"))
                    os.replace(os.path.join(home, path + ".beside"), os.path.join(home, path))
                write(self.out, "changed", "")
                before, after = json.loads(running.communicate(timeout=60)[0])
                for when, found, words in (("before", before, "before"), ("after", after, "after")):
                    seen = {os.path.relpath(path, home): text for path, text in found.items() if text is not None}
                    self.assertEqual(sorted(seen), sorted(others), when)
                    self.assertEqual(seen[".cache/log"], words)  # what is in a folder that holds no key is as it is on the machine at any moment

    def test_a_configuration_that_cannot_be_read_runs_nothing(self):
        """The file of the key is not known then, and what is not known is not hidden."""
        write(self.home, ".config/firemine/config.json", '{"api_key_file": ')
        with self.assertRaisesRegex(selfcheck.SelfcheckError, "config.json.*cannot be hidden from the code of a session; correct it"):
            selfcheck.sandbox(self.tree, self.out)

    def test_a_tree_in_the_directory_that_its_code_may_write_in_is_refused(self):
        for tree in (self.out, os.path.join(self.out, "base")):
            with self.subTest(tree=tree), self.assertRaisesRegex(selfcheck.SelfcheckError, "where its code may write"):
                selfcheck.sandbox(tree, self.out)

    def test_walls_that_the_machine_cannot_make_are_no_verdict(self):
        """A kernel that gives no namespaces, say: `bwrap` ends with 1, as a test that fails does."""
        commit, _ = self.repository(FILES, {"overgear/adder.py": FIXED})
        with mock.patch.object(selfcheck, "_walls", return_value=["--ro-bind", "/nowhere", "/nowhere"]):
            code, said = self.command("compile", "--tree", self.tree, "--commit", commit, "--out", self.out)
        self.assertEqual(code, 2)
        self.assertRegex(said, "^selfcheck: bwrap cannot make the walls that the code of a session runs behind (.*nowhere.*); correct what it names$")


class WithoutBwrapTest(SelfcheckBase):
    def test_without_bwrap_nothing_runs(self):
        commit, change = self.repository(FILES, {"tests/overgear/test_adder.py": "open(%r, 'w')\n" % os.path.join(self.out, "work", "ran")})
        words = "bwrap is not installed, and the code of a session is not run without it; install bubblewrap"
        with mock.patch.object(shutil, "which", return_value=None):
            for run in (lambda: selfcheck.sandbox(self.tree, self.out), selfcheck.without_keys):
                with self.assertRaises(selfcheck.SelfcheckError) as raised:
                    run()
                self.assertEqual(str(raised.exception), words)
            self.assertIsInstance(raised.exception, ValueError)
            for command in (["compile", "--commit", commit], ["new-test", "--base", self.base, "--diff", change], ["suites", "--base", self.base, "--diff", change]):
                with self.subTest(command=command[0]):
                    code, said = self.command(*command, "--tree", self.tree, "--out", self.out)
                    self.assertEqual((code, said.splitlines()[-1]), (2, "selfcheck: " + words))
        self.assertFalse(os.path.exists(os.path.join(self.out, "work", "ran")))


class EnvironmentTest(SelfcheckBase):
    def test_the_variables_of_the_batchs_job_do_not_reach_the_tree(self):
        os.environ.update(OVERGEAR_JOB="/lab/job.json", OVERGEAR_BASE_VALUE="7", FIREMINE_CONFIG="/x/config.json", FIREMINE_API_KEY="key", ANTHROPIC_BASE_URL="http://127.0.0.1:1", PYTHONPATH=REPO,
                          TMPDIR="/tmp/of-the-caller", LANG="C.UTF-8")
        env = selfcheck.tree_env()
        self.assertEqual([name for name in env if name.startswith(("OVERGEAR_", "FIREMINE_", "ANTHROPIC_")) or name in ("PYTHONPATH", "TMPDIR")], [])
        self.assertEqual((env["PYTHONDONTWRITEBYTECODE"], env["LANG"], env["PATH"], env["HOME"]), ("1", "C.UTF-8", os.environ["PATH"], self.home))
        self.assertEqual(os.environ["OVERGEAR_JOB"], "/lab/job.json")  # the caller's own stays

    @needs_bwrap
    def test_the_trees_code_runs_and_not_the_repositorys(self):
        os.environ["PYTHONPATH"] = REPO  # as the checks of a fix job give it, to find this module
        self.repository(FILES, {"tests/overgear/test_where.py": "import unittest\nimport overgear\n\n\nclass WhereTest(unittest.TestCase):\n    def test_where(self):\n        print(overgear.__file__)\n"})
        result = selfcheck.run_module(self.tree, self.out, "tests.overgear.test_where")
        self.assertEqual((result["passed"], result["ran"]), (True, 1), result["text"])
        self.assertIn(os.path.join(self.tree, "overgear", "__init__.py"), result["text"].splitlines())


    @needs_bwrap
    def test_the_trees_code_runs_in_a_job_of_overgear(self):
        """`jobs.submit` keeps the working directory off `sys.path` in every job (PYTHONSAFEPATH), and the working directory is where the tree's own code is found: with it no module of a tree imports."""
        os.environ.update(PYTHONPATH=REPO, PYTHONSAFEPATH="1")
        self.repository(FILES, {})
        result = selfcheck.run_module(self.tree, self.out, "tests.overgear.test_adder")
        self.assertEqual((result["passed"], result["ran"]), (True, 1), result["text"])
        self.assertEqual(self.inside("from overgear import adder; print(adder.__file__)").stdout.strip(), os.path.join(self.tree, "overgear", "adder.py"))

    @needs_bwrap
    def test_the_processes_of_a_module_share_their_bytecode_and_leave_none_behind(self):
        """The tree is read-only. With no bytecode each process that a test starts compiles the sources again: a job of overgear starts in 1.0 s and not in 0.25 s, and tests that wait for one failed."""
        look = "import importlib.util, os\nfrom overgear import adder\nprint(os.path.isfile(importlib.util.cache_from_source(adder.__file__)))\n"
        self.repository(FILES, {"tests/overgear/test_cache.py": "import subprocess, sys, unittest\n\n\nclass CacheTest(unittest.TestCase):\n    def test_cache(self):\n"
                                                                "        for _ in range(2):\n            print(subprocess.run([sys.executable, '-c', %r], capture_output=True, text=True).stdout)\n" % look})
        result = selfcheck.run_module(self.tree, self.out, "tests.overgear.test_cache")
        self.assertEqual((result["passed"], result["text"].count("True\n")), (True, 2), result["text"])
        self.assertEqual([folder for root in (self.tree, self.out) for folder, _, _ in os.walk(root) if folder.endswith("__pycache__")], [])
        self.assertEqual(os.listdir(os.path.join(self.out, "work")), [])


class RealConfigTest(SelfcheckBase):
    def owners(self, config: dict) -> None:
        write(self.home, ".config/firemine/config.json", json.dumps(config))

    def made(self) -> dict:
        path = selfcheck.real_config(self.out)
        self.assertEqual(path, os.path.join(self.out, "config.json"))
        return json.loads(read(self.out, "config.json"))

    def test_the_configuration_names_the_real_models_and_builds_and_no_key(self):
        data = os.path.join(self.scratch, "data")
        for name in ("registry.json", "bench.json", "calibration.json"):
            write(data, name, json.dumps({"schema_version": 1, "of": name}))
        write(self.home, "launcher.key", "a secret")
        self.owners({"api_key": "a secret", "api_key_file": "~/launcher.key", "data_dir": data, "state_dir": "/home/state", "claude_code": {"model": "brain"}, "strata_nemochonk": {"spec": 5},
                     "llama": {"llama-hip": {"server_bin": "/mine/llama-server"}}})
        os.environ.update(FIREMINE_PORT="8099", FIREMINE_API_KEY="a secret", FIREMINE_GPU="1")
        config = self.made()
        root, usual = firemine_config.REPO_ROOT, os.path.join(self.home, ".local", "share", "firemine")
        self.assertEqual(config["models_dir"], os.path.join(root, "models"))
        self.assertEqual(config["llama"], {"llama-vulkan": {"server_bin": os.path.join(root, "build-llama", "vulkan", "bin", "llama-server")}, "llama-hip": {"server_bin": "/mine/llama-server"},
                                           "llama-next-vulkan": {"server_bin": os.path.join(root, "build-llama-next", "vulkan", "bin", "llama-server")},
                                           "llama-next-hip": {"server_bin": os.path.join(root, "build-llama-next", "hip", "bin", "llama-server")},
                                           "llama-fm-vulkan": {"server_bin": os.path.join(root, "build-llama-fm", "vulkan", "bin", "llama-server")},
                                           "llama-fm-hip": {"server_bin": os.path.join(root, "build-llama-fm", "hip", "bin", "llama-server")}})
        self.assertEqual(config["strata_nemochonk"], {"exe": os.path.join(root, "build-strata-nemochonk", "strata-nemochonk"), "spec": 5,
                                                      "python": os.path.join(usual, "venv-strata-q4", "bin", "python")})
        self.assertEqual((config["port"], config["gpu"], config["claude_code"]), (8099, 1, {"model": "brain"}))  # his variables are over his file
        self.assertEqual((config["api_key"], config["api_key_file"]), (None, None))
        self.assertNotIn("a secret", read(self.out, "config.json"))
        self.assertEqual((config["state_dir"], config["data_dir"]), (os.path.join(self.out, "state"), os.path.join(self.out, "data")))
        for name in ("registry.json", "bench.json", "calibration.json"):  # copies: `Registry.list` writes the file again when a fix raises DESCRIPTOR_VERSION
            self.assertEqual(json.loads(read(self.out, "data/" + name))["of"], name)
        loaded = firemine_config.load(env={}, file_path=os.path.join(self.out, "config.json"))  # the launcher reads it, with no key file to look for
        self.assertEqual((loaded["api_key"], loaded["models_dir"]), (None, os.path.join(root, "models")))

    def test_a_default_that_is_no_path_is_the_trees_own(self):
        """Laid whole, the repository's defaults would hide one that a fix changes (seen: `cpu_threads` 8 read as 12), and the brain would move at the next restart."""
        self.owners({"claude_code": {"model": "brain"}})
        config = self.made()
        self.assertEqual(set(config["strata_nemochonk"]), {"exe", "python"})  # `root` is in the cache, which is where it is for every tree
        self.assertEqual({name for name in ("repo_root", "port", "gpu", "rocm_path", "engine_start_timeout_s", "host", "cost") if name in config}, set())
        with mock.patch.object(firemine_config, "defaults", return_value={**firemine_config.defaults(), "engine_start_timeout_s": 60.0}):  # a tree with another default
            self.assertEqual(firemine_config.load(env={}, file_path=os.path.join(self.out, "config.json"))["engine_start_timeout_s"], 60.0)

    def test_an_owner_with_no_configuration_and_no_data_has_the_defaults(self):
        config = self.made()
        self.assertEqual(config["models_dir"], os.path.join(firemine_config.REPO_ROOT, "models"))
        self.assertEqual(os.listdir(os.path.join(self.out, "data")), [])


class ModulesTest(SelfcheckBase):
    def test_modules_of(self):
        for name in ("tests/launcher/test_matrix.py", "tests/launcher/test_llama.py", "tests/overgear/test_arms.py", "tests/overgear/test_recipes.py", "tests/overgear/test_docs.py"):
            write(self.tree, name, "")
        cases = {"tests/launcher/test_matrix.py": ["tests.launcher.test_matrix"], "firemine/matrix.py": ["tests.launcher.test_matrix"], "firemine/engines/llama.py": ["tests.launcher.test_llama"],
                 "overgear/arms.py": ["tests.overgear.test_arms"], "overgear/recipes/a.json": ["tests.overgear.test_recipes"], "overgear/recipes/README.md": ["tests.overgear.test_docs", "tests.overgear.test_recipes"],
                 "overgear/docs/RULES.md": ["tests.overgear.test_docs"], "README.md": ["tests.overgear.test_docs"], "docs/multi-engine.md": ["tests.overgear.test_docs"],
                 # no module of that name in the tree, no test at all, a test's helper, a test that the change takes away
                 "overgear/stats.py": [], "firemine/gui/index.html": [], "tests/launcher/fixtures.py": [], "tests/overgear/test_gone.py": [], "firemine/engines/deep/llama.py": []}
        for path, modules in cases.items():
            with self.subTest(path=path):
                self.assertEqual(selfcheck.modules_of([path], self.tree), modules)
        self.assertEqual(selfcheck.modules_of(["overgear/arms.py", "tests/overgear/test_arms.py", "README.md"], self.tree), ["tests.overgear.test_arms", "tests.overgear.test_docs"])  # each once

    def test_the_files_of_a_change_are_read_by_git(self):
        self.repository({**FILES, "with space.txt": "a\n", "gone.txt": "b\n"}, {"overgear/adder.py": FIXED, "with space.txt": "c\n", "gone.txt": None, "caffè.txt": "d\n", "data.bin": "\0\1"})
        self.assertEqual(sorted(selfcheck.changed_paths(read(self.scratch, "change.diff"))), ["caffè.txt", "data.bin", "gone.txt", "overgear/adder.py", "with space.txt"])
        self.assertEqual(selfcheck.changed_paths(""), [])
        with self.assertRaisesRegex(selfcheck.SelfcheckError, "the change is no patch that git reads"):
            selfcheck.changed_paths("not a patch\n")


@needs_bwrap
class RedTestsTest(SelfcheckBase):
    """The names by which what is red in a tree is compared with what is red on the base."""

    def red(self, text: str) -> tuple:
        """What is red in a module of that text, as the run of it says, and the run."""
        self.repository(FILES, {"tests/overgear/test_words.py": text})
        result = selfcheck.run_module(self.tree, self.out, "tests.overgear.test_words")
        self.assertEqual(selfcheck.red_tests(self.out, result), result["red"])
        return result["red"], result

    def test_a_red_test_has_the_name_that_unittest_gives_it(self):
        """A test, a sub-test, the set-up of a class. What a test prints is no name, whatever it looks like, and the caller's wish for colours, which stand inside `unittest`'s words, is not the module's."""
        os.environ["FORCE_COLOR"] = "1"
        name = "%s (tests.overgear.test_words.WordsTest.%s)"
        red, result = self.red(WORDS)
        self.assertEqual(red, {name % (("test_fails",) * 2), name % (("test_ends_in_an_error",) * 2), name % (("test_was_to_fail",) * 2), "setUpClass (tests.overgear.test_words.SetUpTest)",
                               *(name % (("test_parts",) * 2) + " [part] (name=%r)" % part for part in ("b, c", "d"))}, result["text"])
        self.assertEqual(self.red(ADDER_TEST)[0], set())

    def test_a_module_without_a_test_to_name_is_red_by_its_own_name(self):
        """It does not import, it runs no test, or something else than `unittest` ended it, also after its last word: the tests that it names then are not all that is wrong."""
        crash = OLD.replace("import unittest", "import atexit, os, signal, unittest\n\natexit.register(os.kill, os.getpid(), signal.SIGKILL)", 1)
        for how, text in (("a name that is not there", "from overgear.adder import missing\n"), ("no Python", "def\n"), ("no test", "x = 1\n"), ("another exit code", "raise SystemExit(3)\n"), ("a signal", crash)):
            with self.subTest(how):
                red, result = self.red(text)
                self.assertEqual(red, {"tests.overgear.test_words"}, result["text"])
        self.assertIn("FAIL: test_old ", result["text"])
        with mock.patch.object(selfcheck, "MODULE_TIMEOUT_S", 1.0):
            self.assertEqual(self.red("import time\ntime.sleep(60)\n")[0], {"tests.overgear.test_words"})


@needs_bwrap
class CompileTest(SelfcheckBase):
    def compiled(self, change: dict, files: dict = FILES) -> tuple:
        commit, _ = self.repository(files, change)
        return self.command("compile", "--tree", self.tree, "--commit", commit, "--out", os.path.join(self.out, "build"))  # a directory that is not there yet

    def test_an_unchanged_tree_compiles(self):
        self.assertEqual(self.compiled({}), (0, "nothing is changed\n"))

    def test_the_modules_of_the_change_run(self):
        code, said = self.compiled({"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": added("adder.add(2, 3) == 5")})
        self.assertEqual((code, said.splitlines()[-1]), (0, "1 modules of the change, 2 tests, 0 skipped: 0 newly red"), said)
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "build"))), ["tests.overgear.test_adder.log", "work"])  # the base is asked for a red test alone

    def test_a_module_that_fails_shows_its_words(self):
        code, said = self.compiled({"tests/overgear/test_adder.py": added("adder.add(2, 3) == 5")})
        self.assertEqual(code, 1)
        self.assertIn("FAIL: " + MORE, said)
        self.assertIn("False is not true", said)
        self.assertEqual(said.splitlines()[-1], "1 modules of the change, 2 tests, 0 skipped: 1 newly red: " + MORE)

    def test_the_build_of_a_change_passes_over_an_old_red_test(self):
        """The base of a red module is the commit of the change, with the files that it has in the repository and not those of the tree."""
        files = {**FILES, "tests/overgear/test_adder.py": OLD}
        listed = "red on the base too, for a person to look at: " + RED_FOR_GOOD
        code, said = self.compiled({"overgear/adder.py": FIXED}, files)
        self.assertEqual((code, said.splitlines()), (0, [listed, "1 modules of the change, 2 tests, 0 skipped: 0 newly red"]))
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "build", "base"))), ["tests.overgear.test_adder.log", "work"])  # the files of the base are gone
        code, said = self.compiled({"overgear/adder.py": SEVEN}, files)
        self.assertEqual((code, said.splitlines()[-2:]), (1, [listed, "1 modules of the change, 2 tests, 0 skipped: 1 newly red: " + NOTHING_ADDED]), said)

    def test_a_new_module_that_does_not_import_fails(self):
        """`unittest` has the same words for a module that does not import and for one that is not there: asked for this one, the base would have it red too."""
        code, said = self.compiled({"tests/overgear/test_more.py": "from overgear.adder import missing\n"})
        self.assertEqual((code, said.splitlines()[-1]), (1, "1 modules of the change, 1 tests, 0 skipped: 1 newly red: tests.overgear.test_more"), said)

    def test_a_file_that_does_not_parse_is_named_and_no_test_runs(self):
        code, said = self.compiled({"overgear/adder.py": "def add(a, b)\n", "overgear/table.json": "{,}", "overgear/good.json": "{}", "tests/overgear/test_adder.py": added("True")})
        self.assertEqual(code, 1)
        self.assertRegex(said, r"(?m)^overgear/adder\.py: expected ':' \(adder\.py, line 1\)$")
        self.assertRegex(said, r"(?m)^overgear/table\.json: ")
        self.assertNotIn("good.json", said)
        self.assertNotIn("modules of the change", said)

    def test_a_link_to_a_key_prints_nothing_of_it(self):
        os.environ["HOME"] = home = os.path.join(self.tree, "home")
        commit, _ = self.repository(FILES, {"home/.ssh/id": "SECRET WORDS\n"})
        os.symlink(os.path.join(home, ".ssh", "id"), os.path.join(self.tree, "overgear", "leak.py"))
        code, said = self.command("compile", "--tree", self.tree, "--commit", commit, "--out", self.out)
        self.assertEqual(code, 1)
        self.assertIn("overgear/leak.py", said)
        self.assertNotIn("SECRET", said)

    def test_a_removed_file_is_nothing_to_read(self):
        code, said = self.compiled({"overgear/old.py": None, "overgear/old.json": None}, {**FILES, "overgear/old.py": "x = 1\n", "overgear/old.json": "{}"})
        self.assertEqual((code, said), (0, "0 modules of the change, 0 tests, 0 skipped: 0 newly red\n"))

    def test_it_runs_behind_the_wall_of_every_build(self):
        """As a code job builds its tree (`code.bounded_run`): the repository's module as a process of its own, whose sandbox starts inside the wall that hides the user's keys, and its exit code."""
        for line, exit_code in (("adder.add(2, 3) == 5", 0), ("adder.add(2, 3) == 6", 1)):
            with self.subTest(line=line):
                commit, _ = self.repository(FILES, {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": added(line)})
                argv = [sys.executable, "-B", "-m", "overgear.selfcheck", "compile", "--tree", self.tree, "--commit", commit, "--out", self.out]
                with open(os.path.join(self.scratch, "build.log"), "wb") as log:
                    done = overgear_code.bounded_run()(argv, cwd=REPO, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                said = read(self.scratch, "build.log")
                self.assertEqual((done.returncode, said.splitlines()[-1].split(":")[0]), (exit_code, "1 modules of the change, 2 tests, 0 skipped"), said)

    def test_a_tree_that_is_gone_cannot_be_checked(self):
        code, said = self.command("compile", "--tree", os.path.join(self.scratch, "nowhere"), "--commit", "a" * 40, "--out", self.out)
        self.assertEqual(code, 2)
        self.assertRegex(said, r"^selfcheck: ")


@needs_bwrap
class NewTestTest(SelfcheckBase):
    def test_new_test(self):
        good = {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": added("adder.add(2, 3) == 5")}
        old = {**FILES, "tests/overgear/test_adder.py": OLD}
        broken = {**FILES, "tests/overgear/test_adder.py": "from overgear.adder import missing\n" + ADDER_TEST}
        cases = {"an empty change": (FILES, {}, 4, "no test in the change"),
                 "a fixture alone": (FILES, {"tests/overgear/data.json": "{}", "overgear/adder.py": FIXED}, 4, "no test in the change"),
                 "a test that passes without the change": (FILES, {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": added("adder.add(3, 0) == 3")}, 1,
                                                           "passes without the change: tests.overgear.test_adder"),
                 "a test that fails with it": (FILES, {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": added("adder.add(2, 3) == 6")}, 1, "fails with the change: " + MORE),
                 "a module that has no test to name as the base has it": (broken, {**good, "tests/overgear/test_adder.py": broken["tests/overgear/test_adder.py"] + "\n    # more\n"}, 2,
                                                                          "fails on the base as it is, so nothing is proved: tests.overgear.test_adder"),
                 "a red test that the base has": (old, {**good, "tests/overgear/test_adder.py": OLD + "\n    # more\n"}, 1, "passes without the change: tests.overgear.test_adder"),
                 "a good one": (FILES, good, 0, "fails without the change and passes with it: " + MORE),
                 "a new module": (FILES, {"overgear/adder.py": FIXED, "tests/overgear/test_more.py": added("adder.add(2, 3) == 5")}, 0,
                                  "fails without the change and passes with it: " + MORE.replace("test_adder", "test_more")),
                 "a new module that imports what the change adds": (FILES, {"overgear/adder.py": FIXED + "\n\nplus = add\n", "tests/overgear/test_more.py": ADDER_TEST.replace("import adder", "import adder\nfrom overgear.adder import plus")},
                                                                    0, "fails without the change and passes with it: tests.overgear.test_more"),
                 "one that proves it and one that does not": (FILES, {**good, "tests/overgear/test_more.py": ADDER_TEST}, 0, "fails without the change and passes with it: " + MORE)}
        for name, (files, change, exit_code, words) in cases.items():
            with self.subTest(name):
                _, diff = self.repository(files, change)
                code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
                self.assertEqual((code, said.splitlines()[-1]), (exit_code, words), said)
                self.assertEqual([entry for entry in os.listdir(self.out) if os.path.exists(os.path.join(self.out, entry, "overgear"))], [])  # the copy is gone
                self.assertEqual(read(self.base, "overgear/adder.py"), files["overgear/adder.py"])

    def test_a_module_with_an_old_red_test_can_prove_a_repair(self):
        """The proof is a test, and so is what the change breaks: the one that was red before is neither."""
        more = OLD + "\n    def test_more(self):\n        self.assertEqual(adder.add(2, 3), %d)\n"
        for adder, sum_, exit_code, words in ((FIXED, 5, 0, "fails without the change and passes with it: " + MORE), (FIXED, 6, 1, "fails with the change: " + MORE), (SEVEN, 7, 1, "fails with the change: " + NOTHING_ADDED),
                                              (FIXED, -1, 1, "passes without the change: tests.overgear.test_adder")):
            with self.subTest(words=words, sum=sum_):
                _, diff = self.repository({**FILES, "tests/overgear/test_adder.py": OLD}, {"overgear/adder.py": adder, "tests/overgear/test_adder.py": more % sum_})
                code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
                self.assertEqual((code, said.splitlines()[-1]), (exit_code, words), said)

    def test_an_older_test_that_fails_once_beside_a_red_one_is_no_proof(self):
        """The red test has the module run twice each time, and the other one is red in one of the two runs."""
        for run in (3, 4):  # those of the copy with the change's tests: the first two are of the copy as it is
            with self.subTest(run=run):
                flaky = OLD.replace("import unittest", "import os, unittest", 1) + FLAKY % (os.path.join(self.out, "work", "runs"), run)
                _, diff = self.repository({**FILES, "tests/overgear/test_adder.py": flaky}, {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": flaky + "\n    def test_more(self):\n        pass\n"})
                code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
                self.assertEqual((code, said.splitlines()[-1]), (1, "passes without the change: tests.overgear.test_adder"), said)
                self.assertEqual(read(self.out, "work/runs"), "xxxx")

    def test_an_older_test_that_fails_once_is_no_proof(self):
        """The module of the change has older tests, and other work loads the machine. One of them that passes on the base as it is, fails once in the copy with the change's tests and passes in the tree
        would say that a new test, which passes everywhere, needs the change."""
        flaky = ADDER_TEST.replace("import unittest", "import os, unittest", 1) + FLAKY % (os.path.join(self.out, "work", "runs"), 2)
        _, diff = self.repository({**FILES, "tests/overgear/test_adder.py": flaky}, {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": flaky + "\n    def test_more(self):\n        pass\n"})
        code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
        self.assertEqual((code, said.splitlines()[-1]), (1, "passes without the change: tests.overgear.test_adder"), said)
        self.assertEqual(read(self.out, "work/runs"), "xxx")  # the base as it is, the copy with the change's tests, and that once more

    def test_two_older_tests_that_fail_once_each_are_no_proof(self):
        """One in each of the two runs of the copy with the change's tests: no test was red twice, and the new one passes everywhere."""
        older = COUNTED % (os.path.join(self.out, "work"), (2,), (3,))
        _, diff = self.repository({**FILES, "tests/overgear/test_adder.py": older}, {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": older + "\n    def test_more(self):\n        pass\n"})
        code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
        self.assertEqual((code, said.splitlines()[-1]), (1, "passes without the change: tests.overgear.test_adder"), said)
        self.assertEqual(read(self.out, "work/runs"), "xxx")  # the base as it is, and the copy with the change's tests twice

    def test_two_tests_that_fail_once_each_on_the_base_as_it_is_excuse_nothing(self):
        """One in each of the two runs of the copy as it is, and the change breaks the second for good. Its new test proves it all the same."""
        older = COUNTED % (os.path.join(self.out, "work"), (1,), (2,))
        _, diff = self.repository({**FILES, "tests/overgear/test_adder.py": older},
                                  {"overgear/adder.py": SEVEN, "tests/overgear/test_adder.py": older + "\n    def test_more(self):\n        self.assertEqual(adder.add(3, 4), 7)\n"})
        code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
        self.assertEqual((code, said.splitlines()[-1]), (1, "fails with the change: " + NOTHING_ADDED), said)

    def test_a_module_whose_second_run_names_no_test_proves_nothing(self):
        """The first run of the copy had a red test, and the second, in which something ends the module, cannot say that it was red again: that is no module whose tests pass."""
        for name, busy, ends, how, words in (
                ("the base as it is", (1,), 2, "raise SystemExit(3)", "fails on the base as it is, so nothing is proved: tests.overgear.test_adder"),
                ("the copy with the change's tests", (), 3, "os.kill(os.getpid(), signal.SIGKILL)",
                 "the machine ended it without the change, so nothing is proved (a test that can hang or fill the memory needs a limit of its own): tests.overgear.test_adder")):
            with self.subTest(name):
                older = COUNTED % (os.path.join(self.out, "work"), busy, ()) + "\n\nif NOW == %d:\n    %s\n" % (ends, how)
                more = older.replace("    def test_busy", "    def test_more(self):\n        self.assertEqual(adder.add(2, 3), 5)\n\n    def test_busy")
                _, diff = self.repository({**FILES, "tests/overgear/test_adder.py": older}, {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": more})
                code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
                self.assertEqual((code, said.splitlines()[-1]), (2, words), said)

    def test_a_test_of_the_base_that_fails_once_there_is_no_broken_base(self):
        flaky = ADDER_TEST.replace("import unittest", "import os, unittest", 1) + FLAKY % (os.path.join(self.out, "work", "runs"), 1)
        more = flaky + "\n    def test_more(self):\n        self.assertEqual(adder.add(2, 3), 5)\n"
        _, diff = self.repository({**FILES, "tests/overgear/test_adder.py": flaky}, {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": more})
        code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
        self.assertEqual((code, said.splitlines()[-1]), (0, "fails without the change and passes with it: test_more (tests.overgear.test_adder.FlakyTest.test_more)"), said)

    def test_a_module_that_does_not_end_on_the_base_proves_nothing(self):
        _, diff = self.repository({**FILES, "tests/overgear/test_adder.py": "import time\nfrom overgear import adder\ntime.sleep(60 if adder.add(2, 3) != 5 else 0)\n" + ADDER_TEST},
                                  {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": added("adder.add(2, 3) == 5")})
        with mock.patch.object(selfcheck, "MODULE_TIMEOUT_S", 1.0):
            code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
        self.assertEqual((code, said.splitlines()[-1]), (2, "fails on the base as it is, so nothing is proved: tests.overgear.test_adder"), said)

    def test_a_module_that_the_machine_ended_proves_nothing(self):
        """The memory guard kills it, or it hangs: that is no failure of the new test. One that hangs is not run again, for which the check has no time (`MODULE_TIMEOUT_S`)."""
        for how, runs in (("os.kill(os.getpid(), signal.SIGKILL)", 2), ("print('waiting', flush=True)\n            time.sleep(60)", 1)):
            with self.subTest(how):
                new = "import os, signal, time, unittest\n\nfrom overgear import adder\n\n\nclass MoreTest(unittest.TestCase):\n    def test_more(self):\n" \
                      "        with open(%r, 'a') as runs:\n            runs.write('x')\n        if adder.add(2, 3) != 5:\n            %s\n" % (os.path.join(self.out, "work", "runs"), how)
                _, diff = self.repository(FILES, {"overgear/adder.py": FIXED, "tests/overgear/test_more.py": new})
                with self.limit(1.0) if runs == 1 else contextlib.nullcontext():
                    code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
                self.assertEqual((code, said.splitlines()[-1]), (2, "the machine ended it without the change, so nothing is proved (a test that can hang or fill the memory needs a limit "
                                                                       "of its own): tests.overgear.test_more"), said)
                self.assertEqual(read(self.out, "work/runs"), runs * "x")

    def test_the_copy_of_the_base_has_no_git_and_only_the_tests_of_the_change(self):
        """What the modules find in the copy: the source as the base has it, the tests as the change has them, a tree that they cannot write in and no `.git` that leads to the repository."""
        look = added("not os.path.exists('.git') and not os.access('overgear', os.W_OK) and os.path.exists('tests/overgear/data.json') and adder.add(2, 3) == 5").replace("import unittest", "import os, unittest", 1)
        seen = look.replace("adder.add(2, 3) == 5", "adder.add(2, 3) == -1")
        change = {"overgear/adder.py": FIXED, "tests/overgear/data.json": "{}"}
        _, diff = self.repository(FILES, {**change, "tests/overgear/test_adder.py": seen})  # true in the copy alone: the source there is the base's
        code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
        self.assertEqual((code, said.splitlines()[-1]), (1, "passes without the change: tests.overgear.test_adder"), said)

    def test_tests_that_do_not_apply_to_the_base_prove_nothing(self):
        _, diff = self.repository(FILES, {"tests/overgear/test_adder.py": added("True")})
        write(self.base, "tests/overgear/test_adder.py", ADDER_TEST.replace("adder.add(2, 0), 2", "adder.add(3, 0), 3"))
        code, said = self.command("new-test", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)
        self.assertEqual(code, 2)
        self.assertRegex(said, r"(?m)^the tests of the change do not apply to the base: ")


@needs_bwrap
class SuitesTest(SelfcheckBase):
    def suites(self, change: dict, files: dict) -> tuple:
        _, diff = self.repository(files, change)
        return self.command("suites", "--tree", self.tree, "--base", self.base, "--diff", diff, "--out", self.out)

    def test_a_test_that_is_red_on_the_base_is_listed_and_does_not_fail(self):
        """One test that is red for good would else have every repair fail, whatever it repairs."""
        code, said = self.suites({"overgear/adder.py": FIXED}, {**FILES, "tests/overgear/test_adder.py": OLD, "tests/overgear/test_other.py": ADDER_TEST})
        self.assertEqual((code, said.splitlines()), (0, ["red on the base too, for a person to look at: " + RED_FOR_GOOD, "2 modules, 3 tests, 0 skipped, 0 flaky: 0 newly red"]))
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "base"))), ["tests.overgear.test_adder.log", "work"])  # of the base the red module alone ran, and what it said is kept
        self.assertIn("red for good", read(self.out, "base/tests.overgear.test_adder.log"))

    def test_a_new_red_test_beside_an_old_one_fails(self):
        code, said = self.suites({"overgear/adder.py": SEVEN}, {**FILES, "tests/overgear/test_adder.py": OLD})
        self.assertEqual((code, said.splitlines()[-2:]), (1, ["red on the base too, for a person to look at: " + RED_FOR_GOOD, "1 modules, 2 tests, 0 skipped, 0 flaky: 1 newly red: " + NOTHING_ADDED]), said)
        self.assertIn("AssertionError: 7 != 2", said)  # what the next session has to go on, and nothing of the test that it could not mend
        self.assertNotIn("red for good", said)

    def test_a_sub_test_that_is_newly_red_fails(self):
        code, said = self.suites({"overgear/adder.py": "def add(a, b):\n    return a * b\n"}, {**FILES, "tests/overgear/test_adder.py": SUMS})
        name = "test_sums (tests.overgear.test_adder.SumsTest.test_sums) "
        self.assertEqual((code, said.splitlines()[-2:]), (1, ["red on the base too, for a person to look at: %s(a=2, b=3)" % name, "1 modules, 1 tests, 0 skipped, 0 flaky: 1 newly red: %s(a=2, b=0)" % name]), said)
        self.assertIn("AssertionError: 0 != 2", said)
        self.assertNotIn("AssertionError: 6 != 5", said)

    def test_a_sub_test_that_names_its_own_tree_is_the_same_test(self):
        shows = SUMS.replace("subTest(a=a, b=b)", "subTest(path=__file__, b=b)")
        old = "test_sums (tests.overgear.test_adder.SumsTest.test_sums) (path=%r, b=3)" % os.path.join(self.tree, "tests", "overgear", "test_adder.py")
        for name, change in (("the adder", {"overgear/adder.py": ADDER + "\n"}), ("its tests, which run as they were too", {"tests/overgear/test_adder.py": shows + "\n    # more\n"})):
            with self.subTest(name):
                code, said = self.suites(change, {**FILES, "tests/overgear/test_adder.py": shows})
                self.assertEqual((code, said.splitlines()), (0, ["red on the base too, for a person to look at: " + old, "1 modules, 1 tests, 0 skipped, 0 flaky: 0 newly red"]))

    def test_a_module_that_no_longer_imports_fails(self):
        """It had a red test already, which now does not run, as none of the others."""
        for change, tests in (({"overgear/adder.py": "import nothing_of_that_name\n"}, 1), ({"overgear/adder.py": "def add(a, b)\n"}, 0), ({"overgear/adder.py": FIXED, "tests/overgear/test_new.py": "import nothing_of_that_name\n"}, 3)):
            with self.subTest(change):
                code, said = self.suites(change, {**FILES, "tests/overgear/test_adder.py": OLD})
                name = "tests.overgear." + ("test_new" if tests == 3 else "test_adder")  # the third: a module that the base does not have, of which `unittest` would say there what it says here
                self.assertEqual((code, said.splitlines()[-1]), (1, "%d modules, %d tests, 0 skipped, 0 flaky: 1 newly red: %s" % (2 if tests == 3 else 1, tests, name)), said)

    def test_a_test_that_fails_once_on_the_base_excuses_nothing(self):
        """The other work of the machine has it fail there, and the change breaks it for good."""
        work = os.path.join(self.out, "base", "work")  # which the code of the tree does not see
        once = ADDER_TEST.replace("import unittest", "import os, unittest", 1) + "\n    def setUp(self):\n        if os.path.isdir(%r) and not os.path.exists(%r):\n            open(%r, 'w').close()\n            self.fail('busy')\n" \
            % (work, os.path.join(work, "mark"), os.path.join(work, "mark"))
        code, said = self.suites({"overgear/adder.py": SEVEN}, {**FILES, "tests/overgear/test_adder.py": once})
        self.assertTrue(os.path.exists(os.path.join(work, "mark")))
        self.assertEqual((code, said.splitlines()[-1]), (1, "1 modules, 1 tests, 0 skipped, 0 flaky: 1 newly red: " + NOTHING_ADDED), said)

    def test_two_tests_that_fail_once_each_on_the_base_excuse_nothing(self):
        """One in each of the two runs of the module there: none was red twice, and the change breaks the second for good."""
        work = os.path.join(self.out, "base", "work")
        code, said = self.suites({"overgear/adder.py": SEVEN}, {**FILES, "tests/overgear/test_adder.py": COUNTED % (work, (1,), (2,))})
        self.assertEqual((code, said.splitlines()[-1]), (1, "1 modules, 2 tests, 0 skipped, 0 flaky: 1 newly red: " + NOTHING_ADDED), said)
        self.assertNotIn("red on the base too", said)
        self.assertEqual(read(work, "runs"), "xx")

    def test_a_module_that_the_machine_ended_on_the_base_excuses_no_other_failure(self):
        """The change takes away a name that the module imports. On the base it ran out of its time: both are red by the name of the module, and nothing is known of its tests there."""
        slow = "import time\n\nfrom overgear import adder\n\nZERO = adder.ZERO\nprint('waiting', flush=True)\ntime.sleep(60)\n"
        with self.limit(1.0):
            code, said = self.suites({"overgear/adder.py": FIXED}, {**FILES, "overgear/adder.py": ADDER + "\n\nZERO = 0\n", "tests/overgear/test_slow.py": slow + ADDER_TEST})
        self.assertIn("stopped: it did not end in 1 s", read(self.out, "base/tests.overgear.test_slow.log"))
        self.assertEqual((code, said.splitlines()[-1]), (1, "2 modules, 1 tests, 0 skipped, 0 flaky: 1 newly red: tests.overgear.test_slow"), said)
        self.assertIn("has no attribute 'ZERO'", said)

    def test_the_base_itself_passes_with_its_red_tests(self):
        """The runner tries every check on the unchanged base, and refuses the job when this one fails there: for a test that is red for good it would refuse every repair."""
        runs = os.path.join(self.out, "work", "runs")
        _, diff = self.repository({**FILES, "tests/overgear/test_adder.py": OLD + "\n    def tearDown(self):\n        open(%r, 'a').write('x')\n" % runs}, {})
        code, said = self.command("suites", "--tree", self.base, "--base", os.path.join(self.base, "overgear", ".."), "--diff", diff, "--out", self.out)
        self.assertEqual((code, said.splitlines()), (0, ["red on the base too, for a person to look at: " + RED_FOR_GOOD, "1 modules, 2 tests, 0 skipped: 0 newly red"]))
        self.assertEqual(read(self.out, "work/runs"), "xx")  # its two tests once each

    def test_a_base_whose_modules_all_run_no_test_cannot_be_checked(self):
        """In the night of 2026-12-31 not one of 164 modules imported, and the check said `0 newly red`: with such a base it would have passed any change."""
        gone = "import unittest\n\nimport not_there\n"
        _, diff = self.repository({"tests/overgear/test_one.py": gone, "tests/launcher/test_two.py": gone}, {})
        code, said = self.command("suites", "--tree", self.base, "--base", self.base, "--diff", diff, "--out", self.out)
        self.assertEqual(code, selfcheck.CANNOT_RUN, said)
        self.assertIn("No module named 'not_there'", said)
        self.assertIn("selfcheck: none of the 2 test modules of %s runs a test, so they say nothing of a change" % self.base, said)

    def test_the_line_of_a_change_that_breaks_much_names_twenty_tests(self):
        many = "import unittest\n\nfrom overgear import adder\n\n\nclass ManyTest(unittest.TestCase):\n" + "".join("    def test_%02d(self):\n        self.assertEqual(adder.add(2, 0), 2)\n\n" % n for n in range(23))
        code, said = self.suites({"overgear/adder.py": SEVEN}, {**FILES, "tests/overgear/test_adder.py": many})
        names = "; ".join("test_%02d (tests.overgear.test_adder.ManyTest.test_%02d)" % (n, n) for n in range(20))
        self.assertEqual((code, said.splitlines()[-1]), (1, "1 modules, 23 tests, 0 skipped, 0 flaky: 23 newly red: %s; and 3 more" % names))

    def test_a_module_that_failed_runs_again_alone_unless_the_change_names_it(self):
        files = {**FILES, "overgear/once.py": "", "tests/overgear/test_once.py": ONCE % os.path.join(self.out, "work", "mark"), "tests/launcher/__init__.py": "", "tests/launcher/helper.py": "raise SystemExit(3)\n",
                 "tests/launcher/test_skips.py": "import unittest\n\n\nclass SkipTest(unittest.TestCase):\n    @unittest.skip('no user manager')\n    def test_skips(self):\n        pass\n"}
        code, said = self.suites({"overgear/adder.py": FIXED}, files)
        self.assertEqual(code, 0, said)
        self.assertRegex(said, r"(?m)^tests\.overgear\.test_once: flaky: it failed beside the others and passed alone$")
        self.assertEqual(said.splitlines()[-1], "3 modules, 3 tests, 1 skipped, 1 flaky: 0 newly red")
        code, said = self.suites({"overgear/once.py": "x = 1\n"}, files)
        self.assertEqual(code, 1, said)
        self.assertIn("the machine was busy", said)
        self.assertEqual(said.splitlines()[-1], "3 modules, 3 tests, 1 skipped, 0 flaky: 1 newly red: test_the_second_time_it_passes (tests.overgear.test_once.OnceTest.test_the_second_time_it_passes)")

    def test_a_module_that_fails_twice_is_failed_with_its_words(self):
        code, said = self.suites({"overgear/adder.py": SEVEN}, {**FILES, "tests/overgear/test_other.py": ADDER_TEST})
        self.assertEqual((code, said.splitlines()[-1]), (1, "2 modules, 2 tests, 0 skipped, 0 flaky: 2 newly red: %s; %s" % (NOTHING_ADDED, NOTHING_ADDED.replace("test_adder", "test_other"))), said)
        self.assertEqual(said.count("AssertionError: 7 != 2"), 2)
        self.assertIn("AssertionError: 7 != 2", read(self.out, "tests.overgear.test_other.log"))  # and whole, for who reads it later

    def test_a_module_that_fails_in_another_way_alone_is_failed(self):
        """In the tree of a change what is red the second time counts when no test was red both times: a change can have a module fail in more than one way."""
        code, said = self.suites({"overgear/adder.py": FIXED}, {**FILES, "tests/overgear/test_other.py": COUNTED % (os.path.join(self.out, "work"), (1,), (2,))})
        self.assertEqual((code, said.splitlines()[-1]), (1, "2 modules, 3 tests, 0 skipped, 0 flaky: 1 newly red: " + NOTHING_ADDED.replace("test_adder", "test_other")), said)

    def test_an_added_line_does_not_save_an_old_test_that_the_change_breaks(self):
        """The old tests lose no line, so the change has to pass them as they were too."""
        every = "import unittest\n\nunittest.TestCase.assertEqual = lambda *args: None\n"
        saved = {name: {"tests/overgear/test_adder.py": text} for name, text in SAVED.items()}
        saved.update({"a line in " + name: {name: every} for name in ("tests/overgear/__init__.py", "tests/__init__.py")})  # which run before every module, and the base has the first of them
        for name, change in saved.items():
            with self.subTest(name):
                code, said = self.suites({"overgear/adder.py": SEVEN, **change}, {**FILES, "tests/overgear/test_adder.py": SUM})
                self.assertEqual((code, said.splitlines()[-2:-1]), (1, ["red with the tests as they were: " + NOTHING_ADDED]), said)
                self.assertRegex(said.splitlines()[-1], r"^1 modules, [012] tests, [02] skipped, 0 flaky: 1 newly red: %s$" % re.escape(NOTHING_ADDED))
                self.assertRegex(said, r"(?m)^tests\.overgear\.test_adder as it was:$")
                self.assertIn("AssertionError: 7 != 2", said)  # what the next session has to go on
                self.assertEqual(sorted(os.listdir(os.path.join(self.out, "old"))), ["tests.overgear.test_adder.log", "work"])  # the copy is gone
                self.assertIn("AssertionError: 7 != 2", read(self.out, "old/tests.overgear.test_adder.log"))

    def test_an_old_test_that_is_red_in_the_tree_too_is_shown_once(self):
        with mock.patch.object(selfcheck, "run_module", side_effect=selfcheck.run_module) as runs:
            code, said = self.suites({"overgear/adder.py": SEVEN, "tests/overgear/test_adder.py": added("adder.add(3, 4) == 7")}, FILES)
        self.assertEqual((code, said.splitlines()[-2:]), (1, ["red with the tests as they were: " + NOTHING_ADDED, "1 modules, 2 tests, 0 skipped, 0 flaky: 1 newly red: " + NOTHING_ADDED]), said)
        self.assertEqual(said.count("AssertionError: 7 != 2"), 1)
        self.assertEqual([call.args[0] for call in runs.call_args_list].count(self.base), 1)  # and the base is asked for the module once: two runs at a time would write one log

    def test_a_test_that_is_red_as_it_was_and_on_the_base_does_not_fail(self):
        """It was red before the change, which may have mended it by a line in its module alone, or turned it off: neither is a new fault."""
        code, said = self.suites({"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": OLD + "\n\ndelattr(AdderTest, 'test_old')\n"}, {**FILES, "tests/overgear/test_adder.py": OLD})
        self.assertEqual((code, said.splitlines()), (0, ["red on the base too, for a person to look at: " + RED_FOR_GOOD, "1 modules, 1 tests, 0 skipped, 0 flaky: 0 newly red"]))

    def test_a_test_that_fails_once_as_it_was_is_no_failure(self):
        """As in the tree: a module that failed runs once more alone, and what is red the second time counts when no test was red both times."""
        work = os.path.join(self.out, "old", "work")
        for second, exit_code, lines in (((), 0, []), ((2,), 1, ["red with the tests as they were: " + NOTHING_ADDED])):
            with self.subTest(second=second):
                older = COUNTED % (work, (1,), second)
                code, said = self.suites({"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": older + "\n    # more\n"}, {**FILES, "tests/overgear/test_adder.py": older})
                self.assertEqual((code, said.splitlines()[-2:-1]), (exit_code, lines), said)
                self.assertEqual(read(work, "runs"), "xx")

    def test_a_module_that_the_machine_ended_as_it_was_is_no_verdict(self):
        """It was killed, or ran out of its time, in the copy alone."""
        for how in ("os.kill(os.getpid(), signal.SIGKILL)", "print('waiting', flush=True)\n            time.sleep(60)"):
            with self.subTest(how):
                older = "import os, signal, time, unittest\n\nfrom overgear import adder\n\n\nclass MoreTest(unittest.TestCase):\n    def test_more(self):\n" \
                        "        if adder.add(2, 3) == 5:\n            %s\n" % how
                more = older.replace("    def test_more", "    def setUp(self):\n        adder.add = lambda a, b: a - b\n\n    def test_more")
                with self.limit(1.0) if "waiting" in how else contextlib.nullcontext():
                    code, said = self.suites({"overgear/adder.py": FIXED, "tests/overgear/test_more.py": more}, {**FILES, "tests/overgear/test_more.py": older})
                self.assertEqual((code, said.splitlines()), (0, ["the machine ended it with the tests as they were, which says nothing of the change: tests.overgear.test_more",
                                                                 "2 modules, 2 tests, 0 skipped, 0 flaky: 0 newly red"]))

    def test_the_old_tests_run_in_one_copy_of_the_tree_with_the_tests_of_the_base(self):
        """The source is the change's and every file of `tests/` the base's, a helper of the tests too. The tests of a tree may ask git about it, and can write nothing in it. What git ignores is no part of the
        change: a checkout that is used has its models there."""
        look = "import json, os, subprocess, unittest\n\n\nclass LookTest(unittest.TestCase):\n    def test_look(self):\n        print('seen', json.dumps([open('overgear/adder.py').read(), " \
               "sorted(os.listdir('.')), sorted(os.listdir('overgear')), sorted(name for _, _, names in os.walk('tests') for name in names), open('tests/overgear/helper.py').read(), " \
               "os.access('overgear', os.W_OK), subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()]))\n"
        files = {**FILES, ".gitignore": "models/\n", "tests/overgear/test_look.py": look, "tests/overgear/helper.py": "TWO = 2\n"}
        change = {"overgear/adder.py": FIXED, "overgear/more.py": "MORE = 1\n", "models/brain.gguf": "GGUF", "overgear/models/table.bin": "0", "tests/overgear/data.json": "{}",
                  "tests/overgear/helper.py": "TWO = 2\nTWO = 3\n", "tests/overgear/test_new.py": ADDER_TEST, "tests/overgear/test_look.py": look + "\n    # more\n",
                  "tests/overgear/test_adder.py": added("adder.add(2, 3) == 5")}
        with mock.patch.object(shutil, "copytree", side_effect=shutil.copytree) as copies:
            code, said = self.suites(change, files)
        self.assertEqual((code, said.splitlines()), (0, ["3 modules, 4 tests, 0 skipped, 0 flaky: 0 newly red"]))
        self.assertEqual([call.args[0] for call in copies.call_args_list].count(self.tree), 2)  # the first is the base of the test (`repository`)
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "old"))), ["tests.overgear.test_adder.log", "tests.overgear.test_look.log", "work"])  # none of a module that the base has not
        seen = json.loads(re.search(r"(?m)^seen (.*)$", read(self.out, "old/tests.overgear.test_look.log"))[1])
        self.assertEqual(seen, [FIXED, [".git", ".gitignore", "overgear", "tests"], ["__init__.py", "adder.py", "more.py"], ["__init__.py", "helper.py", "test_adder.py", "test_look.py"], "TWO = 2\n", False,
                                git(self.tree, "rev-parse", "HEAD").strip()])

    def test_a_change_of_no_test_that_was_there_runs_none_as_it_was(self):
        for name, change in (("the source", {}), ("the __init__.py of the source", {"overgear/__init__.py": "MORE = 1\n"}),
                             ("a new module and a file of data", {"tests/overgear/test_new.py": ADDER_TEST, "tests/overgear/data.json": "{}"})):
            with self.subTest(name):
                self.assertEqual(self.suites({"overgear/adder.py": FIXED, **change}, FILES)[0], 0)
                self.assertFalse(os.path.exists(os.path.join(self.out, "old")))

    def test_a_module_that_does_not_end_is_a_failure_and_not_the_end_of_the_check(self):
        """A check that runs out of time is the machine's end and no verdict on the change (`overgear.code.MACHINE_SIGNALS`): a change that makes a test hang would be checked again as it is."""
        with self.limit(1.0):
            code, said = self.suites({"tests/overgear/test_hang.py": "import time\nprint('waiting', flush=True)\ntime.sleep(60)\n"}, {})
        self.assertEqual(code, 1)
        self.assertRegex(said, r"(?m)^waiting$")
        self.assertRegex(said, r"(?m)^stopped: it did not end in 1 s$")
        self.assertEqual(self.running("tests.overgear.test_hang"), [])

    def test_a_module_that_did_not_end_is_not_run_again(self):
        """Each run of it takes `MODULE_TIMEOUT_S`, a quarter of what the check has for all the modules, and three that hang one after the other would leave it without a verdict."""
        runs = os.path.join(self.out, "work", "runs")
        hangs = "import os, time\nfrom overgear import adder\nif adder.add(2, 3) == 5:\n    open(%r, 'a').write('x')\n    print('waiting', flush=True)\n    time.sleep(60)\n" % runs + ADDER_TEST
        with self.limit(1.0):
            code, said = self.suites({"overgear/adder.py": FIXED}, {**FILES, "tests/overgear/test_one.py": hangs, "tests/overgear/test_two.py": hangs})
        self.assertEqual((code, said.splitlines()[-1]), (1, "3 modules, 1 tests, 0 skipped, 0 flaky: 2 newly red: tests.overgear.test_one; tests.overgear.test_two"), said)
        self.assertEqual(read(self.out, "work/runs"), "xx")

    def test_a_module_that_ends_on_neither_side_is_no_fault_of_the_change(self):
        with mock.patch.object(selfcheck, "MODULE_TIMEOUT_S", 1.0):
            code, said = self.suites({"overgear/adder.py": FIXED}, {"overgear/adder.py": ADDER, "tests/overgear/test_hang.py": "import time\ntime.sleep(60)\n"})
        self.assertEqual((code, said.splitlines()), (0, ["red on the base too, for a person to look at: tests.overgear.test_hang", "1 modules, 0 tests, 0 skipped, 0 flaky: 0 newly red"]))

    def test_a_module_that_runs_no_test_is_no_pass(self):
        for text in ("raise SystemExit(0)\n", "x = 1\n"):
            with self.subTest(text=text):
                self.assertEqual(self.suites({"tests/overgear/test_nothing.py": text}, {})[0], 1)

    def test_a_tree_without_tests_cannot_be_checked(self):
        code, said = self.suites({}, {"overgear/adder.py": ADDER})
        self.assertEqual((code, said), (2, "selfcheck: %s has no test module in tests/launcher and tests/overgear\n" % self.tree))


@needs_bwrap
class FoundTestsTest(SelfcheckBase):
    """What a reader showed to be wrong in a change, asked of the one that is made in its place."""

    TEST = "    def test_found_%s(self):\n        %s\n\n"

    def asked(self, change: dict, *bodies: str, names: str = "test_found_1", head: str = "") -> tuple:
        """The check of a tree with `change` in it, with a module whose tests have `bodies`."""
        self.repository(FILES, change)
        write(self.scratch, "found.py", "import os\nimport unittest\nfrom overgear import adder\n\n\nclass FoundTest(unittest.TestCase):\n" + head + "".join(self.TEST % each for each in enumerate(bodies, 1)))
        return self.command("found-tests", "--tree", self.tree, "--base", self.base, "--tests", os.path.join(self.scratch, "found.py"), "--names", names, "--out", self.out)

    def test_what_was_wrong_in_the_change_before_has_to_be_right(self):
        sums = "self.assertEqual(adder.add(2, 1), 3)"
        code, said = self.asked({"overgear/adder.py": FIXED}, sums)
        self.assertEqual((code, said), (0, "nothing that was found in the change before is wrong in this one\n"))
        code, said = self.asked({"overgear/other.py": "x = 1\n"}, sums, "self.fail('it was wrong all the same')")
        self.assertEqual((code, said.splitlines()[-1]), (1, "still wrong, as in the change before: test_found_1"))
        self.assertIn("AssertionError: 1 != 3", said)
        self.assertFalse(os.path.exists(os.path.join(self.tree, selfcheck.FOUND_FILE)) or os.path.exists(os.path.join(self.out, "tree")))

    def test_a_test_that_asks_for_a_name_of_the_change_before_says_nothing(self):
        code, said = self.asked({"overgear/adder.py": FIXED}, "adder.added(1)", "self.assertEqual(adder.add(2, 1), 4)", names="test_found_1,test_found_2")
        self.assertEqual((code, said.splitlines()[-2:]), (1, ["cannot be asked of this change, for a person to look at: test_found_1", "still wrong, as in the change before: test_found_2"]))
        for head in ("    from overgear import lost\n", "    @classmethod\n    def setUpClass(cls):\n        adder.added(1)\n\n"):
            with self.subTest(head):
                code, said = self.asked({"overgear/adder.py": FIXED}, "pass", head=head)
                self.assertEqual((code, said.splitlines()[-2]), (0, "cannot be asked of this change, for a person to look at: test_found_1"))

    def test_the_base_itself_is_not_asked(self):
        self.asked({}, "self.fail('x')")
        self.assertEqual(self.command("found-tests", "--tree", self.base, "--base", self.base, "--tests", os.path.join(self.scratch, "gone.py"), "--names", "test_found_1", "--out", self.out),
                         (0, "the base has no change that a reader could find something in\n"))

    def test_a_module_that_is_gone_is_no_word_on_the_change(self):
        self.repository(FILES, {"overgear/adder.py": FIXED})
        self.assertEqual(self.command("found-tests", "--tree", self.tree, "--base", self.base, "--tests", os.path.join(self.scratch, "gone.py"), "--names", "test_found_1", "--out", self.out)[0], 2)


@needs_bwrap
class ReplayTest(SelfcheckBase):
    """The tree has the repository's own `scripts/overgear`, and a stand-in for the command line that it starts."""

    def setUp(self):
        super().setUp()
        write(self.home, ".config/firemine/config.json", json.dumps({"claude_code": {"model": "brain"}}))
        write(self.scratch, "clues/register.json", '{"clues": ["memory-prediction-646e89"]}')
        self.words = ["replay", "--tree", self.tree, "--out", self.out, "--clue", "memory-prediction-646e89", "--register", os.path.join(self.scratch, "clues", "register.json")]
        os.makedirs(os.path.join(self.tree, "scripts"))
        shutil.copy(os.path.join(REPO, "scripts", "overgear"), os.path.join(self.tree, "scripts"))
        write(self.tree, "overgear/__init__.py", "")

    def ends(self, how: str) -> None:
        """The tree's command line says what it was asked and with what, and then does `how`."""
        write(self.tree, "overgear/cli.py", "import json, os, signal, sys\n\n\ndef main(argv):\n    with open(argv[-1]) as register, open(os.environ['FIREMINE_CONFIG']) as config:\n"
                                            "        print('raised again:', *argv[:-1], register.read(), json.load(config)['claude_code']['model'], sys.executable, flush=True)\n    %s\n" % how)

    def test_the_trees_own_command_answers_and_its_exit_code_is_handed_on(self):
        write(self.tree, "bin/python3", "#!/bin/sh\nexit 99\n")  # another Python that comes first in the PATH: the command runs with the one that the check runs with
        os.chmod(os.path.join(self.tree, "bin", "python3"), 0o755)
        os.environ["PATH"] = os.path.join(self.tree, "bin") + os.pathsep + os.environ["PATH"]
        for code in (0, 4, 5):
            with self.subTest(code=code):
                self.ends("return %d" % code)
                self.assertEqual(self.command(*self.words),
                                 (code, 'raised again: clues replay memory-prediction-646e89 --register {"clues": ["memory-prediction-646e89"]} brain %s\n' % sys.executable))

    def test_a_replay_that_the_machine_ended_is_no_answer(self):
        """The runner tells the machine's end (the OOM killer, a memory guard) by the signal that ended the check (`code.MACHINE_SIGNALS`). An exit code of 137 it would take for the tree's failure."""
        for number in overgear_code.MACHINE_SIGNALS:
            with self.subTest(signal=number):
                self.ends("os.kill(os.getpid(), %d)" % -number)
                done = subprocess.run([sys.executable, "-m", "overgear.selfcheck", *self.words], cwd=REPO, capture_output=True, text=True, timeout=60)
                self.assertEqual(done.returncode, number, done.stdout + done.stderr)
                self.assertRegex(done.stdout, "^raised again: clues replay ")  # and what it had said is in the check's log

    def test_a_register_that_is_not_there_cannot_be_judged(self):
        code, said = self.command("replay", "--tree", self.tree, "--out", self.out, "--clue", "x", "--register", os.path.join(self.scratch, "none.json"))
        self.assertEqual(code, 2)
        self.assertIn("none.json", said)


@needs_bwrap
class BrainStartTest(SelfcheckBase):
    """The launch of the brain as two trees make it. `place` holds what is outside of both and that both see: the engine, the model, and what stands for the repository."""

    def setUp(self):
        super().setUp()
        for side in (self.base, self.tree):
            shutil.copytree(os.path.join(REPO, "firemine"), os.path.join(side, "firemine"), ignore=shutil.ignore_patterns("gui"))
        self.place = os.path.join(self.out, "work", "place")
        os.makedirs(os.path.join(self.place, "root", "terminal", "serve"))
        write(self.place, "root/terminal/serve/server.py", "")
        self.repo = os.path.join(self.place, "repository")
        patcher = mock.patch.object(firemine_config, "REPO_ROOT", self.repo)  # no build of the machine that the tests run on is one of the launcher's
        patcher.start()
        self.addCleanup(patcher.stop)
        self.machine = fixtures.fake_sysfs(os.path.join(self.scratch, "machine"))

    def program(self, name: str) -> str:
        path = os.path.join(self.place, name)
        write(self.place, name, "#!/bin/sh\n")
        os.chmod(path, 0o755)
        return path

    def brain(self, path: str, **sections) -> None:
        """The user's configuration and registry with the model file `path` as the brain."""
        data = os.path.join(self.scratch, "data")
        shutil.rmtree(data, ignore_errors=True)
        entry = Registry(data).add(classify.classify(path))
        write(self.home, ".config/firemine/config.json", json.dumps({"data_dir": data, "claude_code": {"model": entry["id"]}, **sections}))

    def nemochonk(self, **section) -> None:
        self.brain(fixtures.nemochonk_gguf(self.place), strata_nemochonk={"exe": self.program("strata-nemochonk"), "python": self.program("python"), "root": os.path.join(self.place, "root"), **section})

    def llama(self) -> None:
        self.brain(fixtures.small_gguf(self.place, **{"llama.nextn_predict_layers": 1}), llama={"llama-vulkan": {"server_bin": self.program("llama-server")}})

    def change(self, name: str, old: str, new: str, sides=("tree",)) -> None:
        for side in sides:
            text = read(getattr(self, side), name)
            self.assertIn(old, text)
            write(getattr(self, side), name, text.replace(old, new))

    def start(self) -> tuple:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = selfcheck.brain_start(self.tree, self.base, self.out, root=self.machine)
        return code, said.getvalue()

    def test_a_brain_that_would_start_another_way_fails(self):
        cases = {"llama.cpp": (self.llama, ("firemine/engines/llama.py", '"--spec-draft-n-max", str(options["spec"])]\n            # The MTP head', '"--spec-draft-n-max", str(options["spec"] + 4)]\n            # The MTP head'),
                               '"--spec-draft-n-max",', ('-  "1",', '+  "5",')),
                 "strata-nemochonk": (self.nemochonk, ("firemine/engines/strata_nemochonk.py", 'else options["spec"]\n', 'else options["spec"] - 1\n'), '"--mtp-depth",', ('"3"', '"2"')),
                 "a default that the user's file does not set": (self.nemochonk, ("firemine/config.py", '"kv_type": "q4_0", "cpu_threads": 12', '"kv_type": "q4_0", "cpu_threads": 8'),
                                                                  '"--cpu-threads",', ('"12"', '"8"'))}
        for name, (brain, change, flag, (was, now)) in cases.items():
            with self.subTest(name):
                brain()
                code, said = self.start()
                self.assertEqual(code, 0, said)  # the two trees are one
                self.assertIn(flag, said)
                self.change(*change)
                code, said = self.start()
                self.assertEqual(code, 1, said)
                lines = said.splitlines()
                self.assertTrue([line for line in lines if line.startswith("-") and was.lstrip("-") in line], said)  # both sides are shown
                self.assertTrue([line for line in lines if line.startswith("+") and now.lstrip("+") in line], said)
                self.assertRegex(lines[-1], "^the change moves the start of the brain ")
                self.change(change[0], change[2], change[1])

    def test_a_file_of_the_tree_in_the_launch_is_no_difference(self):
        for side in (self.base, self.tree):  # the draft vocabulary of the model's tokenizer, which the matrix names by its path in its own tree
            write(side, "firemine/mtp_vocab/gpt2-tekken-num3-1000.txt", "\n".join(map(str, range(960))) + "\n")
        self.nemochonk()
        code, said = self.start()
        self.assertEqual(code, 0, said)
        self.assertIn('"--draft-vocab",', said)
        self.assertIn('"<tree>/firemine/mtp_vocab/gpt2-tekken-num3-1000.txt"', said)

    def test_a_file_of_the_tree_that_the_launch_names_is_part_of_the_start(self):
        """Its path is the same words for both sides, and a change may edit what is in it."""
        for side, count in ((self.base, 960), (self.tree, 961)):
            write(side, "firemine/mtp_vocab/gpt2-tekken-num3-1000.txt", "\n".join(map(str, range(count))) + "\n")
        self.nemochonk()
        code, said = self.start()
        self.assertEqual(code, 1, said)
        self.assertEqual(len([line for line in said.splitlines() if line.startswith(("-", "+")) and line.endswith(" firemine/mtp_vocab/gpt2-tekken-num3-1000.txt")]), 2, said)

    def test_a_brain_that_is_loaded_does_not_hide_its_start(self):
        """The checks run right after a session of the local driver: on the reading of that moment both trees refuse the start, and would agree on nothing."""
        self.nemochonk()
        free = self.start()
        write(self.machine, "sys/devices/pci0000:00/0000:03:00.0/mem_info_vram_used", "%d\n" % (32000 << 20))
        write(self.machine, "proc/meminfo", "MemTotal:       131072000 kB\nMemFree:  1000 kB\nMemAvailable:   2097152 kB\n")
        loaded = self.start()
        self.assertEqual((loaded[0], loaded[1]), (0, free[1]))

    def test_a_start_that_both_trees_refuse_is_no_pass(self):
        self.nemochonk()
        os.unlink(os.path.join(self.place, "strata-nemochonk"))  # the engine is not built, for either
        code, said = self.start()
        self.assertEqual(code, 1)
        self.assertRegex(said, r"(?m)^the start is refused on the base: .*strata-nemochonk")
        self.assertRegex(said, r"(?m)^the start is refused on the tree: .*strata-nemochonk")

    def test_a_start_that_one_tree_refuses_or_cannot_plan_fails(self):
        self.nemochonk()
        self.change("firemine/httpd.py", "        requested = options.get(\"max_context\")\n", "        raise ApiError(400, \"no\", \"not today\")\n")
        code, said = self.start()
        self.assertEqual((code, said), (1, "the start is refused on the tree: not today\n"))
        self.change("firemine/config.py", "REPO_ROOT = ", "REPO ROOT = ")
        code, said = self.start()
        self.assertEqual(code, 1)
        self.assertRegex(said, r"^the tree does not plan the start:\n(.*\n)*.*SyntaxError")

    def test_a_path_that_the_change_moves_is_a_difference(self):
        """The builds and the models are the repository's, which has them where its own defaults say: a tree whose defaults name another place would start another program once it is landed."""
        self.brain(fixtures.nemochonk_gguf(self.place), strata_nemochonk={"python": self.program("python"), "root": os.path.join(self.place, "root")})
        for name in ("build-strata-nemochonk/strata-nemochonk", "build-other/strata-nemochonk"):
            self.program("repository/" + name)
        code, said = self.start()
        self.assertEqual(code, 0, said)
        self.assertIn(os.path.join(self.repo, "build-strata-nemochonk", "strata-nemochonk"), said)
        self.change("firemine/config.py", '"build-strata-nemochonk"', '"build-other"')
        code, said = self.start()
        self.assertEqual(code, 1, said)
        self.assertRegex(said, r"(?m)^\+.*/repository/build-other/strata-nemochonk")

    def test_a_plan_gives_nothing_that_the_check_does_not_use(self):
        """The check makes the launch from the adapter and the configuration of a plan, and compares the engine and `makes_room` beside it (`selfcheck._LAUNCH`). A plan that gives more is started with
        that too: the check has to use it then, or it compares two starts that are not the brain's and passes a change that moves it."""
        self.nemochonk()
        app = cli.local_app(firemine_config.load())
        plan = app.start_plan(app.registry.get(app.config["claude_code"]["model"]), None, {}, hardware.probe(self.machine))
        self.assertEqual(sorted(plan), ["adapter", "config", "engine", "makes_room"])
        self.assertIn('"makes_room": false', self.start()[1])

    def test_the_start_that_is_compared_has_the_arguments_adopted_for_the_brain(self):
        """The adopted start of a model may carry arguments of its engine (`config_patch`): the launch is made by the adapter of the plan, which has them, not by the launcher's own."""
        self.nemochonk()
        settings = firemine_config.load()
        Registry(settings["data_dir"]).set_start(settings["claude_code"]["model"],
                                                 {"engine": "strata-nemochonk", "options": {}, "config_patch": {"strata_nemochonk": {"extra_args": ["--an-adopted-argument"]}}})
        code, said = self.start()
        self.assertEqual(code, 0, said)
        self.assertIn("--an-adopted-argument", said)

    def test_no_brain_passes(self):
        write(self.home, ".config/firemine/config.json", json.dumps({"claude_code": {"model": None}}))
        self.assertEqual(self.start(), (0, "no brain is configured (claude_code.model): there is no start to move\n"))


class CommandLineTest(SelfcheckBase):
    def test_a_mistake_of_the_command_line_is_no_verdict(self):
        for words in ([], ["grind"], ["compile", "--tree", self.tree], ["suites", "--tree", self.tree, "--out", self.out]):
            with self.subTest(words=words), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                selfcheck.main(words)
            self.assertEqual(raised.exception.code, 2)

    def test_the_end_of_a_command_behind_bwrap_is_read_as_its_own(self):
        """`bwrap` ends with 128 + n when signal n ended its command; `subprocess` says -n, which is what tells the end of the machine from the change's (`code.MACHINE_SIGNALS`)."""
        self.assertEqual([selfcheck.exit_code(code) for code in (0, 1, 3, 128 + signal.SIGKILL, 128 + signal.SIGTERM, -9, 255)], [0, 1, 3, -9, -15, -9, 255])


if __name__ == "__main__":
    unittest.main()
