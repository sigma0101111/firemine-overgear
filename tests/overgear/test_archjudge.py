"""overgear.archjudge: the box, the makers' programs that are installed, the engine as the judge runs it, and the verdict; and `scripts/build-arch-env.sh`, which installs those programs.

The box is the real one. What runs in it is the test's: programs of a few lines that take the words of the real ones and write the files that those write, in place of the makers' interpreter (`INTERPRETER`) and of the engine's
tool (`TOOL`). The real ones are in test_judge.py, which needs the makers' programs and a built engine. No box of a test asks the user's systemd for a scope, but for the one with a `systemd-run` of its own."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from overgear import archjudge, jobs, trees

from .documents import section
from .fast import LIVES_S, until
from .test_trees import read, write

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON = "/usr/bin/python3"  # a box has the system's programs, and none of another place
WALLS = shutil.which("bwrap") is not None and os.path.exists(PYTHON) and subprocess.run(["bwrap", "--unshare-all", "--ro-bind", "/", "/", "true"], capture_output=True).returncode == 0
needs_walls = unittest.skipUnless(WALLS, "bwrap is not installed, or cannot make walls here")

# What a program in the box finds of the machine and of the caller.
LOOKS = r'''
import json, os, socket, sys

try:
    socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=5).close()
    port = "answers"
except OSError as error:
    port = type(error).__name__
try:
    first = open("/proc/1/environ").read()
except OSError:
    first = ""
print(json.dumps({"port": port, "networks": [name for _, name in socket.if_nameindex()], "home": os.listdir(os.path.expanduser("~")), "cards": [name for name in ("/dev/kfd", "/dev/dri") if os.path.exists(name)],
                  "secret": [name for name, text in (("its own environment", repr(dict(os.environ))), ("the first process's", first)) if "OG_TEST_SECRET" in text], "threads": os.environ["OMP_NUM_THREADS"]}))
'''
# Where a program in the box can write.
WRITES = r'''
import json, os, sys


def tried(folder):
    try:
        with open(os.path.join(os.path.expanduser(folder), sys.argv[1]), "w") as stream:
            stream.write("x")
    except OSError as error:
        return type(error).__name__
    return "done"


print(json.dumps({folder: tried(folder) for folder in sys.argv[2:]}))
'''
# A program that starts another one, in a session of its own, and does not end.
STAYS = r'''
import os, subprocess, sys, time

subprocess.Popen(["sleep", sys.argv[1]], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
open(os.path.join(sys.argv[2], "started"), "w").close()
print("started", flush=True)
time.sleep(float(sys.argv[1]))
'''
# A program that leaves more than files and folders.
LEAVES = r'''
import os, socket, sys

out = sys.argv[1]
os.makedirs(os.path.join(out, "folder", "below"))
for name in ("file", "folder/below/file"):
    open(os.path.join(out, name), "w").close()
os.symlink("/etc/passwd", os.path.join(out, "link"))
os.symlink("/etc", os.path.join(out, "folder", "link to a folder"))
os.symlink("nowhere", os.path.join(out, "folder", "below", "link to nothing"))
os.mkfifo(os.path.join(out, "folder", "below", "pipe"))
socket.socket(socket.AF_UNIX).bind(os.path.join(out, "folder", "socket"))
os.makedirs(os.path.join(out, "closed", "below"))
os.chmod(os.path.join(out, "closed"), 0)
os.chmod(out, 0)
'''
# The makers' interpreter: judge.py's three steps. What the converter does is in the table: `says` (it stops with these words), `wrong` (the models on which the engine will be wrong), `pieces` (it is wrong only in pieces),
# `tool` (what the engine says before it stops, or the signal that ends it).
INTERPRETER = "#!%s\n" % PYTHON + r'''
import json, os, sys

script, step, words = sys.argv[1], sys.argv[2], sys.argv[3:]


def put(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as stream:
        json.dump(data, stream)


def get(path):
    with open(path) as stream:
        return json.load(stream)


if step == "prepare":
    source, out = words[:2]
    config = get(os.path.join(source, "config.json"))
    if config.get("says"):
        print(config["says"])
        sys.exit(3)
    put(out + "/ids.txt", 5)
    for name in ("asis", "moved"):
        put("%s/%s/config.json" % (out, name), {"name": name})
        put("%s/%s/ref/ref.json" % (out, name), {})
    put(out + "/prepared.json", {"class": "FakeForCausalLM", "agree": "--own-code" in words or None, "order": ["norm", "mixer"],
                                 "models": {name: {"rounding": 1e-13, "layers": 2, "digest": name} for name in ("asis", "moved")}})
elif step == "convert":
    checkout, model, gguf = words[:3]
    table = get(words[words.index("--fm-table") + 1]) if "--fm-table" in words else {}
    if table.get("says"):
        print(table["says"])
        sys.exit(1)
    name = get(model + "/config.json")["name"]
    put(gguf, {"right": name not in table.get("wrong", []), "pieces": table.get("pieces"), "tool": table.get("tool"), "table": "--fm-table" in words, "judge": sorted(os.listdir(os.path.dirname(script)))})
elif step == "compare":
    model, engine, gguf, result = words[:4]
    found, passes = get(engine + "/whole.logits.f32"), [word for word in words[4:] if word != "--pass"]
    near = all(word.endswith((":full", ":none")) for word in passes)
    verdict = {"passed": found["right"], "step": "comparison", "layer": None if found["right"] else 1, "point": None if found["right"] else "ffn_out", "message": "the numbers part" if not found["right"] else "every number is right",
               "error": 1e-12 if found["right"] else 0.5, "limit": 1e-11, "unread": {}, "ignored": {}, "closer": None}
    if found["pieces"]:
        verdict.update(passed=False, layer=0 if near else None, point="Kcur" if near else None, message="kept" + " (seen closely)" * near, closer=None if near else ["whole:512:0:1:full", "quiet:512:0:1:none", "split:7:0:1:full"])
    put(result, verdict)
'''
# The engine's tool: it writes down all that its box shows it, and then what the converter's file says that it computes.
TOOL = "#!%s\n" % PYTHON + r'''
import json, os, sys, time

words = dict(zip(sys.argv[1::2], sys.argv[2::2]))
seen = []
for top, folders, files in os.walk("/"):
    folders[:] = [name for name in folders if os.path.join(top, name) not in ("/usr", "/proc", "/dev", "/lib", "/lib64", "/bin")]
    seen += [os.path.join(top, name) for name in files]
with open(words["--model"]) as stream:
    model = json.load(stream)
with open(words["--out"] + "/seen.json", "w") as stream:
    json.dump({"files": sorted(seen), "libraries": os.environ["LD_LIBRARY_PATH"], "words": sys.argv[1:]}, stream)
if isinstance(model["tool"], int):
    os.kill(os.getpid(), model["tool"])
if model["tool"]:
    print("loading\nllama_model_load: error loading model: %s\nbye" % model["tool"])
    sys.exit(4)
with open(words["--out"] + "/whole.logits.f32", "w") as stream:
    json.dump(model, stream)
'''


def fake(path: str, text: str) -> str:
    """A program of the test at `path`."""
    write(os.path.dirname(path), os.path.basename(path), text)
    os.chmod(path, 0o755)
    return path


def running(word: str) -> list:
    """The processes of the machine that have `word` in their command line."""
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if word in read("/proc", pid + "/cmdline").split("\0"):
                found.append(int(pid))
        except (OSError, UnicodeDecodeError):  # it has ended
            pass
    return found


class Base(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="og-archjudge-")
        self.addCleanup(scratch.cleanup)
        self.scratch = os.path.realpath(scratch.name)
        self.data, self.cache = os.path.join(self.scratch, "data"), os.path.join(self.scratch, "cache")
        for patcher in (mock.patch.dict(os.environ, XDG_DATA_HOME=self.data, XDG_CACHE_HOME=self.cache), mock.patch.object(jobs, "user_runtime_dir", lambda: None)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def path(self, *names) -> str:
        return os.path.join(self.scratch, *names)

    def refused(self, *words, **more):
        """What `ArchJudgeError` says when the call `words` is refused: one line."""
        with self.assertRaises(archjudge.ArchJudgeError) as caught:
            words[0](*words[1:], **more)
        self.assertNotIn("\n", str(caught.exception))
        return str(caught.exception)


@needs_walls
class BoxTest(Base):
    def setUp(self):
        super().setUp()
        self.out = self.path("out")
        os.makedirs(self.out)

    def run_in(self, program: str, *words, **more) -> archjudge.Boxed:
        """A Python program run in a box that may write in `self.out`."""
        write(self.scratch, "read/program.py", program)
        return archjudge.box([PYTHON, "-I", self.path("read", "program.py"), *map(str, words)], self.out, [self.path("read")], **more)

    def test_the_box_has_no_network_no_home_and_no_card(self):
        with socket.create_server(("127.0.0.1", 0)) as server, mock.patch.dict(os.environ, OG_TEST_SECRET="a key"):
            socket.create_connection(server.getsockname()).close()  # outside it answers
            done = self.run_in(LOOKS, server.getsockname()[1])
        self.assertEqual(done.code, 0, done.text)
        self.assertEqual(json.loads(done.text), {"port": "ConnectionRefusedError", "networks": ["lo"], "home": [], "cards": [], "secret": [], "threads": "4"})

    def test_the_box_writes_in_one_folder_alone(self):
        name = "written-%d" % os.getpid()
        places = [self.out, self.path("read"), "/", "/usr", "/usr/lib", "/etc", "/tmp", "~"]
        done = self.run_in(WRITES, name, *places)
        self.assertEqual(done.code, 0, done.text)
        self.assertEqual(json.loads(done.text), {self.out: "done", self.path("read"): "OSError", "/": "OSError", "/usr": "OSError", "/usr/lib": "OSError", "/etc": "OSError", "/tmp": "done", "~": "done"})
        self.assertEqual(read(self.out, name), "x")
        self.assertFalse([place for place in ("/tmp", os.path.expanduser("~")) if os.path.exists(os.path.join(place, name))], "its /tmp and its home are its own")

    def test_a_folder_that_is_read_inside_the_one_that_is_written_stays_as_it_is(self):
        write(self.out, "maker/number", "1")
        write(self.scratch, "read/program.py", WRITES)
        done = archjudge.box([PYTHON, "-I", self.path("read", "program.py"), "number", self.out, os.path.join(self.out, "maker")], self.out, [self.path("read"), os.path.join(self.out, "maker")])
        self.assertEqual(json.loads(done.text), {self.out: "done", os.path.join(self.out, "maker"): "OSError"})
        self.assertEqual(read(self.out, "maker/number"), "1")

    def test_a_step_that_takes_too_long_ends_with_all_that_it_started(self):
        seconds = "%d.%d" % (LIVES_S, os.getpid())  # an argument that no other process of the machine has
        for limit in (1.0, 10.0, 100.0):  # on a full machine the program may not have started when the time is up
            done = self.run_in(STAYS, seconds, self.out, timeout_s=limit)
            self.assertEqual((done.code, running(seconds)), (124, []))
            if os.path.exists(os.path.join(self.out, "started")):
                break
        self.assertEqual(done.text, "started")
        self.assertGreaterEqual(done.seconds, limit)

    def test_what_a_step_leaves_running_ends_with_it(self):
        seconds = "%d.%d" % (LIVES_S, os.getpid())
        done = self.run_in(STAYS.replace("time.sleep(float(sys.argv[1]))", ""), seconds, self.out)
        self.assertEqual((done.code, done.text, running(seconds)), (0, "started", []))

    def test_a_step_is_over_when_the_last_process_of_its_box_is(self):
        """`bwrap` ends with the program that it started, a moment before the kernel has ended what that one left running. This `bwrap` is the test's: its moment is a second."""
        seconds = "1.%d" % os.getpid()
        fake(self.path("bin", "bwrap"), "#!/bin/bash\nwhile [[ $# -gt 0 && $1 != --info-fd ]]; do shift; done\n[[ $# -gt 0 ]] || exit 0\nsleep %s > /dev/null 2>&1 &\necho \"{ \\\"child-pid\\\": $! }\" >&$2\n" % seconds)
        with mock.patch.dict(os.environ, PATH=self.path("bin") + os.pathsep + os.environ["PATH"]):
            self.assertEqual((archjudge.box(["true"], self.out).code, running(seconds)), (0, []))

    def test_a_step_ends_with_the_job_that_asked_for_it(self):
        """A job is stopped by its process group: what a box runs is not left behind."""
        seconds = "%d.%d" % (LIVES_S, os.getpid())
        write(self.scratch, "read/program.py", STAYS)
        job = subprocess.Popen([sys.executable, "-c", "import sys\nfrom overgear import archjudge, jobs\njobs.user_runtime_dir = lambda: None\narchjudge.box(sys.argv[4:], sys.argv[1], [sys.argv[2]])", self.out, self.path("read"), "--",
                                PYTHON, "-I", self.path("read", "program.py"), seconds, self.out], cwd=REPO, start_new_session=True)
        self.addCleanup(job.wait)
        self.addCleanup(job.kill)
        self.assertTrue(until(lambda: os.path.exists(os.path.join(self.out, "started")) or job.poll() is not None))
        self.assertTrue(running(seconds))
        self.assertIn(job.pid, [os.getpgid(pid) for pid in running(self.out) if pid != job.pid])
        os.killpg(job.pid, signal.SIGTERM)
        self.assertTrue(until(lambda: not running(seconds)))

    def test_what_a_step_leaves_is_files_and_folders(self):
        """Who asked for the step has no walls: a link would lead him to any file of the user's, and he would wait for ever at a pipe."""
        done = self.run_in(LEAVES, self.out)
        self.assertEqual(done.code, 0, done.text)
        self.assertEqual(sorted(os.path.relpath(os.path.join(top, name), self.out) for top, folders, files in os.walk(self.out) for name in folders + files), ["closed", "closed/below", "file", "folder", "folder/below",
                                                                                                                                                                    "folder/below/file"])
        self.assertTrue(os.path.exists("/etc/passwd"))

    def test_the_text_is_the_end_of_what_was_said(self):
        done = self.run_in("import sys\nfor n in range(100000):\n    print('line', n)\nsys.stdout.flush()\nprint('\\x1b[31mred\\x07', end='', file=sys.stderr)\nsys.exit(7)")
        self.assertEqual((done.code, done.text.splitlines()), (7, ["line %d" % n for n in range(99801, 100000)] + ["[31mred"]))

    def test_a_signal_is_told_as_one(self):
        self.assertEqual(self.run_in("import os\nos.kill(os.getpid(), 9)").code, -9)

    def test_the_makers_programs_come_with_their_release(self):
        """The environment, and the interpreter that it was made from when that is not the system's, are read; the folder of the release stands first."""
        tree, home = self.path("interpreters", "3.14.7"), self.path("data", "venv")
        fake(os.path.join(tree, "bin", "python3.14"), "#!/bin/sh\necho \"$PYTHONPATH\" \"$PATH\"\nls %s\n" % self.path("interpreters"))
        os.makedirs(os.path.join(home, "bin"))
        os.symlink(os.path.join(tree, "bin", "python3.14"), os.path.join(home, "bin", "python"))
        write(self.scratch, "interpreters/notes.txt", "not an interpreter")
        python = os.path.join(home, "bin", "python")
        env = archjudge.Environment(python, "4.57.6", os.path.join(home, "releases", "4.57.6"), {})
        done = archjudge.box([python], self.out, env=env)
        self.assertEqual((done.code, done.text), (0, "%s/releases/4.57.6 %s/bin:/usr/bin\n3.14.7" % (home, home)))
        with mock.patch.dict(os.environ, HOME=home):  # one that stands in the user's home itself does not bring all of it into the box
            self.assertIn("No such file", archjudge.box([python], self.out, env=env).text)

    def test_a_limit_of_memory_stands_in_front_where_a_user_manager_runs(self):
        fake(self.path("bin", "systemd-run"), "#!/bin/bash\nprintf '%%s\\n' \"$XDG_RUNTIME_DIR\" \"$@\" > %s\nwhile [[ $1 != -- ]]; do shift; done\nshift\nexec \"$@\"\n" % self.path("scope"))
        with mock.patch.dict(os.environ, PATH=self.path("bin") + os.pathsep + os.environ["PATH"]):
            self.assertEqual(self.run_in("print('in')").text, "in")
            self.assertFalse(os.path.exists(self.path("scope")), "no manager runs")
            with mock.patch.object(jobs, "user_runtime_dir", lambda: "/run/user/of the test"):
                self.assertEqual(self.run_in("import os\nprint('XDG_RUNTIME_DIR' in os.environ)", memory_gib=2.5).text, "False")
        words = read(self.scratch, "scope").splitlines()
        self.assertEqual(words[:words.index("bwrap")], ["/run/user/of the test", "--user", "--scope", "--quiet", "--collect", "-p", "MemoryMax=2560M", "-p", "MemorySwapMax=0", "--"])

    def test_a_machine_that_cannot_make_walls_says_so(self):
        with mock.patch.dict(os.environ, PATH=self.scratch):
            self.assertIn("bwrap is not installed", self.refused(archjudge.box, ["true"], self.out))


@needs_walls
class VerdictTest(Base):
    """`prepare` and `verdict` with the test's own interpreter and tool."""

    def setUp(self):
        super().setUp()
        self.judge = self.path("overgear", "judge")
        shutil.copytree(archjudge.JUDGE, self.judge, ignore=shutil.ignore_patterns("__pycache__"))
        patcher = mock.patch.object(archjudge, "JUDGE", self.judge)
        patcher.start()
        self.addCleanup(patcher.stop)
        python = fake(self.path("data", "venv", "bin", "python"), INTERPRETER)
        self.env = archjudge.Environment(python, "5.26.0", None, {})
        for name in ("engine/exact/libggml-cpu.so.1", "build/bin/libllama.so.1", "checkout/convert_hf_to_gguf.py"):
            write(self.scratch, name, name)
        self.engine = archjudge.Engine("llama-fm", self.path("checkout"), self.path("build"), "%s:%s" % (self.path("engine", "exact"), self.path("build", "bin")), fake(self.path("engine", "judge_tool"), TOOL), "5" * 64)
        self.maker, self.out = self.path("maker"), self.path("out")
        write(self.scratch, "source/config.json", json.dumps({"model_type": "own"}))
        self.made = archjudge.prepare(self.env, self.path("source"), self.maker)

    def verdict(self, table: dict | None = None, **more) -> dict:
        """The verdict on `table`, which must be what VERDICT.json holds."""
        write(self.scratch, "table.json", json.dumps(table))
        said = archjudge.verdict(self.env, self.engine, self.maker, None if table is None else self.path("table.json"), self.out, **more)
        self.assertEqual(json.loads(read(self.out, "VERDICT.json")), said)
        return said

    def test_the_makers_side_is_written_down(self):
        self.assertEqual(self.made, {"class": "FakeForCausalLM", "own_code": False, "transformers": "5.26.0", "agree": None, "order": ["norm", "mixer"],
                                     "models": {name: {"rounding": 1e-13, "layers": 2, "digest": name} for name in ("asis", "moved")}, "seal": archjudge.seal()})
        self.assertEqual(json.loads(read(self.maker, "MAKER.json")), self.made)

    def test_the_makers_own_program_runs_only_when_that_is_asked_for(self):
        self.assertEqual((self.made["own_code"], self.made["agree"]), (False, None))
        made = archjudge.prepare(self.env, self.path("source"), self.maker, own_code=True)
        self.assertEqual((made["own_code"], made["agree"]), (True, True))

    def test_a_makers_program_that_does_not_run_leaves_no_record(self):
        write(self.scratch, "source/config.json", json.dumps({"says": "Traceback\nstopped: ImportError: no module named flash_attn"}))
        said = self.refused(archjudge.prepare, self.env, self.path("source"), self.maker)
        self.assertIn("ImportError: no module named flash_attn", said)
        self.assertEqual(os.listdir(self.maker), ["prepare.log"])
        self.assertIn(os.path.join(self.maker, "prepare.log"), said)
        self.assertIn("Traceback", read(self.maker, "prepare.log"))

    def test_a_verdict_needs_both_models(self):
        said = self.verdict({})
        self.assertEqual({key: said[key] for key in said if key not in ("seconds", "model")},
                         {"passed": True, "step": "comparison", "layer": None, "point": None, "message": "every number is right", "error": 1e-12, "limit": 1e-11, "unread": {}, "ignored": {},
                          "table": hashlib.sha256(b"{}").hexdigest(), "engine": "5" * 64, "seal": archjudge.seal()})
        said = self.verdict({"wrong": ["moved"]})
        self.assertEqual((said["passed"], said["model"], said["step"], said["layer"], said["point"], said["error"]), (False, "moved", "comparison", 1, "ffn_out", 0.5))
        said = self.verdict({"wrong": ["asis", "moved"]})
        self.assertEqual((said["passed"], said["model"], os.path.exists(os.path.join(self.out, "moved"))), (False, "asis", False))  # and it ends there

    def test_a_step_that_dies_says_which(self):
        said = self.verdict({"says": "boom"})
        self.assertEqual((said["passed"], said["step"], said["model"], said["error"], said["limit"]), (None, "conversion", "asis", None, None))
        self.assertIn("boom", said["message"])
        said = self.verdict({"tool": "missing tensor 'blk.0.attn_q.weight'"})
        self.assertEqual((said["passed"], said["step"], said["model"]), (None, "engine", "asis"))
        self.assertIn("missing tensor 'blk.0.attn_q.weight'", said["message"])
        self.assertNotIn("bye", said["message"])
        for number in (9, 15):  # the kernel ends what wants more memory than the box has, and systemd what is left of the scope
            said = self.verdict({"tool": number})
            self.assertEqual((said["passed"], said["step"], said["message"]), (None, "engine", "signal %d ended it (it may use 6 GiB of memory)" % number))

    def test_a_step_that_never_ends_says_so(self):
        with mock.patch.object(archjudge, "box", lambda *words, **more: archjudge.Boxed(124, "still loading", 300.0)):
            said = self.verdict({})
        self.assertEqual((said["passed"], said["step"]), (None, "conversion"))
        self.assertIn("300 s", said["message"])

    def test_the_engines_step_sees_neither_the_makers_results_nor_the_judge(self):
        self.verdict({})
        for name in ("asis", "moved"):
            seen = json.loads(read(self.out, name + "/eng/seen.json"))
            self.assertFalse([path for path in seen["files"] if "/ref/" in path or "MAKER.json" in path or path.startswith(self.judge)])
            self.assertEqual(seen["files"], sorted(["/etc/ld.so.cache", os.path.join(self.out, name, "model.gguf"), os.path.join(self.maker, "ids.txt"), self.engine.tool, self.path("engine", "exact", "libggml-cpu.so.1"),
                                                    self.path("build", "bin", "libllama.so.1")]))  # it had written nothing yet
            self.assertEqual([word for flag, word in zip(seen["words"], seen["words"][1:]) if flag == "--pass"], ["whole:512:0:1:full", "quiet:512:0:1:none", "split:7:0:1:layers", "step:512:20:1:layers"])

    def test_an_own_part_stands_in_front_of_the_engines_library(self):
        write(self.scratch, "part/libllama.so.1", "a part of a model's own")
        said = self.verdict({}, library=self.path("part"))
        self.assertEqual(json.loads(read(self.out, "asis/eng/seen.json"))["libraries"], "%s:%s" % (self.path("part"), self.engine.library))
        self.assertEqual(said["engine"], "5" * 64 + "+" + hashlib.sha256(b"a part of a model's own").hexdigest()[:12])  # another part is another engine

    def test_the_converters_own_class_needs_no_table(self):
        said = self.verdict(None)
        self.assertEqual((said["passed"], said["table"], json.loads(read(self.out, "asis/model.gguf"))["table"]), (True, None, False))

    def test_a_mistake_in_pieces_is_looked_at_closely_for_its_place(self):
        said = self.verdict({"pieces": True})
        self.assertEqual((said["passed"], said["layer"], said["point"], said["message"]), (False, 0, "Kcur", "kept (seen closely)"))
        self.assertNotIn("closer", said)

    def test_a_changed_file_of_the_judge_stops_every_verdict(self):
        self.verdict({})
        real, asked = archjudge.box, []

        def changes_it(*words, **more):
            asked.append(words)
            write(self.judge, "compare.py", "TIMES = 1e9\n")
            return real(*words, **more)

        with mock.patch.object(archjudge, "box", changes_it):
            self.assertIn("the judge", self.refused(self.verdict, {}))  # while it judges
            self.assertEqual(len(asked), 6)
            self.assertFalse(os.path.exists(os.path.join(self.out, "VERDICT.json")))
            self.assertIn("the judge", self.refused(self.verdict, {}))  # and before
            self.assertEqual(len(asked), 6)

    def test_a_file_that_judges_nothing_is_not_in_the_seal(self):
        """The programs that write a table and what they know change often, and a verdict on a finished model is asked again for years. A step is not shown them: what is outside the seal has no part in a verdict."""
        for name in ("search.py", "harmless.json", "texts/italian.txt", "__pycache__/compare.cpython-314.pyc"):
            write(self.judge, name, "what no verdict reads")
        self.assertEqual(archjudge.seal(), self.made["seal"])
        self.assertIs(self.verdict({})["passed"], True)
        judge = ["compare.py", "convert.py", "cut.py", "exact_cpu.sh", "judge.py", "judge_tool.cpp", "records.py", "reference.py", "tiny.py"]
        self.assertEqual(json.loads(read(self.out, "asis/model.gguf"))["judge"], judge)
        for name in judge:
            before = archjudge.seal()
            write(self.judge, name, read(self.judge, name) + "\n")
            self.assertNotEqual(archjudge.seal(), before, name)

    def test_the_table_that_a_verdict_left_can_be_judged_again(self):
        self.verdict({"wrong": ["asis"]})
        said = archjudge.verdict(self.env, self.engine, self.maker, os.path.join(self.out, "table.json"), self.out)
        self.assertEqual((said["passed"], said["table"]), (False, hashlib.sha256(b'{"wrong": ["asis"]}').hexdigest()))

    def test_nothing_of_the_verdict_before_stays(self):
        self.verdict({})
        write(self.out, "attempt.md", "of the caller")
        self.verdict({"says": "boom"})
        self.assertEqual(sorted(os.listdir(self.out)), ["VERDICT.json", "asis", "attempt.md", "conversion.log", "table.json"])
        self.assertEqual(os.listdir(os.path.join(self.out, "asis")), [])
        self.verdict({})
        self.assertNotIn("conversion.log", os.listdir(self.out))

    def test_every_key_of_these_files_is_in_the_reference(self):
        for heading, record in (("MAKER.json", {**self.made, **self.made["models"]["asis"]}), ("VERDICT.json", self.verdict({})), ("ENGINE.json of the judge", dataclasses.asdict(self.engine))):
            part = section("REFERENCE.md", heading)
            self.assertEqual([key for key in record if "`%s`" % key not in part], [], heading)

    def test_a_folder_with_no_makers_side_is_named(self):
        self.assertIn(self.path("nowhere"), self.refused(archjudge.verdict, self.env, self.engine, self.path("nowhere"), None, self.out))
        self.assertIn("no config.json", self.refused(archjudge.prepare, self.env, self.path("nowhere"), self.out))
        self.assertIn("another folder", self.refused(archjudge.verdict, self.env, self.engine, self.maker, None, self.maker))
        self.assertTrue(os.path.exists(os.path.join(self.maker, "MAKER.json")))


class EnvironmentTest(Base):
    def install(self, *releases: str, pinned: str = "5.26.0") -> str:
        """An environment of the test with these releases of transformers; returns its folder."""
        home = os.path.join(self.data, "firemine", "venv-arch")
        fake(os.path.join(home, "bin", "python"), "#!/bin/sh\n")
        write(home, "STAMP.json", json.dumps({"pins": "1" * 64, "releases": {version: {"path": None if version == pinned else "releases/" + version, "classes": {"llama": "Llama" + version}} for version in releases}}))
        return home

    def test_no_environment_names_the_script(self):
        self.assertIn("run scripts/build-arch-env.sh", self.refused(archjudge.environment))
        home = self.install("5.26.0")
        self.assertIn("run scripts/build-arch-env.sh --transformers 4.57.6", self.refused(archjudge.environment, "4.57.6"))
        os.unlink(os.path.join(home, "bin", "python"))  # the system has another Python now, and the link leads nowhere
        self.assertIn("run scripts/build-arch-env.sh", self.refused(archjudge.environment))
        self.assertTrue(os.access(os.path.join(REPO, "scripts", "build-arch-env.sh"), os.X_OK))

    def test_an_environment_that_was_not_finished_is_none(self):
        home = self.install("5.26.0")
        os.unlink(os.path.join(home, "STAMP.json"))
        self.assertIn(home, self.refused(archjudge.environment))

    def test_the_newest_release_is_used_and_another_can_be_named(self):
        home = self.install("5.9.1", "5.26.0", "4.57.6")
        self.assertEqual(archjudge.environment(), archjudge.Environment(os.path.join(home, "bin", "python"), "5.26.0", None, {"llama": "Llama5.26.0"}))
        self.assertEqual(archjudge.environment("4.57.6"), archjudge.Environment(os.path.join(home, "bin", "python"), "4.57.6", os.path.join(home, "releases", "4.57.6"), {"llama": "Llama4.57.6"}))
        self.install("5.26.0", "5.27.0")
        self.assertEqual(archjudge.environment().transformers, "5.27.0")


class EngineTest(Base):
    def setUp(self):
        super().setUp()
        self.checkout, self.build = self.path("llama.cpp-fm"), self.path("build-llama-fm", "vulkan.a")
        write(self.checkout, "ggml/src/ggml-cpu/ops.cpp", "")
        write(self.checkout, "ggml/src/ggml-cpu/vec.h", "#define GGML_GELU_FP16\n")
        for name in ("bin/libllama.so", "bin/libggml-base.so.1", "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/ops.cpp.o", "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/ggml-cpu.c.o"):
            write(self.build, name, name)
        write(self.build, "build-stamp.json", json.dumps({"pin": "1" * 40}))
        self.name = self.path("build-llama-fm", "vulkan")
        os.symlink("vulkan.a", self.name)
        self.log = self.path("compiled")
        write(self.scratch, "compiled", "")
        fake(self.path("bin", "g++"), "#!/bin/bash\n[[ ! -e %s ]] || { echo 'ops.cpp:1: error: no such thing'; exit 1; }\necho \"$*\" >> %s\nwhile [[ $1 != -o ]]; do shift; done\necho made > \"$2\"\n" % (self.path("broken"), self.log))
        patcher = mock.patch.dict(os.environ, PATH=self.path("bin") + os.pathsep + os.environ["PATH"])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.notes = []

    def made(self, **more) -> archjudge.Engine:
        return archjudge.engine("llama-fm", self.checkout, self.name, note=self.notes.append, **more)

    def compiles(self) -> int:
        return len(read(self.scratch, "compiled").splitlines())

    def test_the_engine_is_made_once_for_a_build(self):
        first = self.made()
        folder = os.path.join(self.cache, "firemine", "overgear", "lab", "archs", "engine", "llama-fm-" + first.stamp[:12])
        self.assertEqual(first, archjudge.Engine("llama-fm", self.checkout, self.build, "%s/exact:%s/bin" % (folder, self.build), folder + "/judge_tool", first.stamp))  # the real folder of the build: its libraries name it
        self.assertEqual(json.loads(read(folder, "ENGINE.json")), {"family": "llama-fm", "checkout": self.checkout, "build": self.build, "library": first.library, "tool": first.tool, "stamp": first.stamp})
        self.assertTrue(os.path.exists(first.tool) and os.path.exists(os.path.join(folder, "exact", "libggml-cpu.so.1")))
        self.assertIn("-Wl,-rpath,%s/bin" % self.build, read(self.scratch, "compiled"))
        self.assertEqual((self.compiles(), len(self.notes)), (3, 1))
        self.assertEqual((self.made(), self.compiles(), len(self.notes)), (first, 3, 1))
        os.unlink(os.path.join(folder, "ENGINE.json"))  # it was stopped before its end
        self.assertEqual((self.made(), self.compiles()), (first, 6))
        write(self.build, "build-stamp.json", json.dumps({"pin": "2" * 40}))
        self.assertNotEqual(self.made().stamp, first.stamp)
        self.assertEqual(self.compiles(), 9)

    def test_a_build_with_no_stamp_is_told_by_its_libraries(self):
        os.unlink(os.path.join(self.build, "build-stamp.json"))
        first = self.made()
        self.assertEqual(self.made(), first)
        write(self.build, "bin/libmtmd.so", "it computes no text")
        self.assertEqual(self.made(), first)
        for name in ("libllama.so", "libggml-vulkan.so"):
            before = self.made()
            write(self.build, "bin/" + name, "compiled again")
            self.assertNotEqual(self.made().stamp, before.stamp, name)

    def test_a_compile_that_fails_leaves_no_engine(self):
        write(self.scratch, "broken", "")
        self.assertIn("error: no such thing", self.refused(self.made))
        os.unlink(self.path("broken"))
        self.made()

    def test_an_engine_that_is_not_built_names_its_script(self):
        self.assertIn("run scripts/build-llama-next.sh", self.refused(archjudge.engine, "llama-next", self.checkout, self.path("nowhere")))
        self.assertIn("run scripts/build-llama-next.sh", self.refused(archjudge.engine, "llama-next", self.path("nowhere"), self.build))
        shutil.rmtree(os.path.join(self.build, "ggml"))  # its libraries alone are not enough: the processors' one is linked again from what was compiled
        self.assertIn("ggml-cpu.dir is missing); run scripts/build-llama-fm.sh", self.refused(self.made))
        self.assertIn("nothing", self.refused(archjudge.engine, "nothing"))

    def test_the_places_of_a_family_are_the_projects_own(self):
        family = trees.Family("llama-next", self.checkout, "build-llama-next.sh", "llama-next-patches", "llama")
        with mock.patch.dict(trees.FAMILIES, {"llama-next": family}), mock.patch.object(trees, "REPO_ROOT", self.path("repository")):
            os.makedirs(self.path("repository", "build-llama-next"))
            os.symlink(self.build, self.path("repository", "build-llama-next", "vulkan"))
            found = archjudge.engine("llama-next", note=self.notes.append)
        self.assertEqual((found.family, found.checkout, found.build), ("llama-next", self.checkout, self.build))


# uv: it writes down its words, makes an environment whose interpreter is the system's with the environment's packages, and "installs" what is named: the record of each package, and for transformers the one module that the script
# reads. OG_UV_FAILS: a package that cannot be had. OG_UV_BREAKS: a release of transformers that is installed and does not run.
UV = "#!%s\n" % sys.executable + r'''
import json, os, sys

words = sys.argv[1:]
with open(os.environ["OG_UV_LOG"], "a") as log:
    log.write(json.dumps(words) + "\n")


def put(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as stream:
        stream.write(text)
    os.chmod(path, mode)


if words[0] == "venv":
    home = words[-1]
    import shutil
    shutil.rmtree(home, ignore_errors=True)
    put(home + "/bin/python", '#!/bin/sh\nPYTHONPATH="$PYTHONPATH:%s/site" exec %s -S "$@"\n' % (home, sys.executable), 0o755)
else:
    def value(flag):
        return words[words.index(flag) + 1] if flag in words else None
    place = value("--target") or os.path.dirname(os.path.dirname(value("--python"))) + "/site"
    wanted = [word for word in words[2:] if "==" in word]
    if value("-r"):
        with open(value("-r")) as stream:
            wanted += [line.strip() for line in stream if "==" in line]
    for name, version in (word.split("==") for word in wanted):
        if name == os.environ.get("OG_UV_FAILS"):
            print("Resolved 0 packages\nerror: no such\n   package: " + name, file=sys.stderr)
            sys.exit(1)
        put("%s/%s-%s.dist-info/METADATA" % (place, name, version), "Metadata-Version: 2.1\nName: %s\nVersion: %s\n" % (name, version))
        if name == "transformers":
            for package in ("transformers", "transformers/models", "transformers/models/auto"):
                put("%s/%s/__init__.py" % (place, package), "")
            put(place + "/transformers/models/auto/modeling_auto.py", ("raise ImportError('no such thing in torch')\n" if version == os.environ.get("OG_UV_BREAKS") else "") +
                "from collections import OrderedDict\nMODEL_FOR_CAUSAL_LM_MAPPING_NAMES = OrderedDict([('llama', 'Llama%s'), ('two', ('First', 'Second'))])\n" % version)
'''
TORCH, PYPI = ["--index-url", "https://download.pytorch.org/whl/cpu"], []


class BuildEnvironmentTest(Base):
    """`scripts/build-arch-env.sh` with a uv of the test: nothing is fetched and nothing is installed. The list is a short one."""

    LIST = "# the makers' programs\nnumpy==2.5.5\ntorch==2.15.0+cpu\ntransformers==5.26.0\ntyping_extensions==4.16.0\n"

    def setUp(self):
        super().setUp()
        shutil.copy2(os.path.join(REPO, "scripts", "build-arch-env.sh"), os.path.join(self.scratch))
        os.makedirs(self.path("repository", "scripts"))
        shutil.move(self.path("build-arch-env.sh"), self.path("repository", "scripts"))
        write(self.scratch, "repository/scripts/arch-env.txt", self.LIST)
        fake(self.path("bin", "uv"), UV)
        write(self.scratch, "uv.log", "")
        self.home = os.path.join(self.data, "firemine", "venv-arch")
        self.python = os.path.join(self.home, "bin", "python")

    def script(self, *words, expect: int = 0, **env) -> str:
        done = subprocess.run(["bash", self.path("repository", "scripts", "build-arch-env.sh"), *words], cwd=self.scratch, capture_output=True, text=True, timeout=600,
                              env={**os.environ, "PATH": self.path("bin") + os.pathsep + os.environ["PATH"], "OG_UV_LOG": self.path("uv.log"), **env})
        self.assertEqual(done.returncode, expect, done.stdout + done.stderr)
        return done.stdout + done.stderr

    def asked(self) -> list:
        """What uv was asked for since the last time."""
        calls = [json.loads(line) for line in read(self.scratch, "uv.log").splitlines()]
        write(self.scratch, "uv.log", "")
        return calls

    def stamp(self) -> dict:
        return json.loads(read(self.home, "STAMP.json"))

    def test_the_environment_is_made_of_wheels_from_the_list_and_stamped_last(self):
        self.script()
        wheels = ["pip", "install", "--python", self.python, "--compile-bytecode", "--no-deps", "--only-binary", ":all:"]
        listed = self.path("repository", "scripts", "arch-env.txt")
        self.assertEqual(self.asked(), [["venv", "--clear", "--python", "3.14", self.home], [*wheels, "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.15.0+cpu"], [*wheels, "-r", listed]])
        self.assertEqual(self.stamp(), {"pins": hashlib.sha256(self.LIST.encode()).hexdigest(), "releases": {"5.26.0": {"path": None, "classes": {"llama": "Llama5.26.0", "two": "First"}}}})
        self.assertEqual(archjudge.environment(), archjudge.Environment(self.python, "5.26.0", None, {"llama": "Llama5.26.0", "two": "First"}))

    def test_with_its_stamp_there_it_does_nothing(self):
        self.script()
        self.asked()
        self.script()
        self.assertEqual(self.asked(), [])
        os.unlink(self.python)  # the interpreter that it was made from is gone: another one of the same version is found or fetched
        self.script()
        self.assertEqual(len(self.asked()), 3)
        write(self.scratch, "repository/scripts/arch-env.txt", self.LIST.replace("2.5.5", "2.5.6"))
        self.script()
        self.assertEqual(len(self.asked()), 3)

    def test_an_install_that_fails_leaves_no_stamp(self):
        self.script()
        write(self.scratch, "repository/scripts/arch-env.txt", self.LIST.replace("2.5.5", "2.5.6"))
        self.assertIn("package: numpy", self.script(expect=1, OG_UV_FAILS="numpy"))
        self.assertFalse(os.path.exists(os.path.join(self.home, "STAMP.json")))
        self.assertIn("run scripts/build-arch-env.sh", self.refused(archjudge.environment))

    def test_another_release_stands_beside_with_what_it_asks_for(self):
        self.script("--transformers", "4.57.6")  # the environment is made first
        calls = self.asked()
        self.assertEqual(len(calls), 4)
        without = calls[3].pop(calls[3].index("--excludes") + 1)
        self.assertEqual(calls[3], ["pip", "install", "--python", self.python, "--compile-bytecode", "--target", os.path.join(self.home, "releases", "4.57.6.new"), "--only-binary", ":all:", "--excludes", "transformers==4.57.6"])
        self.assertTrue(without.startswith(("/dev/fd/", "/tmp/", self.scratch)), without)
        self.assertEqual(self.stamp()["releases"], {"5.26.0": {"path": None, "classes": {"llama": "Llama5.26.0", "two": "First"}}, "4.57.6": {"path": "releases/4.57.6", "classes": {"llama": "Llama4.57.6", "two": "First"}}})
        self.assertEqual(os.listdir(os.path.join(self.home, "releases")), ["4.57.6"])
        self.script("--transformers", "4.57.6")
        self.script("--transformers", "5.26.0")  # the pinned one
        self.assertEqual(self.asked(), [])

    def test_a_release_that_cannot_be_had_leaves_the_others(self):
        self.script("--transformers", "4.57.6")
        before = self.stamp()
        for more, why in (({"OG_UV_FAILS": "transformers"}, "does not install: Resolved 0 packages error: no such package: transformers"), ({"OG_UV_BREAKS": "4.99.0"}, "does not run here: ImportError: no such thing in torch")):
            self.assertEqual(self.script("--transformers", "4.99.0", expect=1, **more).strip(), "error: transformers 4.99.0 " + why)
            self.assertEqual((self.stamp(), os.listdir(os.path.join(self.home, "releases"))), (before, ["4.57.6"]))
        self.assertEqual(archjudge.environment("4.57.6").transformers, "4.57.6")
        self.script("--transformers", "4.99.0")
        self.assertEqual(sorted(self.stamp()["releases"]), ["4.57.6", "4.99.0", "5.26.0"])

    def test_a_release_that_was_cut_before_its_stamp_stands_in_no_others_way(self):
        self.script()
        self.script("--transformers", "4.99.0", expect=1, OG_UV_BREAKS="4.99.0")
        shutil.copytree(os.path.join(self.home, "site"), os.path.join(self.home, "releases", "4.99.0"))  # the machine went off between the install and the look at whether it runs
        write(self.home, "releases/4.99.0/transformers/models/auto/modeling_auto.py", "raise ImportError('no such thing in torch')\n")
        self.script("--transformers", "4.57.6")
        self.assertEqual((sorted(self.stamp()["releases"]), os.listdir(os.path.join(self.home, "releases"))), (["4.57.6", "5.26.0"], ["4.57.6"]))

    def test_a_release_is_a_version_and_nothing_else(self):
        """It may come out of a stranger's config.json."""
        for word in ("", "4.57.6 --index-url=http://elsewhere", "../../home", "git+https://elsewhere/x", "4.57.6\n5", "4.57", "5.27.0rc1", "5.10.0.dev0", "4.57.6.post1"):
            self.assertIn("version", self.script("--transformers", word, expect=2))
        self.script("--transformers", expect=2)
        self.script("--else", expect=2)
        self.assertEqual(self.asked(), [])

    def test_the_stamp_alone_is_written_for_an_environment_that_is_there(self):
        self.script("--transformers", "4.57.6")
        before = self.stamp()
        self.asked()
        os.unlink(os.path.join(self.home, "STAMP.json"))
        self.script("--stamp")
        self.assertEqual((self.stamp(), self.asked()), (before, []))
        os.unlink(os.path.join(self.home, "STAMP.json"))
        shutil.rmtree(os.path.join(self.home, "site", "numpy-2.5.5.dist-info"))
        self.assertIn("numpy 2.5.5", self.script("--stamp", expect=1))  # it is not what the list says
        self.assertFalse(os.path.exists(os.path.join(self.home, "STAMP.json")))

    def test_every_package_of_the_real_list_is_pinned(self):
        lines = [line for line in read(REPO, "scripts/arch-env.txt").splitlines() if line and not line.startswith("#")]
        self.assertFalse([line for line in lines if not re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][0-9A-Za-z.+]*", line)])
        self.assertLessEqual({"torch", "transformers", "numpy", "safetensors", "tokenizers"}, {line.split("==")[0] for line in lines})
        self.assertTrue(next(line for line in lines if line.startswith("torch==")).endswith("+cpu"))


if __name__ == "__main__":
    unittest.main()
