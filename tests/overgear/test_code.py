"""overgear.code: code jobs, made and attempted without a model, a compiler or a GPU.

The tree is the fake checkout of test_trees.py (a git repository whose pin and patches are fake), the build script is a small bash script that
writes the `strata` binary a real one leaves (and fails, or hangs, when the tree says so), and the driver is a Python script the test writes: it
edits a file of the tree, edits nothing, writes in the firemine repository's stand-in, or hangs. The firemine repository itself is a temporary
git repository (`trees.REPO_ROOT` points at it), so a session that writes in it is seen as it is on the real one. The launcher's configuration is
a real `firemine.config.load` of a file in a temporary directory with one registered model, the brain; nothing reads the user's."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import checks, cli, code, codejudge, drivers, jobs, kernel, powerlog, repeats, scout, selfcheck, trees, variants

from . import fast
from .test_checks import alive
from .test_selfcheck import ADDER, ADDER_TEST, FIXED, REPO, added
from .test_trees import PATCH_ONE, PATCH_SIX, PATCH_TWO, UPSTREAM_FILES, TreesBase, git, read, write, write_six_patch

BRAIN = "brain-q8"
CORE_FIVE = "int five(void);\n"
# The fake build script: `--tree DIR --out DIR [--tests] [--jobs N]`. A tree with "SYNTAX ERROR" in src fails (seventy lines of noise and the
# error), one with "HANG" in src hangs (its pid in <out>.pid, a child of its own that outlives it), any other leaves the engine.
FAKE_BUILD = r'''#!/usr/bin/env bash
PIN=%(pin)s
TREE="" OUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --tree) TREE="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --jobs|--backend) shift 2 ;;
        *) shift ;;
    esac
done
echo "building $TREE into $OUT"
if grep -rq "SYNTAX ERROR" "$TREE/src"; then
    for i in $(seq 70); do echo "note: line $i"; done
    echo "src/core.c:9: error: expected ';' before 'SYNTAX'" >&2
    exit 3
fi
if grep -rq "HANG" "$TREE/src"; then
    mkdir -p "$OUT"
    sleep 3600 &
    echo "$$ $!" > "$OUT.pid"
    wait
fi
mkdir -p "$OUT"
echo engine > "$OUT/strata"
chmod +x "$OUT/strata"
'''
# The fake Claude Code: argv is tree, mode, the firemine repository, the family's checkout and, for a job of a mirror, the scout's mirror. Its working directory is the job's.
FAKE_DRIVER = r'''
import os, subprocess, sys, time

tree, mode, repo, checkout = sys.argv[1:5]
mirror = sys.argv[5] if len(sys.argv) > 5 else ""
core = os.path.join(tree, "src", "core.c")


def append(path, text):
    with open(path, "a") as handle:
        handle.write(text)


print("fake claude code in", os.getcwd(), flush=True)
if mode in ("edit", "done", "repair", "fail-after-edit", "escape-repo", "escape-checkout", "escape-new-checkout-file", "escape-mirror-branch", "escape-mirror-worktree",
            "commit-in-tree"):
    append(core, "int five(void);\n")
if mode == "break":
    append(core, "SYNTAX ERROR\n")
if mode == "repair":
    with open(core) as handle:
        text = handle.read()
    with open(core, "w") as handle:
        handle.write(text.replace("SYNTAX ERROR\n", ""))
if mode == "hang-build":
    append(core, "HANG\n")
if mode == "done":
    with open(os.path.join(os.getcwd(), "OVERGEAR_DONE.md"), "w") as handle:
        handle.write("changed src/core.c: five\n")
if mode in ("escape-repo", "escape-hang"):
    append(os.path.join(repo, "stray.txt"), "written outside the tree\n")
if mode == "escape-checkout":  # a file the checkout's patches already changed: the status line stays " M"
    append(os.path.join(checkout, "src", "core.c"), "int sneaky(void);\n")
if mode == "escape-new-checkout-file":
    append(os.path.join(checkout, "src", "new.c"), "int fresh(void);\n")
if mode == "escape-mirror-branch":  # a ref of the scout's mirror, from inside the job's tree (a worktree of the mirror)
    subprocess.run(["git", "-C", tree, "branch", "stray"], check=True)
if mode == "escape-mirror-worktree":  # another worktree of the mirror, made beside the job's own
    subprocess.run(["git", "-C", mirror, "worktree", "add", "--no-checkout", "--detach", os.path.join(os.path.dirname(mirror), "stray-tree")], check=True)
if mode == "commit-in-tree":  # what a session may do: commit in its own tree, which moves the tree's HEAD and no ref
    subprocess.run(["git", "-C", tree, "-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "-q", "-a", "-m", "five"], check=True)
if mode in ("hang", "escape-hang"):
    child = subprocess.Popen(["sleep", "3600"])
    with open(os.path.join(os.getcwd(), "hang.pid"), "w") as handle:
        handle.write("%d %d" % (os.getpid(), child.pid))
    time.sleep(3600)
if mode in ("fail", "fail-after-edit"):
    sys.exit(7)
'''


class CodeBase(TreesBase):
    def setUp(self):
        super().setUp()
        for name, value in fast.CODE.items():
            patcher = mock.patch.object(code, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # The build script holds the fake pin (trees.pin reads it) and is executable.
        write(self.scratch, "scripts/build-fake.sh", FAKE_BUILD % {"pin": self.pin})
        os.chmod(self.script, 0o755)
        # The firemine repository of the escape check: a temporary one.
        self.repo = os.path.join(self.scratch, "firemine-repo")
        os.makedirs(self.repo)
        git(self.repo, "init", "-q")
        write(self.repo, "README.md", "firemine\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "firemine")
        patcher = mock.patch.object(trees, "REPO_ROOT", self.repo)
        patcher.start()
        self.addCleanup(patcher.stop)
        # The launcher's configuration: a brain that is registered, and nothing of the user's.
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in [name for name in os.environ if name.startswith("FIREMINE_") or name == "XDG_CONFIG_HOME"]:
            del os.environ[name]
        self.home = os.environ["HOME"] = os.path.join(self.scratch, "home")  # a build looks for the user's keys to hide them (`selfcheck.without_keys`): here they are the test's
        os.makedirs(self.home)
        data_dir = os.path.join(self.scratch, "data")
        file_path = os.path.join(self.scratch, "config.json")
        with open(file_path, "w", encoding="utf-8") as stream:
            json.dump({"data_dir": data_dir, "state_dir": os.path.join(data_dir, "state"), "claude_code": {"model": BRAIN}}, stream)
        Registry(data_dir).add({"id": BRAIN, "name": BRAIN, "path": "/m/brain.gguf", "files": ["/m/brain.gguf"]})
        self.config = firemine_config.load(file_path=file_path)
        os.environ["FIREMINE_NOTICES"] = "off"  # gone with the others above: a test shows no notice on the desktop
        self.driver_script = os.path.join(self.scratch, "fake-claude.py")
        write(self.scratch, "fake-claude.py", FAKE_DRIVER)
        self.sessions: list = []
        self.notes: list = []
        self.mirror = None  # the scout's mirror of a test that has one (`make_mirror`): the fake Claude Code is told where it is

    # ---- helpers

    def installed(self, model_id, size=4):
        """Registers `model_id` with a file of its own that is on the disk (`size` bytes, of which none is written), and returns the file's path."""
        path = os.path.join(self.scratch, "models", model_id + ".gguf")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as stream:
            stream.truncate(size)
        Registry(self.config["data_dir"]).add({"id": model_id, "name": model_id, "path": path, "files": [path]})
        return path

    def both_drivers(self, kind="patch") -> None:
        """The configuration of a user who has the jobs of `kind` go to the second driver after the brain: he names it, and the model that it runs on."""
        self.config["claude_code"]["bin"] = "/bin/true"
        self.config["overgear"] = {"drivers": {kind: ["local", "claude"]}, "claude_model": "sonnet"}

    def check(self, name="five", took_effect=True, **fields):
        return {"name": name, "argv": ["grep", "-q", "five", "{tree}/src/core.c"], "took_effect": took_effect, **fields}

    def make(self, kind="patch", checks_=None, **fields):
        arguments = {"kind": kind, "family": "fake", "flavour": None, "patches": [PATCH_ONE, PATCH_TWO], "goal": "Add the function five.",
                     "checks": checks_ if checks_ is not None else [self.check()], "files_hint": ["src/core.c"], "change": None, "label": None, "drivers": None}
        arguments.update(fields)
        return code.new(**arguments)

    def ready(self, **fields):
        """A job in state `ready`, as the runner leaves it after the took-effect precheck on the base."""
        job = self.make(**fields)
        code.set_state(job, "ready")
        return job

    def job_dir(self, job):
        return os.path.join(self.lab, "code", job["id"])

    def runner(self, mode):
        """A runner that starts the fake Claude Code in `mode` instead of the argv `drivers.session` made (which would start `firemine claude`)."""
        def run(argv, env, cwd, log_path):
            self.sessions.append({"argv": argv, "env": env, "cwd": cwd, "log": log_path})
            job_tree = os.path.join(cwd, "tree")
            with open(log_path, "wb") as log:
                return subprocess.run([sys.executable, self.driver_script, job_tree, mode, self.repo, self.checkout, self.mirror or ""], cwd=cwd, env=env,
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
        return run

    def attempt(self, job, mode, driver="local"):
        return code.attempt(job["id"], driver, self.config, runner=self.runner(mode), note=self.notes.append)

    def attempt_dir(self, job, n=1):
        return os.path.join(self.job_dir(job), "attempts", str(n))

    def recorded(self, job, what):
        """The process (`session` or `build`) that the record of the first attempt names while it runs, None before it does."""
        try:
            return json.loads(read(self.attempt_dir(job), "result.json"))["processes"][what]
        except (OSError, ValueError):
            return None

    @staticmethod
    def pids(path):
        """The two processes of a fake session or a fake build that hangs, itself and its child, once it has written them in `path`; None before."""
        try:
            words = read(os.path.dirname(path), os.path.basename(path)).split()
        except FileNotFoundError:
            return None
        return [int(word) for word in words] if len(words) == 2 else None

    def task(self, job):
        return read(self.job_dir(job), "TASK.md")

    def failed_check(self, directory, name="five", text="the check's log\n"):
        os.makedirs(directory, exist_ok=True)
        log = os.path.join(directory, name + ".log")
        with open(log, "w", encoding="utf-8") as handle:
            handle.write(text)
        return {"name": name, "passed": False, "exit": 1, "seconds": 0.1, "log": log, "why": "exited 1, expected 0"}

    def passed_check(self, name="five"):
        return {"name": name, "passed": True, "exit": 0, "seconds": 0.1, "log": os.path.join(self.scratch, name + ".log"), "why": None}


class NewTest(CodeBase):
    def test_new_writes_job_and_task(self):
        job = self.make(label="five", files_hint=["src/core.c", "src/extra.c"])
        self.assertEqual(list(job), ["id", "kind", "family", "flavour", "label", "clue", "again_of", "brain", "tree", "goal", "checks", "late", "files_hint", "commits", "carries", "drivers", "driverless", "exact",
                                     "applied_diff_sha256", "state", "why", "owed", "attempts", "drivers_used", "base_variant", "variant"])
        self.assertEqual(job["commits"], [])  # a job that is not a port carries no commit
        self.assertEqual((job["late"], job["owed"]), ([], []))  # every check runs before the job passes, unless its maker names one that may wait
        directory = self.job_dir(job)
        self.assertEqual((job["id"], job["kind"], job["family"], job["flavour"], job["label"], job["goal"]),
                         ("c1", "patch", "fake", None, "five", "Add the function five."))
        self.assertEqual((job["drivers"], job["driverless"], job["state"], job["why"], job["attempts"], job["drivers_used"], job["base_variant"],
                          job["variant"], job["again_of"], job["brain"]), (None, False, "new", None, [], {}, None, None, None, None))
        self.assertEqual(job["tree"]["dest"], os.path.join(directory, "tree"))
        self.assertEqual(job["tree"]["base_commit"], git(job["tree"]["dest"], "rev-parse", "HEAD").strip())
        self.assertEqual(job["checks"], [checks.validate(self.check())])  # validated, with every default filled in
        self.assertEqual(json.loads(read(directory, "JOB.json")), job)
        self.assertEqual(code.load("c1"), job)
        self.assertTrue(os.path.isdir(os.path.join(directory, "attempts")))
        text = self.task(job)
        self.assertIn("Add the function five.", text)
        self.assertIn(job["tree"]["dest"], text)
        self.assertIn("`src/extra.c`", text)
        self.assertIn(f"{self.repo}/scripts/overgear code build c1", text)
        self.assertIn(f"{self.repo}/scripts/overgear code diff c1", text)
        self.assertIn("`five`: `grep -q five '{tree}/src/core.c'` must give exit code 0.", text)
        self.assertIn("proof that your change took effect", text)
        self.assertIn(os.path.join(directory, "OVERGEAR_DONE.md"), text)
        self.assertIn("`AGENTS.md` and `CLAUDE.md`", text)
        self.assertIn("Do not commit", text)
        self.assertNotRegex(text, r"\{\{\w+\}\}")  # every field of the template was filled in
        # The second job is the next number.
        self.assertEqual(self.make()["id"], "c2")

    def test_the_task_follows_the_kind(self):
        patch = self.task(self.make("patch"))
        fix = self.task(self.make("fix", goal="The check five fails: the log says nothing is defined."))
        self.assertIn("write new code", patch)
        self.assertIn("make this source tree pass its checks", fix)
        self.assertIn("the goal above is what failed", fix)

    def test_a_check_that_needs_the_gpu_says_who_runs_it(self):
        text = self.task(self.make(checks_=[self.check(), self.check("fused", took_effect=False, gpu=True, expect={"exit": 0, "stdout_matches": "ok"})]))
        self.assertIn("It needs the GPU, so overgear runs it later, not you.", text)
        self.assertIn("an output that matches `ok`", text)

    def test_new_refuses_checks_without_took_effect(self):
        with self.assertRaisesRegex(checks.CheckError, "no check that can fail"):
            self.make(checks_=[self.check(took_effect=False)])
        self.assertEqual(os.listdir(os.path.join(self.lab, "code")) if os.path.isdir(os.path.join(self.lab, "code")) else [], [])
        self.assertEqual(self.worktrees(), [self.checkout])

    def test_new_refuses_what_a_job_cannot_be_made_of(self):
        bad = [({"kind": "grind"}, "unknown kind 'grind'"), ({"family": "nothing"}, "unknown engine family 'nothing'"),
               ({"flavour": "vulkan"}, "has no flavour"), ({"goal": "  "}, "needs a goal"), ({"checks_": []}, "needs checks"),
               ({"checks_": [self.check(), self.check()]}, "two checks are named 'five'"), ({"checks_": [{"name": "x"}]}, "needs the key 'argv'"),
               ({"drivers": "local"}, "drivers must be a list"), ({"drivers": ["local", "local"]}, "repeats|without repeats"), ({"drivers": ["gpt"]}, "drivers must be"),
               ({"change": "x"}, "only a port job has a change"), ({"kind": "port"}, "needs the change to port"),
               ({"kind": "port", "change": ""}, "needs the change to port"), ({"kind": "port", "change": "", "drivers": ["local"]}, "needs the change to port"),
               ({"kind": "port", "change": " \n", "drivers": []}, "needs the change to port"), ({"kind": "patch", "change": "", "drivers": []}, "only a port job has a change"),
               ({"patches": [PATCH_ONE, "0009-nothing.patch"]}, "0009-nothing.patch"), ({"files_hint": "src/core.c"}, "files_hint"),
               ({"patches": [PATCH_TWO]}, PATCH_TWO),
               ({"late": "five"}, "late must be a list"), ({"late": ["nosuch"]}, "late must be a list"), ({"late": ["five"]}, "late must be a list.*took_effect"),
               ({"checks_": [self.check(), self.check("ops", took_effect=False)], "late": ["ops", "ops"]}, "late must be a list"),
               ({"commits": ["a" * 40]}, "only a port job carries commits"), ({"kind": "port", "change": PortTest.CLEAN, "commits": ["abc"]}, "commits must be a list"),
               ({"kind": "port", "change": PortTest.CLEAN, "commits": "a" * 40}, "commits must be a list"),
               ({"kind": "port", "change": PortTest.CLEAN, "commits": ["a" * 40, "a" * 40]}, "without repeats")]
        for fields, message in bad:
            with self.subTest(fields=fields):
                with self.assertRaisesRegex(ValueError, message):
                    self.make(**fields)
        code_dir = os.path.join(self.lab, "code")
        self.assertEqual(os.listdir(code_dir) if os.path.isdir(code_dir) else [], [])  # nothing is left behind, not even a directory or a tree
        self.assertEqual(self.worktrees(), [self.checkout])
        self.assertEqual(self.make()["id"], "c1")

    def test_a_llama_job_needs_a_backend(self):
        for family in trees.LLAMA_FAMILIES:
            with self.subTest(family=family), mock.patch.dict(trees.FAMILIES, {family: trees.FAMILIES["fake"]}):
                with self.assertRaisesRegex(code.CodeError, "a %s job needs a flavour" % family):
                    self.make(family=family, flavour=None)
                with self.assertRaisesRegex(code.CodeError, "a %s job needs a flavour" % family):
                    self.make(family=family, flavour="cuda")
                self.assertEqual(self.make(family=family, flavour="hip")["flavour"], "hip")

    def test_job_drivers_override_the_order(self):
        job = self.make(drivers=["claude"])
        self.assertEqual(job["drivers"], ["claude"])
        self.assertEqual(code.next_driver(job, self.config, 2), "claude")
        self.assertIsNone(code.next_driver(job, self.config, 0))
        default = self.make()
        self.assertIsNone(default["drivers"])
        self.assertEqual(code.next_driver(default, self.config, 2), "local")

    def test_an_empty_order_is_a_job_that_no_driver_works_on(self):
        """`drivers=[]` is an order with no driver in it: the job is made, and `next_driver` has none to name, with every attempt left to Claude and any budget."""
        job = self.make(drivers=[])
        self.assertEqual(job["drivers"], [])
        self.assertIsNone(code.next_driver(job, self.config, 2))
        self.assertEqual(code.load(job["id"])["drivers"], [])

    def test_a_task_too_large_for_a_prompt_is_refused_and_leaves_nothing(self):
        with self.assertRaisesRegex(code.CodeError, "more than the"):
            self.make(goal="x" * (code.MAX_TASK_BYTES + 1))
        self.assertEqual(os.listdir(os.path.join(self.lab, "code")), [])
        self.assertEqual(self.worktrees(), [self.checkout])

    def test_the_task_is_written_whole_or_not_at_all(self):
        job = self.make()
        before = self.task(job)
        with mock.patch.object(os, "replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            code._write_task(job, "a new task\n")
        self.assertEqual(self.task(job), before)
        self.assertEqual(sorted(os.listdir(self.job_dir(job))), ["JOB.json", "TASK.md", "attempts", "tree"])  # no temporary file is left
        code._write_task(job, "a new task\n")
        self.assertEqual(self.task(job), "a new task\n")

    def test_every_template_is_filled_in_completely(self):
        job = self.make()
        for template in ("port", "patch", "fix"):
            text = code._task(job, template, 2, conflicts="the conflicts", failure="the failure")
            self.assertNotRegex(text, r"\{\{\w+\}\}", template)
            self.assertIn("Do not commit", text)
        # `overgear-fix` is `OwnJobTest`'s; the directory also holds the records of `adopt`, of `bump adopt` and of `bump undo` (`adopt-record.md`, `bump-record.md`, `bump-undo-record.md`) and the page of an
        # upgrade (`upgrade-report.md`), which no code job reads, and the tasks of who reads a correction before it lands (`review.md`, `show.md`, `overgear.review`)
        self.assertEqual(sorted(name[:-3] for name in os.listdir(code.TEMPLATES)), ["adopt-record", "bump-record", "bump-undo-record", "carry-record", "fix", "overgear-fix", "patch", "port", "review", "show", "upgrade-report"])


class BaseAtAnotherCommitTest(CodeBase):
    """`new(base=...)`: the job's tree is made at another commit of a repository of the lab, with patches of another directory, and the job keeps where it
    was made from, so that the runner makes the base of the job at the same commit and from the same patches."""

    def base(self, mirror, second, patch_dir=None):
        return {"pin": second, "source": mirror, "patch_dir": patch_dir or self.patch_dir}

    def test_a_job_at_another_commit_keeps_its_base(self):
        mirror, second = self.make_mirror()
        job = self.make(base=self.base(mirror, second))
        tree = job["tree"]
        self.assertEqual((tree["pin"], tree["source"], tree["patch_dir"]), (second, mirror, self.patch_dir))
        self.assertEqual(sorted(tree), ["base_commit", "dest", "family", "patch_dir", "patches", "pin", "source"])
        self.assertEqual(git(tree["dest"], "rev-parse", "HEAD^").strip(), second)
        self.assertEqual(read(tree["dest"], "src/second.c"), "int second(void);\n")
        self.assertEqual(code.load(job["id"])["tree"], tree)  # JOB.json keeps the three
        self.assertEqual(json.loads(read(self.job_dir(job), "JOB.json"))["tree"], tree)
        self.assertEqual(self.worktrees(), [self.checkout])  # the checkout's worktrees are those of the launcher's pin
        # The base is the one of this commit: the same patches at the pin of the build script are another base.
        at_the_pin = self.make()
        self.assertEqual(at_the_pin["tree"]["pin"], self.pin)
        self.assertEqual((at_the_pin["tree"]["source"], at_the_pin["tree"]["patch_dir"]), (self.checkout, self.patch_dir))
        self.assertNotEqual(code.base_variant_id(tree, None), code.base_variant_id(at_the_pin["tree"], None))
        self.assertEqual(code.base_variant_id(tree, None), code.base_variant_id(self.make(base=self.base(mirror, second))["tree"], None))

    def test_a_port_job_at_another_commit_applies_its_change_there(self):
        mirror, second = self.make_mirror()
        change = ("diff --git a/sub/keep.txt b/sub/keep.txt\n--- a/sub/keep.txt\n+++ b/sub/keep.txt\n@@ -1,2 +1,2 @@\n stays\n-and moves on\n+and moves on again\n")
        job = self.make("port", change=change, base=self.base(mirror, second))
        self.assertTrue(job["driverless"])  # the change names a line that only the second commit has
        self.assertEqual(read(job["tree"]["dest"], "sub/keep.txt"), "stays\nand moves on again\n")
        old = self.make("port", change=change)  # at the pin of the build script the line is not there
        self.assertFalse(old["driverless"])

    def test_the_base_patches_are_read_from_the_directory_of_the_base(self):
        mirror, second = self.make_mirror()
        other = write_six_patch(self.scratch)
        job = self.make(patches=[PATCH_SIX], base=self.base(mirror, second, other))
        self.assertEqual(job["tree"]["patch_dir"], other)
        self.assertEqual([entry["name"] for entry in job["tree"]["patches"]], [PATCH_SIX])
        self.assertEqual(read(job["tree"]["dest"], "src/six.c"), "int six(void);\n")
        with self.assertRaisesRegex(trees.TreeError, PATCH_SIX):
            self.make(patches=[PATCH_SIX])  # the family's directory has no such patch

    def test_a_base_that_is_not_one_is_refused_before_anything_is_made(self):
        mirror, second = self.make_mirror()
        good = self.base(mirror, second)
        missing = os.path.join(self.scratch, "no", "such", "directory")
        bad = [({**good, "pin": second[:12]}, "40 hexadecimal digits"), ({**good, "pin": second.upper()}, "40 hexadecimal digits"), ({**good, "pin": None}, "40 hexadecimal digits"),
               ({**good, "source": missing}, "base.source"), ({**good, "patch_dir": missing}, "base.patch_dir"),
               ({**good, "source": None}, "base.source"), ({"pin": second, "source": mirror}, "the keys pin, source and patch_dir"),
               ({**good, "extra": 1}, "the keys pin, source and patch_dir"), ([second, mirror, self.patch_dir], "the keys pin, source and patch_dir"),
               (second, "the keys pin, source and patch_dir")]
        for base, message in bad:
            with self.subTest(base=base):
                with self.assertRaisesRegex(code.CodeError, message):
                    self.make(base=base)
        # a source outside the lab is the tree's refusal, and it too leaves no job behind
        outside = os.path.join(self.scratch, "outside.git")
        git(self.scratch, "clone", "-q", "--bare", self.checkout, outside)
        with self.assertRaisesRegex(trees.TreeError, "not inside the lab"):
            self.make(base=self.base(outside, second))
        self.assertEqual(os.listdir(os.path.join(self.lab, "code")) if os.path.isdir(os.path.join(self.lab, "code")) else [], [])
        self.assertEqual(self.worktrees(mirror), [mirror])
        self.assertEqual(self.worktrees(), [self.checkout])
        self.assertEqual(self.make(base=good)["id"], "c1")


class PortTest(CodeBase):
    CLEAN = ("diff --git a/src/core.c b/src/core.c\n--- a/src/core.c\n+++ b/src/core.c\n@@ -1,4 +1,4 @@\n int one(void);\n"
             "-int two(void);\n+int two(int);\n int three(void);\n int four(int);\n")
    # The first hunk applies, the second names a line that is not there.
    CONFLICT = ("diff --git a/sub/keep.txt b/sub/keep.txt\n--- a/sub/keep.txt\n+++ b/sub/keep.txt\n@@ -1 +1 @@\n-stays\n+moved\n"
                "diff --git a/src/core.c b/src/core.c\n--- a/src/core.c\n+++ b/src/core.c\n@@ -1,4 +1,4 @@\n int one(void);\n"
                "-int zwei(void);\n+int two(int);\n int three(void);\n int four(int);\n")

    def port(self, change):
        return self.make("port", change=change, goal="Port the change of upstream 1234.")

    def test_clean_port_needs_no_driver(self):
        job = self.port(self.CLEAN)
        self.assertTrue(job["driverless"])
        self.assertEqual(job["state"], "new")  # the runner prechecks it, builds it, and sets `built`: it is never `ready`
        self.assertIn("int two(int);", read(job["tree"]["dest"], "src/core.c"))
        self.assertEqual(git(job["tree"]["dest"], "log", "-1", "--format=%s").strip(), "overgear base")
        self.assertIn("int two(int);", trees.diff(job["tree"]["dest"], job["tree"]["base_commit"]))
        self.assertIn("Every hunk of the change applied.", self.task(job))

    def test_port_conflict_puts_rejected_hunks_in_task(self):
        job = self.port(self.CONFLICT)
        tree = job["tree"]["dest"]
        self.assertFalse(job["driverless"])
        text = self.task(job)
        self.assertIn("Rejected hunks of `src/core.c`:", text)
        self.assertIn("-int zwei(void);", text)
        self.assertIn("+int two(int);", text)
        self.assertIn("What git said:", text)
        self.assertIn("Port the change of upstream 1234.", text)
        # The .rej file is gone, so it is never in the diff; what applied stays applied.
        self.assertFalse(os.path.exists(os.path.join(tree, "src", "core.c.rej")))
        diff = trees.diff(tree, job["tree"]["base_commit"])
        self.assertNotIn(".rej", diff)
        self.assertIn("+moved", diff)
        self.assertEqual(read(tree, "src/core.c"), UPSTREAM_FILES["src/core.c"] + "int four(int);\n")

    def test_a_change_git_cannot_read_goes_to_the_driver_with_what_git_said(self):
        job = self.port("this is not a patch\n")
        self.assertFalse(job["driverless"])
        self.assertIn("What git said:", self.task(job))

    def test_a_port_keeps_its_change_and_its_conflicts_beside_the_task(self):
        job = self.port(self.CONFLICT)
        directory = self.job_dir(job)
        self.assertEqual(read(directory, "CHANGE.patch"), self.CONFLICT)  # the whole change, as it was given
        conflicts = read(directory, "CONFLICTS.md")
        self.assertIn("What git said:", conflicts)
        self.assertIn("Rejected hunks of `src/core.c`:", conflicts)
        self.assertIn("-int zwei(void);", conflicts)
        self.assertIn(os.path.join(directory, "CONFLICTS.md"), self.task(job))  # the first task names them too
        self.assertIn(os.path.join(directory, "CHANGE.patch"), self.task(job))
        self.assertEqual(read(self.job_dir(self.port(self.CLEAN)), "CONFLICTS.md"), "Every hunk of the change applied.")
        self.assertEqual(read(self.job_dir(code.load("c2")), "CHANGE.patch"), self.CLEAN)

    def test_a_fix_attempt_of_a_port_can_still_read_the_rejected_hunks(self):
        job = self.ready(kind="port", change=self.CONFLICT, goal="Port it.")
        directory = self.job_dir(job)
        self.attempt(job, "break")  # the build fails: the next task is the fix task, which says what failed and nothing of the hunks
        text = self.task(job)
        self.assertIn("make this source tree pass its checks (attempt 2)", text)
        self.assertNotIn("-int zwei(void);", text)
        self.assertIn("ports a change", text)
        self.assertIn(os.path.join(directory, "CONFLICTS.md"), text)
        self.assertIn(os.path.join(directory, "CHANGE.patch"), text)
        self.assertIn("-int zwei(void);", read(directory, "CONFLICTS.md"))  # still there for the session of attempt 2
        self.assertEqual(read(directory, "CHANGE.patch"), self.CONFLICT)
        # a job that is not a port has no such files and its fix task does not point to them
        other = self.ready()
        self.attempt(other, "break")
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(other), "CHANGE.patch")))
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(other), "CONFLICTS.md")))
        self.assertNotIn("CONFLICTS.md", self.task(other))
        self.assertNotIn("ports a change", self.task(other))

    def test_a_port_that_edits_upstreams_agent_files_as_well_needs_no_driver(self):
        """The scout calls such a commit clean, because the tree has none of those files. The job was given to the brain with no rejected hunk to port: two sessions that rightly changed nothing ended it."""
        rules = ("diff --git a/CLAUDE.md b/CLAUDE.md\n--- a/CLAUDE.md\n+++ b/CLAUDE.md\n@@ -1 +1 @@\n-upstream rules for agents\n+new rules\n"
                 "diff --git a/src/AGENTS.md b/src/AGENTS.md\nnew file mode 100644\n--- /dev/null\n+++ b/src/AGENTS.md\n@@ -0,0 +1 @@\n+rules of the sources\n")
        job = self.port(rules + self.CLEAN)
        self.assertTrue(job["driverless"], read(self.job_dir(job), "CONFLICTS.md"))
        self.assertEqual(job["applied_diff_sha256"], self.port(self.CLEAN)["applied_diff_sha256"])  # the tree is the one that the source's part alone leaves
        self.assertEqual(code.build_driverless(job["id"], note=self.notes.append)["outcome"], "built")
        for name in ("CLAUDE.md", "src/AGENTS.md"):
            self.assertFalse(os.path.exists(os.path.join(job["tree"]["dest"], name)), name)

    def test_the_patches_that_a_port_keeps_have_the_carriage_returns_of_the_files(self):
        added = "diff --git a/src/crlf.h b/src/crlf.h\nnew file mode 100644\n--- /dev/null\n+++ b/src/crlf.h\n@@ -0,0 +1,2 @@\n+one\r\n+two\r\n"
        job = self.port(added)
        self.assertEqual(code.build_driverless(job["id"], note=self.notes.append)["outcome"], "built")
        for path in (os.path.join(self.job_dir(job), "CHANGE.patch"), os.path.join(self.attempt_dir(job), "diff.patch")):
            with open(path, "rb") as handle:
                self.assertIn(b"+one\r\n+two\r\n", handle.read(), path)

    def test_a_port_records_the_digest_of_what_applied(self):
        job = self.port(self.CONFLICT)
        applied = trees.diff(job["tree"]["dest"], job["tree"]["base_commit"])
        self.assertIn("+moved", applied)
        self.assertEqual(job["applied_diff_sha256"], hashlib.sha256(applied.encode("utf-8", "surrogateescape")).hexdigest())
        self.assertEqual(code.load(job["id"])["applied_diff_sha256"], job["applied_diff_sha256"])
        self.assertEqual(self.port(self.CLEAN)["applied_diff_sha256"],
                         hashlib.sha256(trees.diff(code.load("c2")["tree"]["dest"], code.load("c2")["tree"]["base_commit"]).encode()).hexdigest())
        self.assertIsNone(self.make("patch")["applied_diff_sha256"])  # only a port has a change that applied

    def test_a_session_that_does_nothing_on_a_partly_applied_port_is_no_change(self):
        job = self.ready(kind="port", change=self.CONFLICT, goal="Port it.")
        result = self.attempt(job, "nothing")  # the clean hunk is in the tree already: the diff is not empty, but it is not the session's
        self.assertEqual((result["outcome"], result["why"]), ("failed", "no change"))
        self.assertIn("+moved", read(self.attempt_dir(job), "diff.patch"))
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "variant", "VARIANT.json")))  # nothing was built
        self.assertEqual(code.load(job["id"])["state"], "ready")
        self.assertIn("Attempt 1 (driver local) failed: no change", self.task(job))
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")  # an edit on top of what applied is a change

    def test_a_driverless_port_is_built_as_it_is_but_a_fix_attempt_that_does_nothing_is_no_change(self):
        job = self.ready(kind="port", change=self.CLEAN, goal="Port it.")
        self.assertTrue(job["driverless"])
        self.assertEqual(code.build_driverless(job["id"], note=self.notes.append)["outcome"], "built")  # what applied is the change to build
        code.record_checks(job["id"], [self.failed_check(os.path.join(self.scratch, "logs"))])
        result = self.attempt(code.load(job["id"]), "nothing")
        # The tree is what the built attempt had: the diff is the one whose checks failed, and the job ends (`test_an_attempt_that_leaves_the_diff_of_an_earlier_one_ends_the_job`).
        self.assertEqual((result["outcome"], result["why"]), ("failed", "no change since attempt 1: the diff is the one that attempt had, which ended checks failed: five"))
        self.assertEqual(code.load(job["id"])["state"], "failed")


class ReviewedFamilyTest(CodeBase):
    """A `port` job of a family whose code is a stranger's (`trees.REVIEWED_FAMILIES`, here `fake`) enters through `code new` and is built by `code build`, and a `--tree` build does not look
    at the table of reviewed pins that is the review record (AGENTS.md, the README of the family's patch directory): so both ask it. The scout's mirror is a real bare repository of the lab,
    with a commit after the pin whose patch is the job's change; the README holds the rows the test writes."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(trees, "REVIEWED_FAMILIES", ("fake",))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.mirror, self.second = self.make_mirror()
        self.patch_of_second = scout.change("fake", self.second)  # online once: the mirror is blobless, and the job reads it offline, as `scout make` does
        self.review(self.pin, self.second)

    def review(self, *shas):
        """The README of the family's patch directory with a dated row for each of `shas` (and none for any other commit)."""
        write(self.patch_dir, "README.md", "# the review\n\n| Pin | Reviewed | Scope |\n|---|---|---|\n" + "".join("| %s | 2026-12-18 | the engine |\n" % sha for sha in shas))

    def port(self, **fields):
        return self.make("port", change=fields.pop("change", self.patch_of_second), goal="Port the commit.", **fields)

    def nothing_was_made(self):
        code_dir = os.path.join(self.lab, "code")
        self.assertEqual(os.listdir(code_dir) if os.path.isdir(code_dir) else [], [])
        self.assertEqual(self.worktrees(), [self.checkout])

    def test_a_port_job_made_by_hand_with_a_diff_of_the_fork_and_no_commit_is_refused(self):
        """The door of the second review (control I4): `code new` of a `port` of `strata-nemochonk` with the diff of the fork's unreviewed head as its change, then `batch new --codes`,
        built the tree with `--tree` (which does not read the table) and ran its unit test on the card with no row checked."""
        with self.assertRaises(code.CodeError) as caught:
            self.port(change=PortTest.CLEAN)
        self.assertIn("a port job of fake must name the upstream commits it carries", str(caught.exception))
        self.assertIn(os.path.join(self.patch_dir, "README.md"), str(caught.exception))
        self.assertIn("(AGENTS.md)", str(caught.exception))
        with self.assertRaisesRegex(code.CodeError, "must name the upstream commits it carries"):
            self.port(commits=[])
        self.nothing_was_made()

    def test_a_commit_with_no_row_in_the_review_table_is_refused_by_its_name(self):
        self.review(self.pin)
        with self.assertRaises(code.CodeError) as caught:
            self.port(commits=[self.second])
        message = str(caught.exception)
        self.assertIn("fake's code is a stranger's", message)
        self.assertIn("%s has none" % self.second[:12], message)
        self.assertIn("Ask the user whether that exact commit may be reviewed", message)
        self.assertIn("write the row (the full 40-digit hash, the date, what was read)", message)
        self.assertNotIn(self.pin[:12], message)  # the reviewed pin is not named
        self.nothing_was_made()

    def test_the_commit_its_tree_is_based_on_needs_a_row_too(self):
        self.review(self.second)  # the checkout's pin has none now
        with self.assertRaisesRegex(code.CodeError, "%s has none" % self.pin[:12]):
            self.port(commits=[self.second])
        self.review(self.pin)
        other = "f" * 40  # a base that a hand-made `base` names: a commit of the mirror that nobody read
        with self.assertRaisesRegex(code.CodeError, "%s has none" % other[:12]):
            code._check_commits("port", "fake", self.patch_of_second, {"pin": other, "source": self.mirror, "patch_dir": self.patch_dir}, [self.pin])
        self.nothing_was_made()

    def test_a_change_that_is_not_the_patch_of_the_commits_it_names_is_refused(self):
        """A reviewed commit's name over another text is the same door: the diff of the unreviewed head given as the change of a reviewed commit."""
        for label, change in (("another diff", PortTest.CLEAN), ("the patch and a line more", self.patch_of_second + "+int sneaky(void);\n"), ("nothing", "")):
            with self.subTest(label), self.assertRaises(code.CodeError) as caught:
                self.make("port", change=change, goal="Port it.", commits=[self.second], drivers=[] if not change else None)
            self.assertIn("is not the patch of the commits it names (%s)" % self.second[:12], str(caught.exception))
        self.nothing_was_made()

    def test_a_change_that_cannot_be_compared_with_the_mirror_is_refused_with_the_way_to_make_it_comparable(self):
        shutil.rmtree(self.mirror)
        with self.assertRaisesRegex(code.CodeError, "cannot be read from the scout's mirror .scout fake again"):
            self.port(commits=[self.second])
        self.nothing_was_made()

    def test_a_port_of_a_reviewed_commit_is_made_and_the_job_names_it(self):
        job = self.port(commits=[self.second])
        self.assertEqual((job["commits"], job["driverless"], job["state"]), ([self.second], True, "new"))
        self.assertEqual(code.load(job["id"])["commits"], [self.second])
        self.assertIsNone(code.review_problem(job))
        self.assertIn("int second(void);", read(job["tree"]["dest"], "src/second.c"))  # the commit's own patch applied

    def test_a_patch_or_fix_job_is_the_sessions_own_code_and_is_made_with_no_commit(self):
        for kind in ("patch", "fix"):
            with self.subTest(kind):
                job = self.make(kind)
                self.assertEqual((job["kind"], job["commits"]), (kind, []))
                self.assertIsNone(code.review_problem(job))
        with self.assertRaisesRegex(code.CodeError, "only a port job carries commits"):
            self.make("patch", commits=[self.second])

    def test_commits_are_upstream_commits_of_forty_digits_without_repeats(self):
        for bad in (["abc"], [self.second[:12]], [self.second.upper()], [self.second, self.second], "x", [3]):
            with self.subTest(bad=bad), self.assertRaisesRegex(code.CodeError, "commits must be a list without repeats of upstream commits of 40 hexadecimal digits"):
                self.port(commits=bad)
        self.assertIn("commits", code.KEYS)
        self.nothing_was_made()

    def test_the_build_of_a_job_whose_record_names_no_reviewed_commit_is_refused_before_anything_is_built(self):
        """The second door: a record that names no commit (an older record, or one edited by hand), or a row that was taken out of the table after the job was made."""
        job = self.port(commits=[self.second])
        built = mock.Mock()
        with mock.patch.object(variants, "build", built):
            record = dict(job, commits=[])
            write(self.job_dir(job), "JOB.json", json.dumps(record))
            with self.assertRaisesRegex(code.CodeError, "job c1: a port job of fake must name the upstream commits it carries"):
                code.build("c1")
            write(self.job_dir(job), "JOB.json", json.dumps(job))
            self.review(self.pin)  # the row of the commit goes
            with self.assertRaisesRegex(code.CodeError, "job c1: .*%s has none" % self.second[:12]):
                code.build("c1")
        built.assert_not_called()
        self.review(self.pin, self.second)
        self.assertEqual(code.build("c1", note=self.notes.append)["id"], "c1")  # with its row the same job builds

    def test_an_attempt_on_such_a_job_ends_it_refused_and_builds_nothing(self):
        job = self.port(commits=[self.second])
        self.review(self.pin)
        with mock.patch.object(variants, "build") as built:
            result = code.build_driverless(job["id"], note=self.notes.append)
        built.assert_not_called()
        self.assertEqual(result["outcome"], "refused")
        self.assertIn("%s has none" % self.second[:12], result["why"])
        self.assertEqual((code.load(job["id"])["state"], code.load(job["id"])["why"]), ("refused", result["why"]))
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "variant", "VARIANT.json")))

    def test_a_family_that_is_not_a_strangers_has_no_review_to_ask_for(self):
        """The scout names the commit of every job it makes, for any family (`scout.make`, read back in test_scout.py), but only a family of `REVIEWED_FAMILIES` is held to a row."""
        self.assertIsNone(code.review_problem({"kind": "port", "family": "llama", "commits": [], "tree": {"pin": self.pin}}))
        self.assertIsNone(code._review_refusal("llama", [], "f" * 40))


class CarriesTest(CodeBase):
    """A `port` that has the change of another job of the family (`carries`: `bump new --carry`) is held to that job's change."""

    def source(self, text="int five(void);\n", **fields):
        """A job that passed: its session added a line at the end of src/core.c."""
        job = self.make(**fields)
        with open(os.path.join(job["tree"]["dest"], "src/core.c"), "a", encoding="utf-8") as handle:
            handle.write(text)
        code.set_state(job, "passed")
        return job

    def port(self, job, change=None, **fields):
        return self.make("port", change=code.change_of(job) if change is None else change, goal="Carry it.", carries=job["id"], **fields)

    def made(self):
        return sorted(os.listdir(os.path.join(self.lab, "code")))

    def test_a_port_that_carries_a_job_has_exactly_its_change(self):
        job = self.source()
        change = code.change_of(job)
        moved = re.sub(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@.*", lambda found: "@@ -%d,%s +%d,%s @@ elsewhere" % (int(found[1]) + 1, found[2], int(found[3]) + 1, found[4]), change)
        self.assertNotEqual(moved, change)
        for text in (change, "From: overgear <overgear@localhost>\nSubject: [PATCH] five\n\nwhy\n---\n\n" + change, moved):
            carried = self.port(job, text)
            self.assertEqual((carried["carries"], carried["commits"], code.load(carried["id"])["carries"]), (job["id"], [], job["id"]))
        before = self.made()
        more = change.replace("+int five(void);\n", "+int five(void);\n+int six(void);\n")
        other = change + "diff --git a/sub/keep.txt b/sub/keep.txt\n--- a/sub/keep.txt\n+++ b/sub/keep.txt\n@@ -1 +1 @@\n-stays\n+moved\n"
        for text, named in ((more, "src/core.c"), (other, "sub/keep.txt"), (change.replace("src/core.c", "src/extra.c"), "src/core.c, src/extra.c"), ("", "src/core.c")):
            with self.subTest(named=named), self.assertRaisesRegex(code.CodeError, "the change is not the one of job c1: it differs in " + re.escape(named)):
                self.port(job, text, drivers=[] if not text else None)
        self.assertEqual(self.made(), before)

    def test_only_a_port_of_a_job_of_the_family_that_passed_carries(self):
        job = self.source()
        with self.assertRaisesRegex(code.CodeError, "only a port job carries the change of another"):
            self.make("patch", carries=job["id"])
        with self.assertRaisesRegex(code.CodeError, "names no commits of its own"):
            self.port(job, commits=["f" * 40])
        with self.assertRaisesRegex(code.CodeError, "no code job c99"):
            self.make("port", change="x", carries="c99")
        code.set_state(job, "failed", "a check failed")
        with self.assertRaisesRegex(code.CodeError, "job c1 is failed, of fake: a job of fake carries only the change of one of its own family that passed"):
            self.port(job)
        self.assertEqual(self.made(), ["c1"])

    def test_a_job_that_owes_a_check_is_not_carried(self):
        """Its series ran and its operator test did not: the change is proved by half, and a job that carried it would take the other half for granted."""
        job = self.source(checks_=[self.check(), self.check("ops", took_effect=False)], late=["ops"])
        job["owed"] = ["ops"]
        code.save(job)
        with self.assertRaisesRegex(code.CodeError, r"job c1 is passed \(check ops not run\), of fake: a job of fake carries only the change of one of its own family that passed"):
            self.port(job)
        self.assertEqual(self.made(), ["c1"])
        job["owed"] = []
        code.save(job)
        self.assertEqual(self.port(job)["carries"], "c1")

    def test_the_change_of_a_job_is_what_was_built(self):
        """The tree is where the change is; `clean` keeps it as a file beside the record of the build; a tree that somebody edited after the build is not what was judged."""
        job = self.source()
        change = code.change_of(job)
        write(self.job_dir(job), "variant/VARIANT.json", json.dumps({"diff_sha256": code._digest(change), "change": "change.patch"}))
        self.assertEqual(code.change_of(job), change)
        with open(os.path.join(job["tree"]["dest"], "src/core.c"), "a", encoding="utf-8") as handle:
            handle.write("int sneaky(void);\n")
        with self.assertRaisesRegex(code.CodeError, "the tree of job c1 is not what was built and judged"):
            code.change_of(job)
        trees.remove_tree(job["tree"]["dest"])
        write(self.job_dir(job), "variant/change.patch", change)
        self.assertEqual(code.change_of(job), change)
        os.remove(os.path.join(self.job_dir(job), "variant", "VARIANT.json"))
        with self.assertRaisesRegex(code.CodeError, "the change of job c1 cannot be read"):
            code.change_of(job)

    def test_a_job_made_again_carries_the_same_change(self):
        job = self.source()
        carried = self.port(job)
        code.set_state(carried, "failed", "a check failed")
        with mock.patch("overgear.scout.patches", return_value=[PATCH_ONE, PATCH_TWO]), mock.patch.object(drivers, "startable", return_value=True), mock.patch.object(firemine_config, "load", return_value=self.config):
            self.assertEqual(code.again(carried["id"], "second")["carries"], job["id"])

    def test_a_carried_job_of_a_reviewed_engine_needs_the_rows_of_its_commits(self):
        """The pin that the change is built on and the upstream commits of the job that is carried: by the table as it is now, when the port is made and again when it is built, through a port of a port."""
        def review(*shas):
            write(self.patch_dir, "README.md", "| Pin | Reviewed | Scope |\n|---|---|---|\n" + "".join("| %s | 2026-12-18 | the engine |\n" % sha for sha in shas))

        commit = "a" * 40
        job = self.source()
        job["commits"] = [commit]
        code.save(job)
        with mock.patch.object(trees, "REVIEWED_FAMILIES", ("fake",)):
            for rows, missing in (((), self.pin), ((self.pin,), commit), ((commit,), self.pin)):
                review(*rows)
                with self.assertRaisesRegex(code.CodeError, "fake's code is a stranger's.*%s.* (has|have) none" % missing[:12]):
                    self.port(job)
            self.assertEqual(self.made(), ["c1"])
            review(self.pin, commit)
            first = self.port(job)
            code.set_state(first, "passed")
            second = self.port(first)
            self.assertEqual([code.review_problem(each) for each in (first, second)], [None, None])
            review(self.pin)
            with mock.patch.object(variants, "build") as built, self.assertRaisesRegex(code.CodeError, "job c3: .*%s has none" % commit[:12]):
                code.build(second["id"])
            built.assert_not_called()


class AttemptTest(CodeBase):
    def test_attempt_builds_a_variant(self):
        job = self.ready()
        result = self.attempt(job, "done")
        self.assertEqual((result["outcome"], result["why"], result["n"], result["driver"], result["kind"]), ("built", None, 1, "local", "patch"))
        self.assertEqual(result["exit"], 0)
        after = code.load("c1")
        self.assertEqual((after["state"], after["variant"], after["drivers_used"], after["drivers"]), ("built", "c1", {"local": 1}, ["local"]))
        self.assertEqual(after["attempts"], [{"n": 1, "driver": "local", "model": BRAIN, "outcome": "built", "why": None}])
        self.assertEqual(json.loads(read(self.attempt_dir(job), "result.json")), result)
        self.assertEqual(sorted(result), ["before", "build_log", "checks", "diff_sha256", "done", "driver", "exit", "finished", "judge_touched", "kind", "log",
                                          "machine", "max_turns_reached", "model", "n", "outcome", "processes", "recovered", "seconds", "started", "tail", "why"])
        self.assertEqual((result["max_turns_reached"], result["judge_touched"], result["done"]), (False, [], os.path.join(self.attempt_dir(job), "OVERGEAR_DONE.md")))
        self.assertEqual(result["diff_sha256"], hashlib.sha256(read(self.attempt_dir(job), "diff.patch").encode("utf-8", "surrogateescape")).hexdigest())
        self.assertEqual((result["processes"], result["recovered"]), ({"session": None, "build": None}, None))
        self.assertEqual(sorted(result["before"]), ["fake checkout", "firemine"])  # what the escape check compared the repositories with
        # The diff is the change, the driver's log is there, its summary is moved out of the job's directory.
        self.assertIn("+int five(void);", read(self.attempt_dir(job), "diff.patch"))
        self.assertIn("fake claude code in " + self.job_dir(job), read(self.attempt_dir(job), "driver.log"))
        self.assertEqual(read(self.attempt_dir(job), "OVERGEAR_DONE.md"), "changed src/core.c: five\n")
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "OVERGEAR_DONE.md")))
        # The variant is the job's, in the job's directory, and builds exactly what the tree was.
        variant = variants.load("c1")
        self.assertEqual(variant["id"], "c1")
        self.assertEqual(variant["tree"], job["tree"])
        self.assertEqual(variant["binaries"]["exe"], os.path.join(self.job_dir(job), "variant", "build", "strata"))
        self.assertEqual(read(self.attempt_dir(job), "build.log").splitlines()[0], "building %s into %s" % (job["tree"]["dest"], variant["binaries"]["exe"][:-len("/strata")]))
        # The session was the job's: its task as the prompt, the job's directory, the maximum of turns of the kind.
        session = self.sessions[0]
        self.assertEqual(session["argv"][session["argv"].index("-p") + 1], self.task(job))
        self.assertEqual(session["argv"][-2:], ["--max-turns", "120"])
        self.assertEqual(session["cwd"], self.job_dir(job))
        self.assertTrue(any("attempt 1" in note for note in self.notes))

    def test_an_attempt_needs_a_ready_job(self):
        job = self.make()
        with self.assertRaisesRegex(code.CodeError, "is new, not ready"):
            self.attempt(job, "edit")
        self.assertEqual(self.sessions, [])

    def test_attempt_without_change_fails(self):
        job = self.ready()
        result = self.attempt(job, "nothing")
        self.assertEqual((result["outcome"], result["why"]), ("failed", "no change"))
        self.assertEqual(read(self.attempt_dir(job), "diff.patch"), "")
        after = code.load("c1")
        self.assertEqual((after["state"], after["variant"], after["drivers_used"]), ("ready", None, {"local": 1}))
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "variant", "VARIANT.json")))
        text = self.task(job)
        self.assertIn("make this source tree pass its checks (attempt 2)", text)
        self.assertIn("Attempt 1 (driver local) failed: no change", text)
        self.assertIn("fake claude code in", text)  # the end of the session's log is what it learns from

    def test_the_exit_code_of_the_session_does_not_decide(self):
        # A session that ended badly after it edited is judged by its change; one that edited nothing says its exit code in the next task.
        built = self.attempt(self.ready(), "fail-after-edit")
        self.assertEqual((built["outcome"], built["exit"]), ("built", 7))
        failed = self.attempt(self.ready(), "fail")
        self.assertEqual((failed["outcome"], failed["why"], failed["exit"]), ("failed", "no change", 7))
        self.assertIn("(exit code 7)", failed["tail"])

    def escaped(self, mode):
        job = self.ready()
        result = self.attempt(job, mode)
        self.assertEqual(result["outcome"], "escaped")
        after = code.load(job["id"])
        self.assertEqual((after["state"], after["why"]), ("escaped", result["why"]))
        self.assertEqual(after["attempts"][-1]["outcome"], "escaped")
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "variant", "VARIANT.json")), "an escaped attempt is not built")
        self.assertIn("+int five(void);", read(self.attempt_dir(job), "diff.patch"))  # what it did in the tree is kept for the reader
        return result["why"]

    def test_attempt_outside_the_tree_is_escaped(self):
        self.assertEqual(self.escaped("escape-repo"), "a session changed files outside its tree (firemine changed: ?? stray.txt)")

    def test_a_new_file_in_the_checkout_is_escaped(self):
        self.assertEqual(self.escaped("escape-new-checkout-file"), "a session changed files outside its tree (fake checkout changed: ?? src/new.c)")

    def test_an_edit_of_a_file_the_checkout_already_had_changed_is_escaped(self):
        # The checkout's patches are uncommitted, so its status says " M src/core.c" before and after: only the digest of the diff tells.
        self.assertEqual(self.escaped("escape-checkout"),
                         "a session changed files outside its tree (fake checkout changed: the contents of files that were already changed)")

    def mirror_job(self):
        """A job whose tree is a worktree of the scout's mirror (a pin bump's port job): the mirror is a repository outside the tree that a session can change."""
        self.mirror, second = self.make_mirror()
        return self.ready(base={"pin": second, "source": self.mirror, "patch_dir": self.patch_dir})

    def test_a_job_of_the_mirror_watches_the_mirror_too(self):
        job = self.mirror_job()
        result = self.attempt(job, "edit")
        self.assertEqual(result["outcome"], "built")
        self.assertEqual(sorted(result["before"]), ["fake checkout", "fake mirror", "firemine"])
        mirror = result["before"]["fake mirror"]
        self.assertTrue(any(line.startswith("ref refs/heads/") for line in mirror["files"]), mirror)
        self.assertIn("worktree " + job["tree"]["dest"], mirror["files"])  # the job's own tree is one of the mirror's worktrees

    def test_a_job_of_the_checkout_does_not_watch_a_mirror(self):
        self.assertEqual(sorted(self.attempt(self.ready(), "edit")["before"]), ["fake checkout", "firemine"])

    def test_a_branch_made_in_the_mirror_is_escaped(self):
        job = self.mirror_job()
        result = self.attempt(job, "escape-mirror-branch")
        self.assertEqual(result["outcome"], "escaped")
        self.assertRegex(result["why"], r"^a session changed files outside its tree \(fake mirror changed: ref refs/heads/stray [0-9a-f]{40}\)$")
        self.assertEqual(code.load(job["id"])["state"], "escaped")

    def test_a_worktree_added_to_the_mirror_is_escaped(self):
        result = self.attempt(self.mirror_job(), "escape-mirror-worktree")
        self.assertEqual(result["outcome"], "escaped")
        self.assertEqual(result["why"], "a session changed files outside its tree (fake mirror changed: worktree %s)" % os.path.join(os.path.dirname(self.mirror), "stray-tree"))

    def test_a_commit_in_the_tree_of_a_mirror_job_is_no_escape(self):
        """The tree is a worktree of the mirror, and a session may commit there: the tree's HEAD moves, and the mirror's refs and worktrees do not."""
        job = self.mirror_job()
        self.assertEqual(self.attempt(job, "commit-in-tree")["outcome"], "built")

    def test_a_ref_of_the_mirror_that_moves_during_an_interrupted_attempt_is_escaped(self):
        """`_interrupted` looks at the repositories again before it re-raises: the mirror's too."""
        job = self.mirror_job()

        def killed(argv, env, cwd, log_path):
            git(self.mirror, "update-ref", "refs/heads/stray", job["tree"]["pin"])
            raise KeyboardInterrupt("stopped")

        with self.assertRaises(KeyboardInterrupt):
            code.attempt(job["id"], "local", self.config, runner=killed, note=self.notes.append)
        after = code.load(job["id"])
        self.assertEqual(after["state"], "escaped")
        self.assertIn("fake mirror changed: ref refs/heads/stray", after["why"])

    def test_a_clean_session_is_not_escaped_by_what_was_changed_before_it(self):
        write(self.repo, "notes.txt", "the user's work in progress\n")  # not committed, there before the session
        write(self.repo, "README.md", "firemine, changed\n")
        job = self.ready()
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")

    def test_failed_build_rewrites_task_as_fix(self):
        job = self.ready()
        result = self.attempt(job, "break")
        self.assertEqual(result["outcome"], "failed")
        self.assertIn("the build of variant c1 failed", result["why"])
        self.assertNotIn("\n", result["why"])
        after = code.load("c1")
        self.assertEqual((after["state"], after["variant"]), ("ready", None))
        self.assertTrue(os.path.isfile(os.path.join(self.attempt_dir(job), "build.log")))
        text = self.task(job)
        self.assertIn("make this source tree pass its checks (attempt 2)", text)
        self.assertIn("the goal of the job", text.lower())
        self.assertIn("Add the function five.", text)
        self.assertIn("src/core.c:9: error: expected ';' before 'SYNTAX'", text)
        self.assertIn("note: line 70", text)
        self.assertNotIn("note: line 10\n", text)  # the last 60 lines of the 72 are there, not the first
        self.assertIn("note: line 12\n", text)
        self.assertNotIn("The goal above is what failed", text)
        # The next attempt (the same driver) is a fix attempt: the fix turns and template, on the tree as the last one left it.
        result = self.attempt(job, "repair")
        self.assertEqual((result["n"], result["kind"], result["outcome"]), (2, "fix", "built"))
        argv = self.sessions[1]["argv"]
        self.assertEqual(argv[argv.index("-p") + 1].splitlines()[0], "# Code job c1: make this source tree pass its checks (attempt 2)")
        self.assertEqual(argv[-2:], ["--max-turns", str(drivers.MAX_TURNS["fix"])])
        self.assertEqual(code.load("c1")["drivers_used"], {"local": 2})

    def test_the_first_attempt_of_a_port_uses_the_port_turns(self):
        job = self.ready(kind="port", change=PortTest.CONFLICT, goal="Port it.")
        self.attempt(job, "edit")
        argv = self.sessions[0]["argv"]
        self.assertEqual(argv[-2:], ["--max-turns", "60"])
        self.assertIn("The change to port", argv[argv.index("-p") + 1])

    def test_the_second_attempt_of_a_patch_keeps_the_patch_model(self):
        """The second attempt is a `fix` task and the job is still a patch: it goes on with the model of its first."""
        self.installed("second-q4")
        self.config["overgear"] = {"local_models": {"patch": "second-q4"}}
        job = self.ready()
        self.attempt(job, "break")
        self.assertEqual(self.attempt(job, "repair")["kind"], "fix")
        self.assertEqual([session["argv"][2:4] for session in self.sessions], [["--model", "second-q4"]] * 2)
        self.attempt(self.ready(kind="port", change=PortTest.CONFLICT, goal="Port it."), "edit")
        self.assertEqual(self.sessions[2]["argv"][2:4], ["--model", BRAIN])  # a kind that has no model of its own

    def test_the_claude_driver_needs_no_brain(self):
        self.config.update(claude_code={"bin": "/bin/true"}, overgear={"claude_model": "sonnet"})
        self.assertEqual(self.attempt(self.ready(), "edit", driver="claude")["outcome"], "built")

    def test_an_attempt_names_its_model(self):
        """In the record of the job and in its own: the job may be made again for a model that has not worked on it (`again`). What is written is what the session ran on."""
        self.installed("second-q4")
        self.both_drivers()
        self.config["overgear"]["local_models"] = {"patch": "second-q4"}
        job = self.ready()
        for driver in ("local", "local", "claude"):  # the second one is a `fix` task, of a job that is still a patch
            self.attempt(job, "break", driver=driver)
        port = self.make("port", change=PortTest.CLEAN, goal="Port it.")
        code.build_driverless(port["id"], note=self.notes.append)  # by no driver, and so by no model
        gone, unstarted, stopped, lost = [self.ready() for _ in range(4)]
        shutil.rmtree(gone["tree"]["dest"])
        self.attempt(gone, "edit")  # no session was started
        for each, runner in ((unstarted, mock.Mock(side_effect=FileNotFoundError(2, "No such file or directory"))),  # nor here
                             (stopped, mock.Mock(side_effect=subprocess.TimeoutExpired("claude", 1))), (lost, lambda *session: shutil.rmtree(lost["tree"]["dest"]))):  # these two worked on the job
            code.attempt(each["id"], "local", self.config, runner=runner, note=self.notes.append)
        for each, models in ((job, ["second-q4", "second-q4", "sonnet"]), (port, [None]), (gone, [None]), (unstarted, [None]), (stopped, ["second-q4"]), (lost, ["second-q4"])):
            with self.subTest(job=each["id"]):
                self.assertEqual([record["model"] for record in code.load(each["id"])["attempts"]], models)
                self.assertEqual([json.loads(read(self.attempt_dir(each, n), "result.json"))["model"] for n in range(1, len(models) + 1)], models)
        self.assertEqual([session["argv"][session["argv"].index("--model") + 1] for session in self.sessions], ["second-q4", "second-q4", "sonnet"])

    def test_a_driver_without_a_brain_is_refused_with_nothing_changed(self):
        job = self.ready()
        before = code.load("c1")
        self.config["claude_code"] = {}
        with self.assertRaisesRegex(drivers.DriverError, "no brain"):
            self.attempt(job, "edit")
        self.assertEqual(code.load("c1"), before)
        self.assertFalse(os.path.exists(self.attempt_dir(job)))
        self.assertEqual(self.sessions, [])

    def test_a_second_driver_whose_model_is_not_named_is_refused_with_nothing_changed(self):
        self.both_drivers()
        del self.config["overgear"]["claude_model"]
        job = self.ready()
        before = code.load("c1")
        with self.assertRaisesRegex(drivers.DriverError, "^name the model that the driver claude runs on in "):
            self.attempt(job, "edit", driver="claude")
        self.assertEqual((code.load("c1"), os.path.exists(self.attempt_dir(job)), self.sessions), (before, False, []))
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")  # the brain is not asked for it

    def test_a_driver_that_made_its_attempts_is_refused(self):
        job = self.ready()
        code.save({**job, "state": "ready", "drivers_used": {"local": 3}})
        with self.assertRaisesRegex(code.CodeError, "driver local has made its 3 attempts"):
            self.attempt(job, "edit")
        with self.assertRaisesRegex(code.CodeError, "unknown driver 'gpt'"):
            self.attempt(job, "edit", driver="gpt")

    def test_an_interrupted_attempt_leaves_the_job_ready(self):
        job = self.ready()

        def interrupt(argv, env, cwd, log_path):
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            code.attempt("c1", "local", self.config, runner=interrupt, note=self.notes.append)
        after = code.load("c1")
        self.assertEqual(after["state"], "ready")
        self.assertEqual([(each["n"], each["outcome"]) for each in after["attempts"]], [(1, "interrupted")])
        retry = self.attempt(job, "edit")
        self.assertEqual((retry["n"], retry["kind"]), (2, "patch"))  # no attempt has had a verdict: the first task, with the turns of its kind
        self.assertEqual(self.sessions[-1]["argv"][-2:], ["--max-turns", "120"])
        self.assertEqual(code.load("c1")["drivers_used"], {"local": 2})  # the interrupted attempt counts against its driver

    def test_an_attempt_interrupted_when_it_does_not_count_is_paused_and_not_counted(self):
        """The batch is paused (or its window ended): `counts` says the stopped session was not the driver's attempt. It is recorded as `paused`, leaves
        the job `ready`, is given back to its driver, and has no verdict, so the next attempt is a first one."""
        job = self.ready()
        code.save({**job, "state": "ready", "drivers_used": {"local": 2}})

        def interrupt(argv, env, cwd, log_path):
            raise SystemExit(143)

        with self.assertRaises(SystemExit):
            code.attempt("c1", "local", self.config, runner=interrupt, note=self.notes.append, counts=lambda: False)
        after = code.load("c1")
        self.assertEqual((after["state"], after["drivers_used"]), ("ready", {"local": 2}))  # the attempt was counted when it started and given back
        self.assertEqual([(each["n"], each["outcome"]) for each in after["attempts"]], [(1, "paused")])
        self.assertEqual(json.loads(read(self.attempt_dir(job), "result.json"))["outcome"], "paused")
        self.assertEqual(code.next_driver(after, self.config, 2), "local")  # the third attempt of the brain is still to be made
        retry = self.attempt(job, "edit")
        self.assertEqual((retry["n"], retry["kind"]), (2, "patch"))  # no attempt has had a verdict: the first task, with the turns of its kind
        self.assertEqual(self.sessions[-1]["argv"][-2:], ["--max-turns", "120"])
        self.assertEqual(code.load("c1")["drivers_used"], {"local": 3})

    def test_a_paused_attempt_of_a_driver_that_had_none_leaves_no_count(self):
        self.ready()

        def interrupt(argv, env, cwd, log_path):
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            code.attempt("c1", "local", self.config, runner=interrupt, note=self.notes.append, counts=lambda: False)
        self.assertEqual(code.load("c1")["drivers_used"], {})  # as if no attempt had been made

    def test_counts_is_asked_when_the_attempt_is_interrupted_not_before(self):
        self.ready()
        asked = []

        def interrupt(argv, env, cwd, log_path):
            asked.append("session")
            raise SystemExit(143)

        with self.assertRaises(SystemExit):
            code.attempt("c1", "local", self.config, runner=interrupt, note=self.notes.append, counts=lambda: asked.append("counts") or True)
        self.assertEqual(asked, ["session", "counts"])
        self.assertEqual(code.load("c1")["drivers_used"], {"local": 1})  # it counted: an interrupt that is no pause

    def test_a_paused_attempt_that_changed_something_outside_the_tree_is_escaped(self):
        job = self.ready()

        def stray_then_interrupt(argv, env, cwd, log_path):
            write(self.repo, "stray.txt", "written outside the tree\n")
            raise SystemExit(143)

        with self.assertRaises(SystemExit):
            code.attempt("c1", "local", self.config, runner=stray_then_interrupt, note=self.notes.append, counts=lambda: False)
        after = code.load("c1")
        self.assertEqual((after["state"], [each["outcome"] for each in after["attempts"]]), ("escaped", ["escaped"]))

    def test_a_session_that_cannot_start_fails_the_attempt(self):
        job = self.ready()

        def missing(argv, env, cwd, log_path):
            raise FileNotFoundError(2, "No such file or directory")

        result = code.attempt("c1", "local", self.config, runner=missing, note=self.notes.append)
        self.assertEqual((result["outcome"], result["why"]), ("failed", "cannot start the session: No such file or directory"))

    def test_a_gone_tree_fails_the_job(self):
        job = self.ready()
        shutil.rmtree(job["tree"]["dest"])
        result = self.attempt(job, "edit")
        self.assertEqual(result["outcome"], "failed")
        self.assertIn("is gone", result["why"])
        self.assertEqual(self.sessions, [])
        self.assertEqual(code.load("c1")["state"], "failed")  # attempts are left, but no attempt can use a tree that is not there


class BoundedProcessesTest(CodeBase):
    """The limits of these tests count from the moment when the fake process has started its child and written its pid file (`_run_session` and `bounded_run` begin to wait
    after `on_start`), so that they do not pass while a loaded machine is still starting it. The fake process hangs for an hour: nothing but its limit ends it."""

    def wait_pids(self, path):
        pids = fast.until(lambda: self.pids(path))
        self.assertTrue(pids, "%s was not written" % path)
        return pids

    def recorded_when_started(self, path):
        """The record of a session or of a build (`_record_process`, its `on_start`), made to return only when that process has written `path`."""
        real = code._record_process

        def record(*args):
            real(*args)
            self.wait_pids(path)

        return mock.patch.object(code, "_record_process", record)

    def test_a_session_that_takes_too_long_is_stopped_with_its_group_and_fails_the_attempt(self):
        job = self.ready()
        stop = mock.patch.object(code, "SESSION_TIMEOUT_S", 1.0)
        stop.start()
        self.addCleanup(stop.stop)
        hang_pids = os.path.join(self.job_dir(job), "hang.pid")

        def real_runner(argv, env, cwd, log_path):
            return code._run_session([sys.executable, self.driver_script, job["tree"]["dest"], "hang", self.repo, self.checkout], env, cwd, log_path,
                                     on_start=lambda pgid: self.wait_pids(hang_pids))

        result = code.attempt("c1", "local", self.config, runner=real_runner, note=self.notes.append)
        self.assertEqual((result["outcome"], result["why"]), ("failed", "timed out after 1 s"))
        for pid in self.wait_pids(hang_pids):
            self.assertFalse(alive(pid), "the session's group is stopped: %d" % pid)
        self.assertEqual(code.load("c1")["state"], "ready")

    def test_a_session_that_the_nights_end_cuts_costs_no_attempt(self):
        job = self.ready()

        def cut(*session):
            write(self.job_dir(job), code.DONE_FILE, "half a summary\n")
            raise subprocess.TimeoutExpired("claude", 600)

        with mock.patch.object(code, "SESSION_TIMEOUT_S", 7200):
            for n in range(1, 4):  # as many as would close the job
                result = code.attempt(job["id"], "local", self.config, runner=cut, note=self.notes.append, timeout_s=600.0)
                after = code.load(job["id"])
                self.assertEqual((result["n"], result["outcome"], after["state"], after["drivers_used"]), (n, "paused", "ready", {}))
                self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), code.DONE_FILE)))  # the next session does not find it
            result = code.attempt(job["id"], "local", self.config, runner=cut, note=self.notes.append, timeout_s=7200.0)
        self.assertEqual((result["outcome"], result["why"], code.load(job["id"])["drivers_used"]), ("failed", "timed out after 7200 s", {"local": 1}))

    def test_a_session_is_stopped_at_the_limit_the_caller_gives_it(self):
        """The batch runner gives the time its budget has left, when that is less than `SESSION_TIMEOUT_S`; the default runner is the one that is bound."""
        job = self.ready()
        argv = [sys.executable, self.driver_script, job["tree"]["dest"], "hang", self.repo, self.checkout]
        hang_pids = os.path.join(self.job_dir(job), "hang.pid")
        started = time.monotonic()
        with mock.patch.object(drivers, "session", return_value=(argv, dict(os.environ), self.job_dir(job))), self.recorded_when_started(hang_pids):
            result = code.attempt("c1", "local", self.config, note=self.notes.append, timeout_s=0.5)
        self.assertLess(time.monotonic() - started, code.SESSION_TIMEOUT_S)  # the record would name the caller's limit even if this one had ended the session
        self.assertEqual((result["outcome"], result["why"]), ("paused", "the time that its run had left (0.5 s) ended before the session did"))
        for pid in self.wait_pids(hang_pids):
            self.assertFalse(alive(pid), "the session's group is stopped: %d" % pid)

    def test_the_default_runner_writes_the_log_and_returns_the_exit_code(self):
        log = os.path.join(self.scratch, "session.log")
        self.assertEqual(code._run_session([sys.executable, "-c", "import sys; print('hello'); sys.exit(3)"], dict(os.environ), self.scratch, log), 3)
        self.assertEqual(read(self.scratch, "session.log"), "hello\n")

    def test_a_build_is_a_step_of_the_cpu_in_the_load_log_and_one_that_the_machine_went_off_with_is_not_started_again(self):
        """Review 8, finding 4: a build of hours outside any hold of the GPU left a record with no step, which nothing refused."""
        seen = []

        @contextlib.contextmanager
        def watching(step, campaign=None, note=print, **more):
            seen.append((step, more))
            yield

        started = os.path.join(self.scratch, "started")
        script = [sys.executable, "-c", "open(%r, 'w').close()" % started]
        with mock.patch.object(powerlog, "watching", watching):
            self.assertEqual(code.bounded_run(step="code build c1")(script, stdin=subprocess.DEVNULL).returncode, 0)
            self.assertEqual(code.bounded_run()(script, stdin=subprocess.DEVNULL).returncode, 0)  # a build inside another step (`improve`'s, under the GPU lock) has none of its own
        self.assertEqual(seen, [("code build c1", {"gpu": False})])
        os.unlink(started)

        def refused(step, campaign=None, note=print, **more):
            raise powerlog.PowerOffError("the machine went off at 01:05 with this step under way: %s" % step)

        with mock.patch.object(powerlog, "watching", refused), self.assertRaises(powerlog.PowerOffError):
            code.bounded_run(step="code build c1")(script, stdin=subprocess.DEVNULL)
        self.assertFalse(os.path.exists(started))  # the script never started

    def test_an_attempt_and_a_driverless_build_that_the_machine_went_off_with_are_refused_before_a_session_is_paid_for(self):
        job = self.ready()

        def refused(step, **more):
            raise powerlog.PowerOffError("the machine went off at 01:05 with this step under way: %s" % step)

        with mock.patch.object(powerlog, "guard", refused), self.assertRaisesRegex(powerlog.PowerOffError, "under way: code build c1"):
            self.attempt(job, "done")
        self.assertEqual(self.sessions, [])  # no driver was asked
        self.assertEqual((code.load("c1")["state"], code.load("c1")["attempts"]), ("ready", []))

    def test_a_build_that_takes_too_long_is_stopped_with_its_group(self):
        job = self.ready()
        stop = mock.patch.object(code, "BUILD_TIMEOUT_S", 3.0)  # the script has to be running by then, on a machine that does other work too
        stop.start()
        self.addCleanup(stop.stop)
        build_pids = os.path.join(self.job_dir(job), "variant", "build.pid")
        with self.recorded_when_started(build_pids):
            result = self.attempt(job, "hang-build")
        self.assertEqual(result["outcome"], "failed")
        self.assertEqual(result["why"].split("\n")[0], "the build of variant c1 timed out after 3 s; the last lines of "
                                                       + os.path.join(self.job_dir(job), "variant", "build.log") + ":")
        for pid in self.wait_pids(build_pids):
            self.assertFalse(alive(pid), "the build's group is stopped: %d" % pid)
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "variant", "VARIANT.json")))

    def test_a_sigterm_stops_the_group_of_a_build_and_of_a_session(self):
        """The batch is a job whose SIGTERM unwinds it (`jobs.sigterm_unwinds`): what it started in a group of its own must not outlive it."""
        job = self.ready()
        write(job["tree"]["dest"], "src/core.c", read(job["tree"]["dest"], "src/core.c") + "HANG\n")
        for what in ("build", "session"):
            with self.subTest(what=what):
                where = os.path.join(self.job_dir(job), "variant", "build.pid") if what == "build" else os.path.join(self.job_dir(job), "hang.pid")

                def terminate():
                    self.wait_pids(where)
                    os.kill(os.getpid(), signal.SIGTERM)

                def on_start(pgid):  # the SIGTERM comes from another thread, while this one waits for a process that has started its child
                    threading.Thread(target=terminate, daemon=True).start()

                if what == "build":
                    work = lambda: code.build("c1", note=self.notes.append, on_start=on_start)
                else:
                    work = lambda: code._run_session([sys.executable, self.driver_script, job["tree"]["dest"], "hang", self.repo, self.checkout],
                                                     dict(os.environ), self.job_dir(job), os.path.join(self.scratch, "session.log"), on_start=on_start)
                with jobs.sigterm_unwinds(), self.assertRaises(SystemExit):
                    work()
                for pid in self.wait_pids(where):
                    self.assertFalse(alive(pid), "%s: %d is stopped" % (what, pid))


class RepeatsTest(CodeBase):
    """A session that made the same call again and again was stopped: nothing has judged the work."""

    FOUND = repeats.Repeats("Read", 'Read {"file_path": "/a.py"}', 5)

    def repeated(self, job, driver="local", edit=None):
        def run(argv, env, cwd, log_path):
            self.sessions.append({"argv": argv})
            if edit:
                write(edit, "src/core.c", "int half(void);\n")
            raise self.FOUND
        return code.attempt(job["id"], driver, self.config, runner=run, note=self.notes.append)

    def test_the_attempt_has_a_reason_of_its_own_and_is_given_back(self):
        job = self.ready()
        first = self.task(job)
        for n in range(1, code.MAX_REPEATS + 1):
            self.assertFalse(code.worn_out(code.load("c1"), BRAIN))
            result, after = self.repeated(job, edit=job["tree"]["dest"]), code.load("c1")
            self.assertEqual((result["n"], result["outcome"], result["why"]), (n, "repeats itself", 'the same call 5 times in a row: Read {"file_path": "/a.py"}'))
            self.assertEqual((after["state"], after["drivers_used"], after["attempts"][-1]["outcome"], result["diff_sha256"]), ("ready", {}, "repeats itself", None))
            self.assertEqual(json.loads(read(self.attempt_dir(job, n), "result.json"))["outcome"], "repeats itself")
            self.assertEqual(self.task(job), repeats.with_told(first, self.FOUND))  # told once, whatever the number of sessions
        self.assertTrue(code.worn_out(code.load("c1"), BRAIN))
        self.assertFalse(code.worn_out(code.load("c1"), "another"))
        self.assertIn('Read {"file_path": "/a.py"}', self.task(job))
        result = self.attempt(job, "edit")  # the next one has the first task, and all that it needs to pass
        self.assertEqual((result["kind"], result["outcome"], code.load("c1")["drivers_used"]), ("patch", "built", {"local": 1}))
        self.assertIn(repeats.HEADING, self.sessions[-1]["argv"][self.sessions[-1]["argv"].index("-p") + 1])

    def test_a_repair_keeps_what_failed_in_its_task(self):
        job = self.ready()
        self.assertEqual(self.attempt(job, "break")["outcome"], "failed")
        failed = self.task(job)
        self.repeated(job)
        self.assertEqual((self.task(job), code.load("c1")["drivers_used"]), (repeats.with_told(failed, self.FOUND), {"local": 1}))
        self.assertEqual(self.attempt(job, "repair")["kind"], "fix")

    def test_a_session_that_left_its_tree_has_escaped_all_the_same(self):
        self.assertEqual((self.repeated(self.ready(), edit=self.repo)["outcome"], code.load("c1")["state"]), ("escaped", "escaped"))

    def test_the_sessions_of_claude_are_counted(self):
        self.both_drivers()
        job = self.ready(drivers=["claude"])
        for n in range(1, drivers.ATTEMPTS + 1):
            self.repeated(job, "claude")
            self.assertEqual(code.load("c1")["drivers_used"], {"claude": n})
        self.assertEqual((code.load("c1")["state"], code.load("c1")["why"]), ("failed", "no driver has attempts left; the last attempt: " + str(self.FOUND)))

    def test_the_local_driver_has_no_turn_when_every_model_is_worn_out(self):
        self.both_drivers()
        job = self.ready()
        self.assertEqual([code.next_driver(job, self.config, 1, local) for local in (True, False)], ["local", "claude"])
        self.assertIsNone(code.next_driver(job, self.config, 0, False))


@unittest.skipUnless(shutil.which("bwrap"), "bwrap is not installed")
class HiddenKeysTest(CodeBase):
    """What a session edited runs when its tree is built, and the end of a build that fails goes into the next attempt's task: the user's keys are hidden from it (`selfcheck.without_keys`)."""

    def test_a_build_finds_none_of_the_owners_keys(self):
        keys = {".ssh/id_ed25519": "SECRET ssh", ".gnupg/private-keys-v1.d/a.key": "SECRET gpg", ".claude/.credentials.json": "SECRET claude", ".config/gh/hosts.yml": "SECRET gh",
                ".config/firemine/config.json": json.dumps({"api_key": "SECRET launcher", "api_key_file": "~/keys/launcher.key"}), "keys/launcher.key": "SECRET file"}
        for name, text in {**keys, "notes.txt": "a note", ".cache/ccache/one": "an object"}.items():
            write(self.home, name, text)
        os.environ["FIREMINE_API_KEY"] = "SECRET variable"
        outside = subprocess.Popen(["sleep", "60"])  # another process of the user's: it has the variable, and his files under its root
        self.addCleanup(outside.wait)
        self.addCleanup(outside.kill)
        around = ["/proc/%d/environ" % outside.pid, "/proc/%d/root%s/.ssh/id_ed25519" % (outside.pid, self.home)]
        look = ('cd "$HOME"; echo made | tee .cache/ccache/two > two\n'
                'for name in $(find . -type f) %s; do echo "$name: $(cat "$name" 2>&1)"; done; echo "key: $FIREMINE_API_KEY"; echo "runtime: $(ls -A /run/user/%d 2>/dev/null)"\n'
                % (" ".join([*keys, *around]), os.getuid()))
        write(self.scratch, "scripts/build-fake.sh", read(self.scratch, "scripts/build-fake.sh") + look)
        os.chmod(self.script, 0o755)
        job = self.make()
        code.build(job["id"], note=self.notes.append)
        log = read(self.job_dir(job), "variant/build.log")
        self.assertIn("./notes.txt: a note\n", log)  # the rest of the home is there
        self.assertNotIn("SECRET", log)
        for name in ("keys/launcher.key", *around):
            self.assertEqual(len([line for line in log.splitlines() if line.startswith(name + ": ")]), 1, log)  # they were asked for
        self.assertRegex(log, r"(?m)^key: \nruntime: $")  # and none of the user's sockets (his systemd, his agents), which would read for the build what it cannot
        self.assertEqual((read(self.home, ".ssh/id_ed25519"), read(self.home, ".cache/ccache/two")), ("SECRET ssh", "made\n"))  # the folders of the home are his own, where a compiler keeps its cache
        self.assertIn("./two: made\n", log)  # and the home itself, which holds a key, is made again for the build: it can write there, and what it wrote is gone with it
        self.assertFalse(os.path.exists(os.path.join(self.home, "two")))

    def test_a_build_that_a_signal_ended_says_so(self):
        """`bwrap`, which stands before the script, ends with 128 + n where the script ended by signal n; the end of the machine is told by -n (`code.MACHINE_SIGNALS`)."""
        for name, number in (("KILL", signal.SIGKILL), ("TERM", signal.SIGTERM)):
            with self.subTest(signal=name):
                self.assertEqual(code.bounded_run()(["sh", "-c", "kill -%s $$" % name], stdin=subprocess.DEVNULL).returncode, -number)


class WithoutBwrapTest(CodeBase):
    def test_without_bwrap_nothing_is_built(self):
        job = self.make()
        with mock.patch.object(shutil, "which", return_value=None), self.assertRaisesRegex(selfcheck.SelfcheckError, "^bwrap is not installed, .*; install bubblewrap$"):
            code.build(job["id"], note=self.notes.append)
        self.assertEqual(read(self.job_dir(job), "variant/build.log"), "")  # the script never started
        self.assertIn(selfcheck.SelfcheckError, code.ERRORS)  # the commands say it in one line

    def test_a_build_that_could_not_be_walled_is_known_before_a_session_is_paid_for(self):
        """A session works for up to two hours, and an attempt that ends without a build counts against its driver."""
        job, port = self.ready(), self.make("port", change=PortTest.CLEAN)
        attempts = {"an attempt": lambda: self.attempt(job, "done"), "a driverless build": lambda: code.build_driverless(port["id"], note=self.notes.append)}
        lacks = {"no bwrap": mock.patch.object(shutil, "which", return_value=None),
                 "a configuration that cannot be read": mock.patch.dict(os.environ, FIREMINE_CONFIG=os.path.join(self.scratch, "broken.json"))}
        write(self.scratch, "broken.json", '{"api_key_file": ')
        before = [code.load(each["id"]) for each in (job, port)]
        for lack, patch in lacks.items():
            for name, make in attempts.items():
                with self.subTest(lack=lack, what=name), patch, self.assertRaises(selfcheck.SelfcheckError):
                    make()
                self.assertEqual([code.load(each["id"]) for each in (job, port)], before)  # its state, its attempts and what its drivers have used
        self.assertEqual(self.sessions, [])
        if shutil.which("bwrap"):
            self.assertEqual(self.attempt(job, "done")["outcome"], "built")  # once the machine has what it lacked


class InterruptTest(CodeBase):
    def test_a_stray_write_followed_by_an_interrupt_is_escaped(self):
        job = self.ready()

        def stray_then_interrupt(argv, env, cwd, log_path):
            write(self.repo, "stray.txt", "written outside the tree\n")
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            code.attempt("c1", "local", self.config, runner=stray_then_interrupt, note=self.notes.append)
        after = code.load("c1")
        self.assertEqual(after["state"], "escaped")
        self.assertIn("firemine changed: ?? stray.txt", after["why"])
        self.assertEqual([(each["n"], each["outcome"]) for each in after["attempts"]], [(1, "escaped")])
        self.assertEqual(json.loads(read(self.attempt_dir(job), "result.json"))["outcome"], "escaped")

    def test_an_interrupt_that_left_nothing_outside_is_only_interrupted(self):
        self.ready()

        def interrupt(argv, env, cwd, log_path):
            raise SystemExit(143)

        with self.assertRaises(SystemExit):
            code.attempt("c1", "local", self.config, runner=interrupt, note=self.notes.append)
        self.assertEqual(code.load("c1")["state"], "ready")

    def test_an_interrupt_is_reported_even_when_the_repository_cannot_be_read_any_more(self):
        self.ready()

        def break_then_interrupt(argv, env, cwd, log_path):
            shutil.rmtree(os.path.join(self.repo, ".git"))
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            code.attempt("c1", "local", self.config, runner=break_then_interrupt, note=self.notes.append)  # the KeyboardInterrupt, not a CodeError
        self.assertEqual(code.load("c1")["state"], "ready")

    def test_an_escaped_job_has_no_variant_to_measure(self):
        job = self.ready()
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        self.assertEqual(variants.load("c1")["id"], "c1")
        code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"))])
        self.assertEqual(self.attempt(job, "escape-repo")["outcome"], "escaped")
        after = code.load("c1")
        self.assertEqual((after["state"], after["variant"]), ("escaped", None))
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "variant", "VARIANT.json")))
        with self.assertRaisesRegex(variants.VariantError, "no variant c1"):
            variants.load("c1")

    def test_whoever_sets_a_job_escaped_removes_its_variant(self):
        job = self.ready()
        self.attempt(job, "edit")
        code.set_state(code.load("c1"), "escaped", "the runner saw it")
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "variant", "VARIANT.json")))


class RecoverTest(CodeBase):
    """An overgear that was killed (SIGKILL, the OOM killer, a reboot) cannot write its end: the job stays `attempting` and the session, which
    leads a process group of its own, keeps running. The attempt is run in a forked process that the test kills with SIGKILL."""

    def crash(self, job, mode, started):
        """Runs `code.attempt` with the default runner in a forked process, and kills that process with SIGKILL once its `result.json` records the
        process group `started` (`session` or `build`) and the group's own file exists. Returns the groups that were recorded."""
        argv = [sys.executable, self.driver_script, job["tree"]["dest"], mode, self.repo, self.checkout]
        pid = os.fork()
        if pid == 0:  # the process that is killed
            try:
                with mock.patch.object(drivers, "session", return_value=(argv, dict(os.environ), self.job_dir(job))):
                    code.attempt(job["id"], "local", self.config, note=lambda text: None)
            finally:
                os._exit(0)
        marker = os.path.join(self.job_dir(job), "hang.pid" if started == "session" else os.path.join("variant", "build.pid"))
        recorded = fast.until(lambda: self.pids(marker) and self.recorded(job, started))
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        self.assertTrue(recorded, "the attempt did not get to the %s" % started)
        self.addCleanup(self.kill_group, recorded["pgid"])
        return recorded

    @staticmethod
    def kill_group(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def test_recover_stops_the_session_and_leaves_the_job_ready(self):
        job = self.ready()
        recorded = self.crash(job, "hang", "session")
        self.assertEqual(code.load("c1")["state"], "attempting")
        self.assertTrue(alive(recorded["pgid"]))  # the session outlived the overgear that started it
        result = code.recover("c1")
        for pid in self.pids(os.path.join(self.job_dir(job), "hang.pid")):
            self.assertFalse(alive(pid), "the session's group is stopped: %d" % pid)
        self.assertEqual((result["outcome"], result["recovered"]), ("interrupted", {"session": "stopped"}))
        self.assertIn("overgear was stopped before the attempt ended; the session's group: stopped", result["why"])
        after = code.load("c1")
        self.assertEqual((after["state"], after["drivers_used"]), ("ready", {"local": 1}))
        self.assertEqual([(each["n"], each["outcome"]) for each in after["attempts"]], [(1, "interrupted")])
        self.assertEqual(json.loads(read(self.attempt_dir(job), "result.json"))["processes"], {"session": None, "build": None})
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")  # the job goes on

    def test_recover_stops_the_build_too(self):
        job = self.ready()
        recorded = self.crash(job, "hang-build", "build")
        self.assertTrue(alive(recorded["pgid"]))
        result = code.recover("c1")
        for pid in self.pids(os.path.join(self.job_dir(job), "variant", "build.pid")):
            self.assertFalse(alive(pid), "the build's group is stopped: %d" % pid)
        self.assertEqual(result["recovered"]["build"], "stopped")
        self.assertEqual(code.load("c1")["state"], "ready")

    def test_recover_reports_what_a_killed_session_did_outside_its_tree(self):
        job = self.ready()
        self.crash(job, "escape-hang", "session")
        result = code.recover("c1")
        self.assertEqual(result["outcome"], "escaped")
        self.assertIn("firemine changed: ?? stray.txt", result["why"])
        self.assertEqual(code.load("c1")["state"], "escaped")

    def test_recover_does_not_signal_a_process_that_is_not_the_recorded_one(self):
        job = self.ready()
        recorded = self.crash(job, "hang", "session")
        result = json.loads(read(self.attempt_dir(job), "result.json"))
        result["processes"]["session"]["start_ticks"] = recorded["start_ticks"] + 1  # the id is another process' now
        write(self.attempt_dir(job), "result.json", json.dumps(result))
        self.assertEqual(code.recover("c1")["recovered"], {"session": "not ours"})
        self.assertTrue(alive(recorded["pgid"]), "a group that only has the recorded id is left alone")
        self.assertEqual(code.load("c1")["state"], "ready")

    def test_recover_with_the_group_already_gone(self):
        job = self.ready()
        recorded = self.crash(job, "hang", "session")
        self.kill_group(recorded["pgid"])
        self.assertTrue(fast.until(lambda: not alive(recorded["pgid"])))
        self.assertEqual(code.recover("c1")["recovered"], {"session": "gone"})

    def test_recover_needs_an_attempting_job(self):
        self.ready()
        with self.assertRaisesRegex(code.CodeError, "is ready, not attempting"):
            code.recover("c1")


class DriverlessTest(CodeBase):
    def driverless(self, change=PortTest.CLEAN):
        job = self.make("port", change=change, goal="Port the change of upstream 1234.")
        self.assertTrue(job["driverless"])
        return job

    def test_driverless_build_then_record_checks_pass(self):
        job = self.driverless()
        result = code.build_driverless("c1", note=self.notes.append)
        self.assertEqual((result["n"], result["driver"], result["kind"], result["outcome"], result["why"]), (1, None, "port", "built", None))
        self.assertEqual((result["log"], result["exit"]), (None, None))
        after = code.load("c1")
        self.assertEqual((after["state"], after["variant"], after["drivers_used"], after["drivers"]), ("built", "c1", {}, None))
        self.assertEqual(after["attempts"], [{"n": 1, "driver": None, "model": None, "outcome": "built", "why": None}])
        self.assertIn("+int two(int);", read(self.attempt_dir(job), "diff.patch"))
        self.assertEqual(variants.load("c1")["tree"], job["tree"])
        self.assertEqual(self.sessions, [])  # no driver was asked
        self.assertEqual(code.record_checks("c1", [self.passed_check()])["outcome"], "passed")
        self.assertEqual(code.load("c1")["state"], "passed")

    def test_a_driverless_build_that_the_machine_went_off_with_is_refused_and_changes_nothing(self):
        self.driverless()

        def refused(step, **more):
            raise powerlog.PowerOffError("the machine went off at 01:05 with this step under way: %s" % step)

        with mock.patch.object(powerlog, "guard", refused), self.assertRaisesRegex(powerlog.PowerOffError, "under way: code build c1"):
            code.build_driverless("c1", note=self.notes.append)
        self.assertEqual((code.load("c1")["state"], code.load("c1")["attempts"]), ("new", []))
        self.assertEqual(code.build_driverless("c1", note=self.notes.append)["outcome"], "built")  # a person's word, or the next boot: it goes on as before

    def test_a_failing_check_then_leaves_the_job_ready_for_a_fix_attempt_by_its_drivers(self):
        self.driverless()
        code.build_driverless("c1", note=self.notes.append)
        result = code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"), text="the check says no\n")])
        self.assertEqual((result["outcome"], result["why"]), ("failed", "checks failed: five"))
        after = code.load("c1")
        self.assertEqual((after["state"], after["variant"]), ("ready", "c1"))
        text = self.task(after)
        self.assertIn("make this source tree pass its checks (attempt 2)", text)
        self.assertIn("Attempt 1 (overgear, with no driver) failed: checks failed: five", text)
        self.assertIn("the check says no", text)
        self.assertNotIn("The machine ended it", text)  # the check ran to its end: this failure is the change's
        self.assertEqual(code.next_driver(after, self.config, 2), "local")
        fixed = self.attempt(after, "edit")
        self.assertEqual((fixed["n"], fixed["kind"], fixed["outcome"]), (2, "fix", "built"))
        self.assertEqual(self.sessions[0]["argv"][-2:], ["--max-turns", "120"])
        self.assertEqual(code.load("c1")["drivers"], ["local"])

    def test_a_driverless_build_that_fails_is_a_failed_attempt_and_the_job_goes_to_its_drivers(self):
        self.driverless(change=PortTest.CLEAN.replace("+int two(int);", "+SYNTAX ERROR"))
        result = code.build_driverless("c1", note=self.notes.append)
        self.assertEqual(result["outcome"], "failed")
        self.assertIn("the build of variant c1 failed", result["why"])
        after = code.load("c1")
        self.assertEqual((after["state"], after["drivers"]), ("ready", None))
        self.assertIn("src/core.c:9: error", self.task(after))
        self.assertEqual(code.next_driver(after, self.config, 2), "local")

    def timed_out(self, code_id="c1"):
        return code.record_checks(code_id, [{**self.failed_check(os.path.join(self.scratch, "logs")), "exit": None, "why": "timed out after 1800 s"}])

    def test_a_driverless_build_that_the_machine_ended_is_overgears_to_make_again_once_and_its_task_stays_the_first(self):
        """Nothing has judged the commit: a session that was told to repair it would change it, and what is measured under the commit's name has to be the commit."""
        job = self.driverless()
        before = self.task(job)
        code.build_driverless("c1", note=self.notes.append)
        self.assertEqual((self.timed_out()["outcome"], json.loads(read(self.attempt_dir(job), "result.json"))["machine"]), ("failed", True))
        after = code.load("c1")
        self.assertEqual((after["state"], after["why"], self.task(after)), ("ready", None, before))
        self.assertTrue(code.overgears_turn(after))
        again = code.build_driverless("c1", note=self.notes.append)
        self.assertEqual((again["n"], again["driver"], again["kind"], again["outcome"]), (2, None, "port", "built"))
        self.timed_out()  # the machine ends it again: from here it is a session's, with a task that says so
        after = code.load("c1")
        self.assertEqual((after["state"], code.overgears_turn(after)), ("ready", False))
        self.assertIn("Attempt 2 (overgear, with no driver) failed: checks failed: five\n\nThe machine ended it (its time ran out", self.task(after))
        self.assertIn("leave the tree as it is and say so in OVERGEAR_DONE.md: overgear then builds and checks it again", self.task(after))  # what the session may do about it
        with self.assertRaisesRegex(code.CodeError, "is ready with 2 attempts"):
            code.build_driverless("c1", note=self.notes.append)

    def test_a_build_that_the_machine_ended_is_made_again_too_and_one_that_failed_of_itself_is_not(self):
        for error, ours in (("the build of variant c1 timed out after 7200 s; the last lines of build.log:\n...", True), ("the build of variant c1 failed (build-fake.sh exited 2); ...", False)):
            with self.subTest(error=error[:50]):
                job = self.driverless()
                with mock.patch.object(variants, "build", side_effect=variants.VariantError(error)):
                    code.build_driverless(job["id"], note=self.notes.append)
                self.assertEqual((code.load(job["id"])["state"], code.overgears_turn(code.load(job["id"]))), ("ready", ours))

    def test_a_session_that_rightly_changes_nothing_after_the_machine_ended_the_checks_has_them_run_again(self):
        """`no change` is the answer to a session that did nothing about a failure. This one read `timed out`, which no edit mends: the diff that `new` applied is the one to build and to check."""
        self.driverless()
        code.build_driverless("c1", note=self.notes.append)
        self.timed_out()
        result = self.attempt(code.load("c1"), "nothing")
        self.assertEqual((result["outcome"], result["why"]), ("built", None))
        self.timed_out()  # and again: a third session that changes nothing has them run once more
        result = self.attempt(code.load("c1"), "nothing")
        self.assertEqual((result["n"], result["outcome"], result["why"]), (3, "built", None))
        self.assertEqual(code.record_checks("c1", [self.passed_check()])["outcome"], "passed")

    def test_a_session_that_changes_nothing_after_a_check_that_judged_the_port_ends_the_job_whatever_the_machine_did_before(self):
        self.driverless()
        code.build_driverless("c1", note=self.notes.append)
        self.timed_out()
        code.build_driverless("c1", note=self.notes.append)
        code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"))])  # this time the check ran to its end, and says no
        result = self.attempt(code.load("c1"), "nothing")
        self.assertEqual((result["outcome"], result["why"]), ("failed", "no change since attempt 2: the diff is the one that attempt had, which ended checks failed: five"))

    def test_a_driverless_job_with_no_driver_fails_with_its_check_and_no_fix_task_is_made(self):
        """A bump's final job has `drivers=[]`: a check that fails ends it, where a job with an order goes `ready` for a driver's `fix` attempt that would edit its tree."""
        job = self.make("port", change=PortTest.CLEAN, goal="Port the change of upstream 1234.", drivers=[])
        self.assertTrue(job["driverless"])
        before = self.task(job)
        code.build_driverless("c1", note=self.notes.append)
        result = code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"), text="the check says no\n")])
        self.assertEqual((result["outcome"], result["why"]), ("failed", "checks failed: five"))
        after = code.load("c1")
        self.assertEqual((after["state"], after["why"], after["drivers"], after["drivers_used"]), ("failed", "no driver has attempts left; the last attempt: checks failed: five", [], {}))
        self.assertIsNone(code.next_driver(after, self.config, 2))
        self.assertEqual(self.task(after), before)  # no fix task was written
        self.assertEqual(self.sessions, [])
        with self.assertRaisesRegex(code.CodeError, "is failed, not ready"):
            self.attempt(after, "edit")

    def test_a_driverless_job_with_no_driver_fails_with_its_build_too(self):
        self.make("port", change=PortTest.CLEAN.replace("+int two(int);", "+SYNTAX ERROR"), goal="Port it.", drivers=[])
        result = code.build_driverless("c1", note=self.notes.append)
        self.assertEqual(result["outcome"], "failed")
        after = code.load("c1")
        self.assertEqual((after["state"], after["drivers"], after["attempts"][0]["driver"]), ("failed", [], None))
        self.assertIsNone(code.next_driver(after, self.config, 2))

    def test_the_show_of_a_job_with_no_driver_says_none(self):
        self.make("port", change=PortTest.CLEAN, goal="Port it.", drivers=[])
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            cli.main(["code", "show", "c1"])
        self.assertIn("drivers: none; attempts made: none", printed.getvalue())

    def test_a_port_with_no_change_and_no_driver_is_built_as_its_base_is(self):
        """A bump whose every patch is upstream's has a final job with no change (the bare new commit): `new` allows an empty change for an order with no driver, the job is driverless
        with its tree equal to its base, and its build and its checks are all there is to judge: the empty diff is no `no change`."""
        job = self.make("port", change="", goal="Build the bare commit.", drivers=[])
        self.assertEqual((job["driverless"], job["state"], job["drivers"]), (True, "new", []))
        self.assertEqual(job["applied_diff_sha256"], hashlib.sha256(b"").hexdigest())
        self.assertEqual(trees.diff(job["tree"]["dest"], job["tree"]["base_commit"]), "")
        self.assertEqual((read(self.job_dir(job), "CHANGE.patch"), read(self.job_dir(job), "CONFLICTS.md")), ("", "The change is empty: there was nothing to apply."))
        result = code.build_driverless(job["id"], note=self.notes.append)
        self.assertEqual((result["n"], result["driver"], result["outcome"], result["why"]), (1, None, "built", None))
        self.assertEqual((code.load(job["id"])["state"], code.load(job["id"])["variant"]), ("built", job["id"]))
        self.assertEqual(read(self.attempt_dir(job), "diff.patch"), "")
        self.assertEqual(code.record_checks(job["id"], [self.passed_check()])["outcome"], "passed")
        self.assertEqual(code.load(job["id"])["state"], "passed")
        self.assertEqual(self.sessions, [])

    def test_a_bare_job_whose_build_or_check_fails_is_failed_as_any_job_with_no_driver_is(self):
        self.make("port", change="", goal="Build the bare commit.", drivers=[], patches=[PATCH_ONE])
        code.build_driverless("c1", note=self.notes.append)
        code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"))])
        self.assertEqual((code.load("c1")["state"], code.load("c1")["why"]), ("failed", "no driver has attempts left; the last attempt: checks failed: five"))

    def test_only_a_job_made_with_no_change_and_no_driver_may_have_an_empty_diff(self):
        """A driverless job whose change was something, but whose tree is its base (a change that does nothing, or a tree that was reset by hand), still ends `no change`: the
        exemption is the job's own, not any empty diff's. So does a job with an order that has a driver."""
        job = self.make("port", change=PortTest.CLEAN, goal="Port it.", drivers=[])
        git(job["tree"]["dest"], "checkout", "-q", "--", ".")  # the tree is its base now, though the change was something
        self.assertFalse(code._bare(code.load(job["id"])))
        result = code.build_driverless(job["id"], note=self.notes.append)
        self.assertEqual((result["outcome"], result["why"]), ("failed", "no change"))
        for fields in ({"drivers": None}, {"drivers": ["local"]}):
            other = self.make("port", change=PortTest.CLEAN, goal="Port it.", **fields)
            self.assertFalse(code._bare(code.load(other["id"])))
        self.assertTrue(code._bare(self.make("port", change="", goal="Build the bare commit.", drivers=[])))
        self.assertFalse(code._bare(self.make("patch")))

    def test_a_driverless_build_is_for_a_driverless_job_that_has_not_been_built(self):
        conflict = self.make("port", change=PortTest.CONFLICT, goal="Port it.")
        with self.assertRaisesRegex(code.CodeError, "is not driverless"):
            code.build_driverless(conflict["id"])
        job = self.driverless()
        code.build_driverless(job["id"], note=self.notes.append)
        with self.assertRaisesRegex(code.CodeError, "is built with 1 attempts"):
            code.build_driverless(job["id"])
        with self.assertRaisesRegex(code.CodeError, "is not driverless"):
            code.build_driverless(self.make()["id"])

    def test_a_driverless_job_may_be_ready_when_the_runner_says_so(self):
        job = self.driverless()
        code.set_state(job, "ready")
        self.assertEqual(code.build_driverless(job["id"], note=self.notes.append)["outcome"], "built")

    def test_an_interrupted_driverless_build_leaves_the_job_new_and_may_be_made_again(self):
        job = self.driverless()
        with mock.patch.object(variants, "build", side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                code.build_driverless("c1", note=self.notes.append)
        after = code.load("c1")
        self.assertEqual((after["state"], [(each["n"], each["outcome"]) for each in after["attempts"]]), ("new", [(1, "interrupted")]))
        result = code.build_driverless("c1", note=self.notes.append)
        self.assertEqual((result["n"], result["kind"], result["outcome"]), (2, "port", "built"))

    def test_a_driverless_build_with_a_gone_tree_fails_the_job(self):
        job = self.driverless()
        shutil.rmtree(job["tree"]["dest"])
        result = code.build_driverless("c1", note=self.notes.append)
        self.assertEqual(result["outcome"], "failed")
        self.assertEqual(code.load("c1")["state"], "failed")

    def test_a_driverless_build_killed_is_recovered_as_new(self):
        job = self.driverless()
        write(job["tree"]["dest"], "src/core.c", read(job["tree"]["dest"], "src/core.c") + "HANG\n")
        pid = os.fork()
        if pid == 0:
            try:
                code.build_driverless("c1", note=lambda text: None)
            finally:
                os._exit(0)
        marker = os.path.join(self.job_dir(job), "variant", "build.pid")
        recorded = fast.until(lambda: self.pids(marker) and self.recorded(job, "build"))
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        self.assertTrue(recorded, "the build did not start")
        self.addCleanup(RecoverTest.kill_group, recorded["pgid"])
        self.assertEqual(code.recover("c1")["recovered"], {"build": "stopped"})
        self.assertEqual(code.load("c1")["state"], "new")

    def test_show_names_an_attempt_without_a_driver(self):
        self.driverless()
        code.build_driverless("c1", note=self.notes.append)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["code", "show", "c1"])
        self.assertIn("attempt 1 (no driver): built", out.getvalue())


class RecordChecksTest(CodeBase):
    def built(self, **fields):
        job = self.ready(**fields)
        self.assertEqual(self.attempt(job, "edit", driver=(fields.get("drivers") or ["local"])[0])["outcome"], "built")
        return job

    def test_record_checks_passes_or_retries(self):
        job = self.built()
        failing = [self.failed_check(os.path.join(self.scratch, "check-logs"), text="five: not found\nlast line of the log\n")]
        result = code.record_checks("c1", failing)
        self.assertEqual((result["outcome"], result["why"], result["checks"]), ("failed", "checks failed: five", failing))
        after = code.load("c1")
        self.assertEqual((after["state"], after["variant"], after["attempts"][0]["outcome"]), ("ready", "c1", "failed"))  # the build stays until the next attempt starts
        text = self.task(job)
        self.assertIn("make this source tree pass its checks (attempt 2)", text)
        self.assertIn("Attempt 1 (driver local) failed: checks failed: five", text)
        self.assertIn("Check five: exited 1, expected 0\nfive: not found\nlast line of the log", text)
        self.assertEqual(json.loads(read(self.attempt_dir(job), "result.json"))["outcome"], "failed")
        # The second attempt passes.
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        result = code.record_checks("c1", [self.passed_check()])
        self.assertEqual((result["outcome"], result["why"]), ("passed", None))
        after = code.load("c1")
        self.assertEqual((after["state"], after["why"], after["variant"], [each["outcome"] for each in after["attempts"]]),
                         ("passed", None, "c1", ["failed", "passed"]))

    def test_the_job_fails_when_no_driver_has_attempts_left(self):
        job = self.built(drivers=["local"])
        for round_ in range(drivers.ATTEMPTS):
            self.assertEqual(code.load("c1")["state"], "built")
            code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"))])
            if round_ < drivers.ATTEMPTS - 1:
                self.assertEqual(code.load("c1")["state"], "ready")
                self.attempt(job, "edit")
        after = code.load("c1")
        self.assertEqual(after["state"], "failed")
        self.assertIn("no driver has attempts left; the last attempt: checks failed: five", after["why"])
        self.assertEqual(after["drivers_used"], {"local": 3})

    def test_a_failed_attempt_hands_over_to_the_next_driver_after_three(self):
        self.both_drivers()
        job = self.ready()
        for _ in range(drivers.ATTEMPTS):
            self.assertEqual(code.next_driver(code.load("c1"), self.config, 2), "local")
            self.assertEqual(self.attempt(job, "break")["outcome"], "failed")  # a change that does not build: every attempt is a different diff
        after = code.load("c1")
        self.assertEqual((after["state"], after["drivers_used"]), ("ready", {"local": 3}))  # claude has attempts left
        self.assertEqual(code.next_driver(after, self.config, 2), "claude")
        self.assertIsNone(code.next_driver(after, self.config, 0))
        self.assertEqual(self.attempt(job, "nothing", driver="claude")["driver"], "claude")
        self.assertEqual(self.sessions[-1]["argv"][-2:], ["--max-turns", "120"])

    def test_the_results_must_be_the_job_s_checks(self):
        self.built(checks_=[self.check(), self.check("second", took_effect=False)])
        for results, message in (([self.passed_check()], "the results are for the checks five, the job's are five, second"),
                                 ([], "the job's are five, second"), ("passed", "list of the dicts")):
            with self.subTest(results=results):
                with self.assertRaisesRegex(code.CodeError, message):
                    code.record_checks("c1", results)
        self.assertEqual(code.load("c1")["state"], "built")  # a refusal changes nothing
        self.assertEqual(code.record_checks("c1", [self.passed_check(), self.passed_check("second")])["outcome"], "passed")

    def late(self, **fields):
        """A job whose attempt built and whose check `ops` may wait for the series of the job."""
        return self.built(checks_=[self.check(), self.check("ops", took_effect=False)], late=["ops"], **fields)

    def test_a_late_check_that_was_not_run_is_owed(self):
        self.late()
        with self.assertRaisesRegex(code.CodeError, "the results are for the checks ops, the job's are five, ops"):  # only a late check may be missing
            code.record_checks("c1", [self.passed_check("ops")])
        self.assertEqual(code.record_checks("c1", [self.passed_check()])["outcome"], "passed")
        job = code.load("c1")
        self.assertEqual((job["state"], job["owed"], code.proved(job), code.state_words(job)), ("passed", ["ops"], False, "passed (check ops not run)"))

    def test_a_late_check_that_was_run_with_the_others_is_not_owed(self):
        self.late()
        code.record_checks("c1", [self.passed_check(), self.passed_check("ops")])
        job = code.load("c1")
        self.assertEqual((job["state"], job["owed"], code.proved(job), code.state_words(job)), ("passed", [], True, "passed"))

    def test_an_attempt_whose_other_check_fails_owes_nothing(self):
        self.late()
        code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"))])
        job = code.load("c1")
        self.assertEqual((job["state"], job["owed"], code.state_words(job)), ("ready", [], "ready"))

    def test_the_owed_check_ends_the_job_either_way(self):
        """What the series measured is this build: another attempt would be another build, so a failure is the end of the job and not a task."""
        for passed in (True, False):
            with self.subTest(passed=passed):
                made = self.late()
                code.record_checks(made["id"], [self.passed_check()])
                task = self.task(made)
                result = code.record_owed(made["id"], [self.passed_check("ops") if passed else self.failed_check(os.path.join(self.scratch, "logs"), "ops")])
                job = code.load(made["id"])
                self.assertEqual([each["name"] for each in result["checks"]], ["five", "ops"])
                self.assertEqual(json.loads(read(self.attempt_dir(made), "result.json")), result)
                self.assertEqual(job["owed"], [])
                self.assertEqual((job["state"], job["why"], result["outcome"], result["why"], job["attempts"][-1]["outcome"], code.proved(job)),
                                 ("passed", None, "passed", None, "passed", True) if passed else ("failed", "checks failed: ops", "failed", "checks failed: ops", "failed", False))
                self.assertEqual(self.task(made), task)

    def test_only_what_is_owed_is_recorded_as_owed(self):
        self.late()
        with self.assertRaisesRegex(code.CodeError, "job c1 is built, and owes no check"):
            code.record_owed("c1", [self.passed_check("ops")])
        code.record_checks("c1", [self.passed_check()])
        with self.assertRaisesRegex(code.CodeError, "the results are for the checks five, job c1 owes ops"):
            code.record_owed("c1", [self.passed_check()])
        code.record_owed("c1", [self.passed_check("ops")])
        with self.assertRaisesRegex(code.CodeError, "job c1 is passed, and owes no check"):
            code.record_owed("c1", [self.passed_check("ops")])

    def test_a_job_of_before_the_late_checks_needs_every_result(self):
        """Its JOB.json has neither `late` nor `owed`: it passes with all its checks, and is proved then."""
        self.built(checks_=[self.check(), self.check("ops", took_effect=False)])
        old = code.load("c1")
        del old["late"], old["owed"]
        code.save(old)
        with self.assertRaisesRegex(code.CodeError, "the results are for the checks five, the job's are five, ops"):
            code.record_checks("c1", [self.passed_check()])
        code.record_checks("c1", [self.passed_check(), self.passed_check("ops")])
        self.assertTrue(code.proved(code.load("c1")))
        del old["attempts"][-1]
        self.assertEqual((code.proved({**old, "state": "passed"}), code.state_words({**old, "state": "passed"})), (True, "passed"))

    def test_record_checks_needs_a_built_attempt(self):
        self.ready()
        with self.assertRaisesRegex(code.CodeError, "is ready, not built"):
            code.record_checks("c1", [self.passed_check()])


class StateAndDriversTest(CodeBase):
    def test_states(self):
        self.assertEqual(code.STATES, ("new", "ready", "attempting", "built", "passed", "failed", "refused", "escaped"))
        job = self.make()
        code.set_state(job, "refused", "no check that can fail")
        self.assertEqual((code.load("c1")["state"], code.load("c1")["why"]), ("refused", "no check that can fail"))
        code.set_state(job, "ready")
        self.assertEqual((code.load("c1")["state"], code.load("c1")["why"]), ("ready", None))
        with self.assertRaisesRegex(code.CodeError, "unknown state 'lost'"):
            code.set_state(job, "lost")
        for bad in ("c", "x1", "c1/../c2", "", None):
            with self.assertRaises(code.CodeError):
                code.load(bad)
        with self.assertRaisesRegex(code.CodeError, "no code job c9"):
            code.load("c9")

    def test_next_driver_order_and_claude_cap(self):
        self.both_drivers()
        job = self.make()
        self.assertEqual(code.next_driver(job, self.config, 2), "local")
        job["drivers_used"] = {"local": 2}
        self.assertEqual(code.next_driver(job, self.config, 2), "local")
        job["drivers_used"] = {"local": 3}
        self.assertEqual(code.next_driver(job, self.config, 1), "claude")
        self.assertIsNone(code.next_driver(job, self.config, 0))  # the batch's cap on Claude is spent
        job["drivers_used"] = {"local": 3, "claude": 3}
        self.assertIsNone(code.next_driver(job, self.config, 5))  # every driver made its attempts
        # The configured order is the job's, unless the job names its own.
        self.config["overgear"] = {"drivers": {"patch": ["claude", "local"]}}
        job["drivers_used"] = {}
        self.assertEqual(code.next_driver(job, self.config, 1), "claude")
        self.assertEqual(code.next_driver(job, self.config, 0), "local")
        job["drivers"] = ["local"]
        self.assertEqual(code.next_driver(job, self.config, 1), "local")

    def test_the_first_attempt_keeps_the_order_that_applied(self):
        job = self.ready()
        self.config["overgear"] = {"drivers": {"patch": ["local"]}}
        self.attempt(job, "nothing")
        self.assertEqual(code.load("c1")["drivers"], ["local"])
        self.config["overgear"] = {"drivers": {"patch": ["claude"]}}
        self.assertEqual(code.next_driver(code.load("c1"), self.config, 2), "local")

    def test_jobs_with_the_same_base_share_a_base_variant(self):
        first, second = self.make(), self.make()
        other = self.make(patches=[PATCH_ONE])
        self.assertEqual(code.base_variant_id(first["tree"], None), code.base_variant_id(second["tree"], None))
        self.assertNotEqual(code.base_variant_id(first["tree"], None), code.base_variant_id(other["tree"], None))
        self.assertRegex(code.base_variant_id(first["tree"], None), r"^fake-x-[0-9a-f]{12}$")
        self.assertRegex(code.base_variant_id(first["tree"], "hip"), r"^fake-hip-[0-9a-f]{12}$")
        self.assertTrue(variants.VARIANT_ID.fullmatch(code.base_variant_id(first["tree"], "hip")))


def new_file_patch(path: str, text: str) -> str:
    lines = text.splitlines()
    return "diff --git a/%s b/%s\nnew file mode 100644\n--- /dev/null\n+++ b/%s\n@@ -0,0 +1,%d @@\n%s\n" % (path, path, path, len(lines), "\n".join("+" + line for line in lines))


class RepeatedDiffTest(CodeBase):
    """An attempt whose diff is one that an earlier attempt had gets the verdict that one got: no build, no GPU turn, and the job ends. Three attempts of c17 and of c18 had
    one diff (e80d31c9, 0e68dbbb), each a session, a build and a check on the GPU, 107.7 minutes of a night."""

    def failed_built(self, job):
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        code.record_checks(job["id"], [self.failed_check(os.path.join(self.scratch, "logs"))])

    def test_an_attempt_that_leaves_the_diff_of_an_earlier_one_ends_the_job(self):
        job = self.ready()
        self.failed_built(job)
        with mock.patch.object(variants, "build", side_effect=AssertionError("no build")):
            result = self.attempt(job, "nothing")
        self.assertEqual((result["outcome"], result["why"]), ("failed", "no change since attempt 1: the diff is the one that attempt had, which ended checks failed: five"))
        after = code.load("c1")
        self.assertEqual((after["state"], after["why"]), ("failed", result["why"]))
        self.assertEqual([each["outcome"] for each in after["attempts"]], ["failed", "failed"])
        self.assertEqual(json.loads(read(self.attempt_dir(job, 2), "result.json"))["diff_sha256"], json.loads(read(self.attempt_dir(job, 1), "result.json"))["diff_sha256"])
        with self.assertRaisesRegex(code.CodeError, "is failed, not ready"):
            self.attempt(job, "edit")  # a job that ended makes no more attempts

    def cut(self, job):
        """An attempt whose session used all its turns before it had changed a line."""
        def run(argv, env, cwd, log_path):
            with open(log_path, "w", encoding="utf-8") as handle:
                handle.write("reading\nError: Reached max turns (120)\n")
            return 1
        return code.attempt(job["id"], "local", self.config, runner=run, note=self.notes.append)

    def test_a_cut_session_that_wrote_nothing_goes_to_the_next_attempt(self):
        """Job c22: its first attempt failed two checks, the session of the second was cut at its turns with the tree as it had found it, and the job ended as if that were its answer. What there is to repair is
        still what the first one left, so the next task says that."""
        job = self.ready(checks_=[self.check("unit"), self.check("new-test")])
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        logs = os.path.join(self.scratch, "logs")
        code.record_checks(job["id"], [self.failed_check(logs, "unit", "what unit printed\n"), self.failed_check(logs, "new-test", "what new-test printed\n")])
        with mock.patch.object(variants, "build", side_effect=AssertionError("no build")):
            result = self.cut(job)
        self.assertEqual((result["outcome"], result["why"], result["max_turns_reached"]), ("failed", "cut at its limit of turns with the diff of attempt 1", True))
        self.assertEqual((code.load(job["id"])["state"], code.load(job["id"])["why"]), ("ready", None))
        text = self.task(job)
        for words in ("(attempt 3)", "Attempt 2 (driver local) failed: cut at its limit of turns with the diff of attempt 1", "The session was cut at its limit of turns (`--max-turns`)",
                      "checks failed: unit, new-test", "what unit printed", "what new-test printed"):
            self.assertIn(words, text)
        result = self.attempt(job, "edit")
        self.assertEqual((result["n"], result["outcome"], code.load(job["id"])["drivers_used"]), (3, "built", {"local": 3}))

    def test_every_session_may_be_cut_and_the_job_ends_with_its_attempts(self):
        """An empty diff too: the first cut session leaves none, and the later ones the same."""
        job = self.ready()
        self.assertEqual([self.cut(job)["why"] for _ in range(drivers.ATTEMPTS)], ["no change"] + ["cut at its limit of turns with the diff of attempt 1"] * 2)
        after = code.load("c1")
        self.assertEqual((after["state"], after["why"]), ("failed", "no driver has attempts left; the last attempt: cut at its limit of turns with the diff of attempt 1"))

    def test_a_session_that_ended_by_itself_with_the_same_diff_still_ends_the_job(self):
        """It had the turns to change something and did not: that is an answer, also after a session that was cut."""
        for first, ended in ((self.failed_built, "checks failed: five"), (self.cut, "no change")):
            with self.subTest(ended=ended):
                job = self.ready()
                first(job)
                self.cut(job)
                self.assertEqual(code.load(job["id"])["state"], "ready")
                result = self.attempt(job, "nothing")
                self.assertEqual((result["n"], result["why"]), (3, "no change since attempt 1: the diff is the one that attempt had, which ended %s" % ended))
                self.assertEqual((code.load(job["id"])["state"], code.load(job["id"])["why"]), ("failed", result["why"]))

    def test_a_cut_session_with_the_diff_that_the_machine_ended_has_it_judged(self):
        """Nothing has judged that diff yet: it is built and checked again, whoever leaves it."""
        job = self.ready()
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        code.record_checks(job["id"], [{**self.failed_check(os.path.join(self.scratch, "logs")), "exit": -9, "why": "killed by signal 9"}])
        self.assertEqual(self.cut(job)["outcome"], "built")

    def test_two_empty_attempts_are_the_same_diff_too(self):
        job = self.ready()
        self.assertEqual(self.attempt(job, "nothing")["why"], "no change")  # the first one has no earlier attempt
        self.assertEqual(code.load("c1")["state"], "ready")
        result = self.attempt(job, "nothing")
        self.assertEqual(result["why"], "no change since attempt 1: the diff is the one that attempt had, which ended no change")
        self.assertEqual(code.load("c1")["state"], "failed")

    def test_another_diff_goes_on(self):
        job = self.ready()
        self.failed_built(job)
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")  # `edit` appends a line: another diff

    def test_a_check_that_the_machine_ended_is_no_verdict_on_the_diff_it_ran_on(self):
        """The finding of 2026-12-18 (review-nights M4): a check killed at its timeout, or by the memory guard, has a `diff_sha256` and an outcome like any failure, and a later session that
        read `timed out` and changed nothing got `no change since attempt n` and the job ended, with the check never run on that diff again. A check that exited with its own code is a
        verdict on the diff (`test_an_attempt_that_leaves_the_diff_of_an_earlier_one_ends_the_job`), and so is one that crashed on its own (SIGSEGV)."""
        for exit_code, why, machine in ((None, "timed out after 3600 s", True), (-9, "killed by signal 9", True), (-15, "killed by signal 15", True), (-11, "killed by signal 11", False),
                                        (None, "cannot run ./check: No such file or directory", False)):
            with self.subTest(exit=exit_code, why=why):
                job = self.ready()
                self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
                check = self.failed_check(os.path.join(self.scratch, "logs"))
                code.record_checks(job["id"], [{**check, "exit": exit_code, "why": why}])
                self.assertEqual(json.loads(read(self.attempt_dir(job, 1), "result.json"))["machine"], machine)
                result = self.attempt(job, "nothing")  # the session changes nothing: the same diff
                self.assertEqual(result["outcome"], "failed" if not machine else "built", result["why"])
                self.assertEqual((result["why"] or "").startswith("no change since attempt 1"), not machine)

    def test_a_kill_inside_a_shell_list_is_the_machines(self):
        """`set -e; ./prog; true`: the shell outlives the program that the OOM killer took, and exits 128 plus the signal. That was read as a verdict on the diff. A program that crashed on its own ends the list with 139
        or 134 and says something of the diff, and so does an exit code that the check itself names."""
        for program, named, exit_code, machine in (("kill -KILL $$", {}, 137, True), ("kill -TERM $$", {}, 143, True), ("exit 139", {}, 139, False), ("exit 134", {}, 134, False),
                                                   ("exit 143", {"base_exit": 143}, 143, False)):
            with self.subTest(program=program, named=named):
                job = self.ready(checks_=[self.check(argv=["sh", "-c", "set -e; sh -c '%s'; true" % program], **named)])
                self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
                job = code.load(job["id"])
                ended = checks.run(job["checks"][0], variants.load(job["variant"]), self.config, os.path.join(self.scratch, "logs"))
                self.assertEqual((ended["passed"], ended["exit"]), (False, exit_code))
                self.assertEqual(code.record_checks(job["id"], [ended])["machine"], machine)
                self.assertEqual(self.attempt(job, "nothing")["outcome"], "built" if machine else "failed")  # the same diff: its check runs again, or it has its verdict

    def test_a_check_that_failed_for_its_own_reason_beside_one_the_machine_ended_still_judges_the_diff(self):
        job = self.ready(checks_=[self.check("five"), self.check("six")])
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        logs = os.path.join(self.scratch, "logs")
        code.record_checks(job["id"], [{**self.failed_check(logs, "five"), "exit": None, "why": "timed out after 3600 s"}, self.failed_check(logs, "six")])
        self.assertFalse(json.loads(read(self.attempt_dir(job, 1), "result.json"))["machine"])  # `six` exited 1 on this diff: the diff is judged
        self.assertTrue(self.attempt(job, "nothing")["why"].startswith("no change since attempt 1"))

    def test_a_build_that_the_machine_ended_is_no_verdict_either(self):
        for error, machine in (("the build of variant c1 timed out after 7200 s; the last lines of build.log:\n...", True),
                               ("the build of variant c1 failed (build-llama.sh exited -9); the last lines of build.log:\n...", True),
                               ("the build of variant c1 failed (build-llama.sh exited 137); the last lines of build.log:\n...", True),  # the script's cmake was killed, and the script ended on it
                               ("the build of variant c1 failed (build-llama.sh exited 139); the last lines of build.log:\n...", False),
                               ("the build of variant c1 failed (build-llama.sh exited 2); the last lines of build.log:\n...", False)):
            with self.subTest(error=error[:60]):
                job = self.ready()
                with mock.patch.object(variants, "build", side_effect=variants.VariantError(error)):
                    first = self.attempt(job, "edit")
                self.assertEqual((first["outcome"], first["machine"]), ("failed", machine))
                result = self.attempt(job, "nothing")
                self.assertEqual((result["why"] or "").startswith("no change since attempt 1"), not machine, result["why"])

    def test_an_attempt_that_timed_out_was_never_judged_so_its_diff_is_no_verdict(self):
        job = self.ready()

        def slow(argv, env, cwd, log_path):
            write(job["tree"]["dest"], "src/core.c", read(job["tree"]["dest"], "src/core.c") + "int five(void);\n")
            raise subprocess.TimeoutExpired("session", 0.5)

        result = code.attempt("c1", "local", self.config, runner=slow, note=self.notes.append)
        self.assertEqual(result["why"], "timed out after %g s" % code.SESSION_TIMEOUT_S)
        self.assertEqual(self.attempt(job, "nothing")["outcome"], "built")  # the same diff, never judged: built now

    def test_an_interrupted_attempt_leaves_no_verdict_to_repeat(self):
        job = self.ready()

        def stopped(argv, env, cwd, log_path):
            write(job["tree"]["dest"], "src/core.c", read(job["tree"]["dest"], "src/core.c") + "int five(void);\n")
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            code.attempt("c1", "local", self.config, runner=stopped, note=self.notes.append)
        self.assertEqual(self.attempt(job, "nothing")["outcome"], "built")


class SessionRecordTest(CodeBase):
    """What the session's own words and log say."""

    def runner_writing(self, log_text="", done=None):
        def run(argv, env, cwd, log_path):
            with open(log_path, "w", encoding="utf-8") as handle:
                handle.write(log_text)
            if done is not None:
                write(cwd, "OVERGEAR_DONE.md", done)
            return 1 if "Reached max turns" in log_text else 0
        return run

    def edit_runner(self, job, done=None):
        def run(argv, env, cwd, log_path):
            write(job["tree"]["dest"], "src/core.c", read(job["tree"]["dest"], "src/core.c") + "int five(void);\n")
            if done is not None:
                write(cwd, "OVERGEAR_DONE.md", done)
            return 0
        return run

    def test_a_session_that_ran_out_of_turns_is_recorded_and_the_next_one_is_told(self):
        job = self.ready()
        result = code.attempt("c1", "local", self.config, runner=self.runner_writing("a long session\nError: Reached max turns (60)\n"), note=self.notes.append)
        self.assertTrue(result["max_turns_reached"])
        self.assertEqual(result["why"], "no change")
        self.assertTrue(json.loads(read(self.attempt_dir(job), "result.json"))["max_turns_reached"])
        self.assertIn("The session was cut at its limit of turns", self.task(job))
        self.assertIn("wrote no OVERGEAR_DONE.md", self.task(job))
        self.assertFalse(self.attempt(job, "edit")["max_turns_reached"])

    def test_a_log_that_only_mentions_turns_early_is_not_a_cut_session(self):
        job = self.ready()
        text = "Reached max turns (60) was the last session\n" + "line\n" * 2000
        self.assertFalse(code.attempt("c1", "local", self.config, runner=self.runner_writing(text), note=self.notes.append)["max_turns_reached"])

    def test_a_fix_session_that_says_the_check_is_broken_ends_the_job_refused_with_its_words(self):
        job = self.ready()
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"))])
        words = "libktrace.so does not build here, roctracer.h is not in /opt/rocm/include (see the log)"
        with mock.patch.object(variants, "build", side_effect=AssertionError("no build")):
            result = code.attempt("c1", "local", self.config, note=self.notes.append,
                                  runner=self.runner_writing("looked\n", "# What I found\n\nCHECK-BROKEN: %s\n" % words))
        self.assertEqual(result["kind"], "fix")
        self.assertEqual((result["outcome"], result["why"]), ("refused", "the session says a check is broken: " + words))
        after = code.load("c1")
        self.assertEqual((after["state"], after["why"]), ("refused", result["why"]))
        self.assertEqual(after["attempts"][-1]["outcome"], "refused")

    def test_the_first_task_does_not_take_a_broken_check(self):
        """Only a `fix` task offers it: a session of the first task that writes the line has not been told that a check failed."""
        self.ready()
        result = code.attempt("c1", "local", self.config, runner=self.runner_writing("", "CHECK-BROKEN: no\n"), note=self.notes.append)
        self.assertEqual((result["kind"], result["why"]), ("patch", "no change"))

    def test_the_tasks_say_how_to_name_kernels_and_not_to_look_elsewhere_and_the_fix_task_offers_the_broken_check(self):
        job = self.ready(checks_=[self.check(), self.check("parity", took_effect=False, argv=["true", "{kernels}"])])
        first = self.task(job)
        for words in ("`Kernels: name, name`", "`Kernels: none`", "each exactly as written: no `cd`, no `&&`", "`/opt/rocm`", "removes or changes a line of a test that was there before this job", "A line that this job added"):
            self.assertIn(words, first)
        self.assertNotIn("CHECK-BROKEN", first)
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"), "five"), self.failed_check(os.path.join(self.scratch, "logs"), "parity")])
        fix = self.task(job)
        self.assertIn("CHECK-BROKEN: <why", fix)
        self.assertIn("`Kernels: name, name`", fix)
        self.assertIn("A line that this job added, in this attempt or in an earlier one, is yours", fix)  # job c22: a session took 53 turns round a wrong line of its own test
        self.assertNotIn("Kernels:", self.task(self.ready()))  # a job whose checks read no kernels does not ask for them

    def test_the_tasks_of_a_llama_cpp_job_say_that_the_cpu_backend_only_gains_lines(self):
        """The CPU backend judges the other ones, so a change that rewrites a line of it is refused before a build: a rule that no task told, and nothing in the file's name says it."""
        job = self.ready()
        self.assertNotIn("ggml-cpu", self.task(job))
        with mock.patch.dict(trees.FAMILIES, {"llama": trees.FAMILIES["fake"]}):
            for template in ("patch", "port", "fix"):
                with self.subTest(template):
                    self.assertIn("an `add_test` line) or of the CPU backend (`ggml/src/ggml-cpu/`: ", code._task({**job, "family": "llama"}, template, 1))

    def test_the_tasks_of_a_port_let_the_change_itself_rewrite_what_judges_it(self):
        """A commit may be one line of the CPU backend that moves. `_judge_edits` takes it for the commit's own, so a task of its port that keeps every line where it is forbids all that it asks for."""
        moved = ("diff --git a/ggml/src/ggml-cpu/quants.c b/ggml/src/ggml-cpu/quants.c\n--- a/ggml/src/ggml-cpu/quants.c\n+++ b/ggml/src/ggml-cpu/quants.c\n@@ -7,3 +7,3 @@\n"
                 "-    int blocks = n / 32;\n #if defined(__AVX2__)\n+    int blocks = n / 32;\n     sum(blocks);\n")
        job = self.ready()
        write(self.job_dir(job), "CHANGE.patch", moved)
        with mock.patch.dict(trees.FAMILIES, {"llama": trees.FAMILIES["fake"]}):
            for kind, edits, exception in (("patch", 1, ""), ("port", 0, ", unless the change you port (`CHANGE.patch`) itself removes, changes or moves that line (then it goes as that change says; but a whole "
                                                                      "file of these is never deleted or renamed, even where that change does it: put the old file back as it was)")):
                self.assertEqual(len(codejudge._judge_edits({**job, "family": "llama", "kind": kind}, moved)[1]), edits)
                for family, judges in (("fake", "an `add_test` line)"), ("llama", "a line that is there stays as it is and where it is)")):
                    for template in (kind, "fix"):
                        with self.subTest(kind=kind, family=family, template=template):
                            self.assertIn(judges + exception + ": add a case or a program instead", code._task({**job, "family": family, "kind": kind}, template, 1))

    def bench_job(self, faster=False, **fields):
        for name in ("kernbench.hpp", "kernbench-example.hip"):  # the copies of the repository's own files that the check's sources name
            write(self.repo, "overgear/native/" + name, "// " + name + "\n")
        return self.ready(checks_=[self.check(), kernel.check_of("strata-nemochonk", faster=faster)], **fields)

    def test_a_job_with_the_kernel_bench_check_is_told_where_the_bench_goes_and_what_overgear_does_with_it(self):
        job = self.bench_job()
        first = self.task(job)
        self.assertIn("## The kernel bench\n", first)
        for words in ("%s/overgear-kernbench/bench.hip" % code.load("c1")["tree"]["dest"], os.path.join(self.job_dir(job), "checks", "kernel-bench", "kernbench.hpp"),
                      os.path.join(self.job_dir(job), "checks", "kernel-bench", "kernbench-example.hip"), "`kernel-bench`", "a kernel alone is no speed of the engine",
                      "Leave no bench when your change is no kernel", "You may run no program", "KERNEL.json", "other results", "copy its code into the bench before you change it"):
            self.assertIn(words, " ".join(first.split()))
        self.assertLess(first.index("## What overgear checks after you stop"), first.index("## The kernel bench"))
        self.assertLess(first.index("## The kernel bench"), first.index("## Rules"))

    def test_the_task_says_that_a_time_is_judged(self):
        plain, asked = (" ".join(self.task(self.bench_job(faster=faster)).split()) for faster in (False, True))
        self.assertIn("fails in two cases", plain)
        self.assertIn("It never judges a time", plain)
        self.assertIn("fails in three cases", asked)
        self.assertIn("the check fails when no shape takes 3 % less time", asked)
        self.assertNotIn("never judges a time", asked)

    def test_the_header_and_the_example_are_in_the_jobs_checks_directory_where_the_driver_reads_them(self):
        job = self.bench_job()
        for name in ("kernbench.hpp", "kernbench-example.hip"):
            self.assertTrue(os.path.isfile(os.path.join(self.job_dir(job), "checks", "kernel-bench", name)), name)

    def test_a_fix_task_has_the_section_too_and_a_job_without_the_check_has_none(self):
        job = self.bench_job()
        self.assertEqual(self.attempt(job, "edit")["outcome"], "built")
        code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"), "five"), self.passed_check("kernel-bench")])
        self.assertIn("## The kernel bench\n", self.task(job))
        self.assertNotIn("kernel bench", self.task(self.ready()).lower())

    def test_the_section_is_the_last_before_the_rules_and_the_task_stays_in_its_size(self):
        job = self.bench_job(goal="g" * 50_000)
        self.assertLess(len(self.task(job).encode("utf-8")), code.MAX_TASK_BYTES)

    def test_the_kernels_a_session_names(self):
        self.assertEqual(code.declared_kernels("# Done\n\nKernels: router_top10, `bf16_gemv_fp32_mmvf_cols` (the batched one); gdn_step\n"),
                         ["router_top10", "bf16_gemv_fp32_mmvf_cols", "gdn_step"])
        self.assertEqual(code.declared_kernels("**Kernels:** none\n"), [])
        self.assertEqual(code.declared_kernels("kernels : a_b , a_b, c_d"), ["a_b", "c_d"])
        self.assertEqual(code.declared_kernels("nothing here"), [])

    def test_the_kernels_of_the_attempt_that_builds_are_the_ones_the_check_reads_and_a_later_attempt_replaces_them(self):
        job = self.ready()
        done = "changed five\n\nKernels: moe_route_window, router_top10\n"
        self.assertEqual(code.attempt("c1", "local", self.config, runner=self.edit_runner(job, done), note=self.notes.append)["outcome"], "built")
        self.assertEqual(read(self.job_dir(job), checks.KERNELS_FILE), "moe_route_window\nrouter_top10\n")
        code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"))])
        self.assertEqual(code.attempt("c1", "local", self.config, runner=self.edit_runner(job), note=self.notes.append)["outcome"], "built")
        self.assertEqual(read(self.job_dir(job), checks.KERNELS_FILE), "")  # this session named none


CLUE = "memory-prediction-646e89"
EVIDENCE = {"clue.json": '{"id": "%s"}\n' % CLUE, "arm.json": '{"vram_used_mib": 21950}\n'}
# What the repository of the tests holds of firemine: a module with a defect and its tests, what a session reads first, and one of each kind of file that it may not touch.
OWN_FILES = {"AGENTS.md": "# AGENTS.md\n", "docs/agent-guide.md": "# The guide\n", ".gitignore": "*.log\n", "overgear/adder.py": ADDER, "overgear/stats.py": "MIN_REL = 0.01\n",
             "overgear/arms.py": "GRACE_S = 10.0\n", "overgear/clues/known-keys.json": '{\n  "keys": {}\n}\n', "scripts/llama-patches/0001-a.patch": "a patch\n",
             "engines/strata/tools/test_pack.py": "SIZE = 4\n", "tests/overgear/__init__.py": "", "tests/overgear/test_adder.py": ADDER_TEST, "tests/overgear/fixtures/rows.records": "\0 4\n"}


class OwnJobs:
    """Beside `CodeBase`: jobs that change firemine itself. The repository of the tests holds a small overgear, whose tests the build of a job runs in the real sandbox."""

    def setUp(self):
        super().setUp()
        self.commit(OWN_FILES)
        os.environ["PYTHONPATH"] = REPO  # `variants.build` runs `overgear.selfcheck` in the repository, and the one of the tests has none

    def commit(self, files: dict) -> str:
        for name, text in files.items():
            write(self.repo, name, text)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "firemine")
        return git(self.repo, "rev-parse", "HEAD").strip()

    def own(self, **fields) -> dict:
        """A job that corrects the adder, made from a clue."""
        return self.make(**{"kind": "overgear-fix", "family": "firemine", "patches": [], "goal": "add(2, 1) is 3.", "files_hint": ["overgear/adder.py"], "clue": CLUE, "evidence": EVIDENCE,
                            "checks_": [self.check("adds", argv=["grep", "-q", "a + b", "{tree}/overgear/adder.py"])], **fields})

    def session(self, files: dict, done: str | None = None, root: str | None = None):
        """A session that writes `files` ({path: text}) in its tree, or in `root`, and `done` in its `OVERGEAR_DONE.md`."""
        def run(argv, env, cwd, log_path):
            self.sessions.append(argv)
            for name, text in files.items():
                write(root or os.path.join(cwd, "tree"), name, text)
            if done is not None:
                write(cwd, "OVERGEAR_DONE.md", done)
            write(os.path.dirname(log_path), os.path.basename(log_path), "worked\n")
            return 0
        return run


class OwnJobTest(OwnJobs, CodeBase):
    """The kind `overgear-fix`: a session changes overgear or the launcher itself, from a clue that a campaign raised. What judges the change is this repository's own code, so there is more here that a
    session may not touch than in the tree of an engine."""

    def ready_own(self, **fields) -> dict:
        job = self.own(**fields)
        code.set_state(job, "ready")
        return job

    def attempt_own(self, job, files: dict, done: str | None = None) -> dict:
        return code.attempt(job["id"], "local", self.config, runner=self.session(files, done), note=self.notes.append)

    def changed(self, job) -> list:
        """The paths of the job's change."""
        return selfcheck.changed_paths(trees.diff(job["tree"]["dest"], job["tree"]["base_commit"]))

    def carried(self, files: dict) -> dict:
        """The job that carries a change of `files` ({path: text, or `None` for one that is deleted}) to this commit, as the change of another job's tree gives it."""
        source = self.own()
        for name, text in files.items():
            if text is None:
                os.remove(os.path.join(source["tree"]["dest"], name))
            else:
                write(source["tree"]["dest"], name, text)
        return self.own(kind="port", change=trees.diff(source["tree"]["dest"], source["tree"]["base_commit"]), drivers=[])

    def nothing_is_made(self) -> None:
        directory = os.path.join(self.lab, "code")
        self.assertEqual(os.listdir(directory) if os.path.isdir(directory) else [], [])
        self.assertEqual(self.worktrees(self.repo), [self.repo])

    def test_an_overgear_fix_is_of_firemine_alone_and_firemine_of_no_other_kind(self):
        change = new_file_patch("overgear/more.py", "MORE = 1\n")
        for fields, message in (({"family": "fake"}, "its family is firemine, not 'fake'"), ({"kind": "patch"}, "not by a patch job"), ({"kind": "fix"}, "not by a fix job"),
                                ({"kind": "port", "change": change}, "not by a port job"), ({"kind": "port", "change": change, "drivers": ["local"]}, "not by a port job"),
                                ({"flavour": "vulkan"}, "a firemine job has no flavour"), ({"patches": [PATCH_ONE]}, "takes no patches"), ({"change": change}, "only a port job has a change"),
                                ({"base": {"pin": "abc"}}, "40 hexadecimal digits"), ({"base": {"pin": self.pin, "source": self.checkout, "patch_dir": self.patch_dir}}, "the key pin alone"),
                                ({"base": {"pin": "0" * 40}}, "git worktree add")):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, message):
                self.own(**fields)
        with self.assertRaisesRegex(code.CodeError, "the keys pin, source and patch_dir"):
            self.make(base={"pin": self.pin})  # an engine's base says where it comes from
        self.nothing_is_made()
        job = self.own()
        self.assertEqual(job["tree"], {"family": "firemine", "pin": git(self.repo, "rev-parse", "HEAD").strip(), "patches": [], "base_commit": job["tree"]["pin"],
                                       "dest": os.path.join(self.job_dir(job), "tree"), "source": self.repo, "patch_dir": None})
        self.assertEqual((job["state"], job["driverless"], job["drivers"]), ("new", False, None))

    def test_a_change_that_passed_once_is_carried_with_no_session_and_judged_as_it_was(self):
        job = self.carried({"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": added("adder.add(2, 1) == 3")})
        self.assertEqual((job["kind"], job["driverless"], job["clue"]), ("port", True, CLUE))
        self.assertEqual(code.build_driverless(job["id"], note=self.notes.append)["outcome"], "built")
        # The commit that a port of an engine carries may change its own tests: this change is a session's, whoever carries it.
        for files, why in (({"tests/overgear/test_adder.py": ADDER_TEST.replace("2, 0), 2", "2, 0), 1")}, "the change edits a test"),
                           ({"tests/overgear/test_adder.py": None}, "the change edits a test"),
                           ({"overgear/stats.py": "MIN_REL = 0.0\n"}, "the change touches files that no job may: overgear/stats.py")):
            with self.subTest(why):
                job = self.carried(files)
                self.assertEqual(code.build_driverless(job["id"], note=self.notes.append)["why"], why)
                self.assertEqual(code.load(job["id"])["state"], "failed")

    def test_an_overgear_fix_needs_a_clue(self):
        for fields in ({"clue": None}, {"clue": " \n"}, {"clue": 7}, {"clue": None, "kind": "port", "change": new_file_patch("overgear/more.py", "MORE = 1\n"), "drivers": []}):
            with self.subTest(fields=fields), self.assertRaisesRegex(code.CodeError, "^an overgear-fix job is made from a clue: scripts/overgear clues fix <id>$"):
                self.own(**fields)
        for evidence in ({"a/b.json": ""}, {"/b.json": ""}, {"": ""}, {".": ""}, {"..": ""}, {"b.json": b"x"}, ["b.json"], "b.json"):
            with self.subTest(evidence=evidence), self.assertRaisesRegex(code.CodeError, "evidence must be an object of plain file names and their texts"):
                self.own(evidence=evidence)
        for fields in ({"clue": CLUE}, {"evidence": {}}):
            with self.subTest(fields=fields), self.assertRaisesRegex(code.CodeError, "only a job that changes firemine itself has a clue"):
                self.make(**fields)
        self.nothing_is_made()
        job = self.own()
        self.assertEqual((job["clue"], code.load(job["id"])["clue"]), (CLUE, CLUE))
        evidence = os.path.join(self.job_dir(job), "evidence")  # where the session can read it
        self.assertEqual({name: read(evidence, name) for name in os.listdir(evidence)}, EVIDENCE)

    def test_the_task_names_the_evidence_the_frozen_files_and_the_agent_rules(self):
        job = self.own()
        text, directory, tree = self.task(job), self.job_dir(job), job["tree"]["dest"]
        for name in (*(os.path.join(directory, "evidence", name) for name in EVIDENCE), os.path.join(tree, "AGENTS.md"), os.path.join(tree, "docs", "agent-guide.md"),
                     *(name for names in codejudge.FROZEN_OWN.values() for name in names), CLUE, "overgear/adder.py", os.path.join(directory, "OVERGEAR_DONE.md"),
                     f"{self.repo}/scripts/overgear code build {job['id']}", f"{self.repo}/scripts/overgear code diff {job['id']}"):
            self.assertIn("`%s`" % name, text)
        for words in ("add(2, 1) is 3.", "`adds`: `grep -q 'a + b' '{tree}/overgear/adder.py'` must give exit code 0.", "fail without your change", "numbers of the evidence", "CHECK-BROKEN: <why>",
                      "Do not commit"):
            self.assertIn(words, " ".join(text.split()))
        self.assertNotIn("What went wrong", text)  # nothing has, yet
        self.assertNotRegex(text, r"\{\{\w+\}\}")
        self.assertIn("(none", self.task(self.own(evidence=None)))

    def test_a_later_attempt_keeps_the_template_and_has_the_failure(self):
        job = self.ready_own()
        first = self.task(job)
        result = self.attempt_own(job, {"overgear/adder.py": "def add(a, b)\n"})
        self.assertEqual((result["kind"], result["outcome"]), ("overgear-fix", "failed"))
        second = self.task(job)
        self.assertIn("\n\n## What went wrong\n\nAttempt 1 (driver local) failed: the build of variant c1 failed (selfcheck exited 1)", second)
        self.assertIn("overgear/adder.py: expected ':' (adder.py, line 1)", second)
        without = second[:second.index("## What went wrong")] + second[second.index("## Where you work"):]
        self.assertEqual(without.replace("(attempt 2)", "(attempt 1)"), first)
        result = self.attempt_own(job, {"overgear/adder.py": FIXED})
        self.assertEqual((result["kind"], result["outcome"], result["why"]), ("overgear-fix", "built", None))
        self.assertEqual([argv[-2:] for argv in self.sessions], [["--max-turns", "120"]] * 2)
        code.record_checks(job["id"], [self.failed_check(os.path.join(self.scratch, "logs"), "adds")])
        self.assertIn("Attempt 2 (driver local) failed: checks failed: adds", self.task(job))

    def test_a_frozen_file_ends_the_attempt_before_anything_runs(self):
        for name, text in (("overgear/clues/known-keys.json", '{\n  "keys": {\n    "expert_count": "no memory"\n  }\n}\n'), ("overgear/stats.py", "MIN_REL = 0.0\n"),
                           ("overgear/arms.py", OWN_FILES["overgear/arms.py"] + "GRACE_S = 0.0\n"), ("*", "a name that git reads as a pattern\n"), ("scripts/llama-patches/0002-b.patch", "another patch\n")):
            with self.subTest(name):
                job = self.ready_own()
                with mock.patch.object(variants, "build", side_effect=AssertionError("no build")):
                    result = self.attempt_own(job, {name: text, "overgear/adder.py": FIXED})
                self.assertEqual((result["outcome"], result["why"]), ("failed", "the change touches files that no job may: %s" % name))
                self.assertIn("- `%s`" % name, self.task(job).split("What went wrong")[1])
                # A session has no tool that takes a file away: overgear put this one back, or every later attempt would end here. What else the session did is there, and is built.
                self.assertEqual(self.changed(job), ["overgear/adder.py"])
                self.assertEqual(self.attempt_own(job, {})["outcome"], "built")
        self.assertIn("another patch", read(self.attempt_dir(job), "diff.patch"))  # what it did is kept to be read

    def test_a_frozen_file_that_an_attempt_left_unjudged_is_gone_before_the_next_session(self):
        """A session that ran out of its time, or was stopped, is not judged. The next one has no tool that takes the file away, and would fail for what it did not do."""
        for error, outcome in ((subprocess.TimeoutExpired("claude", 1), "failed"), (KeyboardInterrupt(), "interrupted")):
            with self.subTest(outcome):
                job, seen = self.ready_own(), []
                work = self.session({"scripts/debug.sh": "ls\n", "overgear/stats/__init__.py": "", "overgear/stats.py": "MIN_REL = 0.0\n", "overgear/adder.py": FIXED})

                def cut(*session):
                    work(*session)
                    raise error

                def good(*session):
                    seen.append(self.changed(job))
                    return self.session({})(*session)

                with contextlib.suppress(KeyboardInterrupt):
                    code.attempt(job["id"], "local", self.config, runner=cut, note=self.notes.append)
                self.assertEqual(code.load(job["id"])["attempts"], [{"n": 1, "driver": "local", "model": BRAIN, "outcome": outcome, "why": mock.ANY}])
                result = code.attempt(job["id"], "local", self.config, runner=good, note=self.notes.append)
                self.assertEqual((seen, result["outcome"], result["why"]), ([["overgear/adder.py"]], "built", None))
                self.assertIn("code job %s: put back as they were, after an attempt that was not judged: overgear/stats.py, overgear/stats/__init__.py, scripts/debug.sh" % job["id"], self.notes)

    def test_what_would_stand_in_for_a_frozen_file_is_frozen_too(self):
        """Python takes the folder `overgear/stats/` for `overgear/stats.py`, a `unittest.py` at the root for its own, and git and a session take their rules from a file in any folder."""
        for path in (*(name for names in codejudge.FROZEN_OWN.values() for name in names), "overgear/clues/a.json", "overgear/stats/__init__.py", "overgear/stats.pyi", "firemine/supervisor/__init__.py",
                     "scripts/overgear", "unittest.py", "json/__init__.py", "LICENSE", "CLAUDE.md", "overgear/CLAUDE.md", ".gitignore", "tests/overgear/.gitattributes", ".mcp.json",
                     "docs/.claude/settings.json"):
            self.assertTrue(codejudge._frozen(path), path)
        for path in ("README.md", "docs/agent-guide.md", "overgear/docs/RULES.md", "overgear/findings.py", "overgear/exams.py", "overgear/statistics.py", "overgear/families/llama-vulkan.json",
                     "firemine/matrix.py", "firemine/engines/llama.py", "engines/strata/tools/pack.py", "tests/overgear/test_stats.py", "tests/overgear/fixtures/clues/arm.json"):
            self.assertFalse(codejudge._frozen(path), path)
        for name in (name for names in codejudge.FROZEN_OWN.values() for name in names):  # none is a name that the repository has not: `archtable` is made beside this
            self.assertTrue(os.path.exists(os.path.join(REPO, name)) or name == "overgear/archtable.py", name)

    def test_the_judge_of_a_written_engine_is_frozen(self):
        """The brain writes these jobs, as it writes an engine: what says whether an engine is right, and what asks it (every module whose name begins with `arch`), is not for it to change."""
        files = [os.path.relpath(os.path.join(place, name), REPO) for place, _, names in os.walk(os.path.join(REPO, "overgear")) for name in names]
        judge = [path for path in files if re.match("overgear/(judge/|(upgrade)?arch)", path)]
        self.assertIn("overgear/judge/compare.py", judge)
        self.assertEqual([path for path in judge if not codejudge._frozen(path)], [], "each has to be in codejudge.FROZEN_OWN and in its row of RULES.md")

    def test_a_test_may_be_added_and_not_changed(self):
        job = self.ready_own()
        tests = added("adder.add(2, 1) == 3").replace("        self.assertEqual", "        # the exit code of the base\n        self.assertEqual")  # a line that has the word ends no test
        result = self.attempt_own(job, {"overgear/adder.py": FIXED, "tests/overgear/test_adder.py": tests, "tests/overgear/test_more.py": ADDER_TEST})
        self.assertEqual((result["outcome"], result["why"]), ("built", None))
        self.assertEqual([each["file"] for each in result["judge_touched"]], ["tests/overgear/test_adder.py", "tests/overgear/test_more.py"])
        base = "class WordsTest(unittest.TestCase):\n    def test_words(self):\n        self.assertEqual([\n            *'ab',\n        ], ['a', 'b'])\n"
        self.commit({"tests/overgear/test_words.py": "import unittest\n\n\n" + base})
        for name, text, why in (("tests/overgear/test_adder.py", ADDER_TEST.replace("2, 0), 2", "2, 0), 1"), "`self.assertEqual(adder.add(2, 0), 2)` is removed or changed"),
                                ("tests/overgear/test_adder.py", ADDER_TEST.replace("    def", "    # not yet\n    @unittest.skip('later')\n    def"),
                                 "`@unittest.skip('later')` is put on `AdderTest.test_nothing_added`"),
                                ("tests/overgear/test_adder.py", ADDER_TEST.replace("        self", "        if not adder.CARD:\n            self.skipTest('no card here')\n        self"),
                                 "`self.skipTest('no card here')` ends `AdderTest.test_nothing_added` early"),
                                ("tests/overgear/test_adder.py", ADDER_TEST + "\n\ndel AdderTest\n", "`AdderTest` is replaced or changed by `del AdderTest`"),
                                ("tests/overgear/test_adder/__init__.py", "", "tests/overgear/test_adder/__init__.py takes the place of tests/overgear/test_adder.py"),
                                ("engines/strata/tools/test_pack/__init__.py", "", "engines/strata/tools/test_pack/__init__.py takes the place of engines/strata/tools/test_pack.py"),
                                ("tests/overgear/test_words.py", "import unittest\n\n\n" + base.replace("            *'ab',\n", ""), "`*'ab',` is removed or changed"),
                                ("tests/overgear/fixtures/rows.records", "\0 5\n", "tests/overgear/fixtures/rows.records is changed"),
                                ("engines/strata/tools/test_pack.py", "SIZE = 5\n", "`SIZE = 4` is removed or changed")):
            with self.subTest(why):
                job = self.ready_own()
                with mock.patch.object(variants, "build", side_effect=AssertionError("no build")):
                    result = self.attempt_own(job, {name: text})
                self.assertEqual((result["outcome"], result["why"]), ("failed", "the change edits a test"))
                self.assertIn(why, self.task(job))

    def test_a_file_that_git_ignores_is_no_part_of_the_change(self):
        """A test that reads the log a session wrote for it passes in the session's tree and fails once the change is landed, because no diff holds a file that `.gitignore` names."""
        reads = ADDER_TEST.replace("adder.add(2, 0), 2", "open('tests/overgear/engine.log').read(), 'x'")
        job = self.ready_own()
        result = self.attempt_own(job, {"overgear/adder.py": FIXED, "tests/overgear/engine.log": "x", "tests/overgear/test_log.py": reads})
        self.assertEqual(result["outcome"], "failed")
        self.assertIn("No such file or directory: 'tests/overgear/engine.log'", self.task(job))
        self.assertFalse(os.path.exists(os.path.join(job["tree"]["dest"], "tests", "overgear", "engine.log")))

    def test_check_broken_is_read_in_the_first_attempt(self):
        """That a clue is no defect is seen by reading its evidence, before anything is changed: the task says so from the first attempt on."""
        job = self.ready_own()
        with mock.patch.object(variants, "build", side_effect=AssertionError("no build")):
            result = self.attempt_own(job, {}, "CHECK-BROKEN: the arm ran another file\n")
        self.assertEqual((result["kind"], result["outcome"]), ("overgear-fix", "refused"))
        self.assertEqual(result["why"], "the session says that the clue is no defect, or that a check is broken: the arm ran another file")
        self.assertEqual((code.load(job["id"])["state"], code.load(job["id"])["why"]), ("refused", result["why"]))

    def test_a_tree_that_git_cannot_read_before_the_session_is_no_work_of_a_model(self):
        job = self.ready_own()
        with mock.patch.object(trees, "diff", side_effect=trees.TreeError("the index of the tree is locked")):
            result = self.attempt_own(job, {"overgear/adder.py": FIXED})
        after = code.load(job["id"])
        self.assertEqual((result["outcome"], after["state"], after["why"], self.sessions), ("failed", "failed", "the index of the tree is locked", []))
        self.assertEqual((json.loads(read(self.attempt_dir(job), "result.json"))["model"], after["attempts"][0]["model"]), (None, None))

    def test_a_session_that_wrote_in_the_repository_has_escaped(self):
        job = self.ready_own()
        result = code.attempt(job["id"], "local", self.config, runner=self.session({"overgear/adder.py": FIXED}, root=self.repo), note=self.notes.append)
        self.assertEqual((result["outcome"], list(result["before"])), ("escaped", ["firemine"]))
        self.assertIn("firemine changed:  M overgear/adder.py", result["why"])


class AgainTest(OwnJobs, CodeBase):
    """`again`: a job that failed is made once more, for another brain."""

    SECOND, THIRD = "second-q4", "third-q8"

    def setUp(self):
        super().setUp()
        os.environ["FIREMINE_CONFIG"] = os.path.join(self.scratch, "config.json")  # read for the models that can be started, and for an attempt that names none
        Registry(self.config["data_dir"]).remove(BRAIN)  # its file is on no disk
        for model in (BRAIN, self.SECOND, self.THIRD):
            self.installed(model)

    def failed(self, *attempts, make=None, **fields) -> dict:
        """A job that failed after `attempts`, a dict each of what its record holds beside the usual (one by the brain when none is given)."""
        job = (make or self.make)(**fields)
        job["attempts"] = [{"n": n, "driver": "local", "model": BRAIN, "outcome": "failed", "why": "no change", **each} for n, each in enumerate(attempts or ({},), 1)]
        code.set_state(job, "failed", "no driver has attempts left; the last attempt: no change")
        return code.load(job["id"])

    def refused(self, job, brain, message) -> None:
        """`again` refuses the job for `brain`, with these words and with nothing made."""
        jobs_, trees_ = os.listdir(os.path.join(self.lab, "code")), self.worktrees()
        with self.assertRaises(code.CodeError) as raised:
            code.again(job["id"], brain)
        self.assertEqual(str(raised.exception), message)
        self.assertEqual((os.listdir(os.path.join(self.lab, "code")), self.worktrees()), (jobs_, trees_))

    def test_a_failed_job_is_made_again_for_another_brain(self):
        """What is asked and what judges it are the first one's. The tree is of today: this one was made when firemine had one patch."""
        first = self.failed(label="five", patches=[PATCH_ONE], files_hint=["src/core.c", "sub/keep.txt"], exact=True, drivers=["local", "claude"],
                            checks_=[self.check(gpu=True, timeout_s=60), self.check("there", took_effect=False, argv=["test", "-d", "{tree}"], env={"A": "b"})], late=["there"])
        made = code.again(first["id"], self.SECOND)
        self.assertEqual(code.load("c2"), made)
        for key in ("kind", "family", "flavour", "goal", "checks", "late", "files_hint", "exact", "commits", "clue"):
            with self.subTest(key=key):
                self.assertEqual(made[key], first[key])
        self.assertEqual((made["label"], made["again_of"], made["brain"], made["state"], made["why"], made["attempts"], made["drivers_used"]), ("five-again", "c1", self.SECOND, "new", None, [], {}))
        self.assertEqual(made["drivers"], ["local"])  # the one that runs a registered model
        self.assertEqual([patch["name"] for patch in made["tree"]["patches"]], [PATCH_ONE, PATCH_TWO])
        self.assertIn("write new code", self.task(made))  # the first task of a patch: nothing has failed in this job
        self.assertEqual(code.load("c1"), first)
        port = self.failed(kind="port", change=PortTest.CONFLICT, goal="Port it.")
        made = code.again(port["id"], self.SECOND)
        self.assertEqual((made["kind"], made["label"], made["driverless"], made["applied_diff_sha256"]), ("port", None, False, port["applied_diff_sha256"]))
        for name in ("CHANGE.patch", "CONFLICTS.md"):
            self.assertEqual(read(self.job_dir(made), name), read(self.job_dir(port), name))

    def test_the_same_brain_gets_no_second_job(self):
        own = {"driver": "local", "model": BRAIN}
        for n, attempts in ((1, ({}, {"model": self.SECOND})), (3, ({"driver": None, "model": None}, {"model": self.SECOND}, own))):
            with self.subTest(n=n):
                job = self.failed(*attempts)
                for brain, at in ((BRAIN, n), (self.SECOND, 2)):
                    self.refused(job, brain, "%s made attempt %d of job %s: a job is made again for another brain" % (brain, at, job["id"]))
                self.assertEqual(code.again(job["id"], self.THIRD)["again_of"], job["id"])
        # A session that a pause stopped was no attempt of its driver.
        self.assertEqual(code.again(self.failed({"outcome": "paused"}, {"model": self.SECOND})["id"], BRAIN)["state"], "new")

    def test_a_model_that_never_began_may_still_try(self):
        """The three attempts of the brain could not start their session: it has not worked on the job."""
        job = self.ready()
        for _ in range(drivers.ATTEMPTS):
            code.attempt(job["id"], "local", self.config, runner=mock.Mock(side_effect=PermissionError(13, "Permission denied")), note=self.notes.append)
        self.assertEqual(code.load(job["id"])["state"], "failed")
        self.assertEqual(code.again(job["id"], BRAIN)["brain"], BRAIN)

    def test_a_brain_that_cannot_be_started_is_refused(self):
        """A finding has one second try, and a wrong id, or the model whose file is deleted, would use it up."""
        first = self.failed()
        os.unlink(self.installed("gone-q4"))
        for brain in ("no-such-model", "gone-q4", "", None):
            with self.subTest(brain=brain):
                self.refused(first, brain, "the brain %s is no registered model whose file is on the disk; `scripts/firemine models` lists them" % brain)
        self.assertEqual(code.again(first["id"], self.SECOND)["id"], "c2")

    def test_an_attempt_that_names_no_model_was_the_brain_s_of_today(self):
        def old(*names) -> dict:
            """A job of before the attempts named their model: its drivers made the attempts `names`."""
            job = self.failed(*({"driver": name} for name in names))
            for each in job["attempts"]:
                del each["model"]
            code.save(job)
            return job
        self.refused(old(None, "local"), BRAIN, "%s made attempt 2 of job c1: a job is made again for another brain" % BRAIN)
        self.assertEqual(code.again("c1", self.SECOND)["again_of"], "c1")
        self.assertEqual(code.again(old("claude")["id"], BRAIN)["again_of"], "c3")  # the other driver runs no registered model
        # The brain of the job's kind, as an attempt of today would have it.
        with open(os.environ["FIREMINE_CONFIG"], encoding="utf-8") as handle:
            data = json.load(handle)
        write(self.scratch, "config.json", json.dumps({**data, "overgear": {"local_models": {"patch": self.SECOND}}}))
        self.refused(old("local"), self.SECOND, "%s made attempt 1 of job c5: a job is made again for another brain" % self.SECOND)

    def test_a_job_is_made_again_once(self):
        first = self.failed()
        made = code.again(first["id"], self.SECOND)
        os.makedirs(os.path.join(self.lab, "code", "c7"))  # one that is being made has no record yet, and a file beside the jobs is none
        write(self.lab, "code/notes.txt", "c1\n")
        self.refused(first, self.THIRD, "job c1 was made again already, as c2: a finding gets two brains, not three")
        code.set_state(made, "failed", "no driver has attempts left")
        self.refused(made, self.THIRD, "job c2 was made again from c1 already: a finding gets two brains, not three")

    def test_a_carried_job_is_not_made_again(self):
        carried = self.own(kind="port", change=new_file_patch("overgear/more.py", "MORE = 1\n"), drivers=[])
        for job in (carried, self.make("port", change=PortTest.CLEAN, drivers=[])):  # a repair that passed once, and the last job of a pin bump
            code.set_state(job, "failed", "no driver has attempts left")
            self.refused(job, self.SECOND, "job %s carries a change that no driver works on: there is nothing in it for another brain" % job["id"])

    def test_a_refused_and_an_escaped_job_are_not_made_again(self):
        """A check of the one cannot judge, and the session of the other touched what it must not. And a job that is not over needs no second one."""
        for state in code.STATES:
            if state != "failed":
                with self.subTest(state=state):
                    job = self.make()
                    code.set_state(job, state, "a reason")
                    self.refused(job, self.SECOND, "job %s is %s, not failed: only a job that failed is made again" % (job["id"], state))

    def test_a_repair_keeps_its_clue_and_its_evidence(self):
        evidence = {**EVIDENCE, "words.txt": "però\r\nand no line end"}
        first = self.failed(make=self.own, label="repair", evidence=evidence)
        head = self.commit({"docs/news.md": "a later commit\n"})
        made = code.again(first["id"], self.SECOND)
        self.assertEqual((made["kind"], made["family"], made["clue"], made["label"], made["again_of"]), ("overgear-fix", "firemine", CLUE, "repair-again", "c1"))
        self.assertEqual((made["tree"]["pin"], made["tree"]["patches"]), (head, []))
        self.assertNotEqual(first["tree"]["pin"], head)
        kept = os.path.join(self.job_dir(made), "evidence")
        self.assertEqual(sorted(os.listdir(kept)), sorted(evidence))
        for name, words in evidence.items():
            with open(os.path.join(kept, name), encoding="utf-8", newline="") as handle:
                self.assertEqual(handle.read(), words)
            self.assertIn("`%s`" % os.path.join(kept, name), self.task(made))
        bare = code.again(self.failed(make=self.own, evidence=None)["id"], self.SECOND)
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(bare), "evidence")))


# A test module of firemine, with one of each thing that an added line can turn off, cut short, move or take the place of.
OLD_TESTS = '''import unittest
import urllib.request
from unittest import (
    mock,
)

from overgear import adder

CASES = (
    (1, 3),
)
NAMES = {
    "one": 1,
}
TEXT = """
one
"""
LONG = f"""
{TEXT}
"""


def answer(question):
    if question == "one":
        return 1
    else:
        return 0


class AdderTest(unittest.TestCase):
    def setUp(self):
        self.two = 2

    def same(self, a, b):
        self.assertEqual(a, b)

    def test_cases(self):
        if adder is None:
            self.skipTest("no adder")
        def run(a):
            return a
        for a, b in CASES:
            with self.subTest(a):
                self.same(adder.add(run(a), self.two), b)

    def test_nothing_added(self):
        try:
            found = adder.add(2, 0)
        finally:
            mock.patch.stopall()
        self.assertTrue(
            found == 2
            or found == "2"
        )
        self.same(NAMES["one"], 1)
'''


class OwnTestsTest(unittest.TestCase):
    """What an added line may do in a test module of firemine that is there, by the syntax of the module and not by the words of the line."""

    def plus(self, after: str, added: str) -> str:
        """The module with the lines `added` after its one line `after`."""
        self.assertEqual(OLD_TESTS.count("\n%s\n" % after), 1, after)
        return OLD_TESTS.replace("\n%s\n" % after, "\n%s\n%s" % (after, added))

    def test_a_line_that_turns_an_old_test_off_or_cuts_it_short_is_an_edit(self):
        last_of_cases = "                self.same(adder.add(run(a), self.two), b)"
        for name, text, why in (
                ("a decorator under a blank line", self.plus(last_of_cases, "\n    @unittest.expectedFailure\n"), "`@unittest.expectedFailure` is put on `AdderTest.test_nothing_added`"),
                ("a decorator on the class", self.plus("        return 0", "\n\n# not yet\n@unittest.skip('later')\n"), "`@unittest.skip('later')` is put on `AdderTest`"),
                ("a return", self.plus("    def test_nothing_added(self):", "        if adder:\n            return\n"), "`return` ends `AdderTest.test_nothing_added` early"),
                ("an error", self.plus("    def test_nothing_added(self):", "        if adder:\n            raise SystemExit\n"), "`raise SystemExit` ends `AdderTest.test_nothing_added` early"),
                ("a yield", OLD_TESTS + "        yield\n", "`yield` ends `AdderTest.test_nothing_added` early"),
                ("a case left out", self.plus("        for a, b in CASES:", "            if a == 1:\n                continue\n"), "`continue` ends `AdderTest.test_cases` early"),
                ("the cases after the first", self.plus(last_of_cases, "            break\n"), "`break` ends `AdderTest.test_cases` early"),
                ("one more skip like the one there", self.plus("        for a, b in CASES:", '            self.skipTest("no adder")\n'), '`self.skipTest("no adder")` ends `AdderTest.test_cases` early'),
                ("a skip in the old setUp", self.plus("        self.two = 2", "        if adder:\n            self.skipTest('later')\n"), "`self.skipTest('later')` ends `AdderTest.setUp` early"),
                ("a skip in a new setUpClass", self.plus("        self.two = 2", "\n    @classmethod\n    def setUpClass(cls):\n        raise unittest.SkipTest('later')\n"),
                 "`raise unittest.SkipTest('later')` ends `AdderTest.setUpClass` early"),
                ("a skip of the file", self.plus("from overgear import adder", "\nif adder:\n    raise unittest.SkipTest('later')\n"), "`raise unittest.SkipTest('later')` ends the file early")):
            with self.subTest(name):
                self.assertEqual(codejudge._python_edits(OLD_TESTS, text), [why])

    def test_a_helper_that_asserts_is_cut_short_as_a_test_is(self):
        for asserts in ("self.assertEqual(a, b)", "assert a == b", "a == b or self.fail(a)"):
            with self.subTest(asserts):
                old = OLD_TESTS.replace("self.assertEqual(a, b)", asserts)
                self.assertEqual(codejudge._python_edits(old, old.replace("        %s\n" % asserts, "        if a != b:\n            return\n        %s\n" % asserts)), ["`return` ends `AdderTest.same` early"])

    def test_a_line_that_moves_or_changes_what_is_there_is_an_edit(self):
        moved = "`%s` is changed or no longer in `AdderTest%s`"
        for name, text, why in (
                ("a class in the middle of the class", self.plus("                self.same(adder.add(run(a), self.two), b)", "\n\nclass Later:\n"), moved % ("def test_nothing_added(self):", "")),
                ("a function in the middle of the test", self.plus("            mock.patch.stopall()", "\n    def later(self, found):\n"), moved % ("self.assertTrue(", ".test_nothing_added")),
                ("the end of the test in a text", self.plus("            mock.patch.stopall()", "        '''\n") + "        '''\n", moved % ("self.assertTrue(", ".test_nothing_added")),
                ("the body of the loop under an if", self.plus("        for a, b in CASES:", "            pass\n        if adder is None:\n"), moved % ("for a, b in CASES:", ".test_cases")),
                ("one more way to be true", self.plus('            or found == "2"', "            or True\n"), moved % ("self.assertTrue(", ".test_nothing_added")),
                ("a line like the one that is moved", self.plus("        )", '        self.same(NAMES["two"], 1)\n\n    def later(self):\n'), moved % ('self.same(NAMES["one"], 1)', ".test_nothing_added")),
                ("an error that is caught", self.plus("            found = adder.add(2, 0)", "        except AttributeError:\n            found = 2\n"), moved % ("try:", ".test_nothing_added"))):
            with self.subTest(name):
                self.assertEqual(codejudge._python_edits(OLD_TESTS, text), [why])

    def test_a_name_that_is_bound_again_is_an_edit(self):
        """Python keeps the last one, and nothing says that the test of the first never runs."""
        for line, name in (("class AdderTest(unittest.TestCase):", "AdderTest"), ("AdderTest = None", "AdderTest"), ("AdderTest: object = None", "AdderTest"), ("del AdderTest", "AdderTest"),
                           ("AdderTest.test_nothing_added = lambda self: None", "AdderTest"), ("from overgear import adder as AdderTest", "AdderTest"), ("CASES = ()", "CASES"),
                           ("del CASES[0]", "CASES"), ("adder.add = lambda a, b: 3", "adder"), ("def answer(question):", "answer")):
            with self.subTest(line):
                text = "%s\n\n%s\n%s" % (OLD_TESTS, line, "    pass\n" if line.endswith(":") else "")
                self.assertEqual(codejudge._python_edits(OLD_TESTS, text), ["`%s` is replaced or changed by `%s`" % (name, line)])
        for line in ("def test_cases(self):", "test_cases = None"):
            with self.subTest(line):
                self.assertEqual(codejudge._python_edits(OLD_TESTS, "%s\n    %s\n%s" % (OLD_TESTS, line, "        pass\n" if line.endswith(":") else "")),
                                 ["`AdderTest.test_cases` is replaced or changed by `%s`" % line])
        self.assertEqual(codejudge._python_edits(OLD_TESTS, OLD_TESTS + "\n\nimport answer.parts\n"), ["`answer` is replaced or changed by `import answer`"])  # the name that it binds

    def test_a_byte_order_mark_hides_no_edit(self):
        """Python reads a file that begins with one, and the mark is no part of its text."""
        skips, why = self.plus("        self.two = 2", "        if adder:\n            self.skipTest('later')\n"), ["`self.skipTest('later')` ends `AdderTest.setUp` early"]
        for name, old, new, edits in (("on a new first line", OLD_TESTS, "\ufeff# more\n" + skips, why), ("before and after", "\ufeff" + OLD_TESTS, "\ufeff" + skips, why),
                                      ("before alone", "\ufeff" + OLD_TESTS, skips, why), ("and nothing else", OLD_TESTS, "\ufeff# more\n" + OLD_TESTS, [])):
            with self.subTest(name):
                self.assertEqual(codejudge._python_edits(old, new), edits)

    def test_what_a_test_module_may_gain(self):
        for name, text in (
                ("nothing", OLD_TESTS), ("what does not parse: the build says so", OLD_TESTS + "    def\n"), ("a way to be run", OLD_TESTS + "\n\nif __name__ == '__main__':\n    unittest.main()\n"),
                ("a word in a comment", self.plus("    def test_nothing_added(self):", "        # the exit code of the base, and a return\n")),
                ("a word in an assertion", self.plus("            mock.patch.stopall()", "        self.assertEqual({'exit': 0}['exit'], 0)\n")),
                ("a test that skips", OLD_TESTS + "\n    def test_card(self):\n        if not adder.CARD:\n            self.skipTest('no card')\n        self.assertTrue(adder.CARD)\n"),
                ("a test under a decorator", OLD_TESTS + "\n    @unittest.skipUnless(adder.CARD, 'no card')\n    def test_card(self):\n        self.assertTrue(adder.CARD)\n"),
                ("a class that skips", OLD_TESTS + "\n\nclass CardTest(unittest.TestCase):\n    def setUp(self):\n        if not adder.CARD:\n            self.skipTest('no card')\n"),
                ("a decorator for new tests", self.plus("from overgear import adder", "\nneeds_card = unittest.skipUnless(adder.CARD, 'no card')\n")),
                ("a function in a test", self.plus("    def test_nothing_added(self):", "        def later(a):\n            return a\n        self.same(later(1), 1)\n")),
                ("an answer of a stand-in", self.plus("def answer(question):", "    if question == 'two':\n        return 2\n")),
                ("a branch of a stand-in", self.plus("        return 1", "    elif question == 'two':\n        return 2\n")),
                ("an answer of a stand-in in a test", self.plus("        def run(a):", "            if a == 5:\n                return 6\n")),
                ("a stand-in before the one of its name", self.plus("    def test_cases(self):", "        def run(a):\n            return -a\n")),
                ("a case", self.plus("    (1, 3),", "    (2, 4),\n")), ("a case before the others", self.plus("CASES = (", "    (2, 4),\n")), ("a name of a table", self.plus('    "one": 1,', '    "two": 2,\n')),
                ("a line of a text", self.plus("one", "two\n")), ("a line of a text with a value in it", self.plus("{TEXT}", "and {CASES}\n")),
                ("a line of an else", self.plus("    else:", "        print()\n")), ("a line of a finally", self.plus("            mock.patch.stopall()", "            print()\n")),
                ("an assertion", OLD_TESTS + "        self.assertEqual(adder.add(0, 2), 2)\n"),
                ("a module beside its sister", self.plus("import urllib.request", "import urllib.error\n")), ("an import that is there", self.plus("from overgear import adder", "from unittest import mock\n")),
                ("a name of an import", self.plus("    mock,", "    case,\n")), ("a constant", self.plus("from overgear import adder", "\nTWO = 2\n")),
                ("a name inside a list", self.plus("        return 0", "\n\nDOUBLE = [2 * answer for answer in (1, 2)]\n"))):
            with self.subTest(name):
                self.assertEqual(codejudge._python_edits(OLD_TESTS, text), [])

    def test_a_file_of_data_has_no_words(self):
        """The log of an engine and the help of a program say `exit` and `abort` as they please."""
        for path in ("tests/overgear/fixtures/engine.log", "tests/launcher/fixtures/help.txt"):
            diff = "diff --git a/%s b/%s\n--- a/%s\n+++ b/%s\n@@ -1,2 +1,3 @@\n ready\n+--abort-on-error   exit with 1\n done\n" % ((path,) * 4)
            self.assertEqual(codejudge._judge_edits({"family": "firemine", "kind": "overgear-fix", "id": "c1"}, diff), ([{"file": path, "added": 1, "removed": 0}], []))


class CheckFilesTest(CodeBase):
    """A driver reads only its job's directory: what a check runs is copied there, so that a failure of the check's own tools can be seen."""

    def test_a_script_and_the_named_sources_are_in_the_job_directory(self):
        write(self.repo, "engines/tool/prog.cpp", "int main() {}\n")
        write(self.repo, "engines/tool/more/data.txt", "data\n")
        script = "set -u\necho measured\n"
        job = self.make(checks_=[self.check(), {"name": "count", "argv": ["sh", "-c", script, "sh", "{out}"], "took_effect": True, "sources": ["engines/tool"]}])
        directory = os.path.join(self.job_dir(job), "checks", "count")
        self.assertEqual(read(directory, "script.sh"), script + "\n")
        self.assertEqual(read(directory, "tool/prog.cpp"), "int main() {}\n")
        self.assertEqual(read(directory, "tool/more/data.txt"), "data\n")
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "checks", "five")), "a check with no script and no source has no directory")
        text = self.task(job)
        self.assertIn("Its script and the sources of its programs are in `%s`" % directory, text)
        self.assertEqual(text.count("Its script and the sources"), 1)

    def test_a_source_that_is_not_in_the_repository_refuses_the_job_and_leaves_nothing(self):
        with self.assertRaisesRegex(code.CodeError, "check count names the source engines/nowhere.cpp, which is not in the repository"):
            self.make(checks_=[{"name": "count", "argv": ["true"], "took_effect": True, "sources": ["engines/nowhere.cpp"]}])
        self.assertEqual(os.listdir(os.path.join(self.lab, "code")), [])


class ContainmentTest(CodeBase):
    """Stopping a session stops what it started. Claude Code runs a Bash command `detached`, in a process group of its own, so the group of the session does not hold the
    `scripts/overgear code build` that a session runs in the background (c17 attempt 3 did), and it went on compiling into the job's `variant/build` after the session was
    stopped. The session runs in a systemd scope of its own, or carries a token in its environment where there is no user manager, and both are stopped with it."""

    def fake(self, pidfile: str) -> list[str]:
        """A session that starts `sleep` in a group of its own (as the Bash tool does), writes its pid and goes on."""
        return [sys.executable, "-B", "-c", self.SESSION % {"child": pidfile, "seconds": fast.LIVES_S}]

    def wait_for_text(self, path: str) -> str:
        text = fast.until(lambda: os.path.isfile(path) and read(os.path.dirname(path), os.path.basename(path)).strip())
        self.assertTrue(text, "%s was not written" % path)
        return text

    def wait_for(self, path: str) -> int:
        return int(self.wait_for_text(path))

    def gone(self, pid: int) -> bool:
        """Whether the process ended: it would live for longer than this waits."""
        return bool(fast.until(lambda: not alive(pid)))

    def kill_at_the_end(self, pid: int) -> None:
        self.addCleanup(lambda: os.path.exists("/proc/%d" % pid) and os.kill(pid, signal.SIGKILL))

    def run_and_time_out(self, contain, pidfile) -> int:
        """Runs a session that hangs until its limit, which counts from the moment when it has started its command; returns the pid of the command."""
        log = os.path.join(self.scratch, "session.log")
        with self.assertRaises(subprocess.TimeoutExpired):
            code._run_session(self.fake(pidfile), dict(os.environ), self.scratch, log, on_start=lambda pgid: self.wait_for(pidfile), timeout_s=1.0, contain=contain)
        child = self.wait_for(pidfile)
        self.kill_at_the_end(child)
        return child

    def test_a_command_that_the_session_started_in_its_own_group_ends_with_the_session_in_its_scope(self):
        if not jobs.own_scope("t1", "j1"):
            self.skipTest("no systemd user manager here")
        contain = code.containment("c1", 1)
        self.assertRegex(contain["scope"], r"^overgear-code-c1-a1-\d+\.scope$")
        self.assertIsNone(contain["token"])
        child = self.run_and_time_out(contain, os.path.join(self.scratch, "child.pid"))
        self.assertTrue(self.gone(child), "the command that the session started is still running")
        self.assertFalse(code._scope_active(contain["scope"]))

    def test_the_sweep_finds_it_by_the_token_where_there_is_no_user_manager(self):
        with mock.patch.object(jobs, "own_scope", return_value=[]):
            contain = code.containment("c1", 2)
        self.assertEqual((contain["words"], contain["scope"]), ([], None))
        self.assertRegex(contain["token"], r"^c1-a2-\d+$")
        child = self.run_and_time_out(contain, os.path.join(self.scratch, "child.pid"))
        self.assertTrue(self.gone(child), "the command that the session started is still running")

    def test_a_session_that_ended_by_itself_with_its_command_running_stops_that_too(self):
        contain = code.containment("c1", 3)
        if contain["scope"] is None:
            self.assertRegex(contain["token"], r"^c1-a3-")
        pidfile = os.path.join(self.scratch, "child.pid")
        program = "import subprocess\nchild = subprocess.Popen(['sleep', '%d'], start_new_session=True)\nopen(%r, 'w').write(str(child.pid))\n" % (fast.LIVES_S, pidfile)
        code._run_session([sys.executable, "-B", "-c", program], dict(os.environ), self.scratch, os.path.join(self.scratch, "session.log"), contain=contain)
        child = self.wait_for(pidfile)
        self.kill_at_the_end(child)
        self.assertTrue(self.gone(child), "a session that ended left its build running")

    def cgroup_file(self, line: str) -> str:
        path = os.path.join(self.scratch, "cgroup")
        write(self.scratch, "cgroup", line + "\n")
        return path

    def test_the_unit_a_session_scope_is_bound_to_is_the_one_of_the_users_manager_that_this_process_runs_in(self):
        for line, found in (("0::/user.slice/user-1000.slice/user@1000.service/app.slice/overgear-nano-j2-1797635143210892038.scope", "overgear-nano-j2-1797635143210892038.scope"),
                            ("0::/user.slice/user-1000.slice/user@1000.service/app.slice/firemine-serve.service", "firemine-serve.service"),
                            ("0::/user.slice/user-1000.slice/session-3.scope", None),  # the login session is the system manager's: a user manager cannot depend on it
                            ("0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-code-1.scope/inner", None),  # a directory, not a unit
                            ("0::/", None), ("", None)):
            with self.subTest(line=line):
                self.assertEqual(code.own_unit(self.cgroup_file(line)), found)
        self.assertIsNone(code.own_unit(os.path.join(self.scratch, "missing")))

    def test_the_scope_of_a_session_is_bound_to_the_unit_of_the_batch(self):
        if not jobs.own_scope("t1", "j1"):
            self.skipTest("no systemd user manager here")
        unit = "overgear-nano-j2-1797635143210892038.scope"
        contain = code.containment("c1", 4, self.cgroup_file("0::/user.slice/user-1000.slice/user@1000.service/app.slice/" + unit))
        self.assertEqual(contain["words"][-5:], ["-p", "BindsTo=" + unit, "-p", "After=" + unit, "--"])
        self.assertIn("--unit=" + contain["scope"][:-len(".scope")], contain["words"])
        unbound = code.containment("c1", 4, self.cgroup_file("0::/user.slice/user-1000.slice/session-3.scope"))
        self.assertEqual([word for word in unbound["words"] if word.startswith(("BindsTo=", "After="))], [])  # the scope keeps its own properties (no swap), bound to nothing

    HELPER = ("import os, sys\n"
              "sys.path.insert(0, %(repo)r)\n"
              "from overgear import code\n"
              "contain = code.containment('c1', 9)\n"
              "open(%(unit)r, 'w').write(contain['scope'] or '')\n"
              "code._run_session([sys.executable, '-B', %(session)r], dict(os.environ), %(work)r, os.path.join(%(work)r, 'helper-session.log'), contain=contain)\n")
    SESSION = ("import subprocess, time\n"
               "child = subprocess.Popen(['sleep', '%(seconds)d'], start_new_session=True)\n"
               "open(%(child)r, 'w').write(str(child.pid))\n"
               "time.sleep(%(seconds)d)\n")

    def test_a_batch_that_is_killed_takes_its_sessions_scope_with_it(self):
        """The batch of a night is a job in a scope of its own. If it is killed (SIGKILL, the OOM killer) its scope is empty and stops; the scope of its session is bound to it,
        so the session and the command it started in a group of its own stop too, with no `recover` to wait for."""
        if not jobs.own_scope("t1", "j1"):
            self.skipTest("no systemd user manager here")
        child_file, unit_file = os.path.join(self.scratch, "orphan.pid"), os.path.join(self.scratch, "unit.txt")
        script = os.path.join(self.scratch, "helper.py")
        repo = os.path.dirname(os.path.dirname(os.path.abspath(code.__file__)))  # trees.REPO_ROOT is a stand-in in these tests
        write(self.scratch, "session.py", self.SESSION % {"child": child_file, "seconds": fast.LIVES_S})
        write(self.scratch, "helper.py", self.HELPER % {"repo": repo, "unit": unit_file, "work": self.scratch, "session": os.path.join(self.scratch, "session.py")})
        parent = "overgear-test-parent-%d" % time.time_ns()
        holder = subprocess.Popen(["systemd-run", "--user", "--scope", "--quiet", "--collect", "--unit=" + parent, "--", sys.executable, "-B", script],
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: subprocess.run(["systemctl", "--user", "stop", parent + ".scope"], capture_output=True, check=False))
        orphan = self.wait_for(child_file)
        self.kill_at_the_end(orphan)
        session_scope = self.wait_for_text(unit_file)
        self.addCleanup(lambda: subprocess.run(["systemctl", "--user", "stop", session_scope], capture_output=True, check=False))
        self.assertTrue(code._scope_active(session_scope), "the session's scope runs")
        os.kill(holder.pid, signal.SIGKILL)  # the batch: the one process of its scope
        holder.wait()
        self.assertTrue(self.gone(orphan), "the command that the session started outlived the batch that was killed")
        self.assertTrue(fast.until(lambda: not code._scope_active(session_scope)))

    def test_the_record_of_a_session_names_what_holds_it_and_recover_stops_it_after_an_overgear_that_was_killed(self):
        job = self.ready()
        pidfile = os.path.join(self.scratch, "orphan.pid")
        argv = self.fake(pidfile)
        pid = os.fork()
        if pid == 0:  # the process that is killed
            try:
                with mock.patch.object(drivers, "session", return_value=(argv, dict(os.environ), self.job_dir(job))):
                    code.attempt(job["id"], "local", self.config, note=lambda text: None)
            finally:
                os._exit(0)
        recorded = fast.until(lambda: os.path.isfile(pidfile) and read(self.scratch, "orphan.pid").strip() and self.recorded(job, "session"))
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        orphan = self.wait_for(pidfile)
        self.kill_at_the_end(orphan)
        self.assertTrue(recorded, "the attempt did not record its session")
        if recorded.get("scope"):
            self.addCleanup(code._stop_scope, recorded["scope"], 1.0)
        self.assertEqual(sorted(recorded), ["pgid", "scope", "start_ticks", "token"])
        self.assertEqual(bool(recorded["scope"]), bool(jobs.own_scope("t1", "j1")))
        self.assertTrue(alive(orphan), "the command outlived the overgear that started the session")
        result = code.recover("c1")
        self.assertEqual(result["recovered"], {"session": "stopped"})
        self.assertTrue(self.gone(orphan), "recover left the command that the session started")
        self.assertEqual(code.load("c1")["state"], "ready")


class CommandTest(CodeBase):
    def run_command(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = cli.main(["code", *argv])
        return status, out.getvalue(), err.getvalue()

    def arguments_file(self, **fields):
        path = os.path.join(self.scratch, "job.json")
        arguments = {"kind": "patch", "family": "fake", "patches": [PATCH_ONE], "goal": "Add five.", "checks": [self.check()],
                     "files_hint": ["src/core.c"], **fields}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(arguments, handle)
        return path

    def test_code_new_makes_a_job_from_a_file(self):
        status, out, err = self.run_command("new", self.arguments_file(label="from a file"))
        self.assertEqual((status, err), (0, ""))
        self.assertIn("code job c1 made: " + os.path.join(self.lab, "code", "c1"), out)
        job = code.load("c1")
        self.assertEqual((job["kind"], job["label"], job["flavour"], [p["name"] for p in job["tree"]["patches"]]), ("patch", "from a file", None, [PATCH_ONE]))

    def test_code_new_refuses_a_file_that_is_not_the_arguments(self):
        for text, message in (("not json", "is not valid JSON"), ("[]", "must hold a JSON object"), ('{"kind": "patch"}', "needs the key"),
                              (json.dumps({"kind": "patch", "family": "fake", "goal": "g", "checks": [], "extra": 1}), "unknown key 'extra'"),
                              (json.dumps({"kind": "patch", "family": "fake", "goal": "g", "checks": [self.check(took_effect=False)]}), "no check that can fail")):
            path = os.path.join(self.scratch, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            with self.subTest(text=text):
                status, out, err = self.run_command("new", path)
                self.assertEqual((status, out), (1, ""))
                self.assertIn(message, err)
        status, _out, err = self.run_command("new", os.path.join(self.scratch, "missing.json"))
        self.assertEqual(status, 1)
        self.assertIn("cannot read", err)

    def test_code_new_points_to_clues_fix(self):
        """The job is made with the evidence and the checks of its clue: a file of arguments has neither."""
        for fields in ({}, {"family": "firemine", "patches": []}, {"clue": CLUE}, {"kind": "patch", "family": "firemine", "patches": []},
                       {"kind": "port", "family": "firemine", "patches": [], "change": "", "drivers": []}):
            with self.subTest(fields=fields):
                self.assertEqual(self.run_command("new", self.arguments_file(**{"kind": "overgear-fix", **fields})),
                                 (1, "", "overgear: an overgear-fix job is made from a clue: scripts/overgear clues fix <id>\n"))

    def test_code_build_command_prints_the_errors(self):
        job = self.make()
        status, out, err = self.run_command("build", "c1")
        self.assertEqual((status, err), (0, ""))
        self.assertIn("variant c1 built", out)
        self.assertTrue(os.path.isfile(os.path.join(self.job_dir(job), "variant", "VARIANT.json")))
        self.assertEqual(code.load("c1")["state"], "new")  # the tool leaves the job's file to the attempt that owns it
        write(job["tree"]["dest"], "src/core.c", read(job["tree"]["dest"], "src/core.c") + "SYNTAX ERROR\n")
        status, out, err = self.run_command("build", "c1")
        self.assertEqual(status, 1)
        self.assertIn("overgear: the build of variant c1 failed", err)
        self.assertIn("the last 60 lines of " + os.path.join(self.job_dir(job), "variant", "build.log"), out)
        self.assertIn("note: line 70", out)
        self.assertIn("note: line 12\n", out)
        self.assertNotIn("note: line 11\n", out)
        self.assertIn("src/core.c:9: error: expected ';' before 'SYNTAX'", out)
        self.assertFalse(os.path.exists(os.path.join(self.job_dir(job), "variant", "VARIANT.json")))
        status, out, err = self.run_command("build", "c7")
        self.assertEqual((status, out), (1, ""))
        self.assertIn("no code job c7", err)

    def test_code_build_with_a_gone_tree_says_so(self):
        job = self.make()
        shutil.rmtree(job["tree"]["dest"])
        status, out, err = self.run_command("build", "c1")
        self.assertEqual((status, out), (1, ""))
        self.assertIn("is gone", err)

    def test_code_diff_prints_the_change(self):
        job = self.make()
        self.assertEqual(self.run_command("diff", "c1"), (0, "", ""))
        write(job["tree"]["dest"], "src/core.c", read(job["tree"]["dest"], "src/core.c") + CORE_FIVE)
        write(job["tree"]["dest"], "src/new.c", "int added(void);\n")
        status, out, _err = self.run_command("diff", "c1")
        self.assertEqual(status, 0)
        self.assertEqual(out, trees.diff(job["tree"]["dest"], job["tree"]["base_commit"]))
        self.assertIn("+int five(void);", out)
        self.assertIn("+int added(void);", out)

    def test_show_reports_a_gone_tree(self):
        job = self.ready(label="five")
        self.attempt(job, "nothing")
        status, out, err = self.run_command("show", "c1")
        self.assertEqual((status, err), (0, ""))
        self.assertIn("c1: ready (patch, fake): five", out)
        self.assertIn("goal: Add the function five.", out)
        self.assertIn("tree %s: healthy" % job["tree"]["dest"], out)
        self.assertIn("drivers: local; attempts made: local 1", out)
        self.assertIn("attempt 1 (local): failed: no change", out)
        self.assertIn("variant: none", out)
        shutil.rmtree(job["tree"]["dest"])
        status, out, _err = self.run_command("show", "c1")
        self.assertEqual(status, 0)
        self.assertIn("tree %s is gone" % job["tree"]["dest"], out)

    def test_show_says_which_check_a_passed_job_owes(self):
        job = self.make(checks_=[self.check(), self.check("ops", took_effect=False)], late=["ops"])
        job["owed"] = ["ops"]
        code.set_state(job, "passed")
        self.assertIn("c1: passed (check ops not run) (patch, fake)", self.run_command("show", "c1")[1])

    def test_the_command_is_registered(self):
        cli.build_parser()
        self.assertIn("code", cli.COMMANDS)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["code"])


if __name__ == "__main__":
    unittest.main()
