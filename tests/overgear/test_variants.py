"""overgear.variants: engines built from a tree.

No test builds anything: each patches `trees.FAMILIES` so that the family's build script is a small fake that records its argv and its
working directory and writes the binaries a real build leaves (`bin/llama-server` and libraries for llama.cpp, `strata` and
`src/inkling2/strata-inkling` for Strata). The tree is a real git repository with one commit (a Strata server in `terminal/serve` among its files),
so `trees.check_tree` and `trees.diff` run as they do on a worktree. The lab root is a temporary directory (`XDG_CACHE_HOME`), and the machine's memory is a fake /proc/meminfo."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from firemine import build_stamp
from overgear import arms, trees, variants
from tests.overgear.test_gate import FakeMachine

GIT_ENV = dict(os.environ, LC_ALL="C", GIT_AUTHOR_NAME="test", GIT_AUTHOR_EMAIL="test@localhost", GIT_COMMITTER_NAME="test",
               GIT_COMMITTER_EMAIL="test@localhost")
PIN = "a" * 40

# The fake build script. FAMILY, FAILS and the log lines are filled in by the test; it records [argv, cwd] in `<out>/../argv.json`'s
# sibling `calls.json` next to itself, then writes what the real script leaves in OUT.
FAKE_SCRIPT = r'''#!/usr/bin/env python3
import json, os, sys

FAMILY = %(family)r
FAILS = %(fails)r
CCACHE_LOG = %(ccache_log)r
argv = sys.argv[1:]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls.json"), "a") as calls:
    calls.write(json.dumps({"argv": argv, "cwd": os.getcwd()}) + "\n")
out = argv[argv.index("--out") + 1]


def put(relative, text):
    path = os.path.join(out, relative)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(text)
    os.chmod(path, 0o755)


for number in range(60):
    print("compiling object %%d" %% number, flush=True)
if FAILS:
    print("error: the linker failed", file=sys.stderr, flush=True)
    sys.exit(3)
if CCACHE_LOG:
    put("ccache.log", CCACHE_LOG)
if FAMILY in ("llama", "llama-next", "llama-fm"):
    put("bin/llama-server", "server\n")
    put("bin/llama-tokenize", "tokenize\n")
    put("bin/libggml-" + argv[argv.index("--backend") + 1] + ".so", "backend library\n")
    put("bin/libllama.so", "llama library\n")
    if "--tests" in argv:
        put("bin/test-backend-ops", "test backend ops\n")
else:
    put("strata", "strata engine\n")
    if FAMILY == "strata":
        put("src/inkling2/strata-inkling", "inkling engine\n")
'''


def git(cwd, *args):
    done = subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, env=GIT_ENV)
    if done.returncode:
        raise AssertionError(f"git {' '.join(args)} in {cwd}: {done.stderr}")
    return done.stdout


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


class VariantsBase(FakeMachine):
    """A fake machine for /proc/meminfo, a temporary lab root, a git tree, and fake build scripts."""

    def setUp(self):
        super().setUp()
        self.cache = os.path.join(self.root, "cache")
        patcher = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": self.cache})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tree_dest = os.path.join(self.root, "tree")
        os.makedirs(self.tree_dest)
        git(self.tree_dest, "init", "-q")
        self.write_file(self.tree_dest, "src/core.c", "int one(void);\n")
        self.write_file(self.tree_dest, "terminal/serve/server.py", "from serve.server_parts.base import MAX\n")
        self.write_file(self.tree_dest, "terminal/serve/server_parts/base.py", "MAX = 1\n")
        git(self.tree_dest, "add", "-A")
        git(self.tree_dest, "commit", "-q", "-m", "overgear base")
        self.base = git(self.tree_dest, "rev-parse", "HEAD").strip()
        # 200 GiB free and 64 cores: neither limits the number of jobs unless a test says so.
        self.write_meminfo(avail_kb=200 * 1024 * 1024)
        cores = mock.patch("os.cpu_count", return_value=64)
        cores.start()
        self.addCleanup(cores.stop)
        self.families = dict(trees.FAMILIES)
        self.scripts = {}

    @staticmethod
    def write_file(root, name, text):
        path = os.path.join(root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def tree(self, family="llama"):
        return {"family": family, "pin": PIN, "patches": [{"name": "0001-x.patch", "sha256": "b" * 64}], "base_commit": self.base,
                "dest": self.tree_dest}

    def use_script(self, family, fails=False, ccache_log=None):
        """Make `trees.FAMILIES[family]` build with the fake script; returns the path of the file the script records its calls in. `ccache_log` is the text the script leaves as
        `<out>/ccache.log`, as the real scripts do when ccache is installed."""
        directory = os.path.join(self.root, "fake-" + family)
        os.makedirs(directory, exist_ok=True)
        script = os.path.join(directory, "build.py")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write(FAKE_SCRIPT % {"family": family, "fails": fails, "ccache_log": ccache_log})
        os.chmod(script, 0o755)
        patcher = mock.patch.dict(trees.FAMILIES, {family: dataclasses.replace(self.families[family], build_script=script)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.scripts[family] = script
        return os.path.join(directory, "calls.json")

    @staticmethod
    def calls(path):
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle]

    def build(self, family="llama", variant_id="v1", flavour=None, tests=False, **kwargs):
        if trees.is_llama(family) and flavour is None:
            flavour = "vulkan"
        notes = []
        built = variants.build(family, self.tree(family), variant_id, flavour, tests, note=notes.append, root=self.root, **kwargs)
        self.notes = notes
        return built


class BuildTest(VariantsBase):
    def test_build_writes_variant_json(self):
        self.use_script("llama")
        self.write_file(self.tree_dest, "src/core.c", "int one(void);\nint two(void);\n")  # the change under test
        self.write_file(self.tree_dest, "src/new.c", "int three(void);\n")
        built = self.build(tests=True)
        directory = os.path.join(self.cache, "firemine", "overgear", "lab", "variants", "v1", "variant")
        self.assertEqual(variants.variant_dir("v1"), directory)
        bin_dir = os.path.join(directory, "build", "bin")
        script = self.scripts["llama"]
        self.assertEqual(built["binaries"], {"server_bin": os.path.join(bin_dir, "llama-server"),
                                             "test_backend_ops": os.path.join(bin_dir, "test-backend-ops")})
        self.assertEqual(built["id"], "v1")
        self.assertEqual((built["family"], built["flavour"]), ("llama", "vulkan"))
        self.assertEqual(built["tree"], self.tree())
        self.assertEqual(built["diff_sha256"], hashlib.sha256(trees.diff(self.tree_dest, self.base).encode()).hexdigest())
        self.assertEqual(built["build_argv"], [script, "--tree", self.tree_dest, "--out", os.path.join(directory, "build"), "--backend",
                                               "vulkan", "--tests", "--jobs", "64"])
        self.assertRegex(built["built"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")
        self.assertEqual(built["sha256"], variants.identity("llama", built["binaries"]))
        self.assertIsNone(built["cache"], "the fake script ran no ccache")
        with open(os.path.join(directory, "VARIANT.json"), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), built)
        self.assertEqual(sorted(os.listdir(directory)), ["VARIANT.json", "build", "build.log"])
        with open(os.path.join(directory, "build.log"), encoding="utf-8") as handle:
            log = handle.read()
        self.assertIn("compiling object 59", log)
        self.assertTrue(any("v1" in note for note in self.notes))

    def test_build_passes_tree_out_backend_tests_and_jobs(self):
        calls = self.use_script("llama")
        self.write_meminfo(avail_kb=6 * 1024 * 1024)
        self.build(flavour="hip", tests=True)
        self.build(variant_id="v2", flavour="vulkan", tests=False)
        out = lambda name: os.path.join(self.cache, "firemine", "overgear", "lab", "variants", name, "variant", "build")
        first, second = self.calls(calls)
        self.assertEqual(first["argv"], ["--tree", self.tree_dest, "--out", out("v1"), "--backend", "hip", "--tests", "--jobs", "3"])
        self.assertEqual(second["argv"], ["--tree", self.tree_dest, "--out", out("v2"), "--backend", "vulkan", "--jobs", "3"])
        # The script runs from the repository root, whatever the caller's directory.
        self.assertEqual(os.path.realpath(first["cwd"]), os.path.realpath(trees.REPO_ROOT))

    def test_jobs_follow_mem_available(self):
        calls = self.use_script("llama")
        for index, (avail_gib, cores, jobs) in enumerate([(10, 64, 5), (11.9, 64, 5), (3, 64, 1), (1, 64, 1), (100, 4, 4)]):
            with self.subTest(avail_gib=avail_gib, cores=cores):
                self.write_meminfo(avail_kb=int(avail_gib * 1024 * 1024))
                with mock.patch("os.cpu_count", return_value=cores):
                    self.build(variant_id=f"v{index}")
                argv = self.calls(calls)[-1]["argv"]
                self.assertEqual(argv[argv.index("--jobs") + 1], str(jobs))

    def test_the_variant_goes_to_out_dir_when_given(self):
        self.use_script("llama")
        target = os.path.join(self.root, "lab-code", "c7", "variant")
        built = self.build(variant_id="c7", out_dir=target)
        self.assertEqual(sorted(os.listdir(target)), ["VARIANT.json", "build", "build.log"])
        self.assertEqual(built["binaries"]["server_bin"], os.path.join(target, "build", "bin", "llama-server"))
        self.assertFalse(os.path.exists(os.path.join(self.cache, "firemine", "overgear", "lab", "variants")))

    def test_a_build_without_tests_has_no_test_backend_ops(self):
        self.use_script("llama")
        self.assertIsNone(self.build()["binaries"]["test_backend_ops"])

    def test_every_llama_family_builds_as_llama_cpp_does_with_the_script_of_its_own(self):
        for number, family in enumerate(("llama-next", "llama-fm"), 1):
            with self.subTest(family=family):
                calls = self.use_script(family)
                built = self.build(family, variant_id="v%d" % number, flavour="hip", tests=True)
                directory = variants.variant_dir("v%d" % number)
                bin_dir = os.path.join(directory, "build", "bin")
                self.assertEqual(self.calls(calls)[0]["argv"], ["--tree", self.tree_dest, "--out", os.path.join(directory, "build"), "--backend", "hip", "--tests", "--jobs", "64"])
                self.assertEqual((built["family"], built["flavour"]), (family, "hip"))
                self.assertEqual(built["binaries"], {"server_bin": os.path.join(bin_dir, "llama-server"), "test_backend_ops": os.path.join(bin_dir, "test-backend-ops")})
                self.assertEqual(built["sha256"], variants.identity(family, built["binaries"]))
                self.assertEqual(built["sha256"], variants.identity("llama", built["binaries"]), "the identity of a llama.cpp build is its directory, whichever family built it")
                self.assertEqual(variants.load("v%d" % number), built)

    def test_strata_builds_both_engines(self):
        calls = self.use_script("strata")
        built = self.build("strata", tests=True)
        build_dir = os.path.join(variants.variant_dir("v1"), "build")
        argv = self.calls(calls)[0]["argv"]
        self.assertEqual(argv, ["--tree", self.tree_dest, "--out", build_dir, "--tests", "--jobs", "64"])  # no --backend
        self.assertIsNone(built["flavour"])
        self.assertEqual(built["binaries"], {"exe": os.path.join(build_dir, "strata"), "server": os.path.join(self.tree_dest, "terminal", "serve", "server.py"),
                                             "inkling_exe": os.path.join(build_dir, "src", "inkling2", "strata-inkling")})
        self.assertEqual(built["sha256"], variants.identity("strata", built["binaries"]))

    def test_strata_q4_builds_one_engine(self):
        self.use_script("strata-q4")
        built = self.build("strata-q4")
        self.assertEqual(built["binaries"], {"exe": os.path.join(variants.variant_dir("v1"), "build", "strata"), "server": os.path.join(self.tree_dest, "terminal", "serve", "server.py")})
        self.assertNotEqual(built["sha256"], sha256(built["binaries"]["exe"]), "the Python server of the tree is part of what runs")
        self.assertEqual(built["sha256"], variants.identity("strata-q4", built["binaries"]))

    def test_a_failed_build_raises_with_the_log_tail(self):
        self.use_script("llama", fails=True)
        with self.assertRaises(variants.VariantError) as caught:
            self.build()
        self.assertIsInstance(caught.exception, ValueError)
        message = str(caught.exception)
        self.assertIn("error: the linker failed", message)
        self.assertIn("compiling object 59", message)
        # The last 40 lines only: the script printed 61, the error line and the 39 before it are the tail.
        self.assertNotIn("compiling object 20\n", message)
        self.assertIn("compiling object 21\n", message)
        self.assertEqual(len([line for line in message.splitlines() if line.startswith("compiling object")]), 39)
        self.assertFalse(os.path.exists(os.path.join(variants.variant_dir("v1"), "VARIANT.json")))
        self.assertTrue(os.path.isfile(os.path.join(variants.variant_dir("v1"), "build.log")))

    def test_a_failed_rebuild_removes_the_old_record(self):
        self.use_script("llama")
        self.build()
        self.use_script("llama", fails=True)
        with self.assertRaises(variants.VariantError):
            self.build()
        with self.assertRaisesRegex(variants.VariantError, "no variant v1"):
            variants.load("v1")

    def test_a_build_that_leaves_no_binary_is_a_failure(self):
        calls = self.use_script("llama")
        # The script succeeds but does not write test-backend-ops: --tests is not honoured.
        with open(self.scripts["llama"], encoding="utf-8") as handle:
            text = handle.read().replace('put("bin/test-backend-ops", "test backend ops\\n")', "pass")
        with open(self.scripts["llama"], "w", encoding="utf-8") as handle:
            handle.write(text)
        with self.assertRaisesRegex(variants.VariantError, "test-backend-ops"):
            self.build(tests=True)
        self.assertEqual(len(self.calls(calls)), 1)

    def test_the_script_is_started_by_the_run_given(self):
        self.use_script("llama")
        seen = []

        def run(argv, **kwargs):
            seen.append((argv, kwargs))
            return subprocess.run(argv, **kwargs)

        built = self.build(run=run)
        self.assertEqual(len(seen), 1)
        argv, kwargs = seen[0]
        self.assertEqual(argv, built["build_argv"])
        self.assertEqual(sorted(kwargs), ["cwd", "stderr", "stdin", "stdout"])  # the call subprocess.run gets by default
        self.assertEqual((kwargs["cwd"], kwargs["stdin"], kwargs["stderr"]), (trees.REPO_ROOT, subprocess.DEVNULL, subprocess.STDOUT))
        self.assertEqual(variants.load("v1")["sha256"], built["sha256"])

    def test_a_run_that_fails_is_a_failed_build_and_its_other_exceptions_are_the_callers(self):
        self.use_script("llama")
        for exit_code in (1, 3):
            with self.subTest(exit_code=exit_code):
                with self.assertRaisesRegex(variants.VariantError, "failed .* exited %d" % exit_code):
                    self.build(run=lambda argv, **kwargs: subprocess.CompletedProcess(argv, exit_code))
        with self.assertRaisesRegex(variants.VariantError, "cannot run"):
            self.build(run=mock.Mock(side_effect=FileNotFoundError(2, "No such file")))
        with self.assertRaises(KeyboardInterrupt):
            self.build(run=mock.Mock(side_effect=KeyboardInterrupt()))
        self.assertFalse(os.path.exists(os.path.join(variants.variant_dir("v1"), "VARIANT.json")))

    def test_a_script_that_cannot_run_is_a_failure(self):
        self.use_script("llama")
        os.chmod(self.scripts["llama"], 0o644)
        with self.assertRaisesRegex(variants.VariantError, "cannot run"):
            self.build()

    def test_a_tree_that_is_gone_is_refused_before_building(self):
        calls = self.use_script("llama")
        tree = self.tree()
        tree["base_commit"] = "c" * 40
        with self.assertRaises(trees.TreeError):
            variants.build("llama", tree, "v1", "vulkan", False, root=self.root)
        self.assertFalse(os.path.exists(calls))

    def test_arguments_are_checked_before_building(self):
        calls = self.use_script("llama")
        self.use_script("strata")
        self.use_script("llama-next")
        cases = [("llama", self.tree("llama"), "v1", None, "flavour"), ("llama", self.tree("llama"), "v1", "cuda", "flavour"),
                 ("llama-next", self.tree("llama-next"), "v1", None, "flavour"), ("llama-next", self.tree("llama-next"), "v1", "cuda", "flavour"),
                 ("llama-next", self.tree("llama"), "v1", "vulkan", "family"),
                 ("strata", self.tree("strata"), "v1", "vulkan", "flavour"), ("llama", self.tree("strata"), "v1", "vulkan", "family"),
                 ("llama", self.tree("llama"), "V1", "vulkan", "variant id"), ("llama", self.tree("llama"), "-v", "vulkan", "variant id"),
                 ("llama", self.tree("llama"), "a/b", "vulkan", "variant id"), ("llama", self.tree("llama"), "", "vulkan", "variant id"),
                 ("nope", self.tree("llama"), "v1", None, "family")]
        for family, tree, variant_id, flavour, word in cases:
            with self.subTest(family=family, variant_id=variant_id, flavour=flavour):
                with self.assertRaisesRegex(variants.VariantError, word):
                    variants.build(family, tree, variant_id, flavour, False, root=self.root)
        self.assertFalse(os.path.exists(calls))


class VariantDirTest(VariantsBase):
    def test_a_code_jobs_variant_is_in_the_job(self):
        lab = os.path.join(self.cache, "firemine", "overgear", "lab")
        self.assertEqual(variants.variant_dir("c12"), os.path.join(lab, "code", "c12", "variant"))
        self.assertEqual(variants.variant_dir("fusion-2"), os.path.join(lab, "variants", "fusion-2", "variant"))
        self.assertEqual(variants.variant_dir("c"), os.path.join(lab, "variants", "c", "variant"))     # `c<N>` needs its number
        self.assertEqual(variants.variant_dir("c1.5"), os.path.join(lab, "variants", "c1.5", "variant"))
        self.assertEqual(variants.variant_dir("0.2.26-x"), os.path.join(lab, "variants", "0.2.26-x", "variant"))

    def test_a_tree_is_beside_the_variant_of_a_job_and_of_any_other(self):
        lab = os.path.join(self.cache, "firemine", "overgear", "lab")
        self.assertEqual(variants.tree_dir("c12"), os.path.join(lab, "code", "c12", "tree"))
        self.assertEqual(variants.tree_dir("fusion-2"), os.path.join(lab, "variants", "fusion-2", "tree"))
        for bad in ("", "C1", "a/b"):
            with self.subTest(bad=bad), self.assertRaises(variants.VariantError):
                variants.tree_dir(bad)

    def test_the_build_is_in_the_same_place_relative_to_its_tree_whichever_the_variant(self):
        """ccache hashes a compile with every path under its base directory made relative to the build directory (`-I../../tree/ggml/include`, the `# 1 "..."` lines of the
        preprocessed text): a base variant and a job's, built in two layouts, would never find each other's objects. Measured with a C file and `CCACHE_BASEDIR`: two trees
        beside a `variant/build` hit, a tree beside a `build` of the same depth does not."""
        seen = set()
        for variant_id in ("c12", "llama-vulkan-0123456789ab", "exam-base", "q4-0.2.33"):
            build = os.path.join(variants.variant_dir(variant_id), "build")
            seen.add(os.path.relpath(variants.tree_dir(variant_id), build))
        self.assertEqual(seen, {os.path.join("..", "..", "tree")})

    def test_an_id_that_is_not_one_is_refused(self):
        for bad in ("", "C1", "-a", ".a", "..", "a/b", "a b", "a\n", "é"):
            with self.subTest(bad=bad), self.assertRaises(variants.VariantError):
                variants.variant_dir(bad)

    def test_the_id_pattern(self):
        self.assertTrue(variants.VARIANT_ID.fullmatch("a1.b-c"))
        self.assertFalse(variants.VARIANT_ID.fullmatch("a_b"))


class IdentityTest(VariantsBase):
    def test_llama_identity_covers_the_libraries(self):
        self.use_script("llama")
        built = self.build()
        before = variants.identity("llama", built["binaries"])
        self.assertEqual(before, built["sha256"])
        bin_dir = os.path.dirname(built["binaries"]["server_bin"])
        # The server alone does not say which libraries it loads: changing only the backend library changes the identity.
        with open(os.path.join(bin_dir, "libggml-vulkan.so"), "a") as handle:
            handle.write("a changed kernel\n")
        after = variants.identity("llama", built["binaries"])
        self.assertNotEqual(after, before)
        # The identity is exactly the sorted `name\0sha256\n` lines of every regular file of the directory.
        names = sorted(name for name in os.listdir(bin_dir) if os.path.isfile(os.path.join(bin_dir, name)))
        self.assertEqual(names, ["libggml-vulkan.so", "libllama.so", "llama-server", "llama-tokenize"])
        lines = "".join(f"{name}\0{sha256(os.path.join(bin_dir, name))}\n" for name in names)
        self.assertEqual(after, hashlib.sha256(lines.encode()).hexdigest())

    def test_llama_identity_covers_the_executable_and_a_new_file(self):
        self.use_script("llama")
        built = self.build()
        bin_dir = os.path.dirname(built["binaries"]["server_bin"])
        seen = {variants.identity("llama", built["binaries"])}
        with open(os.path.join(bin_dir, "llama-server"), "a") as handle:
            handle.write("patched\n")
        seen.add(variants.identity("llama", built["binaries"]))
        with open(os.path.join(bin_dir, "libextra.so"), "w") as handle:
            handle.write("another library\n")
        seen.add(variants.identity("llama", built["binaries"]))
        os.mkdir(os.path.join(bin_dir, "subdir"))  # a directory is not a regular file
        seen.add(variants.identity("llama", built["binaries"]))
        self.assertEqual(len(seen), 3)

    def test_llama_identity_ignores_the_name_of_the_build_directory(self):
        # The same files in two directories are the same build: nothing of the path goes into the identity.
        self.use_script("llama")
        first = self.build()
        second = self.build(variant_id="v2")
        self.assertEqual(first["sha256"], second["sha256"])

    def test_strata_identity_is_the_engine_the_inkling_engine_and_the_servers_python(self):
        self.use_script("strata")
        built = self.build("strata")
        exe, inkling = built["binaries"]["exe"], built["binaries"]["inkling_exe"]
        server = variants.server_sha256(self.tree_dest)
        lines = f"exe\0{sha256(exe)}\ninkling_exe\0{sha256(inkling)}\nserver\0{server}\n"
        self.assertEqual(built["sha256"], hashlib.sha256(lines.encode()).hexdigest())
        seen = {built["sha256"]}
        for path in (exe, inkling, os.path.join(self.tree_dest, "terminal", "serve", "server_parts", "base.py")):
            with open(path, "a") as handle:
                handle.write("changed\n")
            seen.add(variants.identity("strata", built["binaries"]))
        self.assertEqual(len(seen), 4)
        # Without a server named (the launcher's pinned engine, which an arm hashes before it knows a tree) the identity is the engine's own sha256.
        self.assertEqual(variants.identity("strata", {"exe": exe}), sha256(exe))

    def test_two_variants_with_one_executable_and_another_server_are_two_engines(self):
        """qwen4-q8-1m/series/mtp-layer-1207: `q4-0.2.31` and `q4-0.2.31-mtp1207` ran one `strata` and the `server.py` of two trees (one commit, +3 -1 lines), and the
        record said `binary_sha256 3c0d682d...` for both."""
        self.use_script("strata-q4")
        first = self.build("strata-q4", variant_id="v1")
        other = os.path.join(self.root, "other-tree")
        shutil.copytree(self.tree_dest, other)
        self.write_file(other, "terminal/serve/server.py", "from serve.server_parts.base import MAX\nMTP_LAYER = 'the 12-07 layer'\n")
        git(other, "add", "-A")
        git(other, "commit", "-q", "-m", "a server that points --mtp at its own layer")
        second = variants.build("strata-q4", {**self.tree("strata-q4"), "dest": other, "base_commit": git(other, "rev-parse", "HEAD").strip()}, "v2", None, False, note=lambda text: None,
                                root=self.root)
        self.assertEqual(sha256(first["binaries"]["exe"]), sha256(second["binaries"]["exe"]), "one executable")
        self.assertNotEqual(first["sha256"], second["sha256"])

    def test_the_server_part_of_the_identity_is_the_digest_an_arm_records(self):
        """The record of an arm has `server_sha256` (`arms.server_sha256`): the identity of a variant holds that digest, so the two records agree on what the server was."""
        root = os.path.join(self.root, "a-tree")
        for name, text in (("terminal/serve/server.py", "import x\n"), ("terminal/serve/server_parts/base.py", "MAX = 1\n"), ("terminal/serve/test_server.py", "assert False\n"),
                           ("terminal/serve/notes.md", "not python\n"), ("terminal/serve/__pycache__/server.cpython-314.pyc.py", "cache\n"), ("terminal/tools/pack.py", "tools\n")):
            self.write_file(root, name, text)
        found = variants.server_sha256(root)
        self.assertRegex(found, "^[0-9a-f]{64}$")
        self.assertEqual(found, arms.server_sha256(types.SimpleNamespace(root=root)))
        self.write_file(root, "terminal/serve/test_server.py", "assert True\n")  # a test of the server, a document, a cache and the tools are not the server
        self.write_file(root, "terminal/serve/notes.md", "other words\n")
        self.write_file(root, "terminal/tools/pack.py", "other tools\n")
        self.assertEqual(variants.server_sha256(root), found)
        self.write_file(root, "terminal/serve/server_parts/base.py", "MAX = 2\n")
        self.assertNotEqual(variants.server_sha256(root), found)
        self.assertEqual(variants.server_sha256(root), arms.server_sha256(types.SimpleNamespace(root=root)))
        self.assertIsNone(variants.server_sha256(os.path.join(self.root, "no-such-tree")))
        self.assertIsNone(variants.server_sha256(self.root), "a tree with no terminal/serve")

    def test_an_unknown_family_or_no_engine_is_refused(self):
        with self.assertRaises(variants.VariantError):
            variants.identity("sdcpp", {"exe": "/x"})
        with self.assertRaises(variants.VariantError):
            variants.identity("strata", {"inkling_exe": "/x"})

    def test_a_server_with_no_python_around_it_has_no_identity(self):
        self.use_script("strata-q4")
        built = self.build("strata-q4")
        nothing = os.path.join(self.root, "nothing", "terminal", "serve", "server.py")
        with self.assertRaisesRegex(variants.VariantError, "no Python server"):
            variants.identity("strata-q4", {**built["binaries"], "server": nothing})


class LoadTest(VariantsBase):
    def test_load_returns_what_build_wrote(self):
        self.use_script("llama")
        built = self.build()
        self.assertEqual(variants.load("v1"), built)

    def test_a_code_jobs_variant_loads_from_its_job(self):
        self.use_script("llama")
        built = self.build(variant_id="c3", out_dir=variants.variant_dir("c3"))
        self.assertEqual(variants.load("c3"), built)
        self.assertTrue(os.path.isfile(os.path.join(self.cache, "firemine", "overgear", "lab", "code", "c3", "variant", "VARIANT.json")))

    def test_load_refuses_a_changed_variant(self):
        self.use_script("llama")
        built = self.build()
        with open(os.path.join(os.path.dirname(built["binaries"]["server_bin"]), "libllama.so"), "a") as handle:
            handle.write("edited after the build\n")
        with self.assertRaisesRegex(variants.VariantError, "variant v1 changed since it was built"):
            variants.load("v1")

    def test_load_refuses_a_variant_whose_binary_is_gone(self):
        self.use_script("strata-q4")
        built = self.build("strata-q4")
        os.unlink(built["binaries"]["exe"])
        with self.assertRaisesRegex(variants.VariantError, "variant v1 changed since it was built"):
            variants.load("v1")

    def test_load_refuses_a_strata_variant_whose_server_was_edited_after_the_build(self):
        """The reproduction of `repro/repro_identity.py` (report 13): the server.py of a tree edited after its record was written was measured under the old record."""
        for family in ("strata", "strata-q4"):
            with self.subTest(family=family):
                self.use_script(family)
                built = self.build(family, variant_id="v" + family[-2:])
                self.assertEqual(variants.load(built["id"]), built)
                server = built["binaries"]["server"]
                with open(server, "a") as handle:
                    handle.write("EDITED = True\n")
                with self.assertRaisesRegex(variants.VariantError, "changed since it was built"):
                    variants.load(built["id"])

    def test_the_servers_tests_a_bytecode_cache_and_a_document_of_the_tree_do_not_change_a_variant(self):
        self.use_script("strata-q4")
        built = self.build("strata-q4")
        serve = os.path.join(self.tree_dest, "terminal", "serve")
        for name, text in (("test_server.py", "assert False\n"), ("__pycache__/server.cpython-314.pyc.py", "cache\n"), ("notes.md", "words\n")):
            self.write_file(serve, name, text)
        self.assertEqual(variants.load("v1"), built)

    def test_load_refuses_the_record_of_a_strata_variant_that_names_no_server(self):
        """`q4-0.2.31` and `q4-0.2.31-mtp1207` of the real lab are such records: the executable alone, and a hand-made `build_argv` null."""
        self.use_script("strata-q4")
        built = self.build("strata-q4")
        old = {**built, "binaries": {"exe": built["binaries"]["exe"]}, "sha256": sha256(built["binaries"]["exe"])}
        with open(os.path.join(variants.variant_dir("v1"), "VARIANT.json"), "w", encoding="utf-8") as handle:
            json.dump(old, handle)
        with self.assertRaisesRegex(variants.VariantError, "does not name its server.*build it again"):
            variants.load("v1")

    def test_load_refuses_an_unknown_variant(self):
        with self.assertRaisesRegex(variants.VariantError, "no variant v9"):
            variants.load("v9")

    def test_load_refuses_a_record_of_another_id_or_a_broken_one(self):
        self.use_script("llama")
        built = self.build()
        path = os.path.join(variants.variant_dir("v1"), "VARIANT.json")
        for broken in ({**built, "id": "v2"}, {key: value for key, value in built.items() if key != "binaries"},
                       {**built, "binaries": {"exe": "/x"}}, {**built, "family": "llama-next", "binaries": {"exe": "/x"}}, {**built, "family": "nope"},
                       {**built, "family": ["llama"]}, [1, 2]):
            with self.subTest(broken=str(broken)[:40]):
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(broken, handle)
                with self.assertRaises(variants.VariantError):
                    variants.load("v1")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        with self.assertRaises(variants.VariantError):
            variants.load("v1")


class OwnVariantTest(VariantsBase):
    """The variant of a tree of firemine itself. Nothing is compiled: its build is the repository's own `selfcheck compile`, for which the tests put a stand-in, and its identity is the commit and the change."""

    def setUp(self):
        super().setUp()
        self.ran = []

    def own(self, code=0, flavour=None):
        def run(argv, **kwargs):
            self.ran.append((argv, {key: value for key, value in kwargs.items() if key == "cwd"}))
            kwargs["stdout"].write(b"tests.overgear.test_a: failed\n" if code else b"0 modules failed\n")
            return types.SimpleNamespace(returncode=code)
        self.own_tree = {"family": trees.OWN, "pin": self.base, "patches": [], "base_commit": self.base, "dest": self.tree_dest, "source": trees.REPO_ROOT, "patch_dir": None}
        return variants.build(trees.OWN, self.own_tree, "c7", flavour, True, note=lambda text: None, root=self.root, run=run)

    def test_an_own_tree_is_built_by_the_repositorys_own_selfcheck(self):
        self.write_file(self.tree_dest, "src/core.c", "int two(void);\n")
        built = self.own()
        out = os.path.join(variants.variant_dir("c7"), "build")
        argv = [sys.executable, "-m", "overgear.selfcheck", "compile", "--tree", self.tree_dest, "--commit", self.base, "--out", out]
        self.assertEqual(self.ran, [(argv, {"cwd": trees.REPO_ROOT})])  # run from the repository: its `selfcheck` judges the tree, never the tree's own
        self.assertEqual((built["family"], built["flavour"], built["tree"], built["build_argv"]), ("firemine", None, self.own_tree, argv))
        self.assertEqual(built["binaries"], {"tree": self.tree_dest, "commit": self.base})
        self.assertEqual(built["sha256"], hashlib.sha256((self.base + "\0" + trees.diff(self.tree_dest, self.base)).encode()).hexdigest())
        self.assertEqual(variants.load("c7"), built)
        with self.assertRaisesRegex(variants.VariantError, "a firemine variant has no flavour"):
            self.own(flavour="vulkan")

    def test_an_own_tree_that_does_not_compile_is_a_failed_build_with_what_was_said(self):
        with self.assertRaises(variants.VariantError) as raised:
            self.own(code=1)
        self.assertRegex(str(raised.exception), r"^the build of variant c7 failed \(selfcheck exited 1\); the last 40 lines of .*build\.log:\ntests\.overgear\.test_a: failed$")
        with self.assertRaisesRegex(variants.VariantError, "no variant c7"):
            variants.load("c7")

    def test_an_own_variant_that_was_edited_after_its_build_is_refused(self):
        built = self.own()
        self.assertEqual(variants.load("c7"), built)
        core = os.path.join(self.tree_dest, "src", "core.c")
        with open(core, encoding="utf-8") as handle:
            before = handle.read()
        self.write_file(self.tree_dest, "src/core.c", "int edited(void);\n")
        with self.assertRaisesRegex(variants.VariantError, "variant c7 changed since it was built"):
            variants.load("c7")
        self.write_file(self.tree_dest, "src/core.c", before)
        self.assertEqual(variants.load("c7"), built)
        self.write_file(self.tree_dest, "src/new.c", "int new(void);\n")  # a file that was not there
        with self.assertRaisesRegex(variants.VariantError, "variant c7 changed since it was built"):
            variants.load("c7")
        shutil.rmtree(self.tree_dest)
        with self.assertRaisesRegex(variants.VariantError, "variant c7 changed since it was built"):
            variants.load("c7")

    def test_a_record_that_names_no_tree_or_no_commit_is_refused(self):
        built = self.own()
        path = os.path.join(variants.variant_dir("c7"), "VARIANT.json")
        for binaries in ({"tree": self.tree_dest}, {"commit": self.base}, {"tree": self.tree_dest, "commit": None}, {"exe": "/x"}):
            with self.subTest(binaries=binaries):
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump({**built, "binaries": binaries}, handle)
                with self.assertRaisesRegex(variants.VariantError, "does not describe a built 'firemine' variant"):
                    variants.load("c7")


class CacheTest(VariantsBase):
    """What ccache did in a build: the script's own log (`CCACHE_STATSLOG`), in the record of the variant, so that a cache that stops hitting is seen."""

    LOG = ("# ../../tree/src/a.c\ncache_miss\ndirect_cache_miss\nlocal_storage_miss\npreprocessed_cache_miss\n"
           "# ../../tree/src/b.c\ndirect_cache_hit\nlocal_storage_hit\n"
           "# ../../tree/src/c.c\npreprocessed_cache_hit\nlocal_storage_hit\n"
           "# ../../tree/src/d.c\ndirect_cache_hit\nlocal_storage_hit\n"
           "# link\ncalled_for_link\n")

    def test_the_log_is_counted_by_compile(self):
        path = os.path.join(self.root, "ccache.log")
        self.write_file(self.root, "ccache.log", self.LOG)
        self.assertEqual(variants.cache_counts(path), {"hits": 3, "misses": 1, "other": 1})
        self.write_file(self.root, "ccache.log", "")
        self.assertEqual(variants.cache_counts(path), {"hits": 0, "misses": 0, "other": 0}, "ccache ran and compiled nothing")
        self.assertIsNone(variants.cache_counts(os.path.join(self.root, "no-log")), "no ccache, or no log: not the same as nothing hit")

    def test_a_build_records_what_its_script_logged_and_says_it(self):
        self.use_script("llama", ccache_log=self.LOG)
        built = self.build()
        self.assertEqual(built["cache"], {"hits": 3, "misses": 1, "other": 1})
        self.assertEqual(variants.load("v1")["cache"], built["cache"])
        self.assertTrue(any("ccache 3 hits and 1 misses" in note for note in self.notes), self.notes)

    def test_a_build_with_no_log_says_so(self):
        self.use_script("llama")
        built = self.build()
        self.assertIsNone(built["cache"])
        self.assertTrue(any("no ccache log" in note for note in self.notes), self.notes)

    def test_a_second_build_into_the_same_directory_has_its_own_counts(self):
        """The script empties the log when it starts (the fake writes the whole log each time): the record is of the build that was just made."""
        self.use_script("llama", ccache_log=self.LOG)
        self.build()
        self.use_script("llama", ccache_log="# ../../tree/src/a.c\ndirect_cache_hit\n")
        self.assertEqual(self.build()["cache"], {"hits": 1, "misses": 0, "other": 0})


class PinnedStampTest(unittest.TestCase):
    """The launcher's own build is the engine an arm runs when it names no variant, and nothing but the stamp its script wrote says what it was built from."""

    PIN = "a" * 40

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = os.path.realpath(scratch.name)
        self.scripts = os.path.join(self.root, "scripts")
        self.patches = os.path.join(self.scripts, "fake-patches")
        os.makedirs(self.patches)
        self.write(self.patches, "0001-first.patch", "first\n")
        for family, name in (("llama", "build-llama.sh"), ("strata-q4", "build-strata-q4.sh"), ("strata", "build-strata.sh")):
            self.write(self.scripts, name, f"#!/usr/bin/env bash\nPIN={self.PIN}   # tag b100\nUPSTREAM=file:///x\n")
            patcher = mock.patch.dict(trees.FAMILIES, {family: trees.Family(family, os.path.join(self.root, "checkout"), os.path.join(self.scripts, name), self.patches)})
            patcher.start()
            self.addCleanup(patcher.stop)
        # What the build scripts leave: llama.cpp's bin/ and Strata's executables, the stamp beside them and newer than every one.
        self.llama = os.path.join(self.root, "build-llama", "hip")
        self.q4 = os.path.join(self.root, "build-strata-q4")
        self.strata = os.path.join(self.root, "build-strata")
        for path in ("build-llama/hip/bin/llama-server", "build-llama/hip/bin/libllama.so", "build-strata-q4/strata", "build-strata/strata", "build-strata/src/inkling2/strata-inkling"):
            self.write(self.root, path, "binary\n")
            os.utime(os.path.join(self.root, path), (1000, 1000))
        self.stamp_for("llama", self.llama)
        self.stamp_for("strata-q4", self.q4)
        self.stamp_for("strata", self.strata)

    @staticmethod
    def write(directory, name, text):
        path = os.path.join(directory, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def stamp_for(self, family, directory, **changes):
        """The stamp that the script of `family` leaves in `directory` after a build, with `changes`; a time later than the binaries'."""
        found = build_stamp.stamp(trees.FAMILIES[family].build_script, trees.FAMILIES[family].patch_dir, None, (), now="2026-12-19T00:00:00+01:00")
        self.write(directory, "build-stamp.json", json.dumps({**found, **changes}, indent=2) + "\n")
        os.utime(os.path.join(directory, "build-stamp.json"), (2000, 2000))

    def hip(self):
        return os.path.join(self.llama, "bin", "llama-server")

    def test_a_build_that_its_script_stamped_with_the_pin_and_the_patches_of_the_repository_is_provable(self):
        found = variants.pinned_stamp("llama-hip", self.hip())
        self.assertEqual((found["pin"], found["since"]), (self.PIN, "2026-12-19T00:00:00+01:00"))
        self.assertEqual(variants.pinned_stamp("strata-q4", os.path.join(self.q4, "strata"))["pin"], self.PIN)
        self.assertEqual(variants.pinned_stamp("strata", os.path.join(self.strata, "strata"))["pin"], self.PIN)
        self.assertEqual(variants.pinned_stamp("strata-inkling", os.path.join(self.strata, "src", "inkling2", "strata-inkling"))["pin"], self.PIN,
                         "strata-inkling is built by the script of strata, beside the stamp of its executable")

    def test_a_build_with_no_stamp_is_refused_with_the_command_that_builds_it(self):
        """build-llama/{hip,vulkan}, build-strata and build-strata-q4 of this machine have none: they were built before the scripts wrote one."""
        os.unlink(os.path.join(self.llama, "build-stamp.json"))
        with self.assertRaisesRegex(variants.VariantError, r"no build stamp.*run scripts/build-llama\.sh --backend hip"):
            variants.pinned_stamp("llama-hip", self.hip())
        os.unlink(os.path.join(self.q4, "build-stamp.json"))
        with self.assertRaisesRegex(variants.VariantError, r"no build stamp.*run scripts/build-strata-q4\.sh$"):
            variants.pinned_stamp("strata-q4", os.path.join(self.q4, "strata"))

    def test_a_stamp_that_is_not_one_is_refused(self):
        for text in ("{not json", "[]", json.dumps({"pin": self.PIN}), json.dumps({"pin": "abc", "patches": "a" * 64, "script": "b" * 64, "tools": {}, "since": "x"}),
                     json.dumps({"pin": self.PIN, "patches": "a" * 64, "script": 1, "tools": {}, "since": "x"})):
            with self.subTest(text=text[:30]):
                self.write(self.llama, "build-stamp.json", text)
                os.utime(os.path.join(self.llama, "build-stamp.json"), (2000, 2000))
                with self.assertRaisesRegex(variants.VariantError, "not a build stamp|no build stamp"):
                    variants.pinned_stamp("llama-hip", self.hip())

    def test_a_build_with_a_file_newer_than_its_stamp_was_made_again_by_hand(self):
        for family, path in (("llama-hip", os.path.join(self.llama, "bin", "libllama.so")), ("strata-q4", os.path.join(self.q4, "strata"))):
            with self.subTest(engine=family):
                os.utime(path, (3000, 3000))
                executable = self.hip() if family == "llama-hip" else path
                with self.assertRaisesRegex(variants.VariantError, "made again after the script stamped it"):
                    variants.pinned_stamp(family, executable)

    def test_a_build_of_another_pin_than_the_script_pins_now_is_refused(self):
        self.stamp_for("llama", self.llama, pin="b" * 40)
        with self.assertRaisesRegex(variants.VariantError, f"built at {'b' * 12}, and build-llama.sh pins {self.PIN[:12]} now; run scripts/build-llama.sh --backend hip"):
            variants.pinned_stamp("llama-hip", self.hip())
        # a bump moved the script's pin after the build
        self.write(self.scripts, "build-strata-q4.sh", f"#!/usr/bin/env bash\nPIN={'c' * 40}\nUPSTREAM=file:///x\n")
        with self.assertRaisesRegex(variants.VariantError, "pins cccccccccccc now"):
            variants.pinned_stamp("strata-q4", os.path.join(self.q4, "strata"))

    def test_a_build_of_other_patches_than_the_directory_holds_now_is_refused(self):
        self.write(self.patches, "0001-first.patch", "first, edited\n")
        with self.assertRaisesRegex(variants.VariantError, "other patches than fake-patches holds now"):
            variants.pinned_stamp("llama-hip", self.hip())
        self.write(self.patches, "0001-first.patch", "first\n")
        variants.pinned_stamp("llama-hip", self.hip())
        self.write(self.patches, "0002-second.patch", "second\n")   # a patch adopted by hand and not built
        with self.assertRaisesRegex(variants.VariantError, "other patches"):
            variants.pinned_stamp("llama-hip", self.hip())

    def test_a_comment_of_the_script_or_another_tool_version_does_not_make_the_build_unprovable(self):
        self.write(self.scripts, "build-llama.sh", f"#!/usr/bin/env bash\n# a new comment\nPIN={self.PIN}   # tag b101\nUPSTREAM=file:///x\n")
        self.stamp_for("llama", self.llama, tools={"cmake": "cmake version 4.4.3"})
        variants.pinned_stamp("llama-hip", self.hip())

    def test_an_engine_that_no_script_builds_is_refused(self):
        with self.assertRaisesRegex(variants.VariantError, "not an engine that a build script"):
            variants.pinned_stamp("sdcpp", "/x/sd")


if __name__ == "__main__":
    unittest.main()
