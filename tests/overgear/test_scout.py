"""overgear.scout: the mirrors of the upstreams and the list of the commits since the pin.

No network and nothing of ~/.cache/firemine: the "upstream" is a repository in a temporary directory, the build script of the fake family
(named `llama`, so that the architectures of the registered models count) has `UPSTREAM=file://<that repository>`, and the lab, the checkout of
the family, its patch directory and the scout's tables are temporary too. The history after the pin holds one commit of every kind the scout
has a rule for: a Vulkan change that applies, one that touches the hunk of a firemine patch, a docs-only commit, a commit whose subject is a
skipped one, a commit that touches only skipped files of a watched directory, two merges (one brings a watched file, one only a skipped one and a document), a commit of too many files, one of too many lines, a
commit and its revert (written as `git revert` writes it) and another and its revert (written as GitHub's button does), a model file, and a
file of a glob with a star."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from firemine.registry import Registry
from overgear import arms, batch, checks, cli, code, drivers, paths, scout, trees
from overgear.campaign import Campaign

from tests.launcher import fixtures

from .test_arms import CONTEXT as MACHINE_CONTEXT
from .test_phases import PhasesBase

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GIT_ENV = dict(os.environ, LC_ALL="C", GIT_AUTHOR_NAME="test", GIT_AUTHOR_EMAIL="test@localhost", GIT_COMMITTER_NAME="test",
               GIT_COMMITTER_EMAIL="test@localhost", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null")
VULKAN = "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
CUDA = "ggml/src/ggml-cuda/mmq.cu"
REGISTRY_CPP = "ggml/src/ggml-backend-reg.cpp"
MODEL = "src/models/qwen35.cpp"
LINES = "".join(f"line {number}\n" for number in range(1, 31))
BASE_FILES = {VULKAN: LINES, CUDA: LINES, REGISTRY_CPP: LINES, MODEL: LINES, "src/models/other.cpp": LINES, "docs/backend.md": "docs\n",
              "README.md": "readme\n", "tools/server/server.cpp": LINES, "CLAUDE.md": "upstream rules for agents\n", "src/AGENTS.md": "more rules\n"}
PATCH = "0001-the-patch-of-firemine.patch"
TABLE = {"branch": "master",
         "paths": ["ggml/src/ggml-vulkan/**", "ggml/src/ggml-cuda/**", "ggml/src/ggml-backend*.cpp"],
         "skip_paths": ["docs/**", "**/*.md"],
         "skip_subjects": ["^(docs|ci|readme)\\b"],
         "max_files": 5, "max_lines": 50,
         "checks": [{"name": "differs", "argv": ["sh", "-c", "! diff -rq {bin} {base_bin} >/dev/null"], "took_effect": True}],
         "not_built": {"vulkan": ["ggml/src/ggml-cuda/**"], "hip": ["ggml/src/ggml-vulkan/**"]},
         "check_paths": {}, "after_faster": [],
         "drafter_paths": [], "about": {"MUL_MAT": ["matmul", "mul_mm"]},
         "workloads": ["u2"]}


def git(cwd, *args, check=True, text=None):
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, env=GIT_ENV, input=text)
    if check and done.returncode:
        raise AssertionError(f"git {' '.join(args)} in {cwd}: {done.stderr}")
    return done.stdout


def write(root, name, text):
    path = os.path.join(root, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def read(root, name):
    with open(os.path.join(root, name), encoding="utf-8") as handle:
        return handle.read()


def git_ok(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, env=GIT_ENV).returncode == 0


def with_line(text, number, new):
    lines = text.splitlines(keepends=True)
    lines[number - 1] = new + "\n"
    return "".join(lines)


class ScoutBase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = os.path.realpath(scratch.name)
        self.up = os.path.join(self.scratch, "up")
        self.checkout = os.path.join(self.scratch, "cache", "firemine", "llama.cpp-upstream")
        self.patch_dir = os.path.join(self.scratch, "scripts", "fake-patches")
        self.script = os.path.join(self.scratch, "scripts", "build-fake.sh")
        self.tables = os.path.join(self.scratch, "tables")
        self.data_dir = os.path.join(self.scratch, "data")  # the launcher's data directory of the tests: its registry holds the models of a test
        self.lab = os.path.join(self.scratch, "lab")
        self.notes: list[str] = []
        git(self.scratch, "init", "-q", "-b", "master", self.up)
        git(self.up, "config", "uploadpack.allowFilter", "true")  # what GitHub allows: a blobless clone and the blobs asked for by id
        git(self.up, "config", "uploadpack.allowAnySHA1InWant", "true")
        for name, text in BASE_FILES.items():
            write(self.up, name, text)
        self.pin = self.commit("base")
        # Firemine's patch: it changes line 10 of the Vulkan file, so that an upstream change of that line conflicts with it.
        write(self.up, VULKAN, with_line(LINES, 10, "line 10 patched by firemine"))
        write(self.scratch, f"scripts/fake-patches/{PATCH}", git(self.up, "diff"))
        git(self.up, "checkout", "-q", "--", ".")
        # Like the real checkout: at the pin, the patch applied and not committed.
        git(self.scratch, "clone", "-q", self.up, self.checkout)
        git(self.checkout, "apply", os.path.join(self.patch_dir, PATCH))
        self.write_script(f"file://{self.up}")
        family = trees.Family("llama", self.checkout, self.script, self.patch_dir)
        self.start_patch(trees, "FAMILIES", {"llama": family})
        self.start_patch(scout, "TABLES_DIR", self.tables)
        self.start_patch(scout.firemine_config, "load", lambda: {"data_dir": self.data_dir})  # never the user's configuration
        patcher = mock.patch.object(paths, "lab_root", return_value=self.lab)  # the lab of the tests: trees are made only inside it
        patcher.start()
        self.addCleanup(patcher.stop)
        self.write_table(TABLE)
        self.history()

    def start_patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_script(self, url):
        write(self.scratch, "scripts/build-fake.sh", f"#!/usr/bin/env bash\nPIN={self.pin}   # tag fake-1\nUPSTREAM={url}\n")

    def write_table(self, table, family="llama"):
        os.makedirs(self.tables, exist_ok=True)
        write(self.tables, f"{family}.json", json.dumps(table, indent=2) + "\n")

    def commit(self, subject, changes=None, body=None):
        """A commit of upstream: `changes` is a dict path -> new text (None deletes). Returns its id."""
        for name, text in (changes or {}).items():
            if text is None:
                os.remove(os.path.join(self.up, name))
            else:
                write(self.up, name, text)
        git(self.up, "add", "-A")
        git(self.up, "commit", "-q", "-m", subject, *(["-m", body] if body else []))
        return git(self.up, "rev-parse", "HEAD").strip()

    def history(self):
        """The commits after the pin, oldest first, by name."""
        self.c = {}
        c = self.c
        c["clean"] = self.commit("vulkan: tune the tile of the matmul", {VULKAN: with_line(LINES, 25, "line 25 tuned")})
        c["docs"] = self.commit("explain the backends", {"docs/backend.md": "docs, longer\n", "README.md": "readme, longer\n",
                                                          "tools/server/server.cpp": with_line(LINES, 2, "server")})
        c["ci"] = self.commit("ci: run the vulkan tests", {CUDA: with_line(LINES, 3, "line 3 ci")})
        c["skipped"] = self.commit("vulkan: describe the shaders", {"ggml/src/ggml-vulkan/README.md": "shaders\n"})
        c["conflict"] = self.commit("vulkan: use a wider mat-vec", {VULKAN: with_line(LINES, 10, "line 10 wider")})
        git(self.up, "checkout", "-q", "-b", "side")
        self.commit("cuda: a side commit", {"ggml/src/ggml-cuda/side.cu": "side\n"})
        git(self.up, "checkout", "-q", "master")
        git(self.up, "merge", "--no-ff", "-q", "side", "-m", "Merge pull request #1 from side")
        c["merge"] = git(self.up, "rev-parse", "HEAD").strip()
        git(self.up, "checkout", "-q", "-b", "side2")
        self.commit("docs: a second side commit", {"docs/backend.md": "docs, side\n", "ggml/src/ggml-vulkan/NOTES.md": "notes\n"})
        git(self.up, "checkout", "-q", "master")
        git(self.up, "merge", "--no-ff", "-q", "side2", "-m", "Merge pull request #2 from side2")
        c["merge2"] = git(self.up, "rev-parse", "HEAD").strip()
        c["files"] = self.commit("cuda: rework every kernel", {f"ggml/src/ggml-cuda/k{n}.cu": f"kernel {n}\n" for n in range(1, 7)})
        c["lines"] = self.commit("cuda: a long new kernel", {"ggml/src/ggml-cuda/long.cu": "".join(f"row {n}\n" for n in range(60))})
        c["reverted"] = self.commit("vulkan: speed up the copy", {CUDA: with_line(LINES, 20, "line 20 faster")})
        git(self.up, "revert", "--no-edit", c["reverted"])
        c["revert"] = git(self.up, "rev-parse", "HEAD").strip()
        c["reverted2"] = self.commit("cuda: faster softmax (#12)", {CUDA: with_line(LINES, 21, "line 21 faster")})
        git(self.up, "revert", "--no-commit", c["reverted2"])
        git(self.up, "commit", "-q", "-m", 'Revert "cuda: faster softmax (#12)" (#13)', "-m", "Reverts example/repo#12")
        c["revert2"] = git(self.up, "rev-parse", "HEAD").strip()
        c["model"] = self.commit("qwen35: fuse the gate", {MODEL: with_line(LINES, 4, "line 4 fused")})
        c["last"] = self.commit("ggml : make the backend registry thread safe", {REGISTRY_CPP: with_line(LINES, 2, "line 2 locked")})
        self.head = c["last"]

    def mirror(self):
        return scout.mirror("llama", note=self.notes.append)

    def candidates(self, **extra):
        table = scout.table("llama")
        return scout.candidates("llama", self.mirror(), table, self.pin, **extra)

    def make_tree(self, name="tree"):
        return trees.make_tree("llama", os.path.join(self.lab, "code", name), [PATCH])


class LlamaFamiliesTest(ScoutBase):
    """The llama.cpp families (`llama`, `llama-next`, `llama-fm`) have one upstream, so one mirror, and each watches the files of the architectures of the registry."""

    def setUp(self):
        super().setUp()
        self.start_patch(trees, "FAMILIES", {"llama": trees.FAMILIES["llama"], "llama-next": trees.Family("llama-next", self.checkout, self.script, self.patch_dir, "llama"),
                                              "llama-fm": trees.Family("llama-fm", self.checkout, self.script, self.patch_dir, "llama"),
                                              "strata": trees.Family("strata", self.checkout, self.script, self.patch_dir)})
        for family in ("llama-next", "llama-fm"):
            self.write_table(TABLE, family)

    def test_the_mirror_of_the_other_two_is_the_mirror_of_llama(self):
        self.assertEqual({scout.mirror_path(family) for family in ("llama-next", "llama-fm")}, {scout.mirror_path("llama")})
        self.assertEqual(scout.mirror_path("llama"), os.path.join(self.lab, "upstream", "llama.git"))
        self.assertEqual(scout.mirror_path("strata"), os.path.join(self.lab, "upstream", "strata.git"))
        self.assertEqual(scout.mirror("llama-next", note=self.notes.append), scout.mirror_path("llama"))
        self.assertEqual(scout.change("llama-next", self.c["clean"]), scout.change("llama", self.c["clean"]))

    def test_the_files_of_the_model_architectures_are_watched_for_every_llama_family_and_not_for_strata(self):
        mirror = scout.mirror("llama", note=self.notes.append)
        table = scout.table("llama")
        for family in trees.LLAMA_FAMILIES:
            with self.subTest(family=family):
                self.assertEqual(scout.watched(family, mirror, table, self.pin, ["qwen35"]), table["paths"] + [MODEL])
        self.assertEqual(scout.watched("strata", mirror, table, self.pin, ["qwen35"]), table["paths"])


class TableTest(ScoutBase):
    def test_the_shipped_tables_are_the_calls_of_the_plan(self):
        self.start_patch(scout, "TABLES_DIR", os.path.join(REPO, "overgear", "scout"))
        skip = ["docs/**", "**/*.md", ".github/**", "ci/**", "examples/**", "tests/**"]  # the tests count in no cap and make no candidate: test-backend-ops is built by every build
        llama = scout.table("llama")
        self.assertEqual(sorted(llama), sorted(scout.TABLE_KEYS))
        self.assertEqual({key: llama[key] for key in ("branch", "paths", "skip_paths", "skip_subjects", "max_files", "max_lines")},
                         {"branch": "master",
                          "paths": ["ggml/src/ggml-vulkan/**", "ggml/src/ggml-cuda/**", "ggml/src/ggml.c", "ggml/src/ggml-backend*.cpp",
                                    # the CPU backend, the mmap and the loader: the host experts of a disk-backed model run there
                                    "ggml/src/ggml-cpu/**", "src/llama-graph.cpp", "src/llama-context.cpp", "src/llama-kv-cache*.cpp",
                                    "src/llama-memory*.cpp", "src/llama-mmap.cpp", "src/llama-model-loader.cpp", "common/speculative*.cpp",
                                    # what the expert cache, the loader's placement, the allocator, the batches and the server's contexts do (the MoE cache of the installed
                                    # Nemo is src/llama-moe-cache.cpp; ggml's allocator and public headers are every backend's)
                                    "src/llama-moe-cache*.cpp", "src/llama-model.cpp", "src/llama.cpp", "src/llama-batch.cpp", "ggml/src/ggml-alloc.c", "ggml/include/**",
                                    "tools/server/server-context.cpp"],
                          "skip_paths": skip, "skip_subjects": ["^(docs|ci|readme)\\b", "\\bwebui\\b", "^(mtmd, )?models?\\s*:\\s*(support|add)\\b"],
                          "max_files": 30, "max_lines": 1500})
        products = ["mul_mm", "mul_mat(?!_vec|_id)", "matmul", "coopmat", "\\bmmq\\b"]
        for family in ("llama", "llama-next"):
            self.assertEqual(scout.table(family)["about"], {"MUL_MAT": products, "MUL_MAT_ID": [*products, "mul_mat_id"], "FLASH_ATTN_EXT": ["flash_attn", "\\bFA\\b"]})
        for family in ("strata", "strata-q4", "strata-nemochonk"):
            self.assertEqual(scout.table(family)["about"], {})
        for family in ("strata", "strata-q4"):
            with self.subTest(family=family):
                table = scout.table(family)
                self.assertEqual(sorted(table), sorted(scout.TABLE_KEYS))
                # engine/include holds the headers the kernels and the options are written in (`gfx11_extra.hpp`, `rdna23_opt.hpp`); the programs that test the engine are no candidates
                self.assertEqual((table["branch"], table["paths"], table["skip_paths"]),
                                 ("main", ["engine/src/**", "terminal/serve/**", "engine/include/**"],
                                  ["docs/**", "**/*.md", "engine/src/**/*_test.cpp", "engine/src/**/*parity*.cpp", "engine/tests/**", "terminal/serve/test_*.py",
                                   "terminal/serve/fixtures/**"]))
        # the proof that the change reached the compiled code (`overgear.reach`): `differs` was true of any two builds (the libraries hold the path they were built in) and is in no table
        reaches = {"name": "reaches-build", "argv": ["python3", "-m", "overgear.reach", "{build}", "{bin}", "{base_bin}"], "took_effect": True, "base_exit": 3, "timeout_s": 900,
                   "env": {"PYTHONPATH": "{repo}"}}
        # the backend by its name; the card and the queue are the runner's to say (`checks._build_env`)
        # `test-backend-ops` passes vacuously when no device matches `-b`: the output must say that the device was tested and agreed (`Backend Vulkan0: ... OK`)
        backend_ops = {"name": "backend-ops", "argv": ["{bin}/test-backend-ops", "test", "-b", "Vulkan0"], "gpu": True,
                       "timeout_s": 3600, "expect": {"exit": 0, "stdout_matches": "Backend Vulkan0: .*OK"}}
        # the parity tests that cover the change (`engines/strata/bench/ctest_cover.py`, as hip-fewer-launches runs it): the programs that pass on the unchanged base are its floor
        # (`--always`: not the whole suite of a build with tests, whose `Not Run` lines and missing executables fail on the base; `gr_parity` only on strata-q4's pin (v0.2.31): on
        # strata's v0.2.23 it fails in its STRATA_QFUSE cases), and the tests that name what the diff touches come on top of them. A scouted commit is a change like a session's.
        def parity(*always):
            return {"name": "parity", "gpu": True, "timeout_s": 3600, "sources": ["engines/strata/bench/ctest_cover.py"], "expect": {"exit": 0, "stdout_matches": "^parity: [1-9][0-9]* tests passed$"},
                    "argv": ["python3", "-I", "{repo}/engines/strata/bench/ctest_cover.py", "--build", "{build}", "--tree", "{tree}", "--diff", "{diff}", "--kernels", "{kernels}",
                             "--base-build", "{base_bin}", *always]}
        self.assertEqual(llama["checks"], [reaches, backend_ops])
        self.assertEqual(scout.table("strata")["checks"], [reaches, parity("--always", "^(gdn_parity|gdn_parity_split|qsa_parity|native_expert_parity_new_.*)$")])
        self.assertEqual(scout.table("strata-q4")["checks"], [reaches, parity()])  # the program's own floor is strata-q4's four programs
        for family in sorted(trees.FAMILIES):
            self.assertNotIn("differs", [check["name"] for check in scout.table(family)["checks"]], family)
        for family in (*trees.LLAMA_FAMILIES, "strata", "strata-q4"):
            self.assertEqual(scout.table(family)["workloads"], ["u2", "u5", "w4"])
        # test-backend-ops tests ggml's operators on the card: a commit that changes `src/` alone cannot change what it says (four minutes of the GPU for each such job, a third of a night's)
        for family in trees.LLAMA_FAMILIES:
            self.assertEqual(scout.table(family)["check_paths"], {"backend-ops": ["ggml/**"]})
        for family in ("strata", "strata-q4"):
            self.assertEqual(scout.table(family)["check_paths"], {})
        # the operator test waits for a series that says faster (91 minutes of the card for the 16 jobs of b3, b11 and b13, which all passed it); Strata's parity tests run first
        for family in trees.FAMILIES:
            self.assertEqual(scout.table(family)["after_faster"], ["backend-ops"] if family in trees.LLAMA_FAMILIES else [], family)
        # the files only the drafter reads: llama.cpp's speculative decoding; Strata's own are not named here (its source is fetched, not stored), so a Strata commit keeps its numerics
        for family, drafter in (*((family, ["common/speculative*.cpp"]) for family in trees.LLAMA_FAMILIES), ("strata", []), ("strata-q4", []), ("strata-nemochonk", [])):
            self.assertEqual(scout.table(family)["drafter_paths"], drafter, family)
        # llama.cpp at the newer release is judged by the same table: it is the same upstream, and its Vulkan check names the same device
        for key in ("branch", "paths", "skip_paths", "skip_subjects", "max_files", "max_lines", "not_built", "checks", "after_faster"):
            for family in ("llama-next", "llama-fm"):
                self.assertEqual(scout.table(family)[key], llama[key], (family, key))
        # what each llama.cpp build compiles: the other backends' directories at the pin are not (ggml-cuda is built by HIP, which compiles it and ggml-hip)
        others = [f"ggml/src/ggml-{name}/**" for name in ("blas", "cann", "et", "hexagon", "hrx", "metal", "musa", "opencl", "openvino", "rpc", "sycl", "virtgpu",
                                                         "webgpu", "zdnn", "zendnn")]
        # the CPU code of the other machines (arm, riscv, s390x, power, loongarch, wasm, the Arm and SpacemiT kernels) is compiled by no build here: a commit of s390x quantization kernels
        # was a job for the night
        cpus = [f"ggml/src/ggml-cpu/arch/{name}/**" for name in ("arm", "loongarch", "powerpc", "riscv", "s390", "wasm")] + ["ggml/src/ggml-cpu/kleidiai/**", "ggml/src/ggml-cpu/spacemit/**"]
        self.assertEqual(llama["not_built"], {"vulkan": sorted(others + cpus + ["ggml/src/ggml-cuda/**", "ggml/src/ggml-hip/**"]),
                                              "hip": sorted(others + cpus + ["ggml/src/ggml-vulkan/**"])})
        for family in ("strata", "strata-q4"):
            self.assertEqual(scout.table(family)["not_built"], {})  # a Strata build compiles everything the scout watches

    def test_the_shipped_tables_have_a_file_for_every_family_and_none_more(self):
        self.assertEqual(sorted(name[:-5] for name in os.listdir(os.path.join(REPO, "overgear", "scout")) if name.endswith(".json")),
                         ["llama", "llama-fm", "llama-next", "strata", "strata-nemochonk", "strata-q4"])
        self.assertEqual(sorted(trees._families()), ["llama", "llama-fm", "llama-next", "strata", "strata-nemochonk", "strata-q4"])

    def test_a_table_is_refused_for_what_the_scout_cannot_use(self):
        bad = {"a missing key": {key: value for key, value in TABLE.items() if key != "max_lines"},
               "an unknown key": dict(TABLE, extra=1),
               "no branch": dict(TABLE, branch=""),
               "no paths": dict(TABLE, paths=[]),
               "a path that is not text": dict(TABLE, paths=["a/**", 3]),
               "a subject that is not a regular expression": dict(TABLE, skip_subjects=["(["]),
               "a limit of zero": dict(TABLE, max_files=0),
               "words of an operation that are no expression": dict(TABLE, about={"MUL_MAT": ["("]}),
               "operations that are no object": dict(TABLE, about=["MUL_MAT"]),
               "a limit that is a flag": dict(TABLE, max_lines=True),
               "a check that is not one": dict(TABLE, checks=[{"name": "x"}]),
               "no check that can fail": dict(TABLE, checks=[{"name": "x", "argv": ["true"]}]),
               "two checks of one name": dict(TABLE, checks=TABLE["checks"] * 2),
               "no workload": dict(TABLE, workloads=[]),
               "a workload that does not exist": dict(TABLE, workloads=["nosuch"]),
               "not_built that is not an object": dict(TABLE, not_built=["ggml/src/ggml-cuda/**"]),
               "not_built of a flavour there is not": dict(TABLE, not_built={"cuda": ["ggml/src/ggml-vulkan/**"]}),
               "not_built with no globs": dict(TABLE, not_built={"vulkan": []}),
               "not_built with a glob that is not text": dict(TABLE, not_built={"vulkan": [3]}),
               "check_paths that is not an object": dict(TABLE, check_paths=["differs"]),
               "check_paths of a check the table does not have": dict(TABLE, check_paths={"nosuch": ["ggml/**"]}),
               "check_paths of a took-effect check": dict(TABLE, check_paths={"differs": ["ggml/**"]}),
               "after_faster that is not a list": dict(TABLE, after_faster="ops", checks=TABLE["checks"] + [{"name": "ops", "argv": ["true"]}]),
               "after_faster of a check the table does not have": dict(TABLE, after_faster=["nosuch"]),
               "after_faster of a took-effect check": dict(TABLE, after_faster=["differs"]),
               "after_faster that names a check twice": dict(TABLE, after_faster=["ops", "ops"], checks=TABLE["checks"] + [{"name": "ops", "argv": ["true"]}]),
               "drafter_paths that is not a list": dict(TABLE, drafter_paths="common/speculative.cpp"),
               "drafter_paths with a glob that is not text": dict(TABLE, drafter_paths=[3]),
               "check_paths with no globs": dict(TABLE, checks=TABLE["checks"] + [{"name": "ops", "argv": ["true"]}], check_paths={"ops": []})}
        for why, table in bad.items():
            with self.subTest(why):
                self.write_table(table)
                with self.assertRaises(scout.ScoutError):
                    scout.table("llama")
        write(self.tables, "llama.json", "[1]")
        with self.assertRaisesRegex(scout.ScoutError, "object"):
            scout.table("llama")
        with self.assertRaisesRegex(scout.ScoutError, "no table"):
            scout.table("nosuch")


class GlobTest(unittest.TestCase):
    def test_a_star_stays_in_its_directory_and_two_stars_do_not(self):
        match = scout.matches
        self.assertTrue(match("ggml/src/ggml-vulkan/a/b.cpp", ["ggml/src/ggml-vulkan/**"]))
        self.assertFalse(match("ggml/src/ggml-vulkan", ["ggml/src/ggml-vulkan/**"]))
        self.assertTrue(match("ggml/src/ggml-backend-reg.cpp", ["ggml/src/ggml-backend*.cpp"]))
        self.assertFalse(match("ggml/src/ggml-backend/x.cpp", ["ggml/src/ggml-backend*.cpp"]))
        self.assertTrue(match("README.md", ["**/*.md"]))
        self.assertTrue(match("a/b/c.md", ["**/*.md"]))
        self.assertFalse(match("a/b/c.mdx", ["**/*.md"]))
        self.assertTrue(match("src/llama-kv-cache-iswa.cpp", ["src/llama-kv-cache*.cpp"]))
        self.assertFalse(match("src/llama-kv-cache.h", ["src/llama-kv-cache*.cpp"]))
        self.assertTrue(match("a.c", ["?.c"]))
        self.assertFalse(match("a/.c", ["?.c"]))
        self.assertFalse(match("a+c", ["a.c"]))  # a dot is a dot


class MirrorTest(ScoutBase):
    def test_mirror_clones_then_fetches(self):
        path = self.mirror()
        self.assertEqual(path, os.path.join(self.lab, "upstream", "llama.git"))
        self.assertEqual(git(path, "rev-parse", "--is-bare-repository").strip(), "true")
        self.assertEqual(git(path, "config", "remote.origin.partialclonefilter").strip(), "blob:none")
        self.assertEqual(git(path, "rev-parse", "refs/heads/master").strip(), self.head)
        self.assertTrue(any("cloning" in note for note in self.notes), self.notes)
        # A file that git does not make is still there after the second call: the second call fetches, it does not clone again.
        write(path, "marker", "x\n")
        new = self.commit("vulkan: one more", {VULKAN: with_line(LINES, 26, "line 26 one more")})
        git(self.up, "tag", "b9999")
        self.notes.clear()
        self.assertEqual(self.mirror(), path)
        self.assertTrue(os.path.exists(os.path.join(path, "marker")))
        self.assertEqual(git(path, "rev-parse", "refs/heads/master").strip(), new)
        self.assertEqual(git(path, "rev-parse", "refs/tags/b9999^{commit}").strip(), new)
        self.assertTrue(any("fetching" in note for note in self.notes), self.notes)
        self.assertFalse(any("cloning" in note for note in self.notes), self.notes)

    def test_a_branch_that_the_caller_names_is_fetched_too_and_not_the_one_the_clone_made(self):
        """`bump new llama --to <branch>` read `refs/heads/<branch>` as the clone had left it (the mirror fetched the table's branch only): a branch of the upstream that
        moved after the clone was built under its name at its old commit. The caller names the branches it is about to read, and `mirror` brings them up to date."""
        git(self.up, "checkout", "-q", "-b", "feature")
        first = self.commit("vulkan: a feature", {VULKAN: with_line(LINES, 22, "line 22 feature")})
        git(self.up, "checkout", "-q", "master")
        path = self.mirror()  # the first call clones: every branch of that day
        self.assertEqual(git(path, "rev-parse", "refs/heads/feature").strip(), first)
        git(self.up, "checkout", "-q", "feature")
        moved = self.commit("vulkan: the feature again", {VULKAN: with_line(LINES, 23, "line 23 feature")})
        git(self.up, "checkout", "-q", "master")
        self.mirror()
        self.assertEqual(git(path, "rev-parse", "refs/heads/feature").strip(), first)  # the table's branch only, as it was
        self.notes.clear()
        scout.mirror("llama", note=self.notes.append, branches=["feature"])
        self.assertEqual(git(path, "rev-parse", "refs/heads/feature").strip(), moved)
        self.assertIn("fetched the branch feature too", self.notes)
        git(self.up, "checkout", "-q", "feature")
        self.commit("vulkan: the feature rewritten", {VULKAN: with_line(LINES, 24, "line 24 feature")})
        git(self.up, "reset", "-q", "--hard", first)
        rewritten = self.commit("vulkan: the feature, another way", {VULKAN: with_line(LINES, 25, "line 25 feature")})
        git(self.up, "checkout", "-q", "master")
        scout.mirror("llama", note=self.notes.append, branches=["feature", "feature", "master"])  # forced, once; the table's own branch is not fetched twice
        self.assertEqual(git(path, "rev-parse", "refs/heads/feature").strip(), rewritten)

    def test_a_name_that_is_no_branch_of_the_upstream_is_left_alone_and_a_name_that_cannot_be_one_is_refused(self):
        path = self.mirror()
        git(self.up, "tag", "b9998")
        self.notes.clear()
        scout.mirror("llama", note=self.notes.append, branches=["b9998", self.c["clean"][:10]])
        self.assertIn("b9998 is no branch of the upstream: it is read as a tag or a commit", self.notes)
        self.assertEqual(git(path, "rev-parse", "refs/tags/b9998^{commit}").strip(), self.head)
        for name in ("--upload-pack=x", "a..b", "-x", "feature.lock", "with space"):
            with self.subTest(name=name), self.assertRaisesRegex(scout.ScoutError, "cannot be a branch name"):
                scout.mirror("llama", note=self.notes.append, branches=[name])

    def test_the_mirror_follows_a_branch_that_was_rewritten(self):
        path = self.mirror()
        git(self.up, "reset", "-q", "--hard", self.c["clean"])
        other = self.commit("vulkan: another way", {VULKAN: with_line(LINES, 26, "line 26 other way")})
        self.mirror()
        self.assertEqual(git(path, "rev-parse", "refs/heads/master").strip(), other)

    def test_the_mirror_follows_the_upstream_line_of_the_script(self):
        path = self.mirror()
        moved = os.path.join(self.scratch, "moved")
        git(self.scratch, "clone", "-q", self.up, moved)
        git(moved, "config", "uploadpack.allowFilter", "true")
        git(moved, "config", "uploadpack.allowAnySHA1InWant", "true")
        write(moved, VULKAN, with_line(LINES, 27, "line 27 elsewhere"))
        git(moved, "commit", "-qam", "vulkan: elsewhere")
        self.write_script(f"file://{moved}")
        self.mirror()
        self.assertEqual(git(path, "config", "remote.origin.url").strip(), f"file://{moved}")
        self.assertEqual(git(path, "rev-parse", "refs/heads/master").strip(), git(moved, "rev-parse", "HEAD").strip())

    def test_an_upstream_that_cannot_be_reached_is_an_error_that_says_so(self):
        self.write_script(f"file://{self.scratch}/nowhere")
        with self.assertRaisesRegex(scout.ScoutError, "clone"):
            self.mirror()
        self.assertFalse(os.path.exists(os.path.join(self.lab, "upstream", "llama.git")))
        shutil.rmtree(os.path.join(self.lab, "upstream"), ignore_errors=True)
        self.write_script(f"file://{self.up}")
        path = self.mirror()
        self.write_script(f"file://{self.scratch}/nowhere")
        with self.assertRaisesRegex(scout.ScoutError, "fetch"):
            self.mirror()
        self.assertTrue(os.path.isdir(path))

    def test_a_branch_the_upstream_does_not_have_is_replaced_by_its_default_branch(self):
        self.write_table(dict(TABLE, branch="main"))
        path = self.mirror()
        self.assertEqual(scout.branch(path, "main"), "master")
        self.assertEqual(scout.branch(path, "master"), "master")
        self.assertEqual(git(path, "rev-parse", "refs/heads/master").strip(), self.head)
        self.mirror()  # the fetch names the branch it found
        self.assertEqual(git(path, "rev-parse", "refs/heads/master").strip(), self.head)


class CandidatesTest(ScoutBase):
    def shas(self, found):
        return [entry["sha"] for entry in found]

    def whys(self, left):
        """The reason of each left-out commit, by the name the history gave it."""
        return {name: entry["why"] for entry in left for name, sha in self.c.items() if sha == entry["sha"]}

    def test_candidates_are_oldest_first_and_filtered(self):
        kept, left = self.candidates()
        c = self.c
        self.assertEqual(self.shas(kept), [c["clean"], c["conflict"], c["last"]])
        self.assertEqual(self.shas(left), [c[name] for name in ("docs", "ci", "skipped", "files", "lines", "reverted", "revert", "reverted2", "revert2",
                                                                "model")])
        why = self.whys(left)
        self.assertRegex(why["docs"], "no watched path")
        self.assertRegex(why["ci"], r"skip_subjects.*\^\(docs\|ci\|readme\)")
        self.assertRegex(why["skipped"], "skip_paths")
        self.assertNotIn("merge", why)  # a merge is not left out: `merges` lists it
        self.assertRegex(why["files"], r"max_files: 6 watched files \(limit 5\)")
        self.assertRegex(why["lines"], r"max_lines: 60 lines of the watched files \(limit 50\)")
        self.assertEqual(why["reverted"], "reverted by " + c["revert"][:12])
        self.assertEqual(why["revert"], "reverts " + c["reverted"][:12])
        self.assertEqual(why["reverted2"], "reverted by " + c["revert2"][:12])
        self.assertEqual(why["revert2"], "reverts " + c["reverted2"][:12])
        self.assertRegex(why["model"], "no watched path")  # no registered architecture asked for src/models/qwen35.cpp

    def test_the_caps_count_the_watched_files_and_the_lines_of_them_and_not_the_tests_or_the_rest_of_the_commit(self):
        """`ade3100086` "moe-cache: look up and fill the cache within the graph" was 1,742 lines with its tests, over a cap of 1,500, and the files of other directories counted too:
        the files that cost a port are the watched ones outside `skip_paths`."""
        self.write_table(dict(TABLE, skip_paths=TABLE["skip_paths"] + ["tests/**"]))
        tests = {f"tests/test-{name}.cpp": "".join(f"row {n}\n" for n in range(40)) for name in "abcdefgh"}
        with_tests = self.commit("vulkan: one more fusion, with its tests", {VULKAN: with_line(LINES, 5, "line 5 fused"), **tests})
        elsewhere = self.commit("vulkan: a rename that reaches the examples", {VULKAN: with_line(LINES, 6, "line 6 renamed"), **{f"tools/other/f{n}.cpp": "x\n" for n in range(9)}})
        too_many = self.commit("vulkan: and the whole backend", {f"ggml/src/ggml-vulkan/v{n}.cpp": "x\n" for n in range(6)})
        kept, left = self.candidates()
        self.assertIn(with_tests, self.shas(kept))  # 9 files and 320 lines in all, 1 file and 2 lines that count
        self.assertIn(elsewhere, self.shas(kept))  # 10 files in all, 1 of them watched
        self.assertNotIn(too_many, self.shas(kept))
        self.assertRegex(next(entry["why"] for entry in left if entry["sha"] == too_many), r"over max_files: 6 watched files \(limit 5\)")
        entry = next(entry for entry in kept if entry["sha"] == with_tests)
        self.assertEqual(len(entry["files"]), 9)  # the candidate still says everything the commit changes: the job ports all of it
        self.assertGreater(entry["added"], 300)

    def test_a_commit_that_only_changes_tests_is_no_candidate(self):
        self.write_table(dict(TABLE, paths=TABLE["paths"] + ["tests/**"], skip_paths=TABLE["skip_paths"] + ["tests/**"]))
        only = self.commit("tests : more cases for the unary ops", {"tests/test-backend-ops.cpp": "cases\n"})
        kept, left = self.candidates()
        self.assertNotIn(only, self.shas(kept))
        self.assertRegex(next(entry["why"] for entry in left if entry["sha"] == only), "the only watched files it touches are in skip_paths")

    def test_a_commit_that_no_build_of_the_jobs_compiles_is_left_out_by_the_scout_and_a_strata_build_compiles_all(self):
        """The Vulkan build does not compile ggml-cuda, so `make` skipped the commit of a CUDA file at every night that a scout kept it among its first 20: the slot was
        spent and nothing was measured."""
        cuda = self.commit("cuda: tune the mmq tile", {CUDA: with_line(LINES, 12, "line 12 tuned")})
        kept, left = self.candidates()
        self.assertNotIn(cuda, self.shas(kept))
        self.assertEqual(next(entry["why"] for entry in left if entry["sha"] == cuda),
                         "no build that jobs are made for compiles it: every file it changes is of a backend that the vulkan build does not compile (ggml/src/ggml-cuda/mmq.cu)")
        family = trees.Family("strata", self.checkout, self.script, self.patch_dir)
        self.start_patch(trees, "FAMILIES", {"strata": family})
        self.write_table(dict(TABLE, not_built={}), "strata")
        kept, _ = scout.candidates("strata", scout.mirror("strata", note=self.notes.append), scout.table("strata"), self.pin)
        self.assertIn(cuda, self.shas(kept))

    def test_the_commits_that_an_earlier_scout_made_jobs_of_are_left_out_before_the_limit_counts(self):
        measured = {self.c["clean"][:7]: {"scout": "s1", "job": "c1", "state": "passed"}, self.c["conflict"][:7]: {"scout": "s1", "job": "c2", "state": "failed"}}
        kept, left = self.candidates(limit=1, measured=measured)
        self.assertEqual(self.shas(kept), [self.c["last"]])  # the oldest that is not measured, not the oldest
        why = self.whys(left)
        self.assertEqual(why["clean"], "measured already: s1 made the job c1 of it (passed), at this pin; `scout make --again` measures it again")
        self.assertIn("job c2 of it (failed)", why["conflict"])
        kept, _ = self.candidates(measured={})
        self.assertEqual(self.shas(kept), [self.c[name] for name in ("clean", "conflict", "last")])

    def test_a_candidate_says_what_it_is(self):
        kept, left = self.candidates()
        entry = kept[0]
        self.assertEqual(sorted(entry), ["added", "date", "files", "removed", "sha", "subject"])
        self.assertEqual((entry["sha"], entry["subject"], entry["files"], entry["added"], entry["removed"]),
                         (self.c["clean"], "vulkan: tune the tile of the matmul", [VULKAN], 1, 1))
        self.assertEqual(entry["date"], git(self.up, "log", "-1", "--format=%cI", self.c["clean"]).strip())
        self.assertEqual(sorted(left[0]), ["added", "date", "files", "removed", "sha", "subject", "why"])
        docs = left[0]
        self.assertEqual((docs["files"], docs["added"], docs["removed"]), (["README.md", "docs/backend.md", "tools/server/server.cpp"], 3, 3))
        lines = next(entry for entry in left if entry["sha"] == self.c["lines"])
        self.assertEqual((lines["files"], lines["added"], lines["removed"]), (["ggml/src/ggml-cuda/long.cu"], 60, 0))

    def test_a_merge_is_listed_with_its_diff_against_the_first_parent_and_is_neither_a_candidate_nor_left_out(self):
        mirror = self.mirror()
        found = scout.merges("llama", mirror, scout.table("llama"), self.pin)
        self.assertEqual([entry["sha"] for entry in found], [self.c["merge"], self.c["merge2"]])
        first, second = found
        self.assertEqual(sorted(first), ["added", "date", "files", "removed", "sha", "subject", "watched"])
        self.assertEqual((first["subject"], first["files"], first["added"], first["removed"], first["watched"]),
                         ("Merge pull request #1 from side", ["ggml/src/ggml-cuda/side.cu"], 1, 0, True))
        # The second brings a document and a Markdown file of a watched directory: nothing a candidate could be made of.
        self.assertEqual((second["files"], second["added"], second["removed"], second["watched"]),
                         (["docs/backend.md", "ggml/src/ggml-vulkan/NOTES.md"], 2, 1, False))
        self.assertEqual(first["date"], git(self.up, "log", "-1", "--format=%cI", self.c["merge"]).strip())
        # What `git diff --numstat <sha>^1 <sha>` says.
        for entry in found:
            numstat = git(self.up, "diff", "--numstat", "--no-renames", entry["sha"] + "^1", entry["sha"]).splitlines()
            self.assertEqual([line.split("\t")[2] for line in numstat], entry["files"])
            self.assertEqual((sum(int(line.split("\t")[0]) for line in numstat), sum(int(line.split("\t")[1]) for line in numstat)),
                             (entry["added"], entry["removed"]))
        kept, left = scout.candidates("llama", mirror, scout.table("llama"), self.pin)
        for name in ("merge", "merge2"):
            self.assertNotIn(self.c[name], self.shas(kept) + self.shas(left))

    def test_a_merge_does_not_count_against_the_limit(self):
        mirror = self.mirror()
        self.assertEqual(len(scout.merges("llama", mirror, scout.table("llama"), self.pin)), 2)
        kept, left = scout.candidates("llama", mirror, scout.table("llama"), self.pin, limit=1)
        self.assertEqual(self.shas(kept), [self.c["clean"]])

    def test_the_model_files_of_the_registered_architectures_are_watched_when_they_exist_at_the_pin(self):
        kept, left = self.candidates(architectures=["qwen35", "nosuch", "../src/models/other"])
        self.assertEqual(self.shas(kept), [self.c[name] for name in ("clean", "conflict", "model", "last")])
        self.assertNotIn(self.c["model"], self.shas(left))
        mirror = self.mirror()
        found = scout.watched("llama", mirror, scout.table("llama"), self.pin, ["qwen35", "nosuch", "other", "qwen35"])
        self.assertEqual(found, scout.table("llama")["paths"] + ["src/models/other.cpp", "src/models/qwen35.cpp"])

    def test_only_the_llama_family_reads_the_model_files(self):
        family = trees.Family("strata", self.checkout, self.script, self.patch_dir)
        self.start_patch(trees, "FAMILIES", {"strata": family})
        self.write_table(TABLE, "strata")
        mirror = scout.mirror("strata", note=self.notes.append)
        kept, left = scout.candidates("strata", mirror, scout.table("strata"), self.pin, architectures=["qwen35"])
        self.assertNotIn(self.c["model"], self.shas(kept))
        self.assertEqual(scout.watched("strata", mirror, scout.table("strata"), self.pin, ["qwen35"]), TABLE["paths"])

    def test_a_limit_keeps_the_oldest_and_says_why_for_the_rest(self):
        kept, left = self.candidates(limit=2)
        self.assertEqual(self.shas(kept), [self.c["clean"], self.c["conflict"]])
        last = next(entry for entry in left if entry["sha"] == self.c["last"])
        self.assertEqual(last["why"], "beyond --max 2")
        self.assertEqual(self.shas(left), [self.c[name] for name in ("docs", "ci", "skipped", "files", "lines", "reverted", "revert", "reverted2", "revert2",
                                                                    "model", "last")])

    def test_a_revert_of_a_commit_before_the_range_is_a_change_like_any_other(self):
        earlier = self.commit("vulkan: before the range", {VULKAN: with_line(LINES, 28, "line 28 earlier")})
        git(self.up, "revert", "--no-edit", earlier)
        revert = git(self.up, "rev-parse", "HEAD").strip()
        kept, left = scout.candidates("llama", self.mirror(), scout.table("llama"), earlier, [])
        self.assertEqual((self.shas(kept), left), ([revert], []))

    def test_a_pin_that_is_not_in_the_history_of_the_branch_is_refused(self):
        git(self.up, "checkout", "-q", "-b", "stray", self.pin)
        stray = self.commit("vulkan: on a branch of its own", {VULKAN: with_line(LINES, 29, "line 29 stray")})
        git(self.up, "checkout", "-q", "master")
        mirror = self.mirror()
        for pin in ("0" * 40, stray):
            with self.subTest(pin=pin), self.assertRaisesRegex(scout.ScoutError, "not in the history of master"):
                scout.candidates("llama", mirror, scout.table("llama"), pin, [])

    def test_a_branch_at_the_pin_has_no_candidates(self):
        kept, left = scout.candidates("llama", self.mirror(), scout.table("llama"), self.head, [])
        self.assertEqual((kept, left), ([], []))

    def test_git_ignores_the_environment_of_the_caller(self):
        mirror = self.mirror()
        elsewhere = os.path.join(self.scratch, "elsewhere")
        os.makedirs(elsewhere)
        with mock.patch.dict(os.environ, {"GIT_DIR": elsewhere, "GIT_WORK_TREE": elsewhere, "GIT_CEILING_DIRECTORIES": "/", "GIT_CONFIG_COUNT": "1",
                                          "GIT_CONFIG_KEY_0": "log.showSignature", "GIT_CONFIG_VALUE_0": "true"}):
            kept, left = scout.candidates("llama", mirror, scout.table("llama"), self.pin, [])
        self.assertEqual(self.shas(kept), [self.c["clean"], self.c["conflict"], self.c["last"]])


class AboutTest(ScoutBase):
    def history(self):
        self.c = {name: self.commit(subject, {path: text}) for name, subject, path, text in (
            ("copy", "vulkan: a faster copy", VULKAN, with_line(LINES, 20, "copy")), ("subject", "vulkan: add n-first quantized MatMul", VULKAN, with_line(LINES, 25, "matmul")),
            ("softmax", "vulkan: faster softmax", VULKAN, with_line(LINES, 5, "softmax")), ("file", "vulkan: unroll by four", "ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp", "shader\n"),
            ("attention", "vulkan: Flash attn for wide heads", VULKAN, with_line(LINES, 7, "heads")))}
        self.head = self.c["attention"]

    def scouted(self, **arguments):
        data = scout.read(scout.run("llama", note=self.notes.append, architectures=[], **arguments))
        return data, [entry["sha"] for entry in data["candidates"]], {entry["sha"]: entry["why"] for entry in data["left_out"]}

    def test_only_the_changes_that_name_an_operation_are_candidates(self):
        data, kept, why = self.scouted(max_candidates=1, about=["MUL_MAT"], label="improve-x")
        self.assertEqual(kept, [self.c["subject"]])
        self.assertEqual(why, {self.c["file"]: "beyond --max 1", **{self.c[name]: "does not name MUL_MAT" for name in ("copy", "softmax", "attention")}})
        self.assertEqual((data["about"], data["label"]), (["MUL_MAT"], "improve-x"))
        self.assertIn("Only the commits that name one of these operations: MUL_MAT.", read(os.path.join(self.lab, "scouts", data["id"]), "SCOUT.md"))
        data, kept, _ = self.scouted()
        self.assertEqual((len(kept), data["about"], data["label"]), (5, None, None))

    def test_an_operation_that_the_table_does_not_have_is_looked_for_by_its_name(self):
        _, kept, why = self.scouted(about=["FLASH_ATTN", "SOFTMAX"])
        self.assertEqual(kept, [self.c["softmax"], self.c["attention"]])
        self.assertEqual(why[self.c["copy"]], "does not name FLASH_ATTN, SOFTMAX")
        for wrong in ([], [""], ["a b"]):
            with self.subTest(wrong), self.assertRaisesRegex(scout.ScoutError, "--about takes names of operations"):
                self.scouted(about=wrong)


class LeftScoutTest(ScoutBase):
    def test_an_upstream_that_cannot_be_fetched_is_told_from_a_scout_that_fails(self):
        self.mirror()
        self.write_script("file:///nowhere/at/all")
        with self.assertRaises(scout.MirrorError):
            scout.run("llama", note=self.notes.append, architectures=[])
        self.assertNotIsInstance(self.failure("rev-parse", "nothing"), scout.MirrorError)

    def failure(self, *args):
        with self.assertRaises(scout.ScoutError) as failed:
            scout._git(self.up, *args)
        return failed.exception

    def test_the_jobs_of_a_labelled_scout_that_has_no_batch_measured_nothing(self):
        job = {"id": "c1", "family": "llama", "state": "new", "tree": {"pin": self.pin}}
        for label, counted in ((None, True), ("improve-x", False)):
            made = scout.run("llama", note=self.notes.append, architectures=[], label=label)
            os.makedirs(os.path.join(self.lab, "code", "c1"), exist_ok=True)
            with self.subTest(label=label), mock.patch.object(scout.code, "load", return_value={**job, "label": f"scout-{made}-{self.c['clean'][:7]}"}):
                self.assertEqual(self.c["clean"][:7] in scout.measured_commits("llama", self.pin), counted)


class ApplyCheckTest(ScoutBase):
    def test_apply_check_tells_clean_from_conflict(self):
        kept, _ = self.candidates(architectures=["qwen35"])
        tree = self.make_tree()
        before = (git(tree["dest"], "rev-parse", "HEAD"), git(tree["dest"], "status", "--porcelain"), read(tree["dest"], VULKAN))
        self.assertIsNone(scout.apply_check("llama", kept, tree))
        by = {entry["sha"]: entry for entry in kept}
        for name in ("clean", "model", "last"):
            self.assertEqual((by[self.c[name]]["apply"], by[self.c[name]]["conflict_files"]), ("clean", []), name)
        self.assertEqual((by[self.c["conflict"]]["apply"], by[self.c["conflict"]]["conflict_files"]), ("conflict", [VULKAN]))
        # The tree is the one it was: no hunk applied, no reject file, nothing staged.
        self.assertEqual(before, (git(tree["dest"], "rev-parse", "HEAD"), git(tree["dest"], "status", "--porcelain"), read(tree["dest"], VULKAN)))
        self.assertEqual(git(tree["dest"], "status", "--porcelain"), "")

    def test_a_commit_that_does_not_apply_names_every_file_it_fails_on(self):
        both = self.commit("vulkan: and cuda together", {VULKAN: with_line(LINES, 10, "line 10 again"), CUDA: with_line(LINES, 15, "line 15 again")})
        tree = self.make_tree()
        write(tree["dest"], CUDA, with_line(LINES, 15, "line 15 of the tree"))  # the tree has changed that line too
        self.mirror()
        entries = [{"sha": both}]
        scout.apply_check("llama", entries, tree)
        self.assertEqual((entries[0]["apply"], entries[0]["conflict_files"]), ("conflict", [CUDA, VULKAN]))

    def test_a_missing_file_and_an_existing_one_are_conflicts_too(self):
        removed = self.commit("cuda: drop a file", {"src/models/other.cpp": None})
        added = self.commit("cuda: add a file", {"src/models/new.cpp": "new\n"})
        entries = [{"sha": removed}, {"sha": added}]
        tree = self.make_tree()
        write(tree["dest"], "src/models/new.cpp", "already here\n")
        os.remove(os.path.join(tree["dest"], "src/models/other.cpp"))
        self.mirror()
        scout.apply_check("llama", entries, tree)
        self.assertEqual([(entry["apply"], entry["conflict_files"]) for entry in entries],
                         [("conflict", ["src/models/other.cpp"]), ("conflict", ["src/models/new.cpp"])])

    def test_a_commit_that_edits_upstreams_agent_files_as_well_applies_when_the_rest_does(self):
        """`trees.make_tree` hides upstream's `CLAUDE.md` and `AGENTS.md` (removed from the tree): they are not a conflict of the candidate."""
        both = self.commit("vulkan: tune the shaders and the notes for agents",
                           {VULKAN: with_line(read(self.up, VULKAN), 27, "line 27 tuned"), "CLAUDE.md": "upstream rules for agents, new\n",
                            "src/AGENTS.md": "more rules, new\n"})
        wrong = self.commit("vulkan: and a line the tree has changed", {VULKAN: with_line(read(self.up, VULKAN), 10, "line 10 tuned"),
                                                                       "CLAUDE.md": "upstream rules, again\n"})
        tree = self.make_tree()
        self.assertFalse(os.path.exists(os.path.join(tree["dest"], "CLAUDE.md")))  # hidden, as the tree makes it
        self.assertFalse(os.path.exists(os.path.join(tree["dest"], "src", "AGENTS.md")))
        self.mirror()
        entries = [{"sha": both}, {"sha": wrong}]
        scout.apply_check("llama", entries, tree)
        self.assertEqual((entries[0]["apply"], entries[0]["conflict_files"]), ("clean", []))
        # A real conflict in the same commit still names its file, and only that one.
        self.assertEqual((entries[1]["apply"], entries[1]["conflict_files"]), ("conflict", [VULKAN]))
        self.assertEqual(git(tree["dest"], "status", "--porcelain"), "")

    def test_only_the_agent_files_by_name_are_left_out_of_the_check(self):
        """A file that merely ends in the name (`src/MYAGENTS.md`, `CLAUDE.md.bak`) is a file like any other."""
        extra = self.commit("vulkan: a file named like an agent file", {"src/MYAGENTS.md": "x\n", "CLAUDE.md.bak": "y\n",
                                                                       VULKAN: with_line(read(self.up, VULKAN), 27, "line 27 tuned")})
        tree = self.make_tree()
        write(tree["dest"], "src/MYAGENTS.md", "already here\n")
        self.mirror()
        entries = [{"sha": extra}]
        scout.apply_check("llama", entries, tree)
        self.assertEqual((entries[0]["apply"], entries[0]["conflict_files"]), ("conflict", ["src/MYAGENTS.md"]))

    def test_a_commit_of_a_file_with_crlf_line_ends_applies(self):
        """A patch read as text lost its carriage returns, and a clean commit of such a file was a conflict for the brain to port."""
        header = "ggml/src/ggml-vulkan/rope.hpp"
        added = "".join(f"line {number}\r\n" for number in range(1, 11))
        self.commit("vulkan: a header with CRLF", {header: added})
        changed = self.commit("vulkan: tune it", {header: added.replace("line 5\r\n", "line 5 tuned\r\n")})
        tree = self.make_tree()
        write(tree["dest"], header, added)
        self.mirror()
        self.assertIn("-line 5\r\n+line 5 tuned\r\n", scout.change("llama", changed))
        entries = [{"sha": changed}]
        scout.apply_check("llama", entries, tree)
        self.assertEqual((entries[0]["apply"], entries[0]["conflict_files"]), ("clean", []))

    def test_change_is_the_diff_of_a_commit_as_git_show_makes_it(self):
        self.mirror()
        text = scout.change("llama", self.c["clean"])
        self.assertEqual(text, git(self.up, "show", "--format=", "--binary", "--no-color", self.c["clean"]))
        self.assertTrue(text.startswith(f"diff --git a/{VULKAN} b/{VULKAN}\n"))


class RunTest(ScoutBase):
    def run_scout(self, **extra):
        return scout.run("llama", note=self.notes.append, **extra)

    def scout_json(self, scout_id):
        with open(os.path.join(self.lab, "scouts", scout_id, "SCOUT.json"), encoding="utf-8") as handle:
            return json.load(handle)

    def test_scout_writes_scout_json_with_documented_keys(self):
        scout_id = self.run_scout(architectures=["qwen35"])
        self.assertEqual(scout_id, "s1")
        data = self.scout_json("s1")
        self.assertEqual(sorted(data), sorted(scout.SCOUT_KEYS))
        self.assertEqual((data["id"], data["family"], data["pin"], data["upstream"], data["branch"], data["head"]),
                         ("s1", "llama", self.pin, f"file://{self.up}", "master", self.head))
        self.assertRegex(data["fetched"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$")
        self.assertEqual([entry["sha"] for entry in data["candidates"]], [self.c[name] for name in ("clean", "conflict", "model", "last")])
        self.assertEqual([entry["apply"] for entry in data["candidates"]], ["clean", "conflict", "clean", "clean"])
        self.assertEqual(data["candidates"][1]["conflict_files"], [VULKAN])
        self.assertEqual(sorted(data["candidates"][0]), ["added", "apply", "conflict_files", "date", "files", "removed", "sha", "subject"])
        self.assertEqual(len(data["left_out"]), 9)
        self.assertTrue(all(entry["why"] for entry in data["left_out"]))
        self.assertEqual(data["watched"], TABLE["paths"] + [MODEL])
        self.assertEqual([(entry["sha"], entry["watched"]) for entry in data["merges"]], [(self.c["merge"], True), (self.c["merge2"], False)])
        self.assertEqual(sorted(data["merges"][0]), ["added", "date", "files", "removed", "sha", "subject", "watched"])
        report = read(os.path.join(self.lab, "scouts", "s1"), "SCOUT.md")
        for words in ("# Scout s1", self.pin[:12], self.head[:12], "vulkan: use a wider mat-vec", "conflict", "reverted by", "src/models/qwen35.cpp"):
            self.assertIn(words, report)
        merges = report[report.index("## Merges"):report.index("## Left out")]
        self.assertIn("2 merges lie on the first-parent line", merges)
        self.assertIn("1 of them touch watched paths", merges)
        self.assertIn("a pin bump brings every merge", merges)
        self.assertIn("`scripts/overgear bump new llama` makes one", merges)  # the command that brings the merges, for the family of the scout
        self.assertIn("Merge pull request #1 from side", merges)
        self.assertNotIn("Merge pull request #2", merges)  # it touches no watched path: it is in SCOUT.json, not in the table
        self.assertNotIn("a merge", report[report.index("## Left out"):])

    def test_without_architectures_the_registry_is_read_and_the_scout_records_what_it_watched(self):
        data = self.scout_json(self.run_scout())
        self.assertEqual(data["watched"], TABLE["paths"])  # no model registered: no model file
        self.assertNotIn(self.c["model"], [entry["sha"] for entry in data["candidates"]])
        Registry(self.data_dir).add({"id": "m", "name": "m", "path": "/m/m.gguf", "files": ["/m/m.gguf"], "arch": "qwen35"})
        data = self.scout_json(self.run_scout())
        self.assertEqual(data["watched"], TABLE["paths"] + [MODEL])
        self.assertIn(self.c["model"], [entry["sha"] for entry in data["candidates"]])
        data = self.scout_json(self.run_scout(architectures=[]))  # a caller that says there are none is believed
        self.assertEqual(data["watched"], TABLE["paths"])
        data = self.scout_json(self.run_scout(architectures=["other"]))
        self.assertEqual(data["watched"], TABLE["paths"] + ["src/models/other.cpp"])

    def test_candidates_and_watched_read_the_registry_too_when_no_architectures_are_given(self):
        Registry(self.data_dir).add({"id": "m", "name": "m", "path": "/m/m.gguf", "files": ["/m/m.gguf"], "arch": "qwen35"})
        mirror = self.mirror()
        self.assertEqual(scout.watched("llama", mirror, scout.table("llama"), self.pin), TABLE["paths"] + [MODEL])
        kept, left = scout.candidates("llama", mirror, scout.table("llama"), self.pin)
        self.assertIn(self.c["model"], [entry["sha"] for entry in kept])

    def test_another_family_never_reads_the_registry(self):
        family = trees.Family("strata", self.checkout, self.script, self.patch_dir)
        self.start_patch(trees, "FAMILIES", {"strata": family})
        self.write_table(TABLE, "strata")
        with mock.patch.object(scout, "registered_architectures", side_effect=AssertionError("the registry is for llama.cpp's model files")):
            data = self.scout_json(scout.run("strata", note=self.notes.append))
        self.assertEqual(data["watched"], TABLE["paths"])

    def test_the_scratch_tree_is_removed_and_the_checkout_is_as_it_was(self):
        status = git(self.checkout, "status", "--porcelain")
        self.run_scout()
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "scouts", "s1"))), ["SCOUT.json", "SCOUT.md"])
        self.assertEqual(re.findall(r"(?m)^worktree (.*)$", git(self.checkout, "worktree", "list", "--porcelain")), [self.checkout])
        self.assertEqual(git(self.checkout, "status", "--porcelain"), status)
        self.assertEqual(git(self.checkout, "rev-parse", "HEAD").strip(), self.pin)
        # The checkout is not fetched into: it has no object that only upstream's later history has.
        self.assertFalse(git_ok(self.checkout, "cat-file", "-e", self.head))

    def test_every_run_is_a_scout_of_its_own(self):
        self.assertEqual(self.run_scout(), "s1")
        self.assertEqual(self.run_scout(), "s2")
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "scouts"))), ["s1", "s2"])

    def test_max_keeps_the_oldest_candidates_and_checks_only_those(self):
        self.run_scout(max_candidates=1)
        data = self.scout_json("s1")
        self.assertEqual([entry["sha"] for entry in data["candidates"]], [self.c["clean"]])
        self.assertIn("beyond --max 1", [entry["why"] for entry in data["left_out"]])

    def test_a_range_with_no_candidate_needs_no_tree(self):
        self.write_script(f"file://{self.up}")
        text = read(self.scratch, "scripts/build-fake.sh").replace(self.pin, self.head)
        write(self.scratch, "scripts/build-fake.sh", text)
        with mock.patch.object(trees, "make_tree", side_effect=AssertionError("no tree for no candidate")):
            self.assertEqual(self.run_scout(), "s1")
        data = self.scout_json("s1")
        self.assertEqual((data["pin"], data["head"], data["candidates"], data["left_out"]), (self.head, self.head, [], []))

    def test_a_pin_that_upstream_does_not_have_is_refused_before_a_scout_is_made(self):
        write(self.scratch, "scripts/build-fake.sh", read(self.scratch, "scripts/build-fake.sh").replace(self.pin, "1" * 40))
        with self.assertRaisesRegex(scout.ScoutError, "not in the history"):
            self.run_scout()
        self.assertFalse(os.path.exists(os.path.join(self.lab, "scouts", "s1")))

    def test_a_checkout_that_is_not_at_the_pin_is_refused_and_leaves_no_scout_directory(self):
        git(self.checkout, "fetch", "-q", self.up)
        git(self.checkout, "checkout", "-q", "-f", "--detach", self.c["clean"])
        with self.assertRaisesRegex(trees.TreeError, "pin"):
            self.run_scout()
        self.assertEqual(os.listdir(os.path.join(self.lab, "scouts")), [])
        self.assertEqual(re.findall(r"(?m)^worktree (.*)$", git(self.checkout, "worktree", "list", "--porcelain")), [self.checkout])

    def test_an_unknown_family_and_a_bad_max_are_refused(self):
        with self.assertRaises(trees.TreeError):
            scout.run("nosuch", note=self.notes.append)
        with self.assertRaisesRegex(scout.ScoutError, "--max"):
            self.run_scout(max_candidates=0)


class RegisteredArchitecturesTest(unittest.TestCase):
    def test_the_architectures_are_those_of_the_registered_models_once_each(self):
        with tempfile.TemporaryDirectory() as data:
            registry = Registry(data)
            for number, arch in enumerate(("qwen35", "qwen35", "inkling2_loop", None)):
                path = f"/m/model-{number}.gguf"
                registry.add({"id": f"m{number}", "name": f"m{number}", "path": path, "files": [path], "arch": arch})
            registry.add({"id": "picture", "name": "picture", "path": "/m/picture.gguf", "files": ["/m/picture.gguf"]})
            self.assertEqual(scout.registered_architectures({"data_dir": data}), ["inkling2_loop", "qwen35"])

    def test_an_empty_registry_has_none(self):
        with tempfile.TemporaryDirectory() as data:
            self.assertEqual(scout.registered_architectures({"data_dir": data}), [])


class MeasuredCommitsTest(ScoutBase):
    """What the lab remembers of the commits a scout made jobs of: `jobs` of the scouts' SCOUT.json and the labels of the code jobs, at one pin of one family."""

    SHA_A, SHA_B, SHA_C, SHA_D = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)

    def scout_file(self, scout_id, **fields):
        data = {"id": scout_id, "family": "llama", "pin": self.pin, **fields}
        os.makedirs(os.path.join(self.lab, "scouts", scout_id), exist_ok=True)
        write(os.path.join(self.lab, "scouts", scout_id), "SCOUT.json", json.dumps(data))

    def job_file(self, job_id, label, state, family="llama", pin=None, **fields):
        os.makedirs(os.path.join(self.lab, "code", job_id), exist_ok=True)
        write(os.path.join(self.lab, "code", job_id), "JOB.json", json.dumps({"id": job_id, "label": label, "state": state, "family": family, "tree": {"pin": pin or self.pin}, **fields}))

    def test_the_jobs_of_the_scouts_and_the_labels_of_the_code_jobs_say_what_was_measured(self):
        self.scout_file("s1", jobs={self.SHA_A: "c1", self.SHA_B: "c2"})
        self.job_file("c1", "scout-s1-aaaaaaa", "passed")
        self.job_file("c2", "scout-s1-bbbbbbb", "failed")
        self.job_file("c3", "scout-s2-ccccccc", "ready")  # made by a `make` that was cut before it wrote its scout's `jobs`: no SCOUT.json lists it
        self.assertEqual(scout.measured_commits("llama", self.pin),
                         {"aaaaaaa": {"scout": "s1", "job": "c1", "state": "passed"}, "bbbbbbb": {"scout": "s1", "job": "c2", "state": "failed"},
                          "ccccccc": {"scout": "s2", "job": "c3", "state": "ready"}})
        found = scout.measured_commits("llama", self.pin)
        self.assertEqual(scout.measured_as(self.SHA_A, found)["job"], "c1")
        self.assertIsNone(scout.measured_as(self.SHA_D, found))
        self.assertIsNone(scout.measured_as(self.SHA_D, None))

    def test_a_commit_whose_job_has_not_run_is_said_to_be_made_into_a_job_and_not_measured(self):
        """The finding of 2026-12-18 (review-nights M2): a job still `new` in a batch that was never run was worded `measured already`. It is still counted (a second scout does not make
        it twice), and the words say what it is and which batch runs it; a job that ran to its end, or whose files were cleaned away, is measured."""
        self.scout_file("s1", jobs={self.SHA_A: "c1"}, batch="b4")
        self.scout_file("s2")  # a make that was cut before it made its batch
        for state, measured in (("passed", True), ("failed", True), ("escaped", True), ("new", False), ("ready", False), ("attempting", False), ("built", False)):
            with self.subTest(state):
                found = {"scout": "s1", "job": "c1", "state": state}
                words = scout.made_words(found)
                self.assertEqual(words.startswith("measured already: s1 made the job c1 of it (%s), at this pin; `scout make --again` measures it again" % state), measured, words)
                if not measured:
                    self.assertEqual(words, "made into a job already and not measured yet: s1 made the job c1 of it (%s), at this pin; `scripts/overgear batch run b4` runs it, and "
                                            "`scout make --again` makes it again (when that batch is given up)" % state)
        self.assertTrue(scout.made_words({"scout": "s1", "job": "c1", "state": "gone"}).startswith("measured already: "))
        self.assertIn("no batch of s2 holds it", scout.made_words({"scout": "s2", "job": "c5", "state": "new"}))
        self.job_file("c1", "scout-s1-aaaaaaa", "passed", owed=["backend-ops"])  # its series was not faster: nobody ran its operator test
        self.assertTrue(scout.made_words(scout.measured_commits("llama", self.pin)["aaaaaaa"]).startswith("measured already: s1 made the job c1 of it (passed (check backend-ops not run)), at this pin"))
        self.assertIn("no batch of s9 holds it", scout.made_words({"scout": "s9", "job": "c6", "state": "ready"}))  # a scout whose SCOUT.json is gone

    def test_a_commit_that_was_only_explored_is_not_said_to_be_measured(self):
        self.scout_file("s1", jobs={self.SHA_A: "c1"}, batch="b4")
        self.job_file("c1", "scout-s1-aaaaaaa", "passed")
        why = "one arm of it beside the base arms of scout-c0/old1 was not faster on any workload (u2 -0.1 %): no series was run"
        with mock.patch.object(scout.batch, "entries_of", return_value=[{"state": "screened", "why": why}]):
            found = scout.measured_commits("llama", self.pin)["aaaaaaa"]
        self.assertEqual(scout.made_words(found), "looked at already, without a series: s1 made the job c1 of it (passed), at this pin, and %s; `scout make --again` makes it again" % why)
        with mock.patch.object(scout.batch, "entries_of", return_value=[{"state": "screened", "why": why}, {"state": "done", "why": None}]):
            self.assertNotIn("screened", scout.measured_commits("llama", self.pin)["aaaaaaa"])  # a later batch ran its series

    def test_a_refused_job_measured_nothing_and_a_deleted_one_did(self):
        self.scout_file("s1", jobs={self.SHA_A: "c1", self.SHA_B: "c2"})
        self.job_file("c1", "scout-s1-aaaaaaa", "refused")  # the base did not build, or a check could not run on it
        self.assertEqual(scout.measured_commits("llama", self.pin), {"bbbbbbb": {"scout": "s1", "job": "c2", "state": "gone"}})  # c2's directory was cleaned away: the record stays

    START = {"model_id": "muse", "engine": "llama-vulkan", "options": {"max_context": 1048576}, "config_patch": None}

    def left_out_job(self, job_id, sha, batch_id="b1", left_out=True, **start):
        """A job that the runner refused because its commit changes nothing that the start runs, with the entry of its batch (`left_out` False: the entry was skipped only because the job was refused by then)."""
        why = "the model runs nothing of what the commit changed: of the 80 shaders that differ in its build, 80 need cooperative matrix 2"
        self.job_file(job_id, "scout-s1-" + sha[:7], "refused", why=why if left_out else "the base variant is not there to try the checks on: it does not build")
        os.makedirs(os.path.join(self.lab, "batches", batch_id), exist_ok=True)
        write(os.path.join(self.lab, "batches", batch_id), "BATCH.json", json.dumps({"id": batch_id, "speed": [{"code": job_id, "state": "skipped", "spec": {**self.START, **start, "workloads": ["u2"]}, "why": why if left_out else "the code job %s is refused" % job_id, **({"never_runs": True} if left_out else {})}]}))
        return why

    def test_a_commit_that_a_model_never_runs_is_open_for_every_other_start(self):
        self.scout_file("s1", jobs={self.SHA_A: "c1"})
        why = self.left_out_job("c1", self.SHA_A)
        self.assertEqual(scout.measured_commits("llama", self.pin), {})  # the scout lists it: it does not know for which model
        found = scout.measured_commits("llama", self.pin, self.START)
        self.assertEqual(found, {"aaaaaaa": {"scout": "s1", "job": "c1", "state": "refused", "why": why}})
        self.assertEqual(scout.made_words(found["aaaaaaa"]), "left out for this start already: s1 made the job c1 of it (refused), at this pin, and %s; `scout make --again` makes it again" % why)
        for changed in ({"model_id": "other"}, {"options": {"max_context": 4096}}, {"config_patch": {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}}, {"engine": "llama-hip"}):
            with self.subTest(changed):  # another file, another drafter or another type of the K/V cache may run it
                self.assertEqual(scout.measured_commits("llama", self.pin, {**self.START, **changed}), {})
        self.left_out_job("c2", self.SHA_B, batch_id="b2", left_out=False)  # refused for its base, or for another start before this one was looked at: it is made again
        self.assertNotIn("bbbbbbb", scout.measured_commits("llama", self.pin, self.START))

    def test_a_job_that_measured_the_commit_counts_before_one_that_was_refused(self):
        self.scout_file("s1", jobs={self.SHA_A: "c1"})
        self.scout_file("s2", jobs={self.SHA_A: "c2"})
        self.left_out_job("c1", self.SHA_A)
        self.job_file("c2", "scout-s2-aaaaaaa", "passed")
        for start in (None, self.START):
            self.assertEqual(scout.measured_commits("llama", self.pin, start), {"aaaaaaa": {"scout": "s2", "job": "c2", "state": "passed"}})

    def test_another_pin_another_family_and_a_job_that_is_not_a_scouts_are_not_the_same_measurement(self):
        self.scout_file("s1", jobs={self.SHA_A: "c1"}, pin="1" * 40)  # the base of another pin
        self.scout_file("s2", jobs={self.SHA_B: "c2"}, family="llama-next")
        self.job_file("c1", "scout-s1-aaaaaaa", "passed", pin="1" * 40)
        self.job_file("c2", "scout-s2-bbbbbbb", "passed", family="llama-next")
        self.job_file("c3", "vk-gdn-gate", "passed")  # an exam's job
        self.job_file("c4", None, "passed")
        self.assertEqual(scout.measured_commits("llama", self.pin), {})
        self.assertEqual(scout.measured_commits("llama-next", self.pin), {"bbbbbbb": {"scout": "s2", "job": "c2", "state": "passed"}})  # the other family has its own
        self.assertEqual(scout.measured_commits("llama", "1" * 40), {"aaaaaaa": {"scout": "s1", "job": "c1", "state": "passed"}})

    def test_no_scout_and_no_job_is_nothing_measured(self):
        self.assertEqual(scout.measured_commits("llama", self.pin), {})


class MakeBase(ScoutBase):
    """A scout of the fake upstream (four candidates: three that apply clean, `clean`, `last` and `cuda`, and one that conflicts; `cuda` changes only a CUDA
    file, which a Vulkan build does not compile, and `clean` and `conflict` only the Vulkan file, which a HIP build does not) and a registered model whose
    campaign is made without hashing a real file. The launcher's matrix is a double: `usable` is what it says the model runs on, `choice` what it
    would pick."""

    MODEL = "qwen4-heretic"
    CONTEXT = 4096
    INSTALLED_CONTEXT = 1048576

    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.scratch, "xdg")})  # the campaigns of the test, not the user's
        patcher.start()
        self.addCleanup(patcher.stop)
        self.model_file = os.path.join(self.scratch, "model.gguf")
        with open(self.model_file, "wb") as handle:
            handle.write(b"GGUF" * 16)
        Registry(self.data_dir).add({"id": self.MODEL, "name": self.MODEL, "path": self.model_file, "files": [self.model_file], "arch": "qwen35",
                                     "metadata": {"general.file_type": 7}})
        self.usable, self.choice = ["llama-vulkan"], "llama-vulkan"
        self.asked: list = []  # the (model, context) of every question to the matrix, and in `configs` the configuration that it was asked with
        self.configs: list = []
        self.c["cuda"] = self.commit("cuda: tune the mmq tile", {CUDA: with_line(read(self.up, CUDA), 12, "line 12 tuned")})

        def usable_engines(config, model_id, context, root="/"):
            self.asked.append((model_id, context))
            self.configs.append(config)
            return list(self.usable), self.choice

        self.start_patch(scout, "usable_engines", usable_engines)
        self.installed = {"engine": "llama-vulkan", "options": {"max_context": self.INSTALLED_CONTEXT}, "config_patch": None, "context": self.INSTALLED_CONTEXT,
                          "where": "its adopted start"}  # what the launcher starts the model with
        self.start_patch(scout, "installed_start", lambda config, model_id: self.installed)
        # A scout that lists the commit of the CUDA file as a candidate, as one made by an earlier overgear did (the scout leaves out a commit that no build compiles now): `make`
        # still skips it, because the build of its jobs does not compile it.
        self.write_table(dict(TABLE, not_built={}))
        self.scout_id = scout.run("llama", note=self.notes.append, architectures=[])
        self.write_table(TABLE)

    def make(self, **extra):
        extra.setdefault("context", self.CONTEXT)
        return scout.make(self.scout_id, self.MODEL, note=self.notes.append, **extra)

    def scout_json(self, scout_id=None):
        with open(os.path.join(self.lab, "scouts", scout_id or self.scout_id, "SCOUT.json"), encoding="utf-8") as handle:
            return json.load(handle)

    def shas(self, *names):
        return [self.c[name] for name in names]

    def nothing_was_made(self):
        self.assertFalse(os.path.exists(os.path.join(self.lab, "code")))
        self.assertFalse(os.path.exists(os.path.join(self.lab, "batches")))
        self.assertFalse(os.path.exists(os.path.join(self.scratch, "xdg", "firemine", "overgear", "scout-s1-" + self.MODEL)))
        self.assertNotIn("batch", self.scout_json())


class MakeTest(MakeBase):
    def test_make_builds_jobs_and_a_batch(self):
        before = self.scout_json()
        self.assertEqual(sorted(before), sorted(scout.SCOUT_KEYS))
        self.assertEqual(self.make(), "b1")
        self.assertEqual(self.asked, [(self.MODEL, self.CONTEXT)])
        order = self.shas("clean", "last", "conflict")  # the clean ones first, each in the scout's order, then the conflict
        data = self.scout_json()
        self.assertEqual(sorted(data), sorted(scout.SCOUT_KEYS + scout.MAKE_KEYS))
        self.assertEqual((list(data["jobs"]), list(data["jobs"].values()), data["batch"]), (order, ["c1", "c2", "c3"], "b1"))
        self.assertEqual([entry["sha"] for entry in data["skipped"]], self.shas("cuda"))  # the Vulkan build does not compile a CUDA file
        self.assertEqual({key: data[key] for key in scout.SCOUT_KEYS}, before)  # nothing else of the scout changed
        by_sha = {entry["sha"]: entry for entry in data["candidates"]}
        for sha, job_id, driverless in zip(order, ("c1", "c2", "c3"), (True, True, False)):
            job, entry = code.load(job_id), by_sha[sha]
            self.assertEqual((job["kind"], job["family"], job["flavour"], job["label"], job["state"], job["drivers"]),
                             ("port", "llama", "vulkan", f"scout-s1-{sha[:7]}", "new", None))
            self.assertEqual(job["goal"], f"Port upstream commit {sha[:7]} ({entry['subject']}) onto the pinned tree, which already has firemine's patches")
            self.assertEqual(job["checks"], [checks.validate(check) for check in TABLE["checks"]])
            self.assertEqual(([patch["name"] for patch in job["tree"]["patches"]], job["files_hint"]), ([PATCH], entry["files"]))
            self.assertEqual(job["driverless"], driverless)  # a clean one needs no driver, a conflict a driver's task
            self.assertEqual(job["commits"], [sha])  # the job names the commit it ports: a family whose code is a stranger's asks for its review row again where the job is built
            self.assertEqual(read(code.job_dir(job_id), "CHANGE.patch"), scout.change("llama", sha))
        self.assertIn(VULKAN, read(code.job_dir("c3"), "CONFLICTS.md"))
        self.assertIn(VULKAN, read(code.job_dir("c3"), "TASK.md"))
        # the batch: the jobs, the budget, and one speed entry for each, against the base variant of the job's own tree
        found = batch.Batch.open("b1").read()
        self.assertEqual((found["codes"], found["budget_minutes"], found["state"]), (["c1", "c2", "c3"], 480, "new"))
        base = code.base_variant_id(code.load("c1")["tree"], "vulkan")
        self.assertRegex(base, r"^llama-vulkan-[0-9a-f]{12}$")
        slug = "scout-s1-" + self.MODEL
        wanted = [batch.speed_entry(job_id, slug, "scout-" + sha[:7], base, self.MODEL, "llama-vulkan", {"max_context": self.CONTEXT}, TABLE["workloads"], numerics=True)
                  for sha, job_id in zip(order, ("c1", "c2", "c3"))]
        self.assertEqual([{key: value for key, value in entry.items() if key not in ("state", "why")} for entry in found["speed"]], wanted)
        self.assertEqual([entry["numerics"] for entry in found["speed"]], [True] * 3)  # a faster variant gets its numerics: the batch makes it after the series
        self.assertEqual([entry["state"] for entry in found["speed"]], ["waiting"] * 3)
        self.assertEqual({code.base_variant_id(code.load(job_id)["tree"], "vulkan") for job_id in ("c1", "c2", "c3")}, {base})
        campaign = Campaign.open(paths.campaign_root(), slug)
        self.assertEqual((campaign.state["invariants"]["context"], campaign.state["invariants"]["quant"], campaign.state["invariants"]["model"]),
                         (self.CONTEXT, "Q8_0", self.model_file))
        report = read(os.path.join(self.lab, "scouts", "s1"), "SCOUT.md")
        self.assertIn("b1", report)
        self.assertIn("c3", report)

    def test_driver_local_makes_every_job_a_job_of_the_brain_alone_and_gives_claude_no_attempt(self):
        """A research night with no Claude: `--driver local` is each job's `drivers`, and the batch's cap of Claude's attempts is 0 (the configuration's order and
        cap are what a job gets with no `--driver`)."""
        self.make(driver="local")
        self.assertEqual([code.load(job_id)["drivers"] for job_id in ("c1", "c2", "c3")], [["local"]] * 3)
        found = batch.Batch.open("b1").read()
        self.assertEqual((found["claude_cap"], found["codes"]), (0, ["c1", "c2", "c3"]))

    def test_driver_claude_gives_each_job_one_attempt_of_the_pool_of_the_batch(self):
        self.make(driver="claude")
        self.assertEqual([code.load(job_id)["drivers"] for job_id in ("c1", "c2", "c3")], [["claude"]] * 3)
        self.assertEqual(batch.Batch.open("b1").read()["claude_cap"], 3)

    def test_no_driver_keeps_the_configurations_order_and_cap(self):
        self.make()
        self.assertEqual([code.load(job_id)["drivers"] for job_id in ("c1", "c2", "c3")], [None] * 3)
        self.assertEqual(batch.Batch.open("b1").read()["claude_cap"], 2)

    def test_an_unknown_driver_is_refused_before_anything_is_made(self):
        with self.assertRaisesRegex(drivers.DriverError, "unknown driver 'gpt'"):
            self.make(driver="gpt")
        self.nothing_was_made()

    def test_a_vulkan_job_is_not_made_of_a_commit_of_other_backends_and_the_skip_is_recorded_and_printed(self):
        self.make()
        skipped = self.scout_json()["skipped"]
        self.assertEqual(sorted(skipped[0]), ["sha", "why"])
        self.assertEqual(skipped[0]["sha"], self.c["cuda"])
        self.assertIn(CUDA, skipped[0]["why"])
        self.assertRegex(skipped[0]["why"], r"vulkan build does not compile")
        self.assertNotIn(self.c["cuda"], self.scout_json()["jobs"])
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "code"))), ["c1", "c2", "c3"])
        summary = scout.made_summary("s1")
        self.assertIn(f"skipped {self.c['cuda'][:12]}", summary)
        self.assertIn("cuda: tune the mmq tile", summary)
        report = read(os.path.join(self.lab, "scouts", "s1"), "SCOUT.md")
        self.assertIn(self.c["cuda"][:12], report[report.index("## Jobs"):])

    def test_a_commit_that_has_a_file_the_build_compiles_is_made_into_a_job(self):
        # the other backend's file and one of the common code: the common file is built by every flavour
        data = self.scout_json()
        mixed = dict(data["candidates"][0], files=[CUDA, "src/llama-graph.cpp"])
        only = dict(data["candidates"][0], files=[CUDA, "docs/ops.md"])  # a document builds nothing: only the CUDA file counts
        table = scout.table("llama")
        self.assertIsNone(scout.not_compiled(mixed, table, "vulkan"))
        self.assertRegex(scout.not_compiled(only, table, "vulkan"), r"^.*vulkan build does not compile")
        # the table is right for a HIP build too (`make` does not make jobs for one yet): ggml-cuda is built by HIP, ggml-vulkan is not
        vulkan_only = dict(data["candidates"][0], files=[VULKAN])
        self.assertIsNone(scout.not_compiled(only, table, "hip"))
        self.assertIsNone(scout.not_compiled(mixed, table, "hip"))
        self.assertRegex(scout.not_compiled(vulkan_only, table, "hip"), rf"{VULKAN}.*hip build does not compile|hip build does not compile.*{VULKAN}")
        self.assertIsNone(scout.not_compiled(vulkan_only, table, "vulkan"))
        self.assertIsNone(scout.not_compiled(only, dict(table, not_built={}), "vulkan"))
        self.assertIsNone(scout.not_compiled(only, table, None))  # a Strata build compiles everything it watches

    def test_make_refuses_a_scout_whose_candidates_the_build_does_not_compile(self):
        data = self.scout_json()
        directory = os.path.join(self.lab, "scouts", "s1")
        write(directory, "SCOUT.json", json.dumps(dict(data, candidates=[entry for entry in data["candidates"] if entry["sha"] == self.c["cuda"]])))
        with self.assertRaisesRegex(scout.ScoutError, "no candidate to make a job of: all 1 candidates are of backends the vulkan build does not compile"):
            self.make()
        self.nothing_was_made()

    def test_a_commit_that_a_job_was_made_of_is_not_made_again_by_another_scout_and_again_makes_it(self):
        """The llama pin had not moved for nine days: the second scout listed the same oldest 20 commits and its `make` would have measured 6 of the first night's 8 again. Three
        scouts of one pin, made before any job: the first makes a job of the first clean commit, the second skips it and makes the others, the third is told `again`."""
        second = scout.run("llama", note=self.notes.append, architectures=[])
        third = scout.run("llama", note=self.notes.append, architectures=[])
        self.make(max_jobs=1)  # s1: the first clean commit
        self.assertEqual(list(self.scout_json()["jobs"]), self.shas("clean"))
        scout.make(second, self.MODEL, context=self.CONTEXT, note=self.notes.append)
        data = self.scout_json(second)
        self.assertEqual(list(data["jobs"]), self.shas("last", "conflict"))
        batch_id = self.scout_json()["batch"]
        self.assertEqual(data["skipped"], [{"sha": self.c["clean"], "why": "made into a job already and not measured yet: s1 made the job c1 of it (new), at this pin; `scripts/overgear batch run %s` "
                                                                            "runs it, and `scout make --again` makes it again (when that batch is given up)" % batch_id}])
        self.assertTrue(any(note.startswith("  %s skipped: made into a job already and not measured yet: s1 made the job c1" % self.c["clean"][:7]) for note in self.notes), self.notes)
        self.assertIn(self.c["clean"][:12], scout.made_summary(second))
        scout.make(third, self.MODEL, context=self.CONTEXT, note=self.notes.append, again=True)
        self.assertEqual(list(self.scout_json(third)["jobs"]), self.shas("clean", "last", "conflict"))
        self.assertEqual(self.scout_json(third)["skipped"], [])

    def test_a_commit_that_the_model_never_runs_is_made_into_a_job_for_another_model_and_not_twice_for_the_same(self):
        """What the runner refused is no measurement, so the scout lists the commit again; without a memory of it every scout would make the same job for the same model, first of the eight."""
        self.make()
        first = batch.Batch.open(self.scout_json()["batch"])
        data = first.read()
        why = "the model runs nothing of what the commit changed: of the 1 shaders that differ in its build, 1 needs cooperative matrix 2"
        data["speed"][0].update(state="skipped", never_runs=True, why=why)
        first.write(data)
        code.set_state(code.load("c1"), "refused", why)
        for job_id in ("c2", "c3"):
            code.set_state(code.load(job_id), "passed")
        second = scout.run("llama", note=self.notes.append, architectures=[])
        self.assertEqual([entry["sha"] for entry in self.scout_json(second)["candidates"]], self.shas("clean"))
        with self.assertRaisesRegex(scout.ScoutError, r"no candidate to make a job of: .*\(left out for this start already: s1 made the job c1 of it \(refused\), at this pin, and the model runs nothing of what"):
            scout.make(second, self.MODEL, context=self.CONTEXT, note=self.notes.append)
        self.assertNotIn("batch", self.scout_json(second))
        scout.make(second, self.MODEL, context=self.CONTEXT * 2, note=self.notes.append)  # another start
        self.assertEqual(list(self.scout_json(second)["jobs"]), self.shas("clean"))
        third = scout.run("llama", note=self.notes.append, architectures=[])
        self.assertEqual(self.scout_json(third)["candidates"], [])  # the job of the other start waits for its batch

    def test_a_scout_with_nothing_left_that_was_not_measured_has_no_job_to_make(self):
        second = scout.run("llama", note=self.notes.append, architectures=[])
        self.make()  # every candidate of s1 gets a job
        with self.assertRaisesRegex(scout.ScoutError, r"no candidate to make a job of: all 3 candidates are of backends the vulkan build does not compile or were made into jobs already "
                                                       r"\(made into a job already and not measured yet: s1 made the job c1 of it"):
            scout.make(second, self.MODEL, context=self.CONTEXT, note=self.notes.append)

    def test_a_scout_made_after_a_make_lists_the_commits_after_the_jobs_and_the_limit_counts_them(self):
        self.make(max_jobs=1)  # s1: a job for the first clean commit
        third = scout.run("llama", note=self.notes.append, architectures=[], max_candidates=1)
        data = self.scout_json(third)
        self.assertEqual([entry["sha"] for entry in data["candidates"]], self.shas("conflict"))  # the oldest that was not measured
        why = {entry["sha"]: entry["why"] for entry in data["left_out"]}
        self.assertTrue(why[self.c["clean"]].startswith("made into a job already and not measured yet: s1 made the job c1 of it (new)"))
        self.assertEqual(why[self.c["last"]], "beyond --max 1")
        self.assertEqual(why[self.c["cuda"]], "no build that jobs are made for compiles it: every file it changes is of a backend that the vulkan build does not compile (%s)" % CUDA)
        self.assertEqual(data["watched"], TABLE["paths"])

    def test_a_check_that_is_tied_to_files_is_a_check_of_the_jobs_that_change_them(self):
        """`backend-ops` is 4.2 minutes of the GPU for each job; the jobs of `src/` alone (four of the eight of the first scouted night) cannot change what it says."""
        ops = {"name": "ops", "argv": ["true"], "gpu": True}
        self.write_table(dict(TABLE, not_built={}, checks=TABLE["checks"] + [ops], check_paths={"ops": ["ggml/**"]}))
        data = self.scout_json()
        entries = {entry["sha"]: entry for entry in data["candidates"]}
        table = scout.table("llama")
        on_ggml, elsewhere = dict(entries[self.c["clean"]], files=[VULKAN, "src/llama-graph.cpp"]), dict(entries[self.c["clean"]], files=["src/llama-graph.cpp", "tests/test-x.cpp"])
        self.assertEqual([check["name"] for check in scout.checks_for(on_ggml, table)], ["differs", "ops"])
        self.assertEqual([check["name"] for check in scout.checks_for(elsewhere, table)], ["differs"])
        self.assertEqual([check["name"] for check in scout.checks_for(dict(elsewhere, files=["tests/ggml/test.cpp"]), dict(table, skip_paths=table["skip_paths"] + ["tests/**"]))], ["differs"])
        # a scout that says the commit `last` changes `src/` alone (its patch still changes a ggml file: what is read for the job is the commit, what is judged is the scout's list)
        data["candidates"] = [dict(entry, files=["src/llama-graph.cpp"]) if entry["sha"] == self.c["last"] else entry for entry in data["candidates"]]
        write(os.path.join(self.lab, "scouts", "s1"), "SCOUT.json", json.dumps(data))
        self.make(max_jobs=3)
        names = {sha: [check["name"] for check in code.load(job_id)["checks"]] for sha, job_id in self.scout_json()["jobs"].items()}
        self.assertEqual(names, {self.c["clean"]: ["differs", "ops"], self.c["last"]: ["differs"], self.c["cuda"]: ["differs", "ops"]})  # the table here compiles every backend

    def test_the_checks_that_wait_for_a_faster_series_are_the_late_ones_of_the_jobs_that_have_them(self):
        """The check itself says nothing of it: a result on the base is kept by the digest of the check, and a bump, which runs every check first, reads the same table."""
        ops = {"name": "ops", "argv": ["true"], "gpu": True}
        self.write_table(dict(TABLE, checks=TABLE["checks"] + [ops], check_paths={"ops": ["ggml/**"]}, after_faster=["ops"]))
        data = self.scout_json()
        data["candidates"] = [dict(entry, files=["src/llama-graph.cpp"]) if entry["sha"] == self.c["last"] else entry for entry in data["candidates"]]
        write(os.path.join(self.lab, "scouts", "s1"), "SCOUT.json", json.dumps(data))
        self.make(max_jobs=3)
        jobs = {sha: code.load(job_id) for sha, job_id in self.scout_json()["jobs"].items()}
        self.assertEqual({sha: job["late"] for sha, job in jobs.items()}, {self.c["clean"]: ["ops"], self.c["last"]: [], self.c["conflict"]: ["ops"]})
        self.assertEqual(jobs[self.c["clean"]]["checks"][-1], checks.validate(ops))
        self.assertEqual([entry["numerics"] for entry in batch.Batch.open("b1").read()["speed"]], [True] * 3)  # what makes the runner ask for them after the series

    def test_a_batch_that_has_not_begun_takes_the_checks_that_the_table_of_today_lets_wait(self):
        """b14 (c41 to c48) was made on 2026-12-29, the day before the operator test could wait, and it waits for its night with 46 minutes of it before the first series. A scout that has a batch is not made again, a new
        one leaves its commits out, and the loop and the night know the batch by its name: its jobs are told, not made anew."""
        ops = {"name": "ops", "argv": ["true"], "gpu": True}
        before = dict(TABLE, checks=TABLE["checks"] + [ops], check_paths={"ops": ["ggml/**"]})
        self.write_table(before)
        data = self.scout_json()
        data["candidates"] = [dict(entry, files=["src/llama-graph.cpp"]) if entry["sha"] == self.c["last"] else entry for entry in data["candidates"]]
        write(os.path.join(self.lab, "scouts", "s1"), "SCOUT.json", json.dumps(data))
        batch_id = self.make(max_jobs=3)
        for job_id in ("c1", "c2", "c3"):
            job = code.load(job_id)
            del job["late"], job["owed"]  # as c41 to c48 are on the disk
            code.save(job)
        made, scouted = batch.Batch.open(batch_id).read(), self.scout_json()
        self.write_table(dict(before, after_faster=["ops"]))
        with self.assertRaises(scout.ScoutError):
            self.make(again=True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["scout", "late", "s1"]), 0)
        self.assertEqual([code.load(job_id)["late"] for job_id in ("c1", "c2", "c3")], [["ops"], [], ["ops"]])  # c2 changes no operator, and has no such check
        self.assertEqual(out.getvalue(), "batch b1 of scout s1: c1 waits with ops until its series says faster\n"
                                         "batch b1 of scout s1: c2 has every check before its series\nbatch b1 of scout s1: c3 waits with ops until its series says faster\n")
        self.assertEqual((batch.Batch.open(batch_id).read(), self.scout_json()), (made, scouted))
        self.assertIn("c1 waits with ops until its series says faster", read(os.path.join(self.lab, "batches", "b1"), "DIARIO.md"))
        self.write_table(before)
        self.assertEqual(scout.let_wait("s1", self.notes.append), {"c1": [], "c2": [], "c3": []})  # the table's word of today, either way

    def test_the_checks_of_a_batch_that_has_begun_keep_their_order(self):
        with self.assertRaisesRegex(scout.ScoutError, "scout s1 has no batch"):
            scout.let_wait("s1")
        batch_id = self.make(max_jobs=1)
        found = batch.Batch.open(batch_id)
        for state, job_state in (("stopped", "new"), ("new", "ready")):
            with self.subTest(state=state, job=job_state):
                found.write({**found.read(), "state": state})
                code.set_state(code.load("c1"), job_state)
                with self.assertRaisesRegex(scout.ScoutError, "batch b1 of scout s1 has begun"):
                    scout.let_wait("s1")

    def test_make_takes_the_clean_ones_first_and_stops_at_max_jobs(self):
        self.make(max_jobs=1)
        self.assertEqual(self.scout_json()["jobs"], {self.c["clean"]: "c1"})
        self.assertEqual(len(batch.Batch.open("b1").read()["speed"]), 1)

    def test_make_takes_the_conflicts_after_the_clean_ones(self):
        self.make(max_jobs=3)
        self.assertEqual(list(self.scout_json()["jobs"]), self.shas("clean", "last", "conflict"))
        self.assertEqual(scout.DEFAULT_JOBS, 8)

    def test_make_takes_the_named_commits_alone(self):
        before = self.scout_json()["candidates"]
        self.make(commits=[self.c["conflict"][:7], self.c["last"]])
        self.assertEqual(list(self.scout_json()["jobs"]), self.shas("last", "conflict"))
        self.assertEqual(self.scout_json()["candidates"], before)  # the list of the scout stays whole

    def test_make_refuses_a_name_that_is_no_candidate(self):
        left = self.scout_json()["left_out"][0]
        for name, why in (("0" * 40, "0{40} is no candidate of scout s1$"), (left["sha"][:12], "is no candidate of scout s1: it was left out \\("), ("HEAD", "7 digits or more"), (self.c["last"][:6], "7 digits or more")):
            with self.subTest(name), self.assertRaisesRegex(scout.ScoutError, why):
                self.make(commits=[name])
        self.nothing_was_made()

    def test_no_conflicts_leaves_the_conflicting_candidates_out(self):
        self.make(conflicts=False)
        self.assertEqual(list(self.scout_json()["jobs"]), self.shas("clean", "last"))
        self.assertTrue(all(code.load(job_id)["driverless"] for job_id in ("c1", "c2")))

    def test_the_context_defaults_to_the_one_the_launcher_starts_the_model_at(self):
        """The speed series of a scouted job were measured at 524288 tokens whatever the model: strata-q4 runs at 1048576, where the K/V is spilled and fewer experts stay in the
        VRAM, so a commit about the experts was measured on a configuration that nobody runs. The context that nothing asked for is the launcher's start of the model."""
        self.make(context=None)
        self.assertEqual(self.asked, [(self.MODEL, self.INSTALLED_CONTEXT)])
        slug = "scout-s1-" + self.MODEL
        self.assertEqual(Campaign.open(paths.campaign_root(), slug).state["invariants"]["context"], self.INSTALLED_CONTEXT)
        self.assertEqual(batch.Batch.open("b1").read()["speed"][0]["spec"]["options"], {"max_context": self.INSTALLED_CONTEXT})
        self.assertTrue(any(note.startswith("the speed series run at context 1048576, the one the launcher starts %s at" % self.MODEL) for note in self.notes), self.notes)

    def test_a_start_with_no_context_is_refused_and_says_which_start_it_is_and_how_to_name_one(self):
        self.installed = dict(self.installed, options={}, context=None, where="its adopted start (`max_context` of `options.start.options`)")
        with self.assertRaisesRegex(scout.ScoutError, r"^model %s has no context in its adopted start \(`max_context` of `options.start.options`\), a whole number of tokens, not None: "
                                                       r"name one with --context$" % self.MODEL):
            self.make(context=None)
        self.assertEqual(self.asked, [])

    def options_of_the_series(self) -> list:
        return [entry["spec"]["options"] for entry in batch.Batch.open("b1").read()["speed"]]

    def test_a_context_that_is_asked_for_is_the_one_measured_and_the_rest_of_the_installed_start_is_kept(self):
        self.installed = dict(self.installed, options={"max_context": 1048576, "spec": 3, "ub": 1024})
        self.make(context=8192)
        self.assertEqual(set(map(json.dumps, self.options_of_the_series())), {json.dumps({"max_context": 8192, "spec": 3, "ub": 1024}, sort_keys=False)})

    def test_the_series_run_the_whole_installed_start_of_a_model_on_its_engine_and_not_the_context_alone(self):
        """`bumpfinal.model_plan` keeps the adopted start whole ("a model that runs with a drafter is not measured without it"); `make` kept the context and dropped the rest, so that the first
        adoption that recorded a drafter, a batch size or an expert cache made every scouted series measure a configuration that nobody runs, A and B alike."""
        adopted = {"max_context": 1048576, "spec": 3, "ub": 1024}
        self.installed = dict(self.installed, options=adopted, context=1048576)
        self.make(context=None)
        self.assertEqual(self.options_of_the_series(), [adopted] * 3)
        self.assertEqual({entry["spec"]["engine"] for entry in batch.Batch.open("b1").read()["speed"]}, {"llama-vulkan"})

    def patches_of_the_series(self) -> list:
        return [entry["spec"]["config_patch"] for entry in batch.Batch.open("b1").read()["speed"]]

    def test_the_series_of_scout_make_run_with_the_patch(self):
        """The start that the launcher makes of the model has the arguments and the variables of its engine too: both arms of each series have them, as they have its options."""
        patch = {"llama": {"llama-vulkan": {"extra_args": ["--no-mmap"], "env": {"GGML_VK_FORCE_MMVQ": "1"}}}}
        self.installed = dict(self.installed, config_patch=patch)
        self.make()
        self.assertEqual(self.patches_of_the_series(), [patch] * 3)

    def test_the_engine_of_the_start_is_judged_with_its_patch(self):
        """The K/V type of a start is in its `config_patch`, and it decides whether an engine holds the context: the matrix was asked for the type of the configuration while the series ran with the start's."""
        patch = {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}
        self.installed = dict(self.installed, config_patch=patch)
        self.make()
        self.assertEqual(self.configs, [{"data_dir": self.data_dir, **patch}])
        self.assertEqual(self.patches_of_the_series(), [patch] * 3)

    def test_the_patch_of_a_start_on_an_engine_of_another_family_means_nothing_to_this_one(self):
        self.installed = dict(self.installed, engine="strata-q4", config_patch={"strata_q4": {"extra_args": ["--promote", "8"]}})
        self.make()
        self.assertEqual(self.patches_of_the_series(), [None] * 3)

    def test_a_patch_that_the_series_would_refuse_is_refused_before_a_job_is_made(self):
        self.installed = dict(self.installed, config_patch={"llama": {"llama-vulkan": {"extra_args": ["-m", "/another.gguf"]}}})
        with self.assertRaisesRegex(scout.ScoutError, "^the speed series of the jobs would be refused: .*-m"):
            self.make()
        self.nothing_was_made()

    def test_the_engine_a_model_is_installed_on_is_the_one_measured_when_it_is_of_the_family(self):
        self.usable, self.choice = ["llama-vulkan", "llama-hip"], "llama-hip"  # the matrix would choose the HIP build, the user's adopted start is on Vulkan
        self.installed = dict(self.installed, engine="llama-vulkan", options={"max_context": self.CONTEXT, "spec": 3}, context=self.CONTEXT)
        self.make()
        self.assertEqual({entry["spec"]["engine"] for entry in batch.Batch.open("b1").read()["speed"]}, {"llama-vulkan"})

    def test_the_options_of_a_start_on_an_engine_of_another_family_mean_nothing_to_this_one(self):
        self.installed = dict(self.installed, engine="strata-q4", options={"max_context": 1048576, "spec": 3, "moe_cache": 1}, context=1048576)
        self.make()
        self.assertEqual(self.options_of_the_series(), [{"max_context": self.CONTEXT}] * 3)

    def test_a_commit_that_changes_only_what_the_drafter_reads_has_an_entry_that_skips_its_numerics_with_the_reason(self):
        self.write_table(dict(TABLE, drafter_paths=[REGISTRY_CPP]))
        self.make()
        entries = {sha: entry for sha, entry in zip(self.scout_json()["jobs"], batch.Batch.open("b1").read()["speed"])}
        drafter, others = entries[self.c["last"]], [entry for sha, entry in entries.items() if sha != self.c["last"]]
        self.assertEqual(drafter["no_numerics"], f"the commit changes only {REGISTRY_CPP}, which only the drafter reads: ref_tool scores the target model, so its numerics would be the "
                                                  "base's bit for bit and measure nothing")
        self.assertTrue(all("no_numerics" not in entry for entry in others))
        self.assertEqual([entry["numerics"] for entry in entries.values()], [True] * 3)  # the others still get theirs after a faster series

    def test_a_commit_that_changes_a_drafter_file_and_another_keeps_its_numerics(self):
        found = dict(TABLE, drafter_paths=[REGISTRY_CPP], skip_paths=["docs/**"])
        entry = {"files": [REGISTRY_CPP, VULKAN]}
        self.assertIsNone(scout.drafter_only(entry, found))
        self.assertIsNone(scout.drafter_only({"files": []}, found))
        self.assertIsNone(scout.drafter_only({"files": ["docs/x.md"]}, found))  # nothing that counts is changed: there is nothing to say
        self.assertRegex(scout.drafter_only({"files": [REGISTRY_CPP, "docs/x.md"]}, found), "^the commit changes only %s," % REGISTRY_CPP)  # a skipped file does not count

    def reviewed_family(self, text: str = "") -> str:
        """`llama` as a family whose code is a stranger's: its patch directory has a README with a table of reviewed pins that holds the pin of its build script (a job's tree is based on
        it, `code.new` asks for its row too) and `text`."""
        write(self.patch_dir, "README.md", "# the review\n\n| Pin | Reviewed | Scope |\n|---|---|---|\n| %s | 2026-12-18 | the pin |\n" % self.pin + text)
        self.start_patch(trees, "REVIEWED_FAMILIES", ("llama",))
        return os.path.join(self.patch_dir, "README.md")

    def test_a_commit_of_a_family_whose_code_is_a_strangers_is_made_into_a_job_only_with_a_row_in_its_review_table(self):
        readme = self.reviewed_family("| %s | 2026-12-18 | the engine |\n" % self.c["clean"])  # one commit is reviewed, the others are not
        with self.assertRaises(scout.ScoutError) as caught:
            self.make()
        message = str(caught.exception)
        self.assertIn("llama's code is a stranger's", message)
        self.assertIn(readme, message)
        self.assertIn("(AGENTS.md)", message)
        self.assertIn("Ask the user whether that exact commit may be reviewed", message)
        self.assertIn("write the row (the full 40-digit hash, the date, what was read)", message)
        self.assertNotIn(self.c["clean"][:12], message)  # the reviewed one is not named
        for name in ("last", "conflict"):
            self.assertIn(self.c[name][:12], message)
        self.nothing_was_made()

    def test_the_pin_the_trees_are_based_on_needs_a_row_too_and_nothing_is_made_without_it(self):
        """`code.new` asks for the row of the commit a tree is based on; `make` asks first, so that the first job is not made and the second refused."""
        readme = self.reviewed_family("\n".join("| %s | 2026-12-18 | the engine |" % self.c[name] for name in ("clean", "last", "conflict")) + "\n")
        write(self.patch_dir, "README.md", read(self.patch_dir, "README.md").replace("| %s | 2026-12-18 | the pin |\n" % self.pin, ""))
        with self.assertRaises(scout.ScoutError) as caught:
            self.make()
        self.assertIn(self.pin[:12], str(caught.exception))
        self.assertIn(readme, str(caught.exception))
        self.nothing_was_made()

    def test_every_commit_with_a_row_is_made_and_a_row_without_a_date_is_no_review(self):
        self.reviewed_family("\n".join("| %s | 2026-12-18 | the engine |" % self.c[name] for name in ("clean", "last", "conflict")) + "\n")
        self.assertEqual(self.make(), "b1")
        self.assertEqual([code.load(job_id)["commits"] for job_id in ("c1", "c2", "c3")], [[self.c[name]] for name in ("clean", "last", "conflict")])
        self.assertIsNone(code.review_problem(code.load("c1")))  # and the build of each asks again: the rows are there
        self.reviewed_family("\n".join("| %s | | the engine |" % self.c[name] for name in ("clean", "last", "conflict")) + "\n")
        self.assertEqual(trees.unreviewed("llama", [self.c["clean"]]), [self.c["clean"]])
        self.assertEqual(trees.unreviewed("llama", ["abbrev"]), ["abbrev"])  # a name that is not a whole commit id is nothing to look up

    def test_a_family_that_is_not_a_strangers_has_no_review_table_to_look_at(self):
        self.assertEqual(trees.unreviewed("llama", [self.c["clean"]]), [])
        self.assertEqual(self.make(), "b1")

    def test_the_report_marks_the_commits_that_have_no_review_and_the_scout_still_lists_them(self):
        self.reviewed_family("| %s | 2026-12-18 | the engine |\n" % self.c["clean"])
        report = read(os.path.join(self.lab, "scouts", self.scout_id), "SCOUT.md")
        scout_id = scout.run("llama", note=self.notes.append, architectures=[])
        text = scout.summary(scout_id)
        self.assertIn("Not reviewed (no row in the table of reviewed pins of", text)
        self.assertIn("so `scout make` refuses them", text)
        self.assertIn("reviewed: `%s`" % self.c["clean"][:12], text)
        self.assertIn(self.c["last"][:12], text)  # still listed
        markdown = read(os.path.join(self.lab, "scouts", scout_id), "SCOUT.md")
        self.assertIn("Not reviewed (no row", markdown)
        self.assertNotIn("Not reviewed", report)  # a scout of a family with no such rule says nothing

    def test_the_python_reader_of_the_review_table_is_the_build_scripts_check(self):
        """`scripts/build-strata-nemochonk.sh` refuses a `PIN=` that is not a dated row of the table with a `grep -Eq`; the scout's refusal reads the table by the same pattern."""
        script = read(os.path.join(REPO, "scripts"), "build-strata-nemochonk.sh")
        self.assertIn('grep -Eq "^\\| $PIN \\| [0-9]{4}-[0-9]{2}-[0-9]{2} \\|" "$REVIEWS"', script)
        self.assertEqual(trees._REVIEW_ROW.format(sha="$PIN").replace("{{", "{").replace("}}", "}"), r"^\| $PIN \| [0-9]{4}-[0-9]{2}-[0-9]{2} \|")
        self.assertEqual(trees.REVIEWED_FAMILIES, ("strata-nemochonk",))
        pinned = re.search(r"(?m)^PIN=([0-9a-f]{40})", script).group(1)
        with mock.patch.object(trees, "FAMILIES", trees._families()):  # the real family: its README is the real review record
            self.assertEqual(trees.review_file("strata-nemochonk"), os.path.join(REPO, "scripts", "strata-nemochonk-patches", "README.md"))
            self.assertEqual(trees.review_where("strata-nemochonk"), os.path.join("scripts", "strata-nemochonk-patches", "README.md"))  # in the repository: as a refusal names it
            self.assertEqual(trees.unreviewed("strata-nemochonk", [pinned]), [])  # the pin that the script builds is a reviewed one: the two readers agree on it
            self.assertEqual(trees.unreviewed("strata-nemochonk", ["0" * 40]), ["0" * 40])

    def test_the_budget_is_the_batchs(self):
        self.make(budget_minutes=90)
        self.assertEqual(batch.Batch.open("b1").read()["budget_minutes"], 90)

    def test_make_refuses_llama_hip_until_its_check_exists(self):
        """The `backend-ops` check of the table names the Vulkan backend: a HIP job would fail it for a reason that is not the commit's."""
        for usable, choice in ((["llama-hip"], "llama-hip"), (["llama-vulkan", "llama-hip"], "llama-hip"), (["llama-hip", "llama-vulkan"], None)):
            with self.subTest(usable=usable, choice=choice):
                self.usable, self.choice = usable, choice
                self.installed = dict(self.installed, engine="llama-hip")  # the model is installed on the HIP build, which is what the series would measure
                with self.assertRaisesRegex(scout.ScoutError, r"scouting for llama-hip is not built: its backend-ops check would need the ROCm backend"):
                    self.make()
                self.nothing_was_made()

    def test_the_flavour_of_a_llama_job_is_vulkan_and_the_engine_is_the_vulkan_one(self):
        self.usable, self.choice = ["llama-hip", "llama-vulkan"], "llama-vulkan"  # the launcher runs the model on Vulkan: that is the engine measured
        self.make()
        job = code.load("c1")
        self.assertEqual(job["flavour"], "vulkan")
        entry = batch.Batch.open("b1").read()["speed"][0]
        self.assertEqual((entry["spec"]["engine"], entry["old_variant"]), ("llama-vulkan", code.base_variant_id(job["tree"], "vulkan")))
        self.assertRegex(entry["old_variant"], r"^llama-vulkan-")

    def test_the_launchers_choice_is_taken_when_it_is_of_the_family_else_the_first_of_the_family(self):
        self.usable, self.choice = ["strata-q4", "llama-vulkan", "llama-hip"], "strata-q4"  # the launcher prefers an engine of another family
        self.make(max_jobs=1)
        self.assertEqual(batch.Batch.open("b1").read()["speed"][0]["spec"]["engine"], "llama-vulkan")
        self.assertEqual(code.load("c1")["flavour"], "vulkan")

    def test_make_refuses_a_model_of_another_family(self):
        self.usable, self.choice = ["strata-q4"], "strata-q4"
        with self.assertRaisesRegex(scout.ScoutError, r"qwen4-heretic.*strata-q4.*llama"):
            self.make()
        self.nothing_was_made()

    def test_make_refuses_what_it_cannot_make_before_it_makes_anything(self):
        bad = {"a scout that does not exist": (dict(scout_id="s9"), "cannot read the scout s9"),
               "a name that is no scout": (dict(scout_id="nosuch"), "no scout 'nosuch'"),
               "a model that is not registered": (dict(model_id="nobody"), "no registered model 'nobody'"),
               "no jobs": (dict(max_jobs=0), "--max"),
               "a bool for jobs": (dict(max_jobs=True), "--max"),
               "a context of zero": (dict(context=0), "context"),
               "a context that is a flag": (dict(context=True), "context"),
               "a budget of zero": (dict(budget_minutes=0), "whole number of minutes")}
        for why, (arguments, pattern) in bad.items():
            with self.subTest(why):
                arguments = {"scout_id": self.scout_id, "model_id": self.MODEL, "context": self.CONTEXT, "note": self.notes.append, **arguments}
                with self.assertRaisesRegex(ValueError, pattern):
                    scout.make(**arguments)
        self.nothing_was_made()

    def test_make_refuses_a_scout_that_has_a_batch(self):
        self.make()
        with self.assertRaisesRegex(scout.ScoutError, "s1 has the batch b1 already"):
            self.make()
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "code"))), ["c1", "c2", "c3"])  # nothing was made by the second

    def test_make_refuses_a_scout_of_another_pin(self):
        write(self.scratch, "scripts/build-fake.sh", f"#!/usr/bin/env bash\nPIN={'1' * 40}\nUPSTREAM=file://{self.up}\n")  # the family has another pin now
        with self.assertRaisesRegex(scout.ScoutError, r"pin of llama is now 111111111111.*s1 was made at " + self.pin[:12]):
            self.make()
        self.nothing_was_made()

    def test_make_refuses_a_scout_with_nothing_to_make(self):
        data = self.scout_json()
        directory = os.path.join(self.lab, "scouts", "s1")
        write(directory, "SCOUT.json", json.dumps(dict(data, candidates=[entry for entry in data["candidates"] if entry["apply"] == "conflict"])))
        with self.assertRaisesRegex(scout.ScoutError, "no candidate to make a job of.*applies clean.*--no-conflicts"):
            self.make(conflicts=False)
        write(directory, "SCOUT.json", json.dumps(dict(data, candidates=[])))
        with self.assertRaisesRegex(scout.ScoutError, "no candidate to make a job of: the scout found none"):
            self.make()
        self.nothing_was_made()

    def test_make_refuses_a_campaign_that_exists_and_a_mirror_that_is_gone(self):
        Campaign.create(paths.campaign_root(), self.model_file, "Q8_0", self.CONTEXT, "scout-s1-" + self.MODEL)
        with self.assertRaisesRegex(scout.ScoutError, "campaign scout-s1-qwen4-heretic exists"):
            self.make()
        self.assertFalse(os.path.exists(os.path.join(self.lab, "code")))
        shutil.rmtree(os.path.join(self.lab, "upstream"))
        with self.assertRaisesRegex(scout.ScoutError, "the mirror .* is gone: run `scripts/overgear scout llama` again"):
            self.make()

    def test_a_speed_arm_that_would_be_refused_stops_make_before_any_job_or_campaign(self):
        with mock.patch.object(scout.arms, "check_spec", side_effect=scout.arms.ArmError("arm 'old': the options are not the engine's")):
            with self.assertRaisesRegex(scout.ScoutError, "the speed series of the jobs would be refused: arm 'old': the options are not the engine's"):
                self.make()
        self.nothing_was_made()

    def test_make_does_not_use_the_network(self):
        """A commit's patch is read from the mirror as it is: a blob the mirror lacks is an error, not a fetch from the upstream."""
        mirror = scout.mirror_path("llama")
        shutil.rmtree(mirror)
        git(self.scratch, "clone", "-q", "--bare", "--filter=blob:none", f"file://{self.up}", mirror)  # blobs not fetched: a scout that had never looked at them
        with self.assertRaisesRegex(scout.ScoutError, "git show .*failed"):
            scout.change("llama", self.c["clean"], offline=True)
        for name in ("clean", "last", "conflict"):
            self.assertTrue(scout.change("llama", self.c[name]))  # the scout's own read may fetch it, as the scout's check of each candidate did
            self.assertTrue(scout.change("llama", self.c[name], offline=True))  # and then it is there
        self.write_script("file:///nowhere/at/all")  # make never asks the upstream for anything, whatever the script says of it
        self.make()
        self.assertEqual(self.scout_json()["batch"], "b1")

    def test_every_patch_is_read_before_the_first_job_is_made(self):
        """A patch the mirror lost fails `make` with no job made, not after some."""
        mirror = scout.mirror_path("llama")
        shutil.rmtree(mirror)
        git(self.scratch, "clone", "-q", "--bare", "--filter=blob:none", f"file://{self.up}", mirror)  # no blobs
        self.assertTrue(scout.change("llama", self.c["clean"]))  # the first candidate's patch is there, the second one's is not
        with self.assertRaisesRegex(scout.ScoutError, "git show .*failed"):
            self.make()
        self.nothing_was_made()

    def test_a_job_that_fails_to_be_made_leaves_the_scout_as_it_was(self):
        real = code.new
        calls = []

        def failing(*args, **kwargs):
            calls.append(kwargs["label"])
            if len(calls) == 2:
                raise code.CodeError("the second job cannot be made")
            return real(*args, **kwargs)

        with mock.patch.object(code, "new", failing), self.assertRaisesRegex(code.CodeError, "second job"):
            self.make()
        self.assertNotIn("batch", self.scout_json())
        self.assertNotIn("jobs", self.scout_json())
        self.assertFalse(os.path.exists(os.path.join(self.scratch, "xdg", "firemine", "overgear", "scout-s1-" + self.MODEL)))  # no campaign yet: its hash is the slow part


class UsableEnginesTest(PhasesBase):
    """The launcher's matrix on the fake machine of test_arms: the engines that can run the registered model at a context."""

    def test_the_engines_that_can_run_the_model_and_the_one_the_launcher_picks(self):
        usable, choice = scout.usable_engines(self.cfg, self.model_id, MACHINE_CONTEXT, root=self.root)
        self.assertEqual((usable, choice), (["llama-vulkan"], "llama-vulkan"))  # the fake engine is built as llama-vulkan only
        usable, choice = scout.usable_engines(self.with_llama_hip(), self.model_id, MACHINE_CONTEXT, root=self.root)
        self.assertEqual(usable, ["llama-vulkan", "llama-hip"])
        self.assertIn(choice, usable)

    def test_an_engine_that_cannot_run_it_at_that_context_is_not_among_them(self):
        self.short_of_memory()
        with self.assertRaisesRegex(scout.ScoutError, r"no engine can run %s at context %d" % (self.model_id, MACHINE_CONTEXT)):
            scout.usable_engines(self.cfg, self.model_id, MACHINE_CONTEXT, root=self.root)

    def test_a_model_that_is_not_registered_is_an_error(self):
        with self.assertRaisesRegex(scout.ScoutError, "no registered model 'nobody'"):
            scout.usable_engines(self.cfg, "nobody", MACHINE_CONTEXT, root=self.root)

    def test_the_k_v_type_of_the_configuration_decides_whether_an_engine_holds_the_context(self):
        """What `make` lays the start's `config_patch` for: the 13 layers of this model that cache every token take 13 GiB for 1048576 of them in f16 and 6.9 in q8_0, and the card has 12."""
        self.put("sys/class/drm/card1/device/mem_info_vram_total", "%d\n" % (12 << 30))
        registry, context = self.registry(), 1048576
        model_id = registry.add(registry.describe(fixtures.swa_gguf(self.work)))["id"]
        with self.assertRaisesRegex(scout.ScoutError, "no engine can run %s at context %d" % (model_id, context)):
            scout.usable_engines(self.cfg, model_id, context, root=self.root)
        patched = arms.patch_config(self.cfg, {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}})
        self.assertEqual(scout.usable_engines(patched, model_id, context, root=self.root), (["llama-vulkan"], "llama-vulkan"))

    def test_a_configuration_that_no_adapter_is_made_from_is_said_in_one_line(self):
        """A patch is checked for what it changes and not for the values that it gives: the adapter refuses one that it does not take."""
        patched = arms.patch_config(self.cfg, {"llama": {"llama-vulkan": {"kv_type": "q7_0"}}})
        with self.assertRaisesRegex(scout.ScoutError, r"^the launcher refuses the configuration of the start of %s: llama-vulkan kv_type must be one of " % self.model_id):
            scout.usable_engines(patched, self.model_id, MACHINE_CONTEXT, root=self.root)

    def planned(self):
        real = scout.phases._planning_machine
        patcher = mock.patch.object(scout.phases, "_planning_machine", lambda config, root: real(config, self.root))  # the machine the fake sysfs says, not the one the tests run on
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_start_of_a_model_is_its_adopted_one_or_the_one_the_launcher_makes_of_it(self):
        self.planned()
        start = scout.installed_start(self.cfg, self.model_id)  # no adopted start: the launcher's own, the matrix's choice and the context of its row
        self.assertEqual((start["engine"], start["options"], start["config_patch"], start["where"]),
                         ("llama-vulkan", {"max_context": start["context"]}, None, "the start that the launcher makes of it (the row of the matrix's choice)"))
        self.assertIsInstance(start["context"], int)
        self.assertGreaterEqual(start["context"], 1)
        self.registry().set_start(self.model_id, {"engine": "strata-q4", "options": {"max_context": 1048576, "kv": "q8_0"}})
        with mock.patch.object(scout.firemine_cli, "local_app", side_effect=AssertionError("an adopted start is read from the registry")):
            self.assertEqual(scout.installed_start(self.cfg, self.model_id), {"engine": "strata-q4", "options": {"max_context": 1048576, "kv": "q8_0"}, "config_patch": None, "context": 1048576,
                                                                              "where": "its adopted start (`max_context` of `options.start.options`)"})
        self.registry().set_start(self.model_id, {"engine": "strata-q4", "options": {}})
        self.assertEqual(scout.installed_start(self.cfg, self.model_id)["context"], None)  # what the caller does with a start that has no context is the caller's to say
        self.registry().set_start(self.model_id, {"options": {"max_context": 4096}})
        with self.assertRaisesRegex(scout.ScoutError, "adopted start that is not an engine and its options"):
            scout.installed_start(self.cfg, self.model_id)
        with self.assertRaisesRegex(scout.ScoutError, "no registered model 'nobody'"):
            scout.installed_start(self.cfg, "nobody")

    def test_installed_start_has_the_patch(self):
        """What the launcher lays for the start: the part of its `config_patch` that the configuration does not hold, so that an arm that is made with it says no word twice."""
        words, kv = {"llama": {"llama-vulkan": {"extra_args": ["--no-mmap"]}}}, {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}
        both = {"llama": {"llama-vulkan": {**words["llama"]["llama-vulkan"], **kv["llama"]["llama-vulkan"]}}}
        adopted = {"engine": "llama-vulkan", "options": {"max_context": 4096}}
        self.registry().set_start(self.model_id, {**adopted, "config_patch": both})
        for config, laid in ((self.cfg, both), (arms.patch_config(self.cfg, words), kv), (arms.patch_config(self.cfg, both), None)):
            self.assertEqual(scout.installed_start(config, self.model_id)["config_patch"], laid)
        for start in (adopted, {**adopted, "config_patch": None}):  # a start that was written before a start could hold one, and one that has none
            self.registry().set_start(self.model_id, start)
            self.assertIsNone(scout.installed_start(self.cfg, self.model_id)["config_patch"])

    def test_a_patch_that_the_launcher_would_refuse_is_said_with_its_words(self):
        for patch, why in (("--no-mmap", "config_patch must be an object or null, got str"), ({"strata_q4": {"spec": 4}}, "config_patch key 'strata_q4' is refused: it is the configuration of another engine")):
            with self.subTest(patch=patch):
                self.registry().set_start(self.model_id, {"engine": "llama-vulkan", "options": {"max_context": 4096}, "config_patch": patch})
                with self.assertRaisesRegex(scout.ScoutError, "^model %s has an adopted start that the launcher refuses: %s" % (self.model_id, why)):
                    scout.installed_start(self.cfg, self.model_id)

    def test_a_start_that_the_launcher_would_refuse_is_said_with_its_words(self):
        self.planned()
        self.short_of_memory()
        with self.assertRaisesRegex(scout.ScoutError, r"has no adopted start, and the launcher would not start it as it is: "):
            scout.installed_start(self.cfg, self.model_id)

    def test_the_family_of_an_engine(self):
        self.assertEqual([scout.engine_family(name) for name in ("llama-vulkan", "llama-hip", "llama-next-vulkan", "llama-next-hip", "strata", "strata-inkling", "strata-q4")],
                         ["llama", "llama", "llama-next", "llama-next", "strata", "strata", "strata-q4"])
        for name in ("comfyui", "llama-cuda", "llama-next", "llama-next-cuda"):  # a name that begins like an engine of llama.cpp is not one: the table decides
            with self.subTest(engine=name), self.assertRaisesRegex(scout.ScoutError, "no family"):
                scout.engine_family(name)

    def test_the_flavour_of_an_engine_and_the_refusal_of_hip(self):
        self.assertEqual([scout.flavour_of(name, "scouting") for name in ("llama-vulkan", "llama-next-vulkan", "strata", "strata-q4")], ["vulkan", "vulkan", None, None])
        for name in ("llama-hip", "llama-next-hip"):
            with self.subTest(engine=name), self.assertRaisesRegex(scout.ScoutError, r"scouting for %s is not built: its backend-ops check would need the ROCm backend" % name):
                scout.flavour_of(name, "scouting")



class CommandTest(unittest.TestCase):
    def run_command(self, *argv):
        calls = []

        def fake_run(family, max_candidates=None, note=print, architectures=None, about=None):
            self.about = about
            calls.append((family, max_candidates, architectures))  # None: `run` reads the registry itself, for llama.cpp
            return "s7"

        out = io.StringIO()
        with mock.patch.object(scout, "run", fake_run), mock.patch.object(scout, "summary", return_value="the summary\n"), contextlib.redirect_stdout(out):
            code = cli.main(["scout", *argv])
        return code, calls, out.getvalue()

    def test_the_command_scouts_the_family_and_leaves_the_architectures_to_run(self):
        self.assertEqual(self.run_command("llama")[:2], (0, [("llama", scout.DEFAULT_MAX, None)]))
        self.assertEqual(scout.DEFAULT_MAX, 20)
        self.assertEqual(self.run_command("strata-q4", "--max", "5")[:2], (0, [("strata-q4", 5, None)]))
        self.assertEqual(self.run_command("llama-next", "--max", "3")[:2], (0, [("llama-next", 3, None)]))
        self.assertIsNone(self.about)
        self.assertEqual(self.run_command("llama", "--about", "MUL_MAT, FLASH_ATTN_EXT")[0], 0)
        self.assertEqual(self.about, ["MUL_MAT", "FLASH_ATTN_EXT"])
        code, calls, out = self.run_command("strata")
        self.assertEqual((code, calls), (0, [("strata", 20, None)]))
        self.assertEqual(out, "the summary\n")

    def test_a_family_that_does_not_exist_and_a_max_below_one_are_mistakes_of_the_command_line(self):
        for argv in (["nosuch"], ["llama", "--max", "0"], ["llama", "--max", "x"], [], ["make"], ["make", "s1"], ["make", "--model", "m"],
                     ["make", "s1", "--model", "m", "--max", "0"], ["make", "s1", "--model", "m", "--context", "0"], ["make", "s1", "--model", "m", "--context", "big"],
                     ["make", "s1", "--model", "m", "--budget-minutes", "soon"], ["make", "s1", "--model", "m", "--no-such-option"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                cli.main(["scout", *argv])
            self.assertEqual(stop.exception.code, 2)

    def test_make_is_a_command_of_its_own_and_takes_the_options_of_the_plan(self):
        calls = []

        def fake_make(scout_id, model_id, context=None, max_jobs=None, conflicts=True, budget_minutes=None, driver=None, note=print, again=False, commits=None):
            calls.append((scout_id, model_id, context, max_jobs, conflicts, budget_minutes, driver, again, commits))
            return "b4"

        out = io.StringIO()
        with mock.patch.object(scout, "make", fake_make), mock.patch.object(scout, "made_summary", return_value="the jobs\n"), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["scout", "make", "s3", "--model", "m1"]), 0)
            self.assertEqual(cli.main(["scout", "make", "s3", "--model", "m1", "--context", "8192", "--max", "2", "--no-conflicts", "--budget-minutes", "90",
                                       "--driver", "local", "--again", "--commit", "b11253a", "--commit", "4f96610"]), 0)
        self.assertEqual(calls, [("s3", "m1", None, scout.DEFAULT_JOBS, True, batch.DEFAULT_BUDGET_MINUTES, None, False, None),
                                 ("s3", "m1", 8192, 2, False, 90, "local", True, ["b11253a", "4f96610"])])
        self.assertEqual(out.getvalue(), "the jobs\n" * 2)
        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
            cli.main(["scout", "make", "s3", "--model", "m1", "--driver", "gpt"])
        self.assertEqual(stop.exception.code, 2)  # the driver is one of the drivers there are

    def test_the_command_says_what_went_wrong_in_one_line(self):
        err = io.StringIO()
        with mock.patch.object(scout, "run", side_effect=scout.ScoutError("the mirror is broken")), contextlib.redirect_stderr(err):
            self.assertEqual(cli.main(["scout", "strata"]), 1)
        self.assertEqual(err.getvalue(), "overgear: the mirror is broken\n")

    def test_the_command_is_registered(self):
        cli.build_parser()
        self.assertIn("scout", cli.COMMANDS)
        self.assertIn("scout", cli.MODULES)


class MakeCommandTest(MakeBase):
    def test_the_command_prints_the_batch_and_how_to_run_it(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["scout", "make", "s1", "--model", self.MODEL, "--context", str(self.CONTEXT)]), 0)
        text = out.getvalue()
        self.assertIn("batch b1", text)
        self.assertIn("scripts/overgear batch run b1", text)
        for name, job_id, how in (("clean", "c1", "driverless"), ("last", "c2", "driverless"), ("conflict", "c3", "for the brain")):
            self.assertRegex(text, r"%s %s .*%s" % (self.c[name][:12], job_id, how))
        self.assertIn("scout-s1-" + self.MODEL, text)  # the campaign the speed series are in
        self.assertTrue(text.endswith(scout.made_summary("s1")))  # after the notes of the jobs it made

    def test_a_refusal_is_one_line_and_exit_code_1(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["scout", "make", "s9", "--model", self.MODEL]), 1)
        self.assertEqual(err.getvalue().count("\n"), 1)
        self.assertRegex(err.getvalue(), r"^overgear: cannot read the scout s9")


class SummaryTest(ScoutBase):
    def test_the_summary_names_the_scout_the_counts_and_every_candidate(self):
        scout_id = scout.run("llama", note=self.notes.append, architectures=[])
        text = scout.summary(scout_id)
        self.assertIn("scout s1: llama", text)
        self.assertIn(self.pin[:12], text)
        self.assertIn("3 candidates (2 apply clean, 1 conflict), 10 left out; merges: 2, touching watched paths: 1", text)
        for name in ("clean", "conflict", "last"):
            self.assertIn(self.c[name][:12], text)
        self.assertNotIn(self.c["docs"][:12], text)
        self.assertIn(os.path.join(self.lab, "scouts", "s1", "SCOUT.md"), text)

    def prscout_report(self, number: int, family: str) -> None:
        directory = os.path.join(self.lab, "prscout", "r%d" % number)
        os.makedirs(directory)
        with open(os.path.join(directory, "PRSCOUT.json"), "w", encoding="utf-8") as handle:
            json.dump({"id": "r%d" % number, "family": family}, handle)

    def test_the_report_and_the_summary_end_with_the_pointer_to_the_open_pull_requests_and_the_newest_report_of_the_family(self):
        """The scout reads the merged commits of one branch, and an open pull request is not one of them (Niko1221/Strata #10138 was missed that way): a reader of SCOUT.md is told where
        they are, and which report is the newest of the family, without the network."""
        self.prscout_report(1, "llama")
        self.prscout_report(2, "strata")
        self.prscout_report(3, "llama")
        self.prscout_report(4, "strata")
        scout_id = scout.run("llama", note=self.notes.append, architectures=[])
        report = read(os.path.join(self.lab, "scouts", scout_id), "SCOUT.md")
        summary = scout.summary(scout_id)
        sentence = ("Open pull requests are not listed here (the scout reads the merged commits of one branch): `scripts/overgear prscout llama` lists them, and the newest report of it "
                    "for this family is `r3` (`%s`)." % os.path.join(self.lab, "prscout", "r3", "PRSCOUT.md"))
        self.assertTrue(report.endswith("\n" + sentence + "\n"), report[-400:])
        self.assertTrue(summary.endswith(sentence + "\n"), summary[-400:])
        self.assertEqual(summary.splitlines()[-2], "written: " + os.path.join(self.lab, "scouts", scout_id, "SCOUT.md"))  # the pointer is the last line, after where the report is

    def test_a_family_with_no_prscout_report_is_told_there_is_none_yet(self):
        self.prscout_report(1, "strata")
        scout_id = scout.run("llama", note=self.notes.append, architectures=[])
        sentence = ("Open pull requests are not listed here (the scout reads the merged commits of one branch): `scripts/overgear prscout llama` lists them, and there is no report of it "
                    "for this family yet.")
        self.assertTrue(read(os.path.join(self.lab, "scouts", scout_id), "SCOUT.md").endswith("\n" + sentence + "\n"))
        self.assertTrue(scout.summary(scout_id).endswith(sentence + "\n"))


if __name__ == "__main__":
    unittest.main()


class CardAloneTest(unittest.TestCase):
    """Every check of a strata-nemochonk code job that runs on the card sees the card alone: with the built-in Radeon graphics as a second device, nc_unit_test crashed after its
    peer test (2026-12-21), so a precheck refused every job on an engine that passes all its tests."""

    def test_every_gpu_check_of_the_family_names_the_card(self):
        from overgear import improve, kernel
        table = scout.table("strata-nemochonk")
        found = [check for check in table["checks"] if check.get("gpu")] + [kernel.check_of("strata-nemochonk")]
        self.assertTrue(found)
        for check in found:
            self.assertEqual(check["env"].get("HIP_VISIBLE_DEVICES"), "0", check["name"])
        self.assertEqual(improve.CARD_ENV, {"HIP_VISIBLE_DEVICES": "0"})
