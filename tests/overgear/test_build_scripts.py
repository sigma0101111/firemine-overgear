"""scripts/build-llama.sh, build-llama-next.sh, build-llama-fm.sh, build-strata.sh, build-strata-q4.sh and build-strata-nemochonk.sh build a given tree into a given directory.

`--tree DIR --out DIR [--tests] [--jobs N]` is what overgear's variants use: the pinned engine source plus a change, built with
exactly the flags of the pinned build into a directory of its own. A pinned build is made in the folder beside the one in use and takes
its place by a link (`PlaceBuildTest`; the functions of `scripts/build-place.sh` alone are in test_build_place.py). Each test runs a copy of
the scripts inside a temporary repository, with fake `git`, `cmake`, `ninja`, `glslc`, `ccache`, `ldd`, `date`, `c++` and `python` first on PATH
that append their argv to a log, a fake ROCm, and `HOME`, `XDG_CACHE_HOME` and `XDG_DATA_HOME` in a temporary directory: nothing is
fetched, nothing is compiled, and neither the repository's build directories nor ~/.cache/firemine are touched. The fakes answer what the
scripts ask: `git rev-parse HEAD` prints the pin read from the script (`PlaceBuildTest` runs the real git, on a small upstream of its own),
a build writes the programs it was asked for, a fake built `strata` prints its geometry, and `python -m venv DIR` makes a
`DIR/bin/python`, which keeps the list that its `pip` was given in `DIR/installed`."""

import ast
import fcntl
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

from firemine import build_stamp
from overgear import mend, trees
from tests.overgear.test_build_place import files_of, git

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = ("build-llama.sh", "build-llama-next.sh", "build-llama-fm.sh", "build-strata.sh", "build-strata-q4.sh", "build-strata-nemochonk.sh", "build-place.sh")
PATCH_DIRS = ("llama-patches", "llama-next-patches", "llama-fm-patches", "strata-patches", "strata-q4-patches", "strata-nemochonk-patches")
LLAMA_SCRIPTS = ("build-llama.sh", "build-llama-next.sh", "build-llama-fm.sh")
PARITY_TARGETS = ["gdn_parity", "qsa_parity", "gr_parity", "native_expert_parity"]
CXX_LAUNCHERS = ["-DCMAKE_C_COMPILER_LAUNCHER=ccache", "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"]
HIP_LAUNCHER = "-DCMAKE_HIP_COMPILER_LAUNCHER=ccache"
# The time at which the fakes say that a stamp is made, and the later one at which the name of a build changes place.
STAMP_TIME, CHANGE_TIME = "2026-12-18T10:00:00+01:00", "2026-12-18T10:02:00+01:00"

# The fake git (bash, because a build applies dozens of patches): it appends ["git", *argv] to $FAKE_LOG, and then is the program $REAL_GIT, or answers the few questions the scripts ask of a checkout.
FAKE_GIT = r'''#!/bin/bash
line='["git"'
for word in "$@"; do word="${word//\\/\\\\}"; line+=", \"${word//\"/\\\"}\""; done
printf '%s]\n' "$line" >> "$FAKE_LOG"
[[ -z "${REAL_GIT:-}" ]] || exec "$REAL_GIT" "$@"
dir="$2"
# FAKE_STALE: a checkout that has the commit of the pin only when something has been fetched into it.
fetched() { [[ -z "${FAKE_STALE:-}" ]] || grep -q '"fetch"' "$FAKE_LOG"; }
case "$3 ${4:-}" in
"init "*) mkdir -p "$dir/.git" ;;
"rev-parse --absolute-git-dir") [[ -d "$dir/.git" ]] && realpath "$dir/.git" || exit 128 ;;
"rev-parse HEAD") if fetched; then echo "$FAKE_PIN"; else echo 0000000000000000000000000000000000000000; fi ;;
"cat-file -e") fetched || exit 128 ;;
"checkout "*) mkdir -p "$dir/terminal"; echo "fastapi==0.115.6" > "$dir/terminal/requirements.txt" ;;
esac
'''

# What the scripts ask of the system: the libraries of a built program (FAKE_LOST: the name of one that is not there) and the time (FAKE_NOW).
FAKE_LDD = r'''#!/bin/bash
[[ -z "${FAKE_LOST:-}" ]] || printf '\t%s => not found\n' "$FAKE_LOST"
'''
FAKE_DATE = r'''#!/bin/bash
echo "$FAKE_NOW"
'''
# A C++ compiler is asked for one thing, where it finds the Vulkan library: it answers with the bare name when there is none (FAKE_NO_VULKAN).
FAKE_CXX = r'''#!/bin/bash
[[ "$*" == -print-file-name=libvulkan.so ]] || exit 1
if [[ -n "${FAKE_NO_VULKAN:-}" ]]; then echo libvulkan.so; else echo /usr/lib/libvulkan.so; fi
'''

# One program under every other name: it appends [name, *argv] to $FAKE_LOG and answers the few questions the scripts ask. A build starts seven of them, so it starts Python without `site` and does
# without `json` (6 ms and not 15): a line of the log is a Python literal (`literals`).
FAKE_TOOL = "#!%s -S" % sys.executable + r'''
import os, stat, sys

name = os.path.basename(sys.argv[0])
argv = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write("%r\n" % [name, *argv])


def write_executable(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


if name == "cmake" and os.environ.get("FAKE_ENV_LOG"):
    # What a compile launched by this call would inherit of ccache's configuration.
    with open(os.environ["FAKE_ENV_LOG"], "a") as seen:
        seen.write("%r\n" % {"call": "build" if argv[:1] == ["--build"] else "configure", **{key: value for key, value in os.environ.items() if key.startswith("CCACHE_")}})
if name == "cmake" and os.environ.get("FAKE_WATCH"):
    # FAKE_WATCH: a file whose presence is noted at every cmake call, to see that the old stamp is gone before the build starts.
    with open(os.environ["FAKE_WATCH_LOG"], "a") as watch:
        watch.write("%s %s\n" % (argv[0] if argv[:1] == ["--build"] else "configure", os.path.exists(os.environ["FAKE_WATCH"])))
if name == "cmake" and argv[:1] == ["--build"]:
    # FAKE_BUILD_FAIL: a compile that stops half way, in every build (`1`) or in those of the folders that begin with the word (`hip`).
    fail = os.environ.get("FAKE_BUILD_FAIL")
    if fail and (fail == "1" or os.path.basename(argv[1]).startswith(fail)):
        write_executable(os.path.join(argv[1], "half-of-it"), "")
        print("error: the compile failed", file=sys.stderr)
        sys.exit(1)
    # The programs of the targets, where the real builds put them. `strata` answers its geometry and the NemoChonk engine its version without touching the GPU
    # (FAKE_GEOMETRY, FAKE_VERSION: another program); nc_unit_test is only made when it is a target.
    programs = {"llama-server": ("bin/llama-server", "exit 0"), "llama-quantize": ("bin/llama-quantize", "exit 0"), "strata-inkling": ("src/inkling2/strata-inkling", "exit 0"), "strata-vision": ("bin/strata-vision", "exit 0"),
                "strata": ("strata", '[ "$1" = --geometry ] && echo "%s"\nexit 0' % os.environ.get("FAKE_GEOMETRY", "q4_lite")),
                "strata-nemochonk": ("strata-nemochonk", '[ "$1" = --version ] && echo "%s"\nexit 0' % os.environ.get("FAKE_VERSION", "strata-nemochonk 0.1.84"))}
    for target in argv:
        if target in programs:
            write_executable(os.path.join(argv[1], programs[target][0]), "#!/bin/sh\n%s\n" % programs[target][1])
    if "llama-server" in argv:
        open(os.path.join(argv[1], "bin", "libllama.so"), "w").close()
    if "nc_unit_test" in argv:
        write_executable(os.path.join(argv[1], "nc_unit_test"), os.environ["FAKE_UNIT_TEST"])
elif name == "cmake" and "-B" in argv:
    # What a configure leaves in the build directory: the options it was given.
    os.makedirs(argv[argv.index("-B") + 1], exist_ok=True)
    with open(os.path.join(argv[argv.index("-B") + 1], "CMakeCache.txt"), "w") as cache:
        cache.writelines("%s:UNINITIALIZED=%s\n" % tuple(word[2:].split("=", 1)) for word in argv if word.startswith("-D"))
elif name == "python" and argv[:2] == ["-m", "firemine.llama_arch"]:
    # The architectures of the checkout or the tree, or those that draft among a list; FAKE_ARCH_FAIL, FAKE_DRAFTS_FAIL: a source that cannot be read.
    drafts = "--draft-vocabulary" in argv
    if os.environ.get("FAKE_DRAFTS_FAIL" if drafts else "FAKE_ARCH_FAIL"):
        print("error: no table", file=sys.stderr)
        sys.exit(1)
    print("llama" if drafts else "llama\nnemochonk")
elif name == "python" and argv[:2] == ["-m", "firemine.build_stamp"]:
    # The stamp of the build, as the real module makes it but for the versions of the tools (FAKE_TOOLS) and the time (FAKE_STAMP_NOW); FAKE_STAMP_FAIL: a script or a patch directory that cannot be read.
    if os.environ.get("FAKE_STAMP_FAIL"):
        print("build_stamp: no PIN= line", file=sys.stderr)
        sys.exit(1)
    sys.path.insert(0, os.environ["FAKE_REPO"])
    from firemine import build_stamp
    build_stamp.tool_version = lambda spec: (spec.partition("=")[0], os.environ["FAKE_TOOLS"])
    build_stamp._now = lambda: os.environ["FAKE_STAMP_NOW"]
    sys.exit(build_stamp.main(argv[2:]))
elif name.startswith("python") and argv[:2] == ["-m", "venv"]:
    write_executable(os.path.join(argv[2], "bin", "python"), open(sys.argv[0]).read())
    open(os.path.join(argv[2], "pyvenv.cfg"), "w").close()
elif name == "python" and argv[:3] == ["-m", "pip", "install"]:
    # FAKE_PIP_FAIL: no package can be installed.
    if os.environ.get("FAKE_PIP_FAIL"):
        print("ERROR: No matching distribution found", file=sys.stderr)
        sys.exit(1)
    with open(os.path.join(os.path.dirname(os.path.dirname(sys.argv[0])), "installed"), "w") as installed:
        installed.write(open(argv[-1]).read())
elif name.startswith("python") and argv[:3] == ["-m", "firemine.system", "missing"]:
    # An environment lacks the packages that its file `lost` names.
    lost = os.path.join(os.path.dirname(os.path.dirname(argv[3])), "lost")
    if os.path.exists(lost):
        print(open(lost).read(), end="")
        sys.exit(1)
elif name == "python" and argv[:1] == ["-c"]:
    print("3.15.0")
elif name == "python" and argv[-1:] == ["--help"]:
    sys.exit(int(os.environ.get("FAKE_SERVER_EXIT", "0")))
'''

# The unit test of the NemoChonk engine, which the fake cmake writes when it is a target (it takes the text from FAKE_UNIT_TEST): it logs whether the GPU lock is held while it runs, which card it was shown and whether the build already has its stamp, and exits with FAKE_UNIT_EXIT.
UNIT_TEST = r'''#!/usr/bin/env python3
import json, os, subprocess, sys

os.makedirs(os.path.dirname(os.environ["FAKE_LOCK"]), exist_ok=True)
held = subprocess.run(["flock", "-n", os.environ["FAKE_LOCK"], "true"]).returncode != 0
with open(os.environ["FAKE_LOG"], "a") as log:
    stamped = os.path.exists(os.path.join(os.path.dirname(sys.argv[0]), "build-stamp.json"))
    log.write(json.dumps(["nc_unit_test", "locked" if held else "free", os.environ.get("HIP_VISIBLE_DEVICES", ""), "stamped" if stamped else "unstamped"]) + "\n")
print("nc_unit_test: all passed" if not os.environ.get("FAKE_UNIT_EXIT") else "nc_unit_test: a test failed")
sys.exit(int(os.environ.get("FAKE_UNIT_EXIT", "0")))
'''


def literals(path):
    """The lines of a log of the fake tools: each is a Python literal (the lines of `FAKE_GIT` and `UNIT_TEST` are JSON lists of strings, which are literals too)."""
    return [ast.literal_eval(line) for line in path.read_text().splitlines()]


class BuildScriptBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="build-scripts-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.repo = self.tmp / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        for name in SCRIPTS:
            shutil.copy2(REPO / "scripts" / name, self.repo / "scripts" / name)
        for name in PATCH_DIRS:
            os.symlink(REPO / "scripts" / name, self.repo / "scripts" / name)
        self.fakes = self.tmp / "fakes"
        self.fakes.mkdir()
        for name, program in {"git": FAKE_GIT, "ldd": FAKE_LDD, "date": FAKE_DATE, "c++": FAKE_CXX, **dict.fromkeys(("cmake", "ninja", "glslc", "ccache", "python"), FAKE_TOOL)}.items():
            self.fake(name, program)
        self.rocm = self.tmp / "rocm"
        for package in ("hip", "hipblas", "hipblaslt", "rocblas"):
            (self.rocm / "lib" / "cmake" / package).mkdir(parents=True)
        clang = self.rocm / "lib" / "llvm" / "bin" / "clang++"
        clang.parent.mkdir(parents=True)
        clang.write_text("#!/bin/sh\n")
        clang.chmod(0o755)
        self.cache = self.tmp / "cache"
        for headers in ("Vulkan-Headers", "SPIRV-Headers"):   # present: the Vulkan build clones nothing, whatever the system has
            (self.cache / "firemine" / headers).mkdir(parents=True)
        self.data = self.tmp / "data"
        self.tree = self.tmp / "tree"
        (self.tree / "engine" / "src" / "nemochonk").mkdir(parents=True)
        (self.tree / "engine" / "src" / "nemochonk" / "CMakeLists.txt").write_text("")
        self.out = self.tmp / "out"
        self.log = self.tmp / "calls.log"
        self.log.write_text("")
        self.work = self.tmp / "elsewhere"   # the scripts must not depend on the directory they are started in
        self.work.mkdir()

    def fake(self, name, program):
        tool = self.fakes / name
        tool.write_text(program)
        tool.chmod(0o755)

    def environment(self, script, **extra):
        text = (REPO / "scripts" / script).read_text()
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("XDG_", "FIREMINE_", "GIT_")) and key not in ("PYTHON", "ROCM_PATH", "STRATA_TEST_TARGETS", "VULKAN_SDK")}
        # What a caller may have exported: the scripts' own variables must not be read from the environment.
        env.update(TREE=str(self.tmp / "inherited-tree"), OUT=str(self.tmp / "inherited-out"), JOBS="7", AGAIN="1", BACK="1", ONLY_PYTHON="1", VENV=str(self.tmp / "inherited-venv"))
        env.update(HOME=str(self.tmp / "home"), XDG_CACHE_HOME=str(self.cache), XDG_DATA_HOME=str(self.data),
                   ROCM_PATH=str(self.rocm), PYTHON=str(self.fakes / "python"),
                   PATH=f"{self.fakes}{os.pathsep}{os.environ['PATH']}", FAKE_LOG=str(self.log),
                   FAKE_PIN=re.search(r"^PIN=([0-9a-f]{40})", text, re.M).group(1), FAKE_REPO=str(REPO), FAKE_TOOLS="fake 1.0", FAKE_STAMP_NOW=STAMP_TIME, FAKE_NOW=CHANGE_TIME,
                   FAKE_LOCK=str(self.cache / "firemine" / "gpu-gate" / "gpu.lock"), FAKE_UNIT_TEST=UNIT_TEST, FAKE_ENV_LOG=str(self.tmp / "env.log"))
        env.update(extra)
        return env

    def run_script(self, name, *args, expect=0, **env):
        """Run the copy of a script in the temporary repository; `expect` is the exit code it must give."""
        done = subprocess.run(["bash", str(self.repo / "scripts" / name), *args], cwd=self.work, env=self.environment(name, **env),
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, expect, f"{name} {args}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}")
        return done

    def calls(self, tool=None):
        lines = literals(self.log)
        return [line for line in lines if tool is None or line[0] == tool]

    def forget(self):
        self.log.write_text("")

    def stamp_calls(self):
        return [index for index, call in enumerate(self.calls()) if call[:3] == ["python", "-m", "firemine.build_stamp"]]

    def tools_of(self, *names, hip=False):
        """The `--tool` options a build is stamped with: the names, and the HIP compiler of the fake ROCm."""
        found = [word for name in names for word in ("--tool", name)]
        return found + (["--tool", "hipcxx=%s" % (self.rocm / "lib" / "llvm" / "bin" / "clang++")] if hip else [])

    def assert_stamped(self, build, script, patches, tools):
        """The pinned build that the name `build` leads to holds the stamp of `script`, `patches` and `tools`, written whole, and no half-written file. The stamp was asked for once
        for the name, with the name (the stamp of the build in use is read there) and the tools, before anything was fetched or compiled, and `since` is the time at which the build
        took its place."""
        stamp = build / "build-stamp.json"
        copy, directory = self.repo / "scripts" / script, self.repo / "scripts" / patches
        made = build_stamp.stamp(str(copy), str(directory), now=CHANGE_TIME)
        self.assertEqual(json.loads(stamp.read_text()), {**made, "tools": {word.split("=")[0]: "fake 1.0" for before, word in zip(tools, tools[1:]) if before == "--tool"}})
        self.assertTrue(stamp.read_text().endswith("}\n"))
        self.assertFalse([path.name for path in build.iterdir() if path.name.endswith(".new")], "no half-written file is left")
        asked = [self.calls()[index] for index in self.stamp_calls() if self.calls()[index][5] == str(build)]
        self.assertEqual(asked, [["python", "-m", "firemine.build_stamp", str(copy), str(directory), str(build), *tools]])
        self.assert_stamps_made_first()
        for checkout in {call[2] for call in self.calls("git") if "clean" in call}:  # none when the build before made it
            self.assertEqual((Path(checkout) / ".git" / "firemine-source").read_text(), f"{made['pin']}\n{made['patches']}\n", "the patches that were applied are those of the stamp")

    def assert_stamps_made_first(self):
        """Before the checkout is touched and before anything is compiled: a stamp that cannot be made stops the run while nothing has changed."""
        others = [index for index, call in enumerate(self.calls()) if call[0] in ("git", "cmake")]
        self.assertTrue(others and self.stamp_calls())
        self.assertLess(max(self.stamp_calls()), min(others))

    def configure(self, marker):
        """The one cmake call that configures an engine: the one carrying `marker` (an option only its configure line has)."""
        found = [call for call in self.calls("cmake") if marker in call]
        self.assertEqual(len(found), 1, f"{marker}: {found}")
        return found[0]

    def builds(self):
        return [call for call in self.calls("cmake") if call[1] == "--build"]

    def old_build(self, folder, pin="1" * 40):
        """The stamp of another pin in `folder`, as an earlier build left it there."""
        path = self.repo / folder / "build-stamp.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"pin": pin, "patches": "2" * 64, "script": "3" * 64, "tools": {}, "since": "2026-11-01T08:00:00+01:00"}, indent=2) + "\n")
        return path

    def assert_a_failed_build_leaves_no_stamp(self, build, *args, script):
        """In the folder beside the one in use, the stamp of the build before is gone before the first cmake call and a build that fails leaves none; the engine in use keeps its own."""
        in_use, old = self.old_build(build), self.old_build(build + ".b")
        watch = self.tmp / "watch.log"
        watch.write_text("")
        kept = in_use.read_text()
        self.run_script(script, "--arch", "gfx1100", *args, expect=1, FAKE_BUILD_FAIL="1", FAKE_WATCH=str(old), FAKE_WATCH_LOG=str(watch))
        self.assertFalse(old.exists(), "the build failed: it leaves no stamp, and not the old one")
        self.assertEqual({line.split()[1] for line in watch.read_text().splitlines()}, {"False"}, "the stamp was gone at the first cmake call")
        self.assertEqual((in_use.read_text(), os.path.islink(self.repo / build)), (kept, False), "the engine in use is what it was")

    @staticmethod
    def value(call, flag):
        return call[call.index(flag) + 1]

    @staticmethod
    def without(call, *dropped):
        return [word for word in call if word not in dropped]

    def flags(self, call, extra_dropped=()):
        """A configure line without its source and build directories and the ccache launchers."""
        stripped = list(call)
        for flag in ("-S", "-B"):
            at = stripped.index(flag)
            del stripped[at:at + 2]
        return self.without(stripped, *CXX_LAUNCHERS, HIP_LAUNCHER, *extra_dropped)

    def target_words(self, call):
        """What follows `--target` up to the next option."""
        words = call[call.index("--target") + 1:]
        return words[:next((at for at, word in enumerate(words) if word.startswith("-")), len(words))]


class LlamaTreeTest(BuildScriptBase):
    """Each llama script, the launcher's own, the second one and the one of the written engines, builds in its own directory from its own checkout; what else they do they do alike. In a
    repository where nothing was built yet, the first build and the first checkout are in the folders with `.a`."""

    SCRIPT, BUILD, CHECKOUT, PATCHES = "build-llama.sh", "build-llama", "llama.cpp-upstream", "llama-patches"
    MARKERS = {"vulkan": "-DGGML_VULKAN=ON", "hip": "-DGGML_HIP=ON"}
    TARGETS = {"vulkan": ["llama-server", "llama-tokenize"], "hip": ["llama-server"]}

    def pinned(self, backend):
        self.forget()
        self.run_script(self.SCRIPT, "--backend", backend, "--arch", "gfx1100")
        return self.configure(self.MARKERS[backend])

    def tree_build(self, backend, *extra, **env):
        self.forget()
        self.run_script(self.SCRIPT, "--backend", backend, "--arch", "gfx1100", "--tree", str(self.tree), "--out", str(self.out),
                        *extra, **env)

    def test_llama_tree_build_uses_the_pinned_flags(self):
        for backend in ("vulkan", "hip"):
            with self.subTest(backend=backend):
                pinned = self.pinned(backend)
                self.assertEqual(self.value(pinned, "-B"), str(self.repo / self.BUILD / (backend + ".a")), "the folder, not the name: the programs hold their folder as a path")
                self.assertEqual(self.value(pinned, "-S"), str(self.cache / "firemine" / (self.CHECKOUT + ".a")))
                self.assertFalse(set(CXX_LAUNCHERS + [HIP_LAUNCHER]) & set(pinned), "the pinned build is unchanged")
                self.tree_build(backend)
                tree = self.configure(self.MARKERS[backend])
                self.assertEqual(self.value(tree, "-S"), str(self.tree))
                self.assertEqual(self.value(tree, "-B"), str(self.out))
                self.assertEqual(self.flags(tree), self.flags(pinned))
                self.assertTrue(set(CXX_LAUNCHERS + ([HIP_LAUNCHER] if backend == "hip" else [])) <= set(tree), tree)
                self.assertEqual(self.calls("git"), [], "no fetch, no checkout, no clean, no patch")

    def test_llama_tests_flag_builds_test_backend_ops(self):
        for backend, targets in self.TARGETS.items():
            with self.subTest(backend=backend):
                self.tree_build(backend)
                plain = self.configure(self.MARKERS[backend])
                self.assertIn("-DLLAMA_BUILD_TESTS=OFF", plain)
                self.assertEqual(self.target_words(self.builds()[-1]), targets)
                self.tree_build(backend, "--tests")
                tests = self.configure(self.MARKERS[backend])
                self.assertIn("-DLLAMA_BUILD_TESTS=ON", tests)
                self.assertNotIn("-DLLAMA_BUILD_TESTS=OFF", tests)
                self.assertEqual(self.flags(tests, ("-DLLAMA_BUILD_TESTS=ON",)),
                                 self.flags(plain, ("-DLLAMA_BUILD_TESTS=OFF",)))
                self.assertEqual(self.target_words(self.builds()[-1]), targets + ["test-backend-ops"])
                self.assertEqual(self.builds()[-1][1:3], ["--build", str(self.out)])

    def test_llama_tree_needs_one_backend(self):
        for args in ((), ("--backend", "vulkan", "--backend", "hip")):
            with self.subTest(args=args):
                self.forget()
                done = self.run_script(self.SCRIPT, *args, "--arch", "gfx1100", "--tree", str(self.tree), "--out", str(self.out),
                                       expect=2)
                self.assertIn("--backend", done.stderr)
                self.assertEqual(self.calls(), [])

    def test_an_unknown_backend_is_refused_before_anything_runs(self):
        for options in ((), ("--back",), ("--tree", str(self.tree), "--out", str(self.out))):
            with self.subTest(options=options):
                done = self.run_script(self.SCRIPT, "--backend", "cuda", "--arch", "gfx1100", *options, expect=2)
                self.assertEqual((done.stderr, self.calls()), ("error: unknown backend: cuda (vulkan or hip)\n", []))

    # What a build needs: what the error says of it, and its package on Arch, on Debian and Ubuntu, and on Fedora.
    NEEDS = {"git": ("git is missing", "git", "git", "git"), "cmake": ("cmake is missing", "cmake", "cmake", "cmake"), "ninja": ("ninja is missing", "ninja", "ninja-build", "ninja-build"),
             "python3": ("python3 is missing", "python", "python3", "python3"), "c++": ("no C++ compiler", "gcc", "g++", "gcc-c++"), "glslc": ("glslc is missing", "shaderc", "glslc", "glslc")}
    LIBRARY = ("the Vulkan library (libvulkan.so) is missing", "vulkan-icd-loader", "libvulkan-dev", "vulkan-loader-devel")
    UNASKED = ("the Vulkan library (libvulkan.so) cannot be looked for with no C++ compiler", *LIBRARY[1:])   # so that one command installs all that a PC with no compiler lacks

    def system_without(self, *programs):
        """A PATH with the fakes but for these programs, and with nothing else of this PC than what a script runs before it looks for them."""
        path = Path(tempfile.mkdtemp(dir=self.tmp))
        for tool in ("bash", "basename", "dirname", "find", "flock", "mkdir", "nproc", "readlink", "realpath", "rm"):
            (path / tool).symlink_to(shutil.which(tool))
        for tool in self.NEEDS:
            if tool not in programs:
                (path / tool).symlink_to(self.fakes / ("python" if tool == "python3" else tool))
        return str(path)

    def assert_lacks(self, done, *needs):
        """The error names each thing that is missing with its package on Arch, in the form that `mend` reads, and then one command for all of them on each other system. Nothing was run."""
        self.assertEqual(done.stderr, "".join(f"error: {what} (sudo pacman -S {arch})\n" for what, arch, _, _ in needs)
                         + "  Debian/Ubuntu: sudo apt install %s; Fedora: sudo dnf install %s (only Arch-based systems were tried)\n" % (" ".join(need[2] for need in needs), " ".join(need[3] for need in needs)))
        self.assertEqual(mend.LACKS.search(done.stderr)[1], needs[0][1])
        self.assertEqual((done.stdout, self.calls()), ("", []), "it is said before anything is fetched or compiled")

    def test_what_is_missing_is_named_with_its_packages_before_anything_is_fetched(self):
        for program, need in self.NEEDS.items():
            with self.subTest(program=program):
                needs = (need, self.UNASKED) if program == "c++" else (need,)
                self.assert_lacks(self.run_script(self.SCRIPT, "--backend", "vulkan", expect=1, PATH=self.system_without(program), PYTHON=""), *needs)
        everything = self.run_script(self.SCRIPT, "--backend", "vulkan", expect=1, PATH=self.system_without(*self.NEEDS), PYTHON="")
        self.assert_lacks(everything, *self.NEEDS.values(), self.UNASKED)
        tree = self.run_script(self.SCRIPT, "--backend", "vulkan", "--tree", str(self.tree), "--out", str(self.out), expect=1, PATH=self.system_without("c++"))
        self.assert_lacks(tree, self.NEEDS["c++"], self.UNASKED)
        self.assertFalse((self.cache / "firemine" / (self.CHECKOUT + ".a")).exists() or self.out.exists())

    def test_a_compiler_of_another_name_is_one_too(self):
        for name in ("g++", "clang++"):
            with self.subTest(name=name):
                path = self.system_without("c++", "glslc")
                (Path(path) / name).symlink_to(self.fakes / "c++")
                self.assert_lacks(self.run_script(self.SCRIPT, "--backend", "vulkan", expect=1, PATH=path), self.NEEDS["glslc"])

    def test_a_vulkan_build_needs_the_library_and_cmake_finds_it(self):
        """Its folder is another one on each family of systems: the script names none."""
        self.assert_lacks(self.run_script(self.SCRIPT, "--backend", "vulkan", expect=1, FAKE_NO_VULKAN="1"), self.LIBRARY)
        self.pinned("vulkan")
        self.assertEqual([word for call in self.calls("cmake") for word in call if "libvulkan" in word or "Vulkan_LIBRARY" in word], [])
        self.forget()
        self.run_script(self.SCRIPT, "--backend", "vulkan", "--again", FAKE_NO_VULKAN="1", VULKAN_SDK=str(self.tmp / "sdk"))  # cmake looks there first, and the compiler does not
        self.assertEqual(len(self.builds()), 1)

    def test_a_hip_build_needs_nothing_of_vulkan(self):
        (self.fakes / "glslc").unlink()
        self.run_script(self.SCRIPT, "--backend", "hip", "--arch", "gfx1100", FAKE_NO_VULKAN="1")
        self.assertEqual(len(self.builds()), 1)

    def test_a_hip_build_with_no_rocm_says_what_is_missing_before_anything_is_fetched(self):
        for options in ((), ("--tree", str(self.tree), "--out", str(self.out))):
            with self.subTest(options=options):
                done = self.run_script(self.SCRIPT, "--backend", "hip", *options, expect=1, ROCM_PATH="/nowhere")
                self.assertRegex(done.stderr, r"\Aerror: ROCm clang\+\+ not found under /nowhere \(sudo pacman -S rocm-hip-sdk\)\n  Debian/Ubuntu: .*; Fedora: .*; only Arch-based systems were tried\n\Z")
                self.assertEqual(mend.LACKS.search(done.stderr)[1], "rocm-hip-sdk")
                self.assertEqual((done.stdout, self.calls()), ("", []))

    def test_a_rocm_that_has_the_compiler_alone_is_not_enough_for_hip(self):
        """On Arch ROCm's OpenCL brings the compiler and no HIP. Both backends would then be tried, and the HIP one would fail after the whole Vulkan build and take it down."""
        for package in ("rocblas", "hipblas", "hip"):   # each time one more is gone, and the first one that is missing is named
            shutil.rmtree(self.rocm / "lib" / "cmake" / package)
            with self.subTest(package=package):
                self.forget()
                named = self.run_script(self.SCRIPT, "--backend", "hip", "--arch", "gfx1100", expect=1)
                self.assertTrue(named.stderr.startswith(f"error: ROCm {package} not found under {self.rocm} (sudo pacman -S rocm-hip-sdk)\n"), named.stderr)
                self.assertEqual(self.calls(), [])
        done = self.run_script(self.SCRIPT)
        self.assertTrue(done.stdout.startswith(f"only Vulkan is built: no ROCm hip under {self.rocm}. "), done.stdout)
        self.assertEqual(len(self.builds()), 1)
        self.configure(self.MARKERS["vulkan"])

    def test_with_no_backend_named_and_no_rocm_the_vulkan_build_is_made_and_one_line_says_so(self):
        """A card that only Vulkan can use, or a PC where nobody installed ROCm: no HIP target is asked for, so the run does not need to find a card."""
        done = self.run_script(self.SCRIPT, ROCM_PATH="/nowhere")
        [line] = [line for line in done.stdout.splitlines() if "HIP" in line]
        self.assertEqual(line, done.stdout.splitlines()[0], "before the long work")
        for words in ("only Vulkan is built", "/nowhere", "sudo pacman -S rocm-hip-sdk", "Debian/Ubuntu: ", "amdrocm-core-dev", "Fedora: ", "only Arch-based systems were tried"):
            self.assertIn(words, line)
        self.assertEqual([call for call in self.calls("python") if call[1] == "-c"], [], "the launcher was not asked for the card")
        self.assertEqual(len(self.builds()), 1)
        self.configure(self.MARKERS["vulkan"])
        self.assertTrue((self.repo / self.BUILD / "vulkan" / "bin" / "llama-server").is_file())
        self.assertEqual(sorted(path.name for path in (self.repo / self.BUILD).iterdir()), ["vulkan", "vulkan.a"])
        self.assertIn(f"Built: {self.BUILD}/vulkan/bin/llama-server\n", done.stdout)
        self.assertNotIn("hip/bin", done.stdout)

    def test_with_no_backend_named_and_rocm_there_both_are_built(self):
        done = self.run_script(self.SCRIPT, "--arch", "gfx1100")
        self.assertIn("HIP target: gfx1100\n", done.stdout)
        self.assertNotIn("only Vulkan", done.stdout)
        for backend in ("vulkan", "hip"):
            self.configure(self.MARKERS[backend])
            self.assertTrue((self.repo / self.BUILD / backend / "bin" / "llama-server").is_file())

    def arch_calls(self):
        return [index for index, call in enumerate(self.calls()) if call[:3] == ["python", "-m", "firemine.llama_arch"]]

    def test_a_pinned_build_lists_its_architectures_beside_bin(self):
        for backend in ("vulkan", "hip"):
            with self.subTest(backend=backend):
                self.pinned(backend)
                listed = self.repo / self.BUILD / backend / "architectures.txt"
                self.assertEqual(listed.read_text(), "llama\nnemochonk\n")
                self.assertEqual((listed.parent / "draft-vocabulary.txt").read_text(), "llama\n")
                self.assertEqual(sorted(path.name for path in listed.parent.iterdir()), ["CMakeCache.txt", "architectures.txt", "bin", "build-stamp.json", "draft-vocabulary.txt"], "no half-written file is left")
                at = self.arch_calls()
                self.assertEqual([self.calls()[index] for index in at],
                                 [["python", "-m", "firemine.llama_arch", *flag, str(self.cache / "firemine" / (self.CHECKOUT + ".a"))] for flag in ([], ["--draft-vocabulary"])])
                self.assertGreater(at[0], max(index for index, call in enumerate(self.calls()) if call[:2] == ["cmake", "--build"]),
                                   "the list is written when the build is done")

    def test_a_tree_build_lists_the_architectures_of_the_tree_in_its_out_directory(self):
        for backend in ("vulkan", "hip"):
            with self.subTest(backend=backend):
                shutil.rmtree(self.out, ignore_errors=True)
                self.tree_build(backend)
                self.assertEqual((self.out / "architectures.txt").read_text(), "llama\nnemochonk\n")
                self.assertEqual([self.calls()[index] for index in self.arch_calls()],
                                 [["python", "-m", "firemine.llama_arch", *flag, str(self.tree)] for flag in ([], ["--draft-vocabulary"])])

    def test_a_pinned_build_is_stamped_beside_bin_for_each_backend(self):
        for backend in ("vulkan", "hip"):
            with self.subTest(backend=backend):
                self.pinned(backend)
                self.assert_stamped(self.repo / self.BUILD / backend, self.SCRIPT, self.PATCHES,
                                    self.tools_of("cmake", "ninja", "cc", "c++", *(["glslc"] if backend == "vulkan" else []), hip=backend == "hip"))
        self.forget()
        self.run_script(self.SCRIPT, "--arch", "gfx1100", "--again")  # both backends: each one has its stamp, made before the first compile of either
        self.assertEqual(len(self.stamp_calls()), 2)
        self.assert_stamps_made_first()
        for backend in ("vulkan", "hip"):
            self.assertTrue((self.repo / self.BUILD / backend / "build-stamp.json").is_file())

    def test_a_tree_build_has_no_stamp(self):
        for backend in ("vulkan", "hip"):
            with self.subTest(backend=backend):
                shutil.rmtree(self.out, ignore_errors=True)
                self.tree_build(backend)
                self.assertEqual(self.stamp_calls(), [])
                self.assertEqual(sorted(path.name for path in self.out.iterdir() if path.is_file()), ["CMakeCache.txt", "architectures.txt", "ccache.log", "draft-vocabulary.txt"])

    def test_a_stamp_that_cannot_be_made_stops_the_build_before_it_compiles_anything(self):
        done = self.run_script(self.SCRIPT, "--backend", "vulkan", "--arch", "gfx1100", expect=1, FAKE_STAMP_FAIL="1")
        self.assertIn("stamp", done.stderr)
        self.assertNotIn("Built:", done.stdout, "a build with no stamp is not a built engine")
        self.assertEqual(self.calls("cmake"), [], "nothing was compiled for a build that could not say what it is")
        self.assertFalse((self.repo / self.BUILD / "vulkan" / "build-stamp.json").exists())

    def test_the_stamp_of_the_last_build_is_gone_before_the_next_one_starts_and_a_failed_build_leaves_none(self):
        for backend in ("vulkan", "hip"):
            with self.subTest(backend=backend):
                self.assert_a_failed_build_leaves_no_stamp(f"{self.BUILD}/{backend}", "--backend", backend, script=self.SCRIPT)

    def test_only_the_backend_that_is_built_loses_its_stamp(self):
        vulkan, hip = self.old_build(f"{self.BUILD}/vulkan"), self.old_build(f"{self.BUILD}/hip")
        self.run_script(self.SCRIPT, "--backend", "vulkan", "--arch", "gfx1100")
        self.assertNotEqual(json.loads(vulkan.read_text())["pin"], "1" * 40)  # the new one, under the same name
        self.assertEqual(json.loads((self.repo / self.BUILD / "vulkan.a" / "build-stamp.json").read_text())["pin"], "1" * 40, "the build of before has its own")
        self.assertEqual(json.loads(hip.read_text())["pin"], "1" * 40)  # the hip build is what it was: its stamp says so
        self.assertFalse(hip.parent.is_symlink())

    def test_a_table_that_cannot_be_listed_stops_the_build(self):
        for fault in ("FAKE_ARCH_FAIL", "FAKE_DRAFTS_FAIL"):
            with self.subTest(fault):
                done = self.run_script(self.SCRIPT, "--backend", "vulkan", "--arch", "gfx1100", expect=1, **{fault: "1"})
                self.assertIn("architectures", done.stderr)
                self.assertNotIn("Built:", done.stdout, "a build whose list is missing is not a built engine")
                self.assertFalse((self.repo / self.BUILD / "vulkan" / "architectures.txt").exists())


class LlamaNextTreeTest(LlamaTreeTest):
    SCRIPT, BUILD, CHECKOUT, PATCHES = "build-llama-next.sh", "build-llama-next", "llama.cpp-next", "llama-next-patches"

    def test_a_directory_of_patches_that_holds_none_applies_none(self):
        """A README alone (what git needs to keep the directory) is the case the guard of the glob is for."""
        link = self.repo / "scripts" / "llama-next-patches"
        link.unlink()
        link.mkdir()
        (link / "README.md").write_text("")
        self.pinned("vulkan")
        git = self.calls("git")
        self.assertTrue(any("checkout" in call for call in git), "the pinned build prepares its checkout")
        self.assertEqual([call for call in git if "apply" in call], [], "no patch, and no `git apply` of the glob that matched nothing")

    def test_the_patches_of_the_directory_are_applied_in_name_order(self):
        link = self.repo / "scripts" / "llama-next-patches"
        link.unlink()
        link.mkdir()
        for name in ("0002-second.patch", "0001-first.patch", "README.md"):
            (link / name).write_text("")
        self.pinned("vulkan")
        applied = [call for call in self.calls("git") if "apply" in call]
        checkout = str(self.cache / "firemine" / "llama.cpp-next.a")
        self.assertEqual(applied, [["git", "-C", checkout, "apply", "--whitespace=nowarn", str(link / name)]
                                   for name in ("0001-first.patch", "0002-second.patch")])


class LlamaFmTreeTest(LlamaTreeTest):
    """The llama.cpp of the engines that overgear writes: a build of its own with the patches of its own directory, and the program that makes the smaller file of a written model."""

    SCRIPT, BUILD, CHECKOUT, PATCHES = "build-llama-fm.sh", "build-llama-fm", "llama.cpp-fm", "llama-fm-patches"
    TARGETS = {"vulkan": ["llama-server", "llama-tokenize", "llama-quantize"], "hip": ["llama-server"]}

    def test_the_pinned_vulkan_build_has_the_program_that_makes_a_smaller_file(self):
        self.pinned("vulkan")
        self.assertEqual(self.target_words(self.builds()[-1]), self.TARGETS["vulkan"])
        self.assertTrue(os.access(self.repo / self.BUILD / "vulkan" / "bin" / "llama-quantize", os.X_OK))

    def test_its_own_patches_are_applied_in_name_order(self):
        self.pinned("vulkan")
        applied = [Path(call[-1]) for call in self.calls("git") if "apply" in call]
        self.assertEqual(applied, sorted((self.repo / "scripts" / self.PATCHES).glob("*.patch")))
        self.assertTrue(applied and applied[0].name.startswith("0001-"))


class StrataTreeTest(BuildScriptBase):
    def tree_build(self, script, *extra, **env):
        self.forget()
        return self.run_script(script, "--arch", "gfx1100", "--tree", str(self.tree), "--out", str(self.out), *extra, **env)

    def pinned(self, script):
        self.forget()
        self.run_script(script, "--arch", "gfx1100")

    def engine_configure(self):
        return self.configure("-DSTRATA_ENABLE_HIP=ON")

    def vision_calls(self):
        return [call for call in self.calls("cmake") if any("vision" in word for word in call)]

    def test_strata_tree_build_skips_vision_and_venv(self):
        self.pinned("build-strata.sh")
        self.assertEqual(len(self.vision_calls()), 2, "the pinned build configures and builds the picture reader")
        self.tree_build("build-strata.sh")
        configure = self.engine_configure()
        self.assertEqual(self.value(configure, "-S"), str(self.tree / "engine"))
        self.assertEqual(self.value(configure, "-B"), str(self.out))
        self.assertEqual(self.vision_calls(), [])
        self.assertFalse((self.out / "vision").exists())
        self.assertEqual(self.calls("git"), [], "no fetch, no checkout, no clean, no patch")
        self.assertEqual(self.target_words(self.builds()[0]), ["strata", "strata-inkling"])
        self.assertEqual(len(self.builds()), 1)

        shutil.rmtree(self.data)
        for script, name in ENVIRONMENTS.items():
            with self.subTest(script=script):
                self.pinned(script)
                self.assertIn(["python", "-m", "venv", str(self.data / "firemine" / (name + ".a"))], self.calls("python"))
                self.assertTrue(any(call[:3] == ["python", "-m", "pip"] for call in self.calls("python")), "the pinned build installs upstream's list")
                shutil.rmtree(self.data)
                shutil.rmtree(self.out, ignore_errors=True)
                self.tree_build(script)
                self.assertEqual(self.calls("python"), [], "no venv and no pip with --tree")
                self.assertFalse(self.data.exists())
                self.assertEqual(self.calls("git"), [])

    def test_strata_tree_build_uses_the_pinned_flags(self):
        for script in ("build-strata.sh", "build-strata-q4.sh"):
            with self.subTest(script=script):
                self.pinned(script)
                pinned = self.engine_configure()
                self.assertEqual(self.value(pinned, "-B"), str(self.repo / ("build-strata.a" if script == "build-strata.sh"
                                                                             else "build-strata-q4.a")))
                self.assertFalse(set(CXX_LAUNCHERS + [HIP_LAUNCHER]) & set(pinned), "the pinned build is unchanged")
                self.tree_build(script)
                tree = self.engine_configure()
                self.assertEqual(self.flags(tree), self.flags(pinned))
                self.assertTrue({*CXX_LAUNCHERS, HIP_LAUNCHER} <= set(tree), tree)
                shutil.rmtree(self.out, ignore_errors=True)

    def test_a_pinned_strata_build_is_stamped_beside_its_executable_and_a_tree_build_is_not(self):
        for script, build, patches in (("build-strata.sh", "build-strata", "strata-patches"), ("build-strata-q4.sh", "build-strata-q4", "strata-q4-patches")):
            with self.subTest(script=script):
                self.pinned(script)
                self.assert_stamped(self.repo / build, script, patches, self.tools_of("cmake", "cc", "c++", hip=True))
                shutil.rmtree(self.out, ignore_errors=True)
                self.tree_build(script)
                self.assertEqual(self.stamp_calls(), [])
                self.assertFalse((self.out / "build-stamp.json").exists())

    def test_a_strata_stamp_that_cannot_be_made_stops_the_build_before_it_compiles_anything(self):
        for script, build in (("build-strata.sh", "build-strata"), ("build-strata-q4.sh", "build-strata-q4")):
            with self.subTest(script=script):
                self.forget()
                done = self.run_script(script, "--arch", "gfx1100", expect=1, FAKE_STAMP_FAIL="1")
                self.assertIn("stamp", done.stderr)
                self.assertNotIn("Built (Strata", done.stdout)
                self.assertEqual(self.calls("cmake"), [])
                self.assertFalse((self.repo / build / "build-stamp.json").exists())

    def test_the_stamp_of_the_last_strata_build_is_gone_before_the_next_one_starts_and_a_failed_build_leaves_none(self):
        for script, build in (("build-strata.sh", "build-strata"), ("build-strata-q4.sh", "build-strata-q4")):
            with self.subTest(script=script):
                self.assert_a_failed_build_leaves_no_stamp(build, script=script)

    def test_strata_q4_tree_build_keeps_the_q4_lite_geometry(self):
        self.tree_build("build-strata-q4.sh")
        configure = self.engine_configure()
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", configure)
        self.assertEqual(self.value(configure, "-S"), str(self.tree / "engine"))
        self.assertEqual(self.value(configure, "-B"), str(self.out))
        self.assertEqual(self.target_words(self.builds()[0]), ["strata"])
        self.assertTrue((self.out / "strata").exists(), "the geometry of the built binary is asked in the out directory")

    def test_strata_q4_tree_build_refuses_another_geometry(self):
        done = self.run_script("build-strata-q4.sh", "--arch", "gfx1100", "--tree", str(self.tree), "--out", str(self.out),
                               expect=1, FAKE_GEOMETRY="full")
        self.assertIn("q4_lite", done.stderr)

    def test_strata_tests_flag_builds_the_parity_targets(self):
        for script, engines in (("build-strata.sh", ["strata", "strata-inkling"]), ("build-strata-q4.sh", ["strata"])):
            with self.subTest(script=script):
                self.tree_build(script)
                self.assertEqual(self.target_words(self.builds()[0]), engines)
                shutil.rmtree(self.out, ignore_errors=True)
                self.tree_build(script, "--tests")
                self.assertEqual(self.target_words(self.builds()[0]), engines + PARITY_TARGETS)
                shutil.rmtree(self.out, ignore_errors=True)
                self.tree_build(script, "--tests", STRATA_TEST_TARGETS="one_parity two_parity")
                self.assertEqual(self.target_words(self.builds()[0]), engines + ["one_parity", "two_parity"])
                shutil.rmtree(self.out, ignore_errors=True)


class StrataNemochonkBuildTest(BuildScriptBase):
    """The build of Strata's NemoChonk engine: the fork of a pull request at a pin that is built only once it has been read, one standalone CMake project, its
    unit test under the GPU lock on request, and the stamp every pinned build has."""

    SCRIPT, BUILD, PATCHES = "build-strata-nemochonk.sh", "build-strata-nemochonk", "strata-nemochonk-patches"
    MARKER = "-DNEMOCHONK_HIP=ON"
    REVIEWED = "8" * 40   # the PIN= of the copy of the script in the tests that move it

    def setUp(self):
        super().setUp()
        self.fake_pin = {}   # what the fake git answers: the PIN= line of the real script, until a test moves the copy's

    def pinned(self, *extra, **env):
        self.forget()
        return self.run_script(self.SCRIPT, "--arch", "gfx1100", *extra, **{**self.fake_pin, **env})

    def tree_build(self, *extra, **env):
        self.forget()
        return self.run_script(self.SCRIPT, "--arch", "gfx1100", "--tree", str(self.tree), "--out", str(self.out), *extra, **{**self.fake_pin, **env})

    def checkout(self):
        return str(self.cache / "firemine" / "strata-nemochonk.a")

    def move_the_pin(self, pin):
        path = self.repo / "scripts" / self.SCRIPT
        path.write_text(re.sub(r"(?m)^PIN=[0-9a-f]{40}", "PIN=" + pin, path.read_text()))
        self.fake_pin = {"FAKE_PIN": pin}

    def own_readme(self, text):
        """The patch directory of the copy is a directory of its own, with this README."""
        link = self.repo / "scripts" / self.PATCHES
        link.unlink()
        link.mkdir()
        (link / "README.md").write_text(text)
        return link

    def real_pin(self):
        return re.search(r"(?m)^PIN=([0-9a-f]{40})", (REPO / "scripts" / self.SCRIPT).read_text()).group(1)

    def test_the_pin_of_the_script_has_its_row_in_the_table_of_reviewed_pins(self):
        text = (REPO / "scripts" / self.PATCHES / "README.md").read_text()
        self.assertRegex(text, r"(?m)^\| %s \| \d{4}-\d{2}-\d{2} \| " % self.real_pin())
        self.assertIn("scripts/strata-nemochonk-patches/README.md", (REPO / "scripts" / self.SCRIPT).read_text())
        for condition in ("--expert-profile", "HIP_VISIBLE_DEVICES=0", "127.0.0.1", "nc_unit_test"):
            self.assertIn(condition, text, "the README carries what binds the use of the engine")
        for condition in ("--offline", "--slot-save-path", "--mmproj", "gpu: 0", "tokenizer", "virtual environment", "strata_", "vision", "mcp_servers", "before_load"):
            self.assertIn(condition, text, "and what binds the Python server that drives it (the second review)")
        self.assertEqual(len(re.findall(r"(?m)^\| %s \| \d{4}-\d{2}-\d{2} \| " % self.real_pin(), text)), 2, "a row for the engine and one for the Python server")

    def test_the_pinned_build_configures_the_standalone_engine_and_builds_its_one_target(self):
        self.pinned()
        configure = self.configure(self.MARKER)
        self.assertEqual(self.value(configure, "-S"), self.checkout() + "/engine/src/nemochonk")
        self.assertEqual(self.value(configure, "-B"), str(self.repo / (self.BUILD + ".a")))
        self.assertEqual(self.without(configure, "-S", self.value(configure, "-S"), "-B", self.value(configure, "-B")),
                         ["cmake", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", self.MARKER, "-DCMAKE_HIP_ARCHITECTURES=gfx1100",
                          f"-DCMAKE_PREFIX_PATH={self.rocm}", f"-DCMAKE_HIP_COMPILER={self.rocm}/lib/llvm/bin/clang++"])
        self.assertEqual(len(self.calls("cmake")), 2, "a configure and a build: nothing else of the checkout's CMake files is configured")
        self.assertEqual(self.builds()[0][1:3], ["--build", str(self.repo / (self.BUILD + ".a"))])
        self.assertEqual(self.target_words(self.builds()[0]), ["strata-nemochonk"])
        self.assertEqual(self.calls("nc_unit_test"), [], "no unit test unless it is asked for")

    def test_the_checkout_is_put_back_to_the_pin_cleaned_and_built_as_it_is(self):
        self.pinned(FAKE_STALE="1")
        git = [call[1:] for call in self.calls("git")]
        checkout, pin = self.checkout(), self.real_pin()
        patches = sorted((self.repo / "scripts" / self.PATCHES).glob("*.patch"))  # those that the folder has: overgear adds one with `bump --carry`
        self.assertIn("0001-dump-every-position.patch", [patch.name for patch in patches])
        self.assertEqual([call for call in git if "rev-parse" not in call],
                         [["-C", checkout, "init", "-q"], ["-C", checkout, "cat-file", "-e", pin + "^{commit}"],
                          ["-C", checkout, "fetch", "-q", "--no-auto-maintenance", "--depth", "1", "https://github.com/RubenTorney/Strata.git", pin],
                          ["-C", checkout, "checkout", "-q", "-f", pin], ["-C", checkout, "clean", "-q", "-f", "-d", "-x"],
                          *(["-C", checkout, "apply", "--whitespace=nowarn", str(patch)] for patch in patches)],
                         "the directory holds a README and the patches, and the clean tree gets them in name order")
        self.forget()
        self.pinned("--again")   # the other folder is made from this one: nothing is fetched from the upstream, and it is cleaned and patched all the same
        other = checkout[:-1] + "b"
        self.assertEqual([call for call in self.calls("git") if "https" in " ".join(call)], [])
        self.assertEqual({call[2] for call in self.calls("git") if "clean" in call or "apply" in call or "checkout" in call}, {other})
        self.assertEqual(self.value(self.configure(self.MARKER), "-S"), other + "/engine/src/nemochonk")

    def test_the_binary_must_answer_as_the_nemochonk_engine(self):
        done = self.pinned(expect=1, FAKE_VERSION="not an engine")
        self.assertIn("--version", done.stderr)
        self.assertNotIn("Built (", done.stdout)
        self.assertFalse((self.repo / self.BUILD / "build-stamp.json").exists(), "a binary that is not the engine is not a built engine")

    def test_a_pin_that_moved_without_its_review_does_not_build(self):
        unreviewed = "ab" * 20
        self.move_the_pin(unreviewed)
        link = self.own_readme("")
        for name, readme in (
                ("no row", "| pin | reviewed |\n|---|---|\n| %s | 2026-12-18 | read |\n" % self.REVIEWED),
                ("only in a sentence", "The commit %s was reviewed on 2026-12-18.\n" % unreviewed),
                ("a row without a date", "| %s | yesterday | read |\n" % unreviewed),
                ("a row without the date's cell", "| %s |\n" % unreviewed),
                ("a row that holds it in another cell", "| 2026-12-18 | %s | 2026-12-18 | read |\n" % unreviewed),
                ("an abbreviated hash", "| %s | 2026-12-18 | read |\n" % unreviewed[:12]),
                ("a hash that goes on", "| %s0 | 2026-12-18 | read |\n" % unreviewed),
                ("an empty README", "")):
            with self.subTest(readme=name):
                (link / "README.md").write_text(readme)
                self.forget()
                done = self.run_script(self.SCRIPT, "--arch", "gfx1100", expect=1)
                self.assertIn(unreviewed, done.stderr)
                self.assertIn("scripts/strata-nemochonk-patches/README.md", done.stderr)
                self.assertEqual(self.calls(), [], "nothing is fetched, configured, compiled or stamped")
                self.assertFalse((self.cache / "firemine" / "strata-nemochonk").exists())
                self.assertFalse((self.repo / self.BUILD).exists())

    def test_a_pin_whose_row_was_written_builds(self):
        unreviewed = "ab" * 20
        self.move_the_pin(unreviewed)
        self.own_readme("| %s | 2026-12-18 | read |\n" % unreviewed)
        self.pinned()
        self.assertEqual(self.value(self.configure(self.MARKER), "-B"), str(self.repo / (self.BUILD + ".a")))
        self.assertEqual(json.loads((self.repo / self.BUILD / "build-stamp.json").read_text())["pin"], unreviewed)

    def test_a_missing_readme_is_no_review(self):
        link = self.own_readme("")
        (link / "README.md").unlink()
        done = self.pinned(expect=1)
        self.assertIn("README", done.stderr)
        self.assertEqual(self.calls(), [])

    def test_a_tree_build_is_the_pinned_build_with_ccache_and_needs_no_review(self):
        self.pinned()
        pinned = self.configure(self.MARKER)
        self.assertFalse(set(CXX_LAUNCHERS + [HIP_LAUNCHER]) & set(pinned), "the pinned build is unchanged")
        self.move_the_pin("ab" * 20)   # a tree is the caller's: it fetches nothing and the pin is not its business
        self.own_readme("")
        self.tree_build()
        tree = self.configure(self.MARKER)
        self.assertEqual(self.value(tree, "-S"), str(self.tree / "engine" / "src" / "nemochonk"))
        self.assertEqual(self.value(tree, "-B"), str(self.out))
        self.assertEqual(self.flags(tree), self.flags(pinned))
        self.assertTrue({"-DCMAKE_CXX_COMPILER_LAUNCHER=ccache", HIP_LAUNCHER} <= set(tree), tree)
        self.assertNotIn("-DCMAKE_C_COMPILER_LAUNCHER=ccache", tree, "the project enables no C")
        self.assertEqual(self.calls("git"), [], "no fetch, no checkout, no clean, no patch")
        self.assertEqual(self.stamp_calls(), [])
        self.assertFalse((self.out / "build-stamp.json").exists())
        self.assertEqual(self.target_words(self.builds()[0]), ["strata-nemochonk"])
        self.assertEqual(self.builds()[0][1:3], ["--build", str(self.out)])
        self.assertTrue((self.out / "strata-nemochonk").exists(), "the version is asked in the out directory")

    def test_a_tree_without_the_engine_is_refused(self):
        shutil.rmtree(self.tree / "engine" / "src")
        self.forget()
        done = self.run_script(self.SCRIPT, "--arch", "gfx1100", "--tree", str(self.tree), "--out", str(self.out), expect=2)
        self.assertIn("NemoChonk", done.stderr)
        self.assertEqual(self.calls(), [])

    def test_jobs_go_with_a_tree(self):
        done = self.pinned("--jobs", "3", expect=2)
        self.assertIn("--tree", done.stderr)
        self.assertEqual(self.calls(), [])
        self.tree_build("--jobs", "3")
        self.assertIn("-j3", self.builds()[0])

    def test_tests_builds_the_unit_test_of_a_tree_and_does_not_run_it(self):
        self.tree_build()
        self.assertEqual(self.target_words(self.builds()[0]), ["strata-nemochonk"])
        shutil.rmtree(self.out)
        self.tree_build("--tests")
        self.assertEqual(self.target_words(self.builds()[0]), ["strata-nemochonk", "nc_unit_test"])
        self.assertEqual(self.calls("nc_unit_test"), [], "the caller runs it (ctest --test-dir OUT)")
        self.assertTrue((self.out / "nc_unit_test").exists())

    def test_tests_with_the_pinned_build_runs_the_unit_test_once_under_the_gpu_lock_before_the_stamp(self):
        self.pinned("--tests")
        self.assertEqual(self.target_words(self.builds()[0]), ["strata-nemochonk", "nc_unit_test"])
        self.assertEqual(self.calls("nc_unit_test"), [["nc_unit_test", "locked", "0", "unstamped"]],
                         "once, with the lock of every GPU job held, on card 0, and the stamp written only after it passed")
        self.assertTrue((self.repo / self.BUILD / "build-stamp.json").is_file())
        lock = subprocess.run(["flock", "-n", str(self.cache / "firemine" / "gpu-gate" / "gpu.lock"), "true"])
        self.assertEqual(lock.returncode, 0, "the lock is let go when the script ends")

    def test_tests_waits_for_the_card_before_it_takes_the_lock_of_the_builds(self):
        """A GPU job can hold the card for hours: with the lock of the builds in its hand, this script kept every other engine from being built meanwhile."""
        card, said = self.cache / "firemine" / "gpu-gate" / "gpu.lock", self.tmp / "said"
        card.parent.mkdir(parents=True)
        with open(card, "a") as job, open(said, "w") as out:
            fcntl.flock(job, fcntl.LOCK_EX)
            script = subprocess.Popen(["bash", str(self.repo / "scripts" / self.SCRIPT), "--arch", "gfx1100", "--tests"], cwd=self.work, env=self.environment(self.SCRIPT), stdout=out, stderr=out,
                                      start_new_session=True)
            try:
                until = time.monotonic() + 60
                while "waiting" not in said.read_text() and script.poll() is None and time.monotonic() < until:
                    time.sleep(0.05)
                self.run_script("build-strata.sh", "--arch", "gfx1100")
                self.assertEqual((said.read_text(), script.poll()), (f"HIP target: gfx1100\nwaiting for the card: a GPU job holds {card}\n", None))
                self.assertFalse((self.repo / (self.BUILD + ".a")).exists(), "nothing is made while it waits")
                lacking = self.run_script(self.SCRIPT, "--arch", "gfx1100", "--tests", expect=1, ROCM_PATH="/nowhere")
                self.assertEqual(lacking.stderr, "error: hip is missing from /nowhere (sudo pacman -S hip)\n", "said at once, not when the card is free")
                fcntl.flock(job, fcntl.LOCK_UN)
                self.assertEqual(script.wait(120), 0, said.read_text())
            finally:
                if script.poll() is None:
                    os.killpg(script.pid, signal.SIGKILL)
                    script.wait()
        self.assertEqual(self.calls("nc_unit_test"), [["nc_unit_test", "locked", "0", "unstamped"]])

    def test_a_unit_test_that_fails_stops_the_build_and_leaves_no_stamp(self):
        old = self.old_build(self.BUILD)
        kept = old.read_text()
        done = self.pinned("--tests", expect=1, FAKE_UNIT_EXIT="3")
        self.assertIn("nc_unit_test", done.stderr)
        self.assertNotIn("Built (", done.stdout)
        self.assertFalse((self.repo / (self.BUILD + ".b") / "build-stamp.json").exists(), "a build whose own test failed is not a built engine")
        self.assertEqual((old.read_text(), old.parent.is_symlink()), (kept, False), "and the engine in use is the one of before")

    def test_the_unit_test_is_not_run_without_tests(self):
        self.pinned()
        self.assertEqual(self.calls("nc_unit_test"), [])
        self.assertFalse((self.repo / self.BUILD / "nc_unit_test").exists())

    def test_a_pinned_build_is_stamped_beside_its_executable(self):
        self.pinned()
        self.assert_stamped(self.repo / self.BUILD, self.SCRIPT, self.PATCHES, self.tools_of("cmake", "ninja", "cc", "c++", hip=True))
        self.assertEqual(sorted(path.name for path in (self.repo / self.BUILD).iterdir() if path.is_file()), ["CMakeCache.txt", "build-stamp.json", "strata-nemochonk"])

    def test_a_stamp_that_cannot_be_made_stops_the_build_before_it_compiles_anything(self):
        done = self.pinned(expect=1, FAKE_STAMP_FAIL="1")
        self.assertIn("stamp", done.stderr)
        self.assertNotIn("Built (", done.stdout)
        self.assertEqual(self.calls("cmake"), [])
        self.assertFalse((self.repo / self.BUILD / "build-stamp.json").exists())

    def test_the_stamp_of_the_last_build_is_gone_before_the_next_one_starts_and_a_failed_build_leaves_none(self):
        self.assert_a_failed_build_leaves_no_stamp(self.BUILD, script=self.SCRIPT)

    def test_the_cpu_experts_patch_names_only_the_cpu_side_of_the_engine(self):
        """Patch 0002 (the experts in RAM on AVX-512 and BF16) is firemine's own code: it changes the CPU experts' files, their lines in the engine's CMake project and a unit test, no kernel
        of the card and no option, and its header says how to go back to the AVX2 kernels."""
        patch = REPO / "scripts" / self.PATCHES / "0002-avx512-bf16-cpu-experts.patch"
        read = subprocess.run(["git", "apply", "--numstat", str(patch)], capture_output=True, text=True, check=True).stdout
        directory = "engine/src/nemochonk/"
        self.assertEqual(sorted(line.split("\t")[2] for line in read.splitlines()),
                         [directory + name for name in ("CMakeLists.txt", "nc_cpu_mxfp4.cpp", "nc_cpu_mxfp4.hpp", "nc_cpu_mxfp4_avx512.cpp", "nc_unit_test.cpp")])
        header = patch.read_text().split("\ndiff --git ", 1)[0]
        for word in ("STRATA_NC_CPU_ISA=avx2", "vdpbf16ps", "avx512-bf16", "How it was checked"):
            self.assertIn(word, header)

    def test_the_dump_patch_names_only_the_files_of_the_engines_own_directory(self):
        """Patch 0001 (`--dump-all` and `--force`) is firemine's own code in the engine's one CMake project: `git apply --numstat` reads the files it changes, and they are those of
        `engine/src/nemochonk` that the change needs (a new header, the engine, its main program and its unit test), nothing of the checkout's other build files, scripts or server. Its
        header, the lines before the first `diff --git` that `git apply` skips, says what it adds."""
        patch = REPO / "scripts" / self.PATCHES / "0001-dump-every-position.patch"
        read = subprocess.run(["git", "apply", "--numstat", str(patch)], capture_output=True, text=True, check=True).stdout
        files = sorted(line.split("\t")[2] for line in read.splitlines())
        directory = "engine/src/nemochonk/"
        self.assertEqual(files, [directory + name for name in ("nc_engine.cu", "nc_engine.hpp", "nc_main.cpp", "nc_top_logprobs.hpp", "nc_unit_test.cpp")])
        header = patch.read_text().split("\ndiff --git ", 1)[0]
        for word in ("--dump-all", "--force", "all_top64", "decode_top64", "--dump-taps"):
            self.assertIn(word, header, "the header of the patch says what it adds")

    def test_a_directory_of_patches_that_holds_none_applies_none(self):
        self.own_readme("| %s | 2026-12-18 | read |\n" % self.real_pin())
        self.pinned()
        self.assertEqual([call for call in self.calls("git") if "apply" in call], [], "no `git apply` of a glob that matched nothing")

    def test_the_patches_of_the_directory_are_applied_in_name_order(self):
        link = self.own_readme("| %s | 2026-12-18 | read |\n" % self.real_pin())
        for name in ("0002-second.patch", "0001-first.patch"):
            (link / name).write_text("")
        self.pinned()
        self.assertEqual([call for call in self.calls("git") if "apply" in call],
                         [["git", "-C", self.checkout(), "apply", "--whitespace=nowarn", str(link / name)] for name in ("0001-first.patch", "0002-second.patch")])


class JobsAndArgumentsTest(BuildScriptBase):
    def nproc(self):
        return subprocess.run(["nproc"], capture_output=True, text=True, check=True).stdout.strip()

    def base_args(self, script):
        return ["--arch", "gfx1100"] + (["--backend", "vulkan"] if script in LLAMA_SCRIPTS else [])

    def tree_args(self, script, *extra):
        return [*self.base_args(script), "--tree", str(self.tree), "--out", str(self.out), *extra]

    def test_jobs_flag_reaches_the_build(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.forget()
                self.run_script(script, *self.tree_args(script, "--jobs", "3"))
                self.assertTrue(self.builds())
                for build in self.builds():
                    if "vision" not in " ".join(build):
                        self.assertIn("-j3", build)
                shutil.rmtree(self.out, ignore_errors=True)
                self.forget()
                self.run_script(script, *self.tree_args(script))
                for build in self.builds():
                    self.assertIn(f"-j{self.nproc()}", build)
                shutil.rmtree(self.out, ignore_errors=True)

    def test_the_pinned_build_keeps_its_jobs(self):
        for script, extra in (("build-llama.sh", ["--backend", "vulkan"]), ("build-llama-next.sh", ["--backend", "vulkan"]), ("build-llama-fm.sh", ["--backend", "vulkan"]),
                              ("build-strata.sh", []), ("build-strata-q4.sh", []), ("build-strata-nemochonk.sh", [])):
            with self.subTest(script=script):
                self.forget()
                self.run_script(script, "--arch", "gfx1100", *extra)
                for build in self.builds():
                    self.assertIn(f"-j{self.nproc()}", build)

    def test_inherited_tree_out_and_jobs_do_not_change_the_pinned_build(self):
        """`environment()` exports TREE, OUT, JOBS, AGAIN, BACK, ONLY_PYTHON and VENV to every run: only the options name a tree, a directory and a number of jobs, and ask to build again,
        to go back or for the environment alone, whose name is the script's."""
        for script, extra, built in (("build-llama.sh", ["--backend", "vulkan"], "build-llama/vulkan.a"),
                                     ("build-llama-next.sh", ["--backend", "vulkan"], "build-llama-next/vulkan.a"),
                                     ("build-llama-fm.sh", ["--backend", "vulkan"], "build-llama-fm/vulkan.a"),
                                     ("build-strata.sh", [], "build-strata.a"), ("build-strata-q4.sh", [], "build-strata-q4.a"),
                                     ("build-strata-nemochonk.sh", [], "build-strata-nemochonk.a")):
            with self.subTest(script=script):
                self.forget()
                done = self.run_script(script, "--arch", "gfx1100", *extra)
                self.assertNotIn("inherited", done.stdout + done.stderr)
                self.assertEqual(self.value(self.configure("-DGGML_VULKAN=ON" if script in LLAMA_SCRIPTS
                                                           else "-DNEMOCHONK_HIP=ON" if script == "build-strata-nemochonk.sh"
                                                           else "-DSTRATA_ENABLE_HIP=ON"), "-B"), str(self.repo / built))
                self.assertTrue(self.calls("git"), "the pinned build prepares its own checkout")
                for build in self.builds():
                    self.assertIn(f"-j{self.nproc()}", build)
                    self.assertNotIn("-j7", build)
                self.forget()
                self.run_script(script, *self.tree_args(script))   # the options win over, and do not inherit from, the environment
                self.assertEqual(self.calls("git"), [])
                self.assertEqual(self.builds()[0][1:3], ["--build", str(self.out)])
                shutil.rmtree(self.out, ignore_errors=True)

    def test_jobs_must_be_a_positive_number(self):
        for jobs in ("0", "many", "-2", ""):
            with self.subTest(jobs=jobs):
                self.forget()
                done = self.run_script("build-strata.sh", *self.tree_args("build-strata.sh", "--jobs", jobs), expect=2)
                self.assertNotIn("unknown option", done.stderr)
                self.assertEqual(self.calls(), [])

    def test_tree_without_out_is_refused(self):
        for script in ENGINE_BUILDS:
            for args in (("--tree", str(self.tree)), ("--out", str(self.out)), ("--tree", "", "--out", str(self.out)),
                         ("--tree", str(self.tree), "--out", ""), ("--tests",), ("--jobs", "2"),
                         ("--tree", str(self.tmp / "missing"), "--out", str(self.out))):
                if script == "build-strata-nemochonk.sh" and args == ("--tests",):
                    continue   # the NemoChonk build runs its unit test with the pinned build too, under the GPU lock
                with self.subTest(script=script, args=args):
                    self.forget()
                    done = self.run_script(script, *self.base_args(script), *args, expect=2)
                    self.assertTrue(done.stderr.strip(), "the refusal says why")
                    self.assertNotIn("unknown option", done.stderr, "the options exist; it is their use that is refused")
                    self.assertEqual(self.calls(), [], "nothing runs before the arguments are known to be right")

    def test_relative_paths_are_made_absolute(self):
        """The scripts change into the repository; a relative --tree or --out is the caller's, not the repository's."""
        self.forget()
        self.run_script("build-strata.sh", "--arch", "gfx1100", "--tree", "../tree", "--out", "../out/nested")
        configure = self.configure("-DSTRATA_ENABLE_HIP=ON")
        self.assertEqual(self.value(configure, "-S"), str(self.tree / "engine"))
        self.assertEqual(self.value(configure, "-B"), str(self.out / "nested"))


class UpstreamTest(BuildScriptBase):
    """The upstream a script fetches its pin from is its `UPSTREAM=` line, next to `PIN=`: overgear's scout reads the same line."""

    FETCHERS = {"build-llama.sh": ("--backend", "vulkan"), "build-llama-next.sh": ("--backend", "vulkan"), "build-llama-fm.sh": ("--backend", "vulkan"), "build-strata.sh": (),
                "build-strata-q4.sh": (), "build-strata-nemochonk.sh": ()}

    def test_the_build_scripts_name_their_upstream(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                lines = (REPO / "scripts" / script).read_text().splitlines()
                pin = next(at for at, line in enumerate(lines) if re.match(r"PIN=[0-9a-f]{40}(\s|$)", line))
                upstream = [at for at, line in enumerate(lines) if line.startswith("UPSTREAM=")]
                self.assertEqual(upstream, [pin + 1], "one UPSTREAM= line, right after PIN=")
                url = lines[upstream[0]].split("=", 1)[1]
                self.assertRegex(url, r"^https://github\.com/[\w.-]+/[\w.-]+\.git$")
                text = "\n".join(lines)
                self.assertEqual(text.count(url), 1, "the URL is written once, in the UPSTREAM= line")
                self.assertRegex(text, r'place_source "\$\w+" "\$PIN" "\$UPSTREAM" ')

    def test_a_stale_checkout_is_fetched_from_the_upstream_line(self):
        for script, extra in self.FETCHERS.items():
            with self.subTest(script=script):
                path = self.repo / "scripts" / script
                path.write_text(re.sub(r"(?m)^UPSTREAM=.*$", "UPSTREAM=file:///srv/upstream-of-the-test.git", path.read_text()))
                self.forget()
                self.run_script(script, *extra, "--arch", "gfx1100", FAKE_STALE="1")
                fetches = [call for call in self.calls("git") if "fetch" in call]
                pin = self.environment(script)["FAKE_PIN"]
                self.assertEqual(len(fetches), 1, fetches)
                self.assertEqual(fetches[0][-2:], ["file:///srv/upstream-of-the-test.git", pin])
                self.assertEqual(fetches[0][-4:-2], ["--depth", "1"])


# Each script with the arguments that make it build one engine, and the option that only its configure line has.
ENGINE_BUILDS = {"build-llama.sh": (("--backend", "vulkan"), "-DGGML_VULKAN=ON"), "build-llama-next.sh": (("--backend", "vulkan"), "-DGGML_VULKAN=ON"),
                 "build-llama-fm.sh": (("--backend", "vulkan"), "-DGGML_VULKAN=ON"),
                 "build-strata.sh": ((), "-DSTRATA_ENABLE_HIP=ON"), "build-strata-q4.sh": ((), "-DSTRATA_ENABLE_HIP=ON"),
                 "build-strata-nemochonk.sh": ((), "-DNEMOCHONK_HIP=ON")}
BUILD_DIRS = {"build-llama.sh": "build-llama/vulkan", "build-llama-next.sh": "build-llama-next/vulkan", "build-llama-fm.sh": "build-llama-fm/vulkan",
              "build-strata.sh": "build-strata", "build-strata-q4.sh": "build-strata-q4",
              "build-strata-nemochonk.sh": "build-strata-nemochonk"}


class CcacheTest(BuildScriptBase):
    """ccache hashes a compile with the paths under its base directory made relative to the build directory, so a tree built beside another with the same layout can find its objects
    only when the script gives ccache a base directory: in 26 builds of 2026-12-18 whose `ggml-vulkan.cpp` was identical to an earlier build's it never did (docs of ccache,
    COMPILING IN DIFFERENT DIRECTORIES). The fake ccache runs nothing, so what a test sees is the environment that every cmake call, and so every compile it starts, inherits."""

    def tree_build(self, script, **env):
        extra, _ = ENGINE_BUILDS[script]
        self.forget()
        (self.tmp / "env.log").write_text("")
        return self.run_script(script, "--arch", "gfx1100", *extra, "--tree", str(self.tree), "--out", str(self.out), **env)

    def seen(self):
        return literals(self.tmp / "env.log")

    def test_a_tree_build_gives_ccache_the_directory_that_holds_the_tree_and_the_build_as_its_base(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                shutil.rmtree(self.out, ignore_errors=True)
                self.tree_build(script)
                seen = self.seen()
                self.assertTrue(seen and {entry["call"] for entry in seen} == {"configure", "build"}, "the configure and the build see it: the compiles are children of the build")
                for entry in seen:
                    self.assertEqual(entry["CCACHE_BASEDIR"], os.path.realpath(self.tmp), "the tree and the build are `tmp/tree` and `tmp/out`: their common directory")
                    self.assertEqual(entry["CCACHE_NOHASHDIR"], "1", "debug information would put the build directory in the hash of every compile")
                    self.assertEqual(entry["CCACHE_STATSLOG"], str(self.out / "ccache.log"))

    def test_the_log_of_the_last_build_is_emptied_before_the_next_one_so_that_a_record_is_of_one_build(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                shutil.rmtree(self.out, ignore_errors=True)
                self.out.mkdir()
                (self.out / "ccache.log").write_text("# old.c\ncache_miss\n")
                self.tree_build(script)
                self.assertEqual((self.out / "ccache.log").read_text(), "")

    def test_a_base_directory_of_the_callers_does_not_stay(self):
        """A variant is built with the base of its own tree and build, whatever the shell that started overgear exports."""
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                shutil.rmtree(self.out, ignore_errors=True)
                self.tree_build(script, CCACHE_BASEDIR="/somewhere/else", CCACHE_NOHASHDIR="0")
                self.assertEqual({entry["CCACHE_BASEDIR"] for entry in self.seen()}, {os.path.realpath(self.tmp)})
                self.assertEqual({entry["CCACHE_NOHASHDIR"] for entry in self.seen()}, {"1"})

    def test_a_tree_and_a_build_that_share_only_the_root_have_no_base_directory(self):
        """A base directory of `/` would make every absolute path, the system's headers among them, relative to the build directory."""
        if not os.path.isdir("/dev/shm"):
            self.skipTest("no /dev/shm to put the build in")
        other = Path(tempfile.mkdtemp(prefix="build-scripts-out-", dir="/dev/shm"))
        self.addCleanup(shutil.rmtree, other, ignore_errors=True)
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                extra, _ = ENGINE_BUILDS[script]
                self.forget()
                (self.tmp / "env.log").write_text("")
                self.run_script(script, "--arch", "gfx1100", *extra, "--tree", str(self.tree), "--out", str(other / "build"), CCACHE_BASEDIR="/somewhere/else")
                self.assertTrue(self.seen())
                self.assertEqual([entry for entry in self.seen() if "CCACHE_BASEDIR" in entry], [], "the caller's value does not stay either")

    def test_a_pinned_build_does_not_use_ccache_and_sets_none_of_it(self):
        for script, (extra, marker) in ENGINE_BUILDS.items():
            with self.subTest(script=script):
                self.forget()
                (self.tmp / "env.log").write_text("")
                self.run_script(script, "--arch", "gfx1100", *extra)
                self.assertTrue(self.seen())
                self.assertEqual([entry for entry in self.seen() if len(entry) > 1], [], "no CCACHE_ variable")
                self.assertFalse(set(CXX_LAUNCHERS + [HIP_LAUNCHER]) & set(self.configure(marker)))


CHECKOUTS = {"build-llama.sh": "llama.cpp-upstream", "build-llama-next.sh": "llama.cpp-next", "build-llama-fm.sh": "llama.cpp-fm", "build-strata.sh": "strata", "build-strata-q4.sh": "strata-q4",
             "build-strata-nemochonk.sh": "strata-nemochonk"}
# The scripts that make the Python environment of their engine's server.
ENVIRONMENTS = {"build-strata.sh": "venv-strata", "build-strata-q4.sh": "venv-strata-q4"}
# What the launcher starts of each build.
PROGRAMS = {"build-llama.sh": ("bin/llama-server",), "build-llama-next.sh": ("bin/llama-server",), "build-llama-fm.sh": ("bin/llama-server",),
            "build-strata.sh": ("strata", "src/inkling2/strata-inkling", "vision/bin/strata-vision"), "build-strata-q4.sh": ("strata",),
            "build-strata-nemochonk.sh": ("strata-nemochonk",)}
# What the scripts read of a checkout.
UPSTREAM_FILES = ("include/llama.h", "ggml/include/ggml-backend.h", "engine/CMakeLists.txt", "engine/src/nemochonk/CMakeLists.txt", "terminal/requirements.txt",
                  "terminal/tools/vision/CMakeLists.txt")
# The one file that the patches change, by what its first line says and the number of its commit, and a patch from one first line to another.
SOURCE = "%s\nthe second line\nthe third line\nthe fourth line\nof commit %d\n"
PATCH = "--- a/source.txt\n+++ b/source.txt\n@@ -1,4 +1,4 @@\n-%s\n+%s\n the second line\n the third line\n the fourth line\n"
# `mv`, and after it FAKE_CUT: the run is cut (a kill, a power-off) as soon as this many names have changed place.
CUTTING_MV = r'''#!/bin/bash
/usr/bin/mv "$@" || exit
[[ -n "${FAKE_CUT:-}" && "$1 $2" == "-T "*.new ]] || exit 0
echo x >> "$FAKE_LOG.changes"
[[ "$(wc -l < "$FAKE_LOG.changes")" -lt "$FAKE_CUT" ]] || kill -9 "$PPID"
'''
# The compiler of the reference tool: what it makes says which headers it was given (FAKE_GXX_FAIL: it makes nothing).
FAKE_GXX = r'''#!/bin/bash
[[ -z "${FAKE_GXX_FAIL:-}" ]] || { echo "error: no such function" >&2; exit 1; }
for word in "$@"; do [[ "$word" != -I*/include || -f "${headers:-}" ]] || headers="${word#-I}/llama.h"; done
while [[ "$1" != -o ]]; do shift; done
cat "$headers" > "$2"
chmod +x "$2"
'''


class PlaceBuildTest(BuildScriptBase):
    """An engine is built beside the one in use and takes its place by a link: the checkout and the build are each a name that leads to one of two folders, `.a` and `.b`
    (scripts/build-place.sh). The git of these tests is the real one, on a small upstream with a patch of its own in each patch directory."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        made = tempfile.TemporaryDirectory(prefix="build-scripts-upstream-")
        cls.addClassCleanup(made.cleanup)
        cls.origin, cls.pins = Path(made.name), []
        git(cls.origin, "init", "-q")
        for number in range(4):
            for name in UPSTREAM_FILES:
                path = cls.origin / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"{name} of commit {number if name != 'terminal/requirements.txt' else min(number, 2)}\n")  # the last commit has the packages of the one before
            (cls.origin / "source.txt").write_text(SOURCE % ("as upstream has it", number))
            git(cls.origin, "add", "-A")
            git(cls.origin, "commit", "-q", "-m", f"commit {number}")
            cls.pins.append(git(cls.origin, "rev-parse", "HEAD"))

    def setUp(self):
        super().setUp()
        for script, patches in zip(ENGINE_BUILDS, PATCH_DIRS):
            self.rewrite(script, "UPSTREAM", str(self.origin))
            self.pin(script, 0)
            directory = self.repo / "scripts" / patches
            directory.unlink()  # the link to the repository's own patches
            directory.mkdir()
            (directory / "0001-first.patch").write_text(PATCH % ("as upstream has it", "patched"))
            (directory / "README.md").write_text("".join(f"| {pin} | 2026-12-18 | read |\n" for pin in self.pins))
        shutil.copy2(REPO / "scripts" / "build-ref-tool.sh", self.repo / "scripts" / "build-ref-tool.sh")
        (self.repo / "overgear" / "ref_tool").mkdir(parents=True)
        (self.repo / "overgear" / "ref_tool" / "ref_tool.cpp").write_text("")
        self.fake("g++", FAKE_GXX)

    def rewrite(self, script, name, value):
        path = self.repo / "scripts" / script
        path.write_text(re.sub(rf"(?m)^{name}=\S+", f"{name}={value}", path.read_text()))

    def pin(self, script, number):
        """Moves the script (its copy) to the commit `number` of the upstream, as a bump does, and the patch with it."""
        self.rewrite(script, "PIN", self.pins[number])

    def patches(self, script):
        return self.repo / "scripts" / dict(zip(ENGINE_BUILDS, PATCH_DIRS))[script]

    def environment(self, script, **extra):
        return super().environment(script, **{"REAL_GIT": shutil.which("git"), "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", **extra})

    def build(self, script, *options, expect=0, **env):
        self.forget()
        return self.run_script(script, "--arch", "gfx1100", *ENGINE_BUILDS[script][0], *options, expect=expect, **env)

    def engine(self, script):
        """The two names of an engine: its checkout and its build."""
        return self.cache / "firemine" / CHECKOUTS[script], self.repo / BUILD_DIRS[script]

    @staticmethod
    def beside(name, letter):
        return name.with_name(f"{name.name}.{letter}")

    def leads(self, script):
        """Where the names of the checkout and of the build lead: the letter of the folder, `itself` for a name that is a folder, None for one that is not there."""
        return tuple(self.letter(name) for name in self.engine(script))

    def letter(self, name):
        if name.is_symlink():
            self.assertRegex(os.readlink(name), r"^%s\.[ab]$" % re.escape(name.name), "a relative link to a folder beside the name")
            return os.readlink(name)[-1]
        return "itself" if name.is_dir() else None

    def stamp(self, folder):
        return json.loads((folder / "build-stamp.json").read_text())

    def fetches(self):
        return [call for call in self.calls("git") if "fetch" in call]

    def assert_nothing_made(self, why=""):
        self.assertEqual((self.calls("cmake"), self.fetches()), ([], []), why)

    def engine_of_before(self, script, stamped=True):
        """An engine as the scripts left it before the places: the checkout, the build and the environment are folders under the names themselves, the checkout and the environment have no record,
        and the stamp is of the script as it was. The builds of `strata` and `strata-q4` were older than the stamps themselves (`stamped=False`)."""
        checkout, build = self.engine(script)
        git(self.tmp, "init", "-q", str(checkout))
        git(checkout, "fetch", "-q", "--depth", "1", str(self.origin), self.pins[0])
        git(checkout, "checkout", "-q", "FETCH_HEAD")
        git(checkout, "apply", str(self.patches(script) / "0001-first.patch"))
        for program in PROGRAMS[script]:
            (build / program).parent.mkdir(parents=True, exist_ok=True)
            (build / program).write_text("#!/bin/sh\n# the engine of before\n")
            (build / program).chmod(0o755)
        if script in LLAMA_SCRIPTS:
            (build / "architectures.txt").write_text("llama\n")
        if stamped:
            stamp = build_stamp.stamp(str(self.repo / "scripts" / script), str(self.patches(script)), now="2026-12-01T08:00:00+01:00")
            (build / "build-stamp.json").write_text(json.dumps({**stamp, "script": "0" * 64}, indent=2) + "\n")
        if script in ENVIRONMENTS:
            (self.venv(script) / "bin").mkdir(parents=True)
            (self.venv(script) / "bin" / "python").write_text("the Python of before")
            (self.venv(script) / "pyvenv.cfg").write_text("")

    def venv(self, script):
        return self.data / "firemine" / ENVIRONMENTS[script]

    def installs(self):
        """What the calls of a run did with an environment: `venv` made one, `pip` installed a list in one."""
        return [call[2] for call in self.calls() if call[1:2] == ["-m"] and call[2] in ("venv", "pip")]

    # ------------------------------------------------------------------ a build

    def test_a_finished_build_is_in_the_other_folder_and_the_name_leads_to_it(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                checkout, build = self.engine(script)
                for number, letter in enumerate("aba"):
                    self.pin(script, number)
                    left = self.beside(build, letter) / "left.o"
                    if left.parent.is_dir():
                        left.write_text("of the pin before")
                    done = self.build(script)
                    self.assertEqual(self.leads(script), (letter, letter))
                    self.assertFalse(left.exists(), "a build begins in an empty folder: a CMake cache would keep the options of another pin")
                    configure = self.configure(ENGINE_BUILDS[script][1])
                    self.assertTrue(self.value(configure, "-S").startswith(str(self.beside(checkout, letter))), "a build names the folder of its checkout, never the link")
                    self.assertEqual(self.value(configure, "-B"), str(self.beside(build, letter)))
                    self.assertEqual(self.stamp(build)["pin"], self.pins[number])
                    self.assertEqual((checkout / "source.txt").read_text(), SOURCE % ("patched", number))
                    self.assertTrue(all(os.access(build / program, os.X_OK) for program in PROGRAMS[script]))
                    self.assertIn("Built", done.stdout)
                    if number:
                        self.assertEqual(self.stamp(self.beside(build, "aba"[number - 1]))["pin"], self.pins[number - 1], "the build of before is kept once")

    def test_a_build_that_fails_in_the_middle_leaves_the_engine_in_use_with_the_same_bytes(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.engine_of_before(script)
                names = self.engine(script)
                before = [files_of(name) for name in names]
                self.pin(script, 1)
                self.build(script, expect=1, FAKE_BUILD_FAIL="1")
                self.assertEqual(self.leads(script), ("itself", "itself"))
                now = [files_of(name) for name in names]
                record = now[0].pop(".git/firemine-source")[2].decode()
                self.assertEqual(record, "{pin}\n{patches}\n".format(**self.stamp(names[1])), "what the stamp proves of the checkout of before is all that is written there")
                del before[0][".git"], now[0][".git"]  # the directory that got the record
                self.assertEqual(now, before)
                self.build(script)
                self.assertEqual(self.leads(script), ("b", "b"))
                self.assertEqual([len(self.builds()) > 0, self.fetches()], [True, []], "what was fetched for the build that failed is there")
                self.assertEqual(files_of(self.beside(names[1], "a")), before[1], "and the build of before is still what it was")
                before = [files_of(name.resolve()) for name in names]
                self.pin(script, 2)
                self.build(script, expect=1, FAKE_BUILD_FAIL="1")
                self.assertEqual((self.leads(script), [files_of(name.resolve()) for name in names]), (("b", "b"), before))

    def test_the_first_run_after_the_places_came_keeps_the_engine_that_runs_and_the_trees_of_its_checkout(self):
        """The folders of 2026-12-22: real ones, with the launcher's engine running from the build, its server from the checkout, and the trees of code jobs made from the checkout."""
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.engine_of_before(script)
                checkout, build = self.engine(script)
                tree = self.tmp / "lab" / script / "tree"
                git(checkout, "worktree", "add", "-q", "--detach", str(tree), "HEAD")
                shutil.copy2("/usr/bin/sleep", build / "running")
                os.utime(build / "running", (1000, 1000))
                before = files_of(build)
                running = subprocess.Popen([str(build / "running"), "60"], cwd=checkout)
                try:
                    self.build(script)
                    self.assertEqual((self.leads(script), self.fetches()), (("itself", "b"), []), "the checkout is of this pin with these patches, by the stamp: only the build is made")
                    self.assertEqual(files_of(self.beside(build, "a")), before)
                    self.assertIsNone(running.poll())
                    self.assertEqual(os.readlink(f"/proc/{running.pid}/exe"), str(self.beside(build, "a") / "running"))
                    self.pin(script, 1)
                    done = self.build(script, expect=1)
                    self.assertIn(f"is in use by process {running.pid} (running): stop it, then run this again", done.stderr)
                    self.assertEqual((self.leads(script), files_of(self.beside(build, "a"))), (("itself", "b"), before), "an engine that was left on keeps its files")
                    self.assert_nothing_made("and it is seen before anything is made")
                finally:
                    running.kill()
                    running.wait()
                server = subprocess.Popen(["sleep", "60"], cwd=checkout)
                try:
                    self.build(script)
                    self.assertEqual(self.leads(script), ("b", "a"))
                    self.assertIsNone(server.poll())
                    self.assertEqual(os.readlink(f"/proc/{server.pid}/cwd"), str(self.beside(checkout, "a")), "a server that runs from the checkout keeps it")
                    self.assertEqual((git(tree, "status", "--porcelain"), git(tree, "rev-parse", "HEAD")), ("", self.pins[0]))
                finally:
                    server.kill()
                    server.wait()

    def test_a_checkout_of_before_with_no_proof_of_its_content_is_made_beside_it_with_no_network(self):
        """The builds of `strata` and `strata-q4` had no stamp when the places came."""
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.engine_of_before(script, stamped=False)
                checkout, build = self.engine(script)
                before = files_of(checkout)
                self.build(script)
                self.assertEqual(self.leads(script), ("b", "b"))
                self.assertEqual([call[-2:] for call in self.fetches()], [[str(checkout), self.pins[0]]], "the commit comes from the checkout in use")
                self.assertEqual(files_of(self.beside(checkout, "a")), before)

    def test_a_backend_that_a_run_was_not_asked_for_is_asked_what_the_checkout_of_before_holds(self):
        for script in LLAMA_SCRIPTS:
            with self.subTest(script=script):
                self.engine_of_before(script)
                checkout, vulkan = self.engine(script)
                vulkan.with_name("hip").mkdir()  # a build that failed, maybe with other patches: it left no stamp
                self.build(script)
                self.assertEqual(self.leads(script), ("b", "b"))
                self.assertFalse((self.beside(checkout, "a") / ".git" / "firemine-source").exists())

    def test_a_folder_that_a_program_uses_is_not_emptied_be_it_the_build_or_the_checkout(self):
        """An engine that was started before the last change runs from the build that is the other one now, and the server of a Strata engine has its working directory in the checkout."""
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                for number in (0, 1):
                    self.pin(script, number)
                    self.build(script)
                self.pin(script, 2)
                others = [self.beside(name, "a") for name in self.engine(script)]
                before = [files_of(folder) for folder in others]
                for folder in others:
                    user = subprocess.Popen(["sleep", "60"], cwd=folder)
                    try:
                        done = self.build(script, expect=1)
                    finally:
                        user.kill()
                        user.wait()
                    self.assertIn(f"error: {folder} is in use by process {user.pid} (sleep): stop it, then run this again\n", done.stderr)
                    self.assert_nothing_made("it is seen before anything is made")
                    self.assertEqual((self.leads(script), [files_of(folder) for folder in others]), (("b", "b"), before))

    def test_a_backend_that_fails_moves_neither_and_the_next_run_builds_only_that_one(self):
        for script in LLAMA_SCRIPTS:
            with self.subTest(script=script):
                names = [self.engine(script)[0], *(self.engine(script)[1].with_name(backend) for backend in ("vulkan", "hip"))]
                self.forget()
                self.run_script(script, "--arch", "gfx1100")
                self.assertEqual([self.letter(name) for name in names], ["a", "a", "a"])
                self.pin(script, 1)
                self.forget()
                self.run_script(script, "--arch", "gfx1100", expect=1, FAKE_BUILD_FAIL="hip")
                self.assertEqual([self.letter(name) for name in names], ["a", "a", "a"], "the backend that was built waits for the other")
                self.forget()
                self.run_script(script, "--arch", "gfx1100")
                self.assertEqual([self.letter(name) for name in names], ["b", "b", "b"])
                self.assertEqual([self.value(call, "--build") for call in self.builds()], [str(self.beside(names[2], "b"))])
                self.assertEqual(self.fetches(), [])

    def test_the_same_content_fetches_and_compiles_nothing(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.build(script)
                before = [files_of(name) for name in self.engine(script)]
                for what, env in (("the same tools", {}), ("a new compiler", {"FAKE_TOOLS": "fake 2.0"})):
                    done = self.build(script, **env)
                    self.assert_nothing_made(what)
                    self.assertEqual(self.installs(), [], "nothing is installed either")
                    self.assertIn(f"{BUILD_DIRS[script]}: built from this pin, these patches and this script already (--again builds it all the same)\n", done.stdout)
                    self.assertNotIn("Built", done.stdout)
                    self.assertEqual((self.leads(script), [files_of(name) for name in self.engine(script)]), (("a", "a"), before))

    def test_another_patch_or_another_script_is_another_build(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.build(script)
                (self.patches(script) / "0002-second.patch").write_text(PATCH % ("patched", "patched twice"))
                self.build(script)
                self.assertEqual(self.leads(script), ("b", "b"))
                self.assertEqual((self.engine(script)[0] / "source.txt").read_text(), SOURCE % ("patched twice", 0))
                path = self.repo / "scripts" / script
                path.write_text(path.read_text() + "true\n")
                self.build(script)
                self.assertEqual(self.leads(script), ("b", "a"), "the checkout is of this pin with these patches: only the build is made")
                self.assertTrue(self.value(self.configure(ENGINE_BUILDS[script][1]), "-S").startswith(str(self.beside(self.engine(script)[0], "b"))))

    def test_a_build_for_another_card_is_another_build(self):
        """No stamp holds the HIP target: with the stamp alone, a script that is asked for the target of a new card would answer `built already`."""
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                backend = ("--backend", "hip") if script in LLAMA_SCRIPTS else ()
                name = self.engine(script)[1].with_name("hip") if backend else self.engine(script)[1]
                for target, letter, builds in (("gfx1100", "a", True), ("gfx1100", "a", False), ("gfx1201", "b", True), ("gfx1201", "b", False)):
                    self.forget()
                    self.run_script(script, *backend, "--arch", target)
                    self.assertEqual((self.letter(name), bool(self.builds())), (letter, builds), target)

    def test_again_builds_it_in_the_other_folder(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.build(script)
                self.build(script, "--again")
                self.assertEqual(self.leads(script), ("b", "b"))
                self.assertTrue(self.builds())
                self.assertEqual([call[-2] for call in self.fetches()], [str(self.beside(self.engine(script)[0], "a"))], "the commit comes from the checkout that is there")

    def test_an_engine_whose_program_or_checkout_is_gone_is_made_again(self):
        """The launcher names the script for an engine whose program is not there: a script that answered `built already` would leave it so."""
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.build(script)
                checkout, build = self.engine(script)
                parts = (PROGRAMS[script][-1], "architectures.txt") if script in LLAMA_SCRIPTS else (PROGRAMS[script][-1],)
                for part, letter in zip(parts, "ba"):
                    (build / part).unlink()
                    self.build(script)
                    self.assertEqual((self.leads(script), self.fetches()), (("a", letter), []))
                    self.assertTrue((build / part).is_file())
                shutil.rmtree(checkout.resolve())
                checkout.unlink()
                self.build(script)
                self.assertEqual((self.calls("cmake"), len(self.fetches())), ([], 1), "the build is right: only the checkout is made")
                self.assertEqual((checkout / "source.txt").read_text(), SOURCE % ("patched", 0))

    def test_the_environment_is_made_again_when_it_is_gone(self):
        for script in ENVIRONMENTS:
            with self.subTest(script=script):
                self.build(script)
                shutil.rmtree(self.data)
                self.build(script)
                self.assert_nothing_made()
                self.assertEqual((self.installs(), self.leads(script), self.letter(self.venv(script))), (["venv", "pip"], ("a", "a"), "a"))

    def test_a_build_leaves_an_environment_of_the_same_list_alone(self):
        for script in ENVIRONMENTS:
            with self.subTest(script=script):
                venv = self.venv(script)
                self.pin(script, 2)
                self.build(script)
                self.assertEqual((venv / "installed").read_text(), "terminal/requirements.txt of commit 2\n")
                before = files_of(venv)
                self.pin(script, 3)
                self.build(script)
                self.assertEqual((self.leads(script), self.letter(venv), self.installs(), files_of(venv)), (("b", "b"), "a", [], before), "another commit with the same packages")
                for options in ((), ("--again",)):
                    (venv / "lost").write_text("regex\njinja2\n")
                    done = self.build(script, *options)
                    self.assertIn(" lacks regex, jinja2\n", done.stderr)
                    self.assertEqual((self.installs(), (venv / "lost").exists()), (["venv", "pip"], False), "one that lost a package is made again, as the build's checkout wants it")
                    self.build(script, *options)
                    self.assertEqual(self.installs(), [])
                (venv / "firemine-env.json").unlink()
                self.build(script)
                self.assertEqual(self.installs(), ["venv", "pip"], "nobody knows of which list one with no record is")
                self.pin(script, 0)
                self.build(script)
                self.assertEqual((self.installs(), (venv / "installed").read_text()), (["venv", "pip"], "terminal/requirements.txt of commit 0\n"))

    def test_a_build_whose_environment_fails_changes_no_name(self):
        for script in ENVIRONMENTS:
            with self.subTest(script=script):
                self.build(script)
                checkout, _ = self.engine(script)
                venv = self.venv(script)
                before = files_of(venv)
                self.pin(script, 1)
                for wrong in ({"FAKE_PIP_FAIL": "1"}, {"FAKE_SERVER_EXIT": "1"}):
                    self.build(script, expect=1, **wrong)
                    self.assertEqual((self.leads(script), self.letter(venv), files_of(venv)), (("a", "a"), "a", before), "an engine without its packages does not take the place of the one in use")
                self.build(script)
                self.assert_nothing_made("the build is finished: only the packages were missing")
                self.assertEqual((self.leads(script), self.letter(venv)), (("b", "b"), "b"))
                self.assertIn(["python", "-m", "pip", "install", "-q", "-r", f"{self.beside(checkout, 'b')}/terminal/requirements.txt"], self.calls("python"))

    # ------------------------------------------------------------------ the environment alone

    def test_python_makes_the_environment_and_nothing_else(self):
        for script in ENVIRONMENTS:
            with self.subTest(script=script):
                done = self.build(script, "--python", expect=1)
                self.assertEqual((done.stderr, self.calls()), ("error: there is no checkout: run the script with no option\n", []))
                self.build(script)
                self.pin(script, 1)   # the packages are those of the checkout in use, not of the pin that the next build moves to
                names, venv = self.engine(script), self.venv(script)
                before = [files_of(name) for name in names]
                for letter in "ba":   # always made anew, however whole it is
                    self.build(script, "--python")
                    self.assertEqual((self.calls("git"), self.calls("cmake"), self.installs()), ([], [], ["venv", "pip"]))
                    self.assertEqual((self.letter(venv), (venv / "installed").read_text()), (letter, "terminal/requirements.txt of commit 0\n"))
                    self.assertEqual((self.leads(script), [files_of(name) for name in names]), (("a", "a"), before))

    def test_python_needs_no_compiler_and_no_rocm(self):
        """The update that took the packages away may have left the compiler and ROCm half done too."""
        path = self.tmp / "path"
        path.mkdir()
        for tool in ("bash", "basename", "cat", "dirname", "find", "flock", "grep", "ln", "mkdir", "mv", "nproc", "readlink", "realpath", "rm", "sed", "sha256sum", "sync"):
            (path / tool).symlink_to(shutil.which(tool))
        (path / "python3").write_text(FAKE_TOOL.replace("#!/usr/bin/env python3", "#!" + sys.executable))
        (path / "python3").chmod(0o755)
        empty = self.tmp / "no-rocm"
        empty.mkdir()
        for script in ENVIRONMENTS:
            with self.subTest(script=script):
                self.engine_of_before(script, stamped=False)   # as on 2026-12-22: real folders, and an environment that an update of Python has emptied
                self.forget()
                self.run_script(script, "--python", PATH=str(path), PYTHON="", ROCM_PATH=str(empty))
                self.assertEqual((self.letter(self.venv(script)), self.leads(script), self.installs()), ("b", ("itself", "itself"), ["venv", "pip"]))

    def test_a_run_cut_between_two_names_is_finished_with_no_compile(self):
        self.fake("mv", CUTTING_MV)
        changes = Path(str(self.log) + ".changes")
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                backends = ("vulkan", "hip") if script in LLAMA_SCRIPTS else (None,)
                builds = [self.engine(script)[1].with_name(backend) if backend else self.engine(script)[1] for backend in backends]
                names = [self.engine(script)[0], *builds, *([self.venv(script)] if script in ENVIRONMENTS else [])]
                letters = "a" * len(names)
                self.forget()
                self.run_script(script, "--arch", "gfx1100")
                for number in range(1, len(names) + 1):
                    self.pin(script, number % 3)
                    old, new = letters, ("b" if letters[0] == "a" else "a") * len(names)
                    changes.write_text("")
                    self.forget()
                    self.run_script(script, "--arch", "gfx1100", expect=-9, FAKE_CUT=str(number), FAKE_NOW="2026-12-19T10:00:00+01:00")
                    self.assertEqual("".join(self.letter(name) for name in names), new[:number] + old[number:], "the checkout first, then the builds, then the environment, one after the other")
                    self.forget()
                    self.run_script(script, "--arch", "gfx1100", FAKE_NOW="2026-12-20T10:00:00+01:00")
                    self.assert_nothing_made(f"cut after {number}")
                    self.assertEqual(self.installs(), [], "the environment was finished too")
                    self.assertEqual("".join(self.letter(name) for name in names), new)
                    for at, name in enumerate(builds, 1):
                        self.assertEqual(self.stamp(name)["pin"], self.pins[number % 3])
                        self.assertEqual(self.stamp(name)["since"], "2026-12-19T10:00:00+01:00" if at < number else "2026-12-20T10:00:00+01:00", "the time at which that name changed")
                    letters = new

    def test_the_checks_of_a_build_run_before_the_name_changes(self):
        cases = [(script, (), {"FAKE_LOST": "libamdhip64.so.7"}, "libamdhip64.so.7 => not found") for script in ENGINE_BUILDS]
        cases += [(script, (), {"FAKE_ARCH_FAIL": "1"}, "architectures") for script in LLAMA_SCRIPTS]
        cases += [("build-strata-q4.sh", (), {"FAKE_GEOMETRY": "full"}, "q4_lite"), ("build-strata-nemochonk.sh", (), {"FAKE_VERSION": "not an engine"}, "--version"),
                  ("build-strata-nemochonk.sh", ("--tests",), {"FAKE_UNIT_EXIT": "3"}, "nc_unit_test")]
        for script, options, wrong, said in cases:
            with self.subTest(script=script, wrong=wrong):
                self.pin(script, 0)
                self.build(script, "--again")
                leads, build = self.leads(script), self.engine(script)[1]
                before = files_of(build.resolve())
                self.pin(script, 1)
                done = self.build(script, *options, expect=1, **wrong)
                self.assertIn(said, done.stderr)
                self.assertEqual((self.leads(script), files_of(build.resolve())), (leads, before), "the engine in use is the one of before")
                self.assertFalse((self.beside(build, {"a": "b", "b": "a"}[leads[1]]) / "build-stamp.json").exists(), "and the other folder holds no finished build")

    def test_the_unit_test_of_the_pinned_nemochonk_build_builds_it_again(self):
        script = "build-strata-nemochonk.sh"
        self.build(script)
        self.build(script, "--tests")
        self.assertEqual((self.leads(script), len(self.calls("nc_unit_test"))), (("b", "b"), 1), "a build that is there already may have no nc_unit_test")

    def test_neither_a_build_nor_the_name_that_leads_to_it_shows_in_git_status(self):
        """A pattern of .gitignore that ends with a slash matches no link, and the names at the top of the repository are links now."""
        for folder in BUILD_DIRS.values():
            build = self.repo / folder
            self.beside(build, "a").mkdir(parents=True)
            (self.beside(build, "a") / "program").write_text("")
            build.symlink_to(self.beside(build, "a").name)
        shutil.copy2(REPO / ".gitignore", self.repo / ".gitignore")
        git(self.repo, "init", "-q")
        shown = [line.split()[1] for line in git(self.repo, "status", "--porcelain").splitlines()]
        self.assertIn("scripts/", shown)
        self.assertEqual([path for path in shown if path.startswith("build-")], [])

    # ------------------------------------------------------------------ the way back

    def test_back_leads_to_the_build_of_before_with_no_compile_and_no_fetch(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                for number in (0, 1):
                    self.pin(script, number)
                    self.build(script)
                self.pin(script, 0)
                left = [name.with_name(name.name + ".new") for name in self.engine(script)]
                for link in left:
                    link.symlink_to("what a run that was cut left")
                path = self.repo / "scripts" / script
                path.write_text(path.read_text() + "true\n")  # a script that changed since the bump does not stand in the way: it is the pin and the patches that come back
                done = self.build(script, "--back", ROCM_PATH="/nowhere")
                self.assertEqual([link for link in left if link.is_symlink()], [])
                self.assert_nothing_made()
                self.assertEqual(self.leads(script), ("a", "a"), "it needs neither ROCm nor a compiler: a system update may be what broke the engine")
                self.assertEqual((self.stamp(self.engine(script)[1])["pin"], (self.engine(script)[0] / "source.txt").read_text()), (self.pins[0], SOURCE % ("patched", 0)))
                self.assertIn(BUILD_DIRS[script], done.stdout)
                self.pin(script, 1)
                self.build(script, "--back")
                self.assertEqual(self.leads(script), ("b", "b"), "and the same way there")

    def test_back_after_a_build_at_the_same_pin_leads_to_the_one_of_before_and_the_next_one_to_the_newer(self):
        """The first run after the places came makes a second build of the pin, because the script changed with them: a build that turns out wrong needs a way back as a new pin does."""
        dates = {"a": "2026-11-09 14:43", "b": "2026-11-21 07:08"}
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.engine_of_before(script)
                build = self.engine(script)[1]
                self.build(script)
                self.assertEqual(self.leads(script), ("itself", "b"))
                for letter, date in dates.items():
                    os.utime(self.beside(build, letter) / PROGRAMS[script][0], (datetime.fromisoformat(date).timestamp(),) * 2)
                for letter, other in ("ab", "ba", "ab"):
                    done = self.build(script, "--back")
                    self.assert_nothing_made()
                    self.assertEqual(self.leads(script), ("itself", letter))
                    self.assertIn(f"{BUILD_DIRS[script]} leads to {build.name}.{letter} now (made on {dates[letter]}; the other one on {dates[other]})\n", done.stdout)

    def test_back_after_again_leads_the_checkout_and_the_build_back_together(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.build(script)
                self.build(script, "--again")
                self.assertEqual(self.leads(script), ("b", "b"))
                for letter in "ab":
                    self.build(script, "--back")
                    self.assert_nothing_made()
                    self.assertEqual(self.leads(script), (letter, letter), "each build with the checkout that it was made from")

    def test_back_moves_the_backend_that_has_two_builds_of_the_pin_and_leaves_the_other(self):
        for script in LLAMA_SCRIPTS:
            with self.subTest(script=script):
                names = [self.engine(script)[0], *(self.engine(script)[1].with_name(backend) for backend in ("vulkan", "hip"))]
                self.run_script(script, "--arch", "gfx1100")
                self.run_script(script, "--arch", "gfx1100", "--backend", "hip", "--again")
                self.assertEqual([self.letter(name) for name in names], ["b", "a", "b"])
                self.run_script(script, "--arch", "gfx1100", "--back")
                self.assertEqual([self.letter(name) for name in names], ["a", "a", "a"])

    def test_back_stays_when_the_other_build_of_the_pin_is_not_what_the_script_made(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.build(script)
                self.build(script, "--again")
                (checkout, build), program = self.engine(script), PROGRAMS[script][0]
                folders = [self.beside(name, letter) for name in (checkout, build) for letter in "ab"]
                made = datetime.fromtimestamp((build / program).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                of_it = f"is of {self.pins[0][:12]} with these patches already"

                def stays(why, **env):
                    before = [files_of(folder) for folder in folders]
                    done = self.build(script, "--back", **env)
                    self.assert_nothing_made()
                    self.assertEqual((self.leads(script), [files_of(folder) for folder in folders]), (("b", "b"), before), "nor does the checkout change alone")
                    self.assertIn(f"{BUILD_DIRS[script]} {of_it} (made on {made}); the other build {why}\n", done.stdout)

                stays("is not whole (above)", FAKE_LOST="libamdhip64.so.7")
                other = self.beside(build, "a") / program
                kept = other.stat().st_mtime
                os.utime(other, (4e9, 4e9))
                stays(f"was changed by hand ({BUILD_DIRS[script]}.a/{program} was written after it was made)")
                os.utime(other, (kept, kept))
                os.utime(self.beside(checkout, "a") / "source.txt", (4e9, 4e9))
                done = self.build(script, "--back")
                self.assertEqual(self.leads(script), ("b", "a"), "a checkout that was edited keeps no build of the pin from coming back")
                self.assertIn(f"{checkout} {of_it}; the other checkout was changed by hand ({checkout}.a/source.txt was written after it was made)\n", done.stdout)

    def test_the_log_of_ctest_in_a_build_does_not_stand_in_the_way_back(self):
        """`ctest --test-dir build-strata` writes below `Testing`, and the message of the refusal called the build one of another pin."""
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.build(script)
                log = self.engine(script)[1] / "Testing" / "Temporary" / "LastTest.log"
                log.parent.mkdir(parents=True)
                log.write_text("56 of 61 tests passed\n")
                os.utime(log, (4e9, 4e9))
                self.build(script)
                self.assert_nothing_made("nor is the engine built again for it")
                self.pin(script, 1)
                self.build(script)
                self.pin(script, 0)
                self.build(script, "--back")
                self.assertEqual(self.leads(script), ("a", "a"))

    def test_back_leads_the_environment_back_when_the_list_is_another(self):
        for script in ENVIRONMENTS:
            with self.subTest(script=script):
                venv = self.venv(script)

                def back(number, letters, expect=0):
                    before = [files_of(self.beside(venv, letter)) for letter in "ab"]
                    self.pin(script, number)
                    done = self.build(script, "--back", expect=expect, FAKE_PIP_FAIL="1")
                    self.assert_nothing_made()
                    self.assertEqual(("".join([*self.leads(script), self.letter(venv)]), self.installs()), (letters, []))
                    self.assertEqual([files_of(self.beside(venv, letter)) for letter in "ab"], before)
                    return done

                for number in (0, 1):
                    self.pin(script, number)
                    self.build(script)
                back(0, "aaa")
                self.assertEqual((venv / "installed").read_text(), "terminal/requirements.txt of commit 0\n")
                back(1, "bbb")
                for number in (2, 3):
                    self.pin(script, number)
                    self.build(script)
                self.assertEqual(self.letter(venv), "a")
                back(2, "aaa")   # the same packages: the environment stays
                self.build(script, "--python")
                self.assertEqual(self.letter(venv), "b")
                back(3, "bbb")
                self.pin(script, 1)
                self.build(script)
                self.assertEqual("".join([*self.leads(script), self.letter(venv)]), "aaa")
                (self.beside(venv, "b") / "lost").write_text("regex\n")
                done = back(3, "aaa", expect=1)
                self.assertEqual(done.stderr, f"{venv}.b lacks regex\nerror: the other environment of {venv} is not whole (above): there is nothing to go back to; run the script with no option to build it\n")
                self.build(script, "--python")   # what was in the other folder goes when this one is made
                done = back(3, "aab", expect=1)
                self.assertEqual(done.stderr, f"error: the other environment of {venv} is not of the packages of {self.beside(self.engine(script)[0], 'b')}: there is nothing to go back to; "
                                              "run the script with no option to build it\n")
                self.build(script)
                self.assert_nothing_made("only the environment is made")
                self.assertEqual("".join([*self.leads(script), self.letter(venv)]), "bba")

    def test_back_leads_to_the_environment_of_before_the_places(self):
        """It has no record: the engine that comes back ran with it. One that was begun and never finished has an empty one."""
        for script in ENVIRONMENTS:
            with self.subTest(script=script):
                self.engine_of_before(script)
                venv = self.venv(script)
                before = files_of(venv)
                self.pin(script, 1)
                self.build(script)
                self.assertEqual((self.letter(venv), self.leads(script)), ("b", ("b", "b")))
                self.pin(script, 0)
                record = self.beside(venv, "a") / "firemine-env.json"
                record.write_text("")
                self.assertIn(f"error: the other environment of {venv} is not of the packages of ", self.build(script, "--back", expect=1).stderr)
                record.unlink()
                self.build(script, "--back")
                self.assert_nothing_made()
                self.assertEqual((self.installs(), self.letter(venv), self.leads(script)), ([], "a", ("a", "a")))
                self.assertEqual(files_of(venv), before)

    def test_back_is_refused_when_the_other_folder_is_of_another_pin_and_nothing_changes(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                checkout, build = self.engine(script)
                for number in (0, 1):
                    self.pin(script, number)
                    self.build(script)

                def refused(said, why="is not of ", **env):
                    before = [files_of(self.beside(name, letter)) for name in (checkout, build) for letter in "ab"]
                    done = self.build(script, "--back", expect=1, **env)
                    self.assertIn(f"error: {said} {why}", done.stderr)
                    self.assertIn(": there is nothing to go back to; run the script with no option to build it\n", done.stderr)
                    self.assertEqual((self.leads(script), [files_of(self.beside(name, letter)) for name in (checkout, build) for letter in "ab"]), (("b", "b"), before))
                    self.assert_nothing_made()

                self.pin(script, 2)
                refused(f"the other checkout of {checkout}")
                self.pin(script, 0)
                (self.beside(checkout, "a") / "source.txt").write_text("changed by hand")
                os.utime(self.beside(checkout, "a") / "source.txt", (4e9, 4e9))
                refused(f"the other checkout of {checkout}", f"was changed by hand ({checkout}.a/source.txt was written after it was made)")
                os.utime(self.beside(checkout, "a") / "source.txt", (1e9, 1e9))
                stamp = self.beside(build, "a") / "build-stamp.json"
                kept = stamp.read_text()
                for text in (kept.replace(self.pins[0], self.pins[2]), kept.replace(self.stamp(build)["patches"], "9" * 64)):
                    stamp.write_text(text)
                    refused(f"the other build of {BUILD_DIRS[script]}")
                stamp.write_text(kept)
                refused(f"the other build of {BUILD_DIRS[script]}", "is not whole (above)", FAKE_LOST="libamdhip64.so.7")
                os.utime(self.beside(build, "a") / PROGRAMS[script][0], (4e9, 4e9))
                refused(f"the other build of {BUILD_DIRS[script]}", f"was changed by hand ({BUILD_DIRS[script]}.a/{PROGRAMS[script][0]} was written after it was made)")

    def test_back_moves_no_backend_when_one_of_them_cannot_go_back(self):
        for script in LLAMA_SCRIPTS:
            with self.subTest(script=script):
                for number in (0, 1):
                    self.pin(script, number)
                    self.build(script)
                self.run_script(script, "--arch", "gfx1100", "--backend", "hip")
                self.pin(script, 0)
                done = self.run_script(script, "--arch", "gfx1100", "--back", expect=1)
                self.assertIn(f"error: the other build of {BUILD_DIRS[script][:-6]}hip is not there", done.stderr)
                self.assertEqual(self.leads(script), ("b", "b"))
                self.run_script(script, "--arch", "gfx1100", "--backend", "vulkan", "--back")
                self.assertEqual(self.leads(script), ("a", "a"))

    def test_back_leaves_out_a_hip_build_that_was_never_made(self):
        """A PC with no ROCm has the Vulkan build alone: the run with no backend named goes back with that one, as it is the one that such a run builds."""
        for script in LLAMA_SCRIPTS:
            with self.subTest(script=script):
                for number in (0, 1):
                    self.pin(script, number)
                    self.run_script(script, ROCM_PATH="/nowhere")
                self.assertEqual(self.leads(script), ("b", "b"))
                self.pin(script, 0)
                self.run_script(script, "--back", ROCM_PATH="/nowhere")
                self.assertEqual(self.leads(script), ("a", "a"))
                done = self.run_script(script, "--backend", "hip", "--back", expect=1)
                self.assertIn(f"error: the other build of {BUILD_DIRS[script][:-6]}hip is not there", done.stderr, "one that is named is not left out")

    def test_back_of_a_build_that_never_changed_place_does_nothing(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.build(script)
                before = [files_of(name) for name in self.engine(script)]
                self.build(script, "--back")
                self.assert_nothing_made()
                self.assertEqual((self.leads(script), [files_of(name) for name in self.engine(script)]), (("a", "a"), before))

    def test_the_first_back_after_the_places_came_compiles_nothing(self):
        """The first adoption takes the names away from the folders of before, and its undo must know them, or the engine of before is compiled again with the tools of that day."""
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.engine_of_before(script)
                checkout, build = self.engine(script)
                program, source = (build / PROGRAMS[script][0]).read_text(), (checkout / "source.txt").read_text()
                self.pin(script, 1)
                self.build(script)
                self.assertEqual(self.leads(script), ("b", "b"))
                self.pin(script, 0)
                self.build(script, "--back")
                self.assert_nothing_made()
                self.assertEqual(self.leads(script), ("a", "a"))
                self.assertEqual(((build / PROGRAMS[script][0]).read_text(), (checkout / "source.txt").read_text()), (program, source), "the folders of before")
                self.assertEqual(self.installs(), [])

    def test_back_of_a_real_folder_whose_new_build_failed_does_nothing(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.engine_of_before(script)
                for number, options in ((1, ()), (0, ("--again",))):  # of a new pin, and of the same one: then the other checkout is of this pin, and there is no build to go with it
                    self.pin(script, number)
                    self.build(script, *options, expect=1, FAKE_BUILD_FAIL="1")
                    self.pin(script, 0)
                    before = [files_of(name) for name in self.engine(script)]
                    self.build(script, "--back")
                    self.assert_nothing_made()
                    self.assertEqual((self.leads(script), [files_of(name) for name in self.engine(script)]), (("itself", "itself"), before), "nothing had moved")

    def test_back_to_an_engine_of_before_with_no_stamp_is_refused(self):
        """Nobody can say what it was made from: the script builds the old pin again."""
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.engine_of_before(script, stamped=False)
                checkout, _ = self.engine(script)
                self.pin(script, 1)
                self.build(script)
                self.pin(script, 0)
                done = self.build(script, "--back", expect=1)
                self.assertEqual(done.stderr, f"error: the other checkout of {checkout} has no record, so nobody can say what it was made from: there is nothing to go back to; run the "
                                              "script with no option to build it\n")
                self.assert_nothing_made()
                self.assertEqual(self.leads(script), ("b", "b"))

    # ------------------------------------------------------------------ since when a content is in use

    def test_since_is_the_time_of_the_change(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                self.build(script, FAKE_STAMP_NOW="2026-12-19T10:00:00+01:00", FAKE_NOW="2026-12-19T10:20:00+01:00")
                self.assertEqual(self.stamp(self.engine(script)[1])["since"], "2026-12-19T10:20:00+01:00", "not of the beginning of the build: until its end the old engine answered")

    def test_a_rebuild_of_the_same_content_keeps_its_time(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                build = self.engine(script)[1]
                self.build(script, FAKE_NOW="2026-12-19T10:00:00+01:00")
                self.build(script, "--again", FAKE_NOW="2026-12-20T10:00:00+01:00")
                self.assertEqual((self.leads(script)[1], self.stamp(build)["since"]), ("b", "2026-12-19T10:00:00+01:00"), "campaigns measured since then stay known")
                self.build(script, "--again", FAKE_TOOLS="fake 2.0", FAKE_NOW="2026-12-21T10:00:00+01:00")
                self.assertEqual((self.leads(script)[1], self.stamp(build)["since"]), ("a", "2026-12-21T10:00:00+01:00"), "another compiler: another engine")

    def test_going_back_starts_a_new_time(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                for number in (0, 1):
                    self.pin(script, number)
                    self.build(script)
                self.pin(script, 0)
                self.build(script, "--back", FAKE_NOW="2026-12-20T10:00:00+01:00")
                stamp = self.stamp(self.engine(script)[1])
                self.assertEqual((stamp["pin"], stamp["since"]), (self.pins[0], "2026-12-20T10:00:00+01:00"), "or arms of the engine that it replaces would count as its own")
                before = files_of(self.engine(script)[1].resolve())
                self.build(script)
                self.assert_nothing_made("the engine that came back is a finished build")
                self.assertEqual(files_of(self.engine(script)[1].resolve()), before)

    # ------------------------------------------------------------------ what does not go together

    def test_again_and_back_do_not_go_with_a_tree_nor_together(self):
        for script in ENGINE_BUILDS:
            with self.subTest(script=script):
                tree = ("--tree", str(self.tree), "--out", str(self.out))
                cases = [("--again", *tree), ("--back", *tree), ("--again", "--back"), ("--back", "--again")] + ([("--back", "--tests")] if script == "build-strata-nemochonk.sh" else [])
                for options in cases:
                    done = self.build(script, *options, expect=2)
                    self.assertRegex(done.stderr, r"^error: .*--(again|back)")
                    self.assertEqual(self.calls(), [])

    def test_python_goes_with_no_other_option(self):
        for script in ENVIRONMENTS:
            with self.subTest(script=script):
                for options in (("--tree", str(self.tree), "--out", str(self.out)), ("--again",), ("--back",)):
                    for order in (("--python", *options), (*options, "--python")):
                        done = self.build(script, *order, expect=2)
                        self.assertRegex(done.stderr, r"^error: .*--python")
                        self.assertEqual(self.calls(), [])
        self.assertIn("unknown option: --python\n", self.build("build-strata-nemochonk.sh", "--python", expect=2).stderr, "its server runs in the environment of strata-q4")

    def test_two_pinned_builds_do_not_run_together(self):
        lock = self.cache / "firemine" / "build-place.lock"
        with open(lock, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            for script in ENGINE_BUILDS:
                with self.subTest(script=script):
                    for options in ((), ("--again",), ("--back",), *([("--python",)] if script in ENVIRONMENTS else [])):
                        done = self.build(script, *options, expect=1)
                        self.assertEqual((done.stderr, self.calls()), (f"error: another build script runs ({lock})\n", []))
                    self.build(script, "--tree", str(self.tree), "--out", str(self.out))  # a tree build touches no name: it does not wait
                    shutil.rmtree(self.out)
        self.build("build-strata.sh")

    # ------------------------------------------------------------------ the reference tool

    def test_a_flavour_with_a_reference_tool_has_it_made_again_also_after_going_back(self):
        """The tool is compiled against the headers of a commit and loads that commit's libraries; `build-ref-tool.sh` leaves alone a tool that is newer than the library, and the library that
        comes back is older than the tool."""
        for script in LLAMA_SCRIPTS:
            with self.subTest(script=script):
                family = script[len("build-"):-len(".sh")]
                tool = self.repo / "build-ref-tool" / family / "vulkan" / "ref_tool"
                self.build(script)
                self.assertFalse(tool.exists(), "a flavour that has no tool gets none")
                tool.parent.mkdir(parents=True)
                tool.write_text("the tool of before")
                tool.chmod(0o755)
                self.build(script)
                self.assertEqual(tool.read_text(), "the tool of before", "nothing changed")
                self.pin(script, 1)
                self.build(script)
                self.assertEqual(tool.read_text(), "include/llama.h of commit 1\n")
                self.pin(script, 0)
                self.build(script, "--back")
                self.assertEqual(tool.read_text(), "include/llama.h of commit 0\n")
                self.pin(script, 1)
                done = self.build(script, "--back", FAKE_GXX_FAIL="1")
                self.assertRegex(done.stderr, rf"warning: .*scripts/build-ref-tool\.sh {family} vulkan")
                self.assertFalse(tool.exists(), "a tool of other headers is worse than none: `numerics` names a missing one with its command")
                self.assertEqual(self.leads(script), ("b", "b"))


class ExecutableBitTest(unittest.TestCase):
    """scripts/build-strata-nemochonk.sh was committed on 2026-12-18 as mode 100644 (`git ls-tree 169ae834 scripts/build-strata-nemochonk.sh`): the launcher, overgear's variants and every doc run
    it as a program, and no test noticed; d5c1c4fc made it executable."""

    @staticmethod
    def not_executable(entries, first_bytes):
        """The paths of `entries` (`git ls-files -s` rows: mode, path) that are programs and are not mode 100755: every shell script directly in `scripts/` (the `build-*.sh` among
        them), and every file there with no extension that `first_bytes(path)` says starts with `#!` (`scripts/overgear`). A Python helper is run with `python3` and is no program."""
        found = []
        for mode, path in entries:
            name = path.split("/")
            if len(name) != 2 or name[0] != "scripts" or mode == "100755":
                continue
            if name[1].endswith(".sh") or ("." not in name[1] and first_bytes(path) == b"#!"):
                found.append(path)
        return found

    def test_the_rule_names_a_shell_script_committed_without_the_bit_and_a_program_with_no_extension_that_starts_with_a_shebang(self):
        rows = [("100755", "scripts/build-llama.sh"), ("100644", "scripts/build-strata-nemochonk.sh"), ("100644", "scripts/gpu-stability.sh"), ("100644", "scripts/fetch.py"),
                ("100755", "scripts/overgear"), ("100644", "scripts/tool"), ("100644", "scripts/notes"), ("100644", "scripts/llama-patches/0001-x.patch"),
                ("100644", "scripts/strata-q4-patches/README.md")]
        shebang = {"scripts/fetch.py": b"#!", "scripts/tool": b"#!", "scripts/notes": b"# "}
        self.assertEqual(self.not_executable(rows, lambda path: shebang.get(path, b"")), ["scripts/build-strata-nemochonk.sh", "scripts/gpu-stability.sh", "scripts/tool"])

    def test_every_shell_script_and_every_program_of_scripts_is_executable_in_the_index(self):
        listed = subprocess.run(["git", "-C", str(REPO), "ls-files", "-s", "--", "scripts"], capture_output=True, text=True)
        if listed.returncode:
            self.skipTest("not a git checkout: there is no index to read the modes from")
        rows = [(line.split()[0], line.split("\t", 1)[1]) for line in listed.stdout.splitlines()]

        def first_bytes(path):
            try:
                return (REPO / path).read_bytes()[:2]
            except OSError:
                return b""

        self.assertEqual(self.not_executable(rows, first_bytes), [], "git update-index --chmod=+x <path>")
        self.assertTrue({f"scripts/{name}" for name in SCRIPTS} <= {path for _, path in rows}, "every build script is tracked")


# The compiler of these tests: the program that it makes is the list of its arguments, one a line (FAKE_GXX_FAIL: it makes nothing).
ARGUMENTS_GXX = r'''#!/bin/bash
[[ -z "${FAKE_GXX_FAIL:-}" ]] || { echo "error: no such function" >&2; exit 1; }
given=("$@")
while [[ "$1" != -o ]]; do shift; done
printf '%s\n' "${given[@]}" > "$2"
'''


class RefToolScriptTest(unittest.TestCase):
    """scripts/build-ref-tool.sh compiles the tool against the headers of a family's checkout and links the libraries of its build: they are one source only when the build's stamp
    says the commit that the checkout is at. With a tree and its libraries, which are one variant, it compiles one tool more and asks for no stamp."""

    PIN = "a" * 40

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ref-tool-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.repo = self.tmp / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        shutil.copy2(REPO / "scripts" / "build-ref-tool.sh", self.repo / "scripts" / "build-ref-tool.sh")
        (self.repo / "overgear" / "ref_tool").mkdir(parents=True)
        (self.repo / "overgear" / "ref_tool" / "ref_tool.cpp").write_text("int main() { return 0; }\n")
        self.cache = self.tmp / "cache"
        self.checkout = self.cache / "firemine" / "llama.cpp-upstream"
        for header in ("include/llama.h", "ggml/include/ggml-backend.h"):
            (self.checkout / header).parent.mkdir(parents=True, exist_ok=True)
            (self.checkout / header).write_text("")
        self.fakes = self.tmp / "fakes"
        self.fakes.mkdir()
        (self.fakes / "git").write_text('#!/bin/sh\necho "$FAKE_HEAD"\n')
        (self.fakes / "g++").write_text(ARGUMENTS_GXX)
        for name in ("git", "g++"):
            (self.fakes / name).chmod(0o755)
        self.bin = self.repo / "build-llama" / "vulkan" / "bin"
        self.bin.mkdir(parents=True)
        (self.bin / "libllama.so").write_text("")
        self.tree, self.libs, self.out = self.tmp / "tree", self.tmp / "variant" / "build" / "bin", self.tmp / "variant" / "ref_tool"  # a variant's; the script reads the first two and writes the last
        self.three = {"--tree": self.tree, "--libs": self.libs, "--out": self.out}

    def stamp(self, pin):
        (self.bin.parent / "build-stamp.json").write_text(json.dumps({"pin": pin, "patches": "a" * 64, "script": "b" * 64, "tools": {}, "since": "2026-12-19T00:00:00+01:00"}, indent=2) + "\n")

    def run_script(self, *words, head=PIN, expect=0, **more):
        """Runs the script with `words` (`llama vulkan` when there are none), from the directory that holds the repository and the variant."""
        env = {**os.environ, "XDG_CACHE_HOME": str(self.cache), "PATH": f"{self.fakes}{os.pathsep}{os.environ['PATH']}", "FAKE_HEAD": head, **more}
        done = subprocess.run(["bash", str(self.repo / "scripts" / "build-ref-tool.sh"), *map(str, words or ("llama", "vulkan"))], cwd=self.tmp, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, expect, done.stdout + done.stderr)
        return done

    def test_libraries_and_headers_of_one_commit_build_the_tool(self):
        self.stamp(self.PIN)
        self.run_script()
        self.assertTrue((self.repo / "build-ref-tool" / "llama" / "vulkan" / "ref_tool").is_file())

    def test_each_family_of_llama_cpp_has_a_tool_of_its_own_headers_and_libraries(self):
        """`trees.LLAMA_FAMILIES`: the tool of one family is compiled against that family's checkout and linked with that family's build, and lands in a directory of its own."""
        (self.fakes / "g++").write_text('#!/bin/sh\nout=\nall="$*"\nwhile [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done\necho "$all" > "$out"\nchmod +x "$out"\n')
        self.assertEqual([script for script in LLAMA_SCRIPTS], ["build-%s.sh" % family for family in trees.LLAMA_FAMILIES])
        for script in LLAMA_SCRIPTS:
            family, checkout = script[len("build-"):-len(".sh")], self.cache / "firemine" / CHECKOUTS[script]
            with self.subTest(family=family):
                for header in ("include/llama.h", "ggml/include/ggml-backend.h"):
                    (checkout / header).parent.mkdir(parents=True, exist_ok=True)
                    (checkout / header).write_text("")
                libraries = self.repo / ("build-" + family) / "vulkan" / "bin"
                libraries.mkdir(parents=True, exist_ok=True)
                (libraries / "libllama.so").write_text("")
                (libraries.parent / "build-stamp.json").write_text(json.dumps({"pin": self.PIN}, indent=2) + "\n")
                self.run_script(family, "vulkan")
                words = (self.repo / "build-ref-tool" / family / "vulkan" / "ref_tool").read_text().split()
                self.assertIn(f"-I{checkout}/include", words)
                self.assertIn(f"-L{libraries}", words)
        self.assertIn("usage: scripts/build-ref-tool.sh <llama|llama-next|llama-fm> [vulkan|hip|all]", self.run_script("strata", "vulkan", expect=2).stderr)

    def test_a_tool_that_is_up_to_date_is_not_compiled_and_asks_nothing_of_the_stamp(self):
        """The check is for the compile, the one place where headers and libraries meet; a script that is cheap to run before every use stays so."""
        tool = self.repo / "build-ref-tool" / "llama" / "vulkan" / "ref_tool"
        tool.parent.mkdir(parents=True)
        tool.write_text("")
        tool.chmod(0o755)
        os.utime(self.bin / "libllama.so", (1000, 1000))
        os.utime(self.repo / "overgear" / "ref_tool" / "ref_tool.cpp", (1000, 1000))
        done = self.run_script()
        self.assertIn("is up to date", done.stdout)

    def test_a_build_with_no_stamp_is_refused_with_the_command_that_stamps_it(self):
        done = self.run_script(expect=1)
        self.assertIn("no build stamp", done.stderr)
        self.assertIn("scripts/build-llama.sh --backend vulkan", done.stderr)
        self.assertFalse((self.repo / "build-ref-tool").exists())

    def test_libraries_of_another_commit_than_the_headers_are_refused(self):
        self.stamp("c" * 40)
        done = self.run_script(expect=1)
        self.assertIn("another commit", done.stderr)
        self.assertIn("scripts/build-llama.sh --backend vulkan", done.stderr)
        self.assertFalse((self.repo / "build-ref-tool").exists())

    def test_a_tree_has_a_tool_of_its_own(self):
        """A variant that changes a header: the compile of the pinned tool with the headers of its tree and its own libraries. It is made again whatever is there, because the caller decides when (no
        time tells that a tool is of another build), and no stamp says that tree and libraries are one: there is none here, and the caller knows it."""
        self.libs.mkdir(parents=True)
        for paths in (self.three, {option: path.relative_to(self.tmp) for option, path in self.three.items()}):  # a path is the caller's, who is not in the repository
            with self.subTest(tree=paths["--tree"]):
                self.out.write_text("a tool that is newer than its source and its libraries")
                self.run_script(*(word for pair in paths.items() for word in pair))
                words = self.out.read_text().splitlines()
                self.assertEqual([word for word in words if word.startswith("-I")], [f"-I{self.tree}/include", f"-I{self.tree}/ggml/include"])
                self.assertEqual([word for word in words if word.startswith(("-L", "-Wl,"))], [f"-L{self.libs}", "-Wl,--enable-new-dtags", f"-Wl,-rpath,{self.libs}"])
                self.assertFalse((self.repo / "build-ref-tool").exists())
        self.stamp(self.PIN)
        self.run_script()
        pinned = (self.repo / "build-ref-tool" / "llama" / "vulkan" / "ref_tool").read_text()
        for one, other in ((self.checkout, self.tree), (self.bin, self.libs), (self.repo / "build-ref-tool" / "llama" / "vulkan" / "ref_tool", self.out)):
            pinned = pinned.replace(str(one), str(other))
        self.assertEqual("\n".join(words) + "\n", pinned)  # nothing else tells the two compiles apart

    def test_tree_libs_and_out_go_together(self):
        self.libs.mkdir(parents=True)
        pairs = [(option, path) for option, path in self.three.items()]
        whole = [word for pair in pairs for word in pair]
        wrong = [list(pair) for pair in pairs] + [[*one, *other] for one, other in itertools.combinations(pairs, 2)]  # one alone, and two of them
        wrong += [["llama", *whole], ["llama", "vulkan", *whole], [*whole, "llama"], [*whole, "llama", "vulkan"]]  # the three with a family
        wrong += [whole[:-1], [*whole[:-1], ""], [*whole, "--again", "yes"], [*whole, *pairs[0]], [*pairs[0], *pairs[0], *pairs[1]], ["--tree"]]
        for words in wrong:
            with self.subTest(words=words):
                self.assertIn("scripts/build-ref-tool.sh --tree <tree> --libs <folder> --out <file>", self.run_script(*words, expect=2).stderr)
                self.assertFalse(self.out.exists() or (self.repo / "build-ref-tool").exists())

    def test_a_compile_that_fails_leaves_the_old_tool(self):
        self.libs.mkdir(parents=True)
        self.out.write_bytes(b"the tool of before\n")
        done = self.run_script(*(word for pair in self.three.items() for word in pair), expect=1, FAKE_GXX_FAIL="1")
        self.assertIn("error: no such function", done.stderr)
        self.assertEqual(self.out.read_bytes(), b"the tool of before\n")


class ScriptSyntaxTest(unittest.TestCase):
    def test_the_scripts_parse(self):
        for name in SCRIPTS:
            with self.subTest(script=name):
                done = subprocess.run(["bash", "-n", str(REPO / "scripts" / name)], capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
