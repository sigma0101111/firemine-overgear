"""scripts/build-place.sh: an engine lives in one of two folders side by side, and the name that everybody uses is a link to one of them.

Each test sources the file in a temporary directory, as the build scripts do (`bash -euo pipefail`), with the real `git`, `mv` and `flock`: no network, no compile,
and neither the repository's build directories nor ~/.cache/firemine are touched. The Python that makes an environment is a fake one. The build scripts that use these functions are run
by test_build_scripts.py."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PLACE = REPO / "scripts" / "build-place.sh"
GIT_ENV = {**{key: value for key, value in os.environ.items() if not key.startswith("GIT_")}, "LC_ALL": "C", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@localhost", "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@localhost"}
DIGEST = "ab" * 32
STAMP = {"pin": "1" * 40, "patches": "2" * 64, "script": "3" * 64, "tools": {"cmake": "cmake version 4.2.0"}, "since": "2026-12-01T08:00:00+01:00"}


def git(cwd, *args):
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, env=GIT_ENV)
    if done.returncode:
        raise AssertionError(f"git {' '.join(args)} in {cwd}: {done.stderr}")
    return done.stdout.strip()


def files_of(folder):
    """Every path below `folder` with its size, its time and what it holds: equal before and after means that nothing was written there."""
    return {str(path.relative_to(folder)): (path.lstat().st_size, path.lstat().st_mtime_ns, path.read_bytes() if path.is_file() else None) for path in Path(folder).rglob("*")}


class PlaceBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="build-place-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def place(self, code, *args, expect=0, **env):
        """Run `code` after the functions of scripts/build-place.sh; `args` are its $1, $2, ... The exit code must be `expect`."""
        done = subprocess.run(["bash", "-euo", "pipefail", "-c", f"source {PLACE}; {code}", "build-place", *map(str, args)], cwd=self.tmp,
                              env={**GIT_ENV, "CACHE": str(self.tmp / "cache"), "AGAIN": "0", **env}, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, expect, f"{code}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}")
        return done

    def folder(self, name, text):
        path = self.tmp / name
        path.mkdir(parents=True)
        (path / "file").write_text(text)
        return path


class PlaceTest(PlaceBase):
    # ------------------------------------------------------------------ the names and their two folders

    def test_the_first_change_of_a_real_folder_makes_the_name_a_link_and_keeps_the_folder(self):
        for name in ("x", "builds/x"):
            with self.subTest(name=name):
                self.folder(name, "old")
                self.folder(name + ".b", "new")
                kept = files_of(self.tmp / name)
                self.place('place_change "$1" "$1.b"', self.tmp / name)
                self.assertEqual(os.readlink(self.tmp / name), "x.b", "a relative link: the directory that holds both can move")
                self.assertEqual((self.tmp / name / "file").read_text(), "new")
                self.assertEqual(files_of(self.tmp / (name + ".a")), kept, "the folder of before is there, as it was")
                self.assertFalse(os.path.lexists(self.tmp / (name + ".new")))

    def test_a_change_leads_each_name_to_its_folder_and_leaves_the_one_that_is_there(self):
        self.folder("first", "old")                                                             # still a real folder
        self.folder("second.a", "old"), (self.tmp / "second").symlink_to("second.a")
        self.folder("third.a", "old"), (self.tmp / "third").symlink_to("third.a")
        for name in ("first.b", "second.b", "fourth.a"):                                        # `fourth` was never built
            self.folder(name, "new")
        self.folder("fifth", "old")
        link = os.lstat(self.tmp / "third").st_ino
        self.place("place_change first first.b second second.b third third.a fourth fourth.a fifth fifth")
        self.assertEqual((os.lstat(self.tmp / "third").st_ino, (self.tmp / "fifth").is_symlink()), (link, False), "a name that leads there already is not touched")
        self.assertEqual({name: os.readlink(self.tmp / name) for name in ("first", "second", "third", "fourth")},
                         {"first": "first.b", "second": "second.b", "third": "third.a", "fourth": "fourth.a"})
        self.assertEqual(sorted(path.name for path in self.tmp.iterdir()), ["fifth", "first", "first.a", "first.b", "fourth", "fourth.a", "second", "second.a", "second.b", "third", "third.a"])
        self.place("place_change second second.a")
        self.assertEqual((self.tmp / "second" / "file").read_text(), "old")

    def test_a_first_change_that_was_cut_after_the_exchange_is_finished_by_the_next_run(self):
        """The change is cut (a kill, a power-off) after each of its `mv` calls and before the first: the name always leads to a whole folder, and the next run finishes it or begins it again."""
        cutter = self.tmp / "bin" / "mv"
        cutter.parent.mkdir()
        cutter.write_text('#!/bin/bash\n[ "$CUT" = 0 ] || /usr/bin/mv "$@"\necho x >> "$CALLS"\n[ "$(wc -l < "$CALLS")" -lt "$CUT" ] || kill -9 $PPID\n')
        cutter.chmod(0o755)
        for cut, there in ((0, "old"), (1, "new"), (2, "new")):
            with self.subTest(cut_after_call=cut):
                name = f"x{cut}"
                self.folder(name, "old")
                self.folder(name + ".b", "new")
                done = subprocess.run(["bash", "-euo", "pipefail", "-c", f"source {PLACE}; place_change {name} {name}.b"], cwd=self.tmp, capture_output=True, text=True, timeout=60,
                                      env={**GIT_ENV, "PATH": f"{cutter.parent}:{os.environ['PATH']}", "CUT": str(cut), "CALLS": str(self.tmp / f"calls{cut}")})
                self.assertEqual(done.returncode, -9, done.stdout + done.stderr)
                self.assertEqual((self.tmp / name / "file").read_text(), there, "the name leads to a whole folder at every moment")
                self.place(f"place_settle {name}; place_change {name} {name}.b")
                self.assertEqual(os.readlink(self.tmp / name), name + ".b")
                self.assertEqual({part: (self.tmp / f"{name}.{part}" / "file").read_text() for part in "ab"}, {"a": "old", "b": "new"})
                self.assertFalse(os.path.lexists(self.tmp / (name + ".new")))

    def test_what_a_cut_run_left_does_not_stand_in_the_way(self):
        self.folder("x", "old")
        (self.tmp / "x.new").symlink_to("x.b")
        self.place("place_settle x")
        self.assertFalse(os.path.lexists(self.tmp / "x.new"), "a link that was never put in place is removed")
        self.assertEqual((self.tmp / "x" / "file").read_text(), "old")
        self.place("place_settle x; place_settle nothing")  # nothing to finish
        self.assertEqual(sorted(path.name for path in self.tmp.iterdir()), ["x"])

    def test_a_real_folder_that_an_older_script_made_in_place_of_the_link_takes_part_again(self):
        """A copy of the scripts from before the places (another worktree of the repository) deletes the link and makes the name a real folder: it is the one in use then, and there
        are two folders beside it."""
        real, first, second = self.folder("x", "in use"), self.folder("x.a", "before"), self.folder("x.b", "new")
        running = subprocess.Popen(["sleep", "60"], cwd=first)
        try:
            self.assertIn("x.a is in use by process", self.place("place_change x x.b", expect=1).stderr)
        finally:
            running.kill()
            running.wait()
        self.assertEqual([(folder / "file").read_text() for folder in (real, first, second)], ["in use", "before", "new"], "nothing changed")
        self.place("place_change x x.b")
        self.assertEqual((os.readlink(real), (first / "file").read_text(), (second / "file").read_text()), ("x.b", "in use", "new"))

    def test_the_spare_is_never_the_folder_in_use(self):
        self.folder("real", "x"), self.folder("on_a.a", "x"), self.folder("on_b.b", "x"), self.folder("elsewhere", "x")
        (self.tmp / "on_a").symlink_to("on_a.a")
        (self.tmp / "on_b").symlink_to("on_b.b")
        (self.tmp / "away").symlink_to("elsewhere")
        (self.tmp / "sub").mkdir()
        (self.tmp / "sub" / "deep").symlink_to("deep.a")
        for name, in_use, spare in (("real", "real", "real.b"), ("on_a", "on_a.a", "on_a.b"), ("on_b", "on_b.b", "on_b.a"), ("nothing", "", "nothing.a"), ("away", "elsewhere", "away.a"),
                                    ("sub/deep", "sub/deep.a", "sub/deep.b"), (str(self.tmp / "sub" / "deep"), str(self.tmp / "sub" / "deep.a"), str(self.tmp / "sub" / "deep.b"))):
            with self.subTest(name=name):
                self.assertEqual(self.place('place_in_use "$1"; echo =; place_spare "$1"', name).stdout.split("="), [in_use + "\n" if in_use else "", "\n" + spare + "\n"])

    def test_a_folder_that_a_process_runs_from_is_not_emptied(self):
        folder = self.folder("x.a", "bytes")
        (folder / "sub").mkdir()
        shutil.copy2("/usr/bin/sleep", folder / "sub" / "sleep")
        self.folder("x.ab", "the name of another folder begins as this one's")
        before = files_of(folder)
        elsewhere = subprocess.Popen(["sleep", "60"], cwd=self.tmp / "x.ab")
        try:
            self.place('place_free "$1"; place_free nothing', folder)
        finally:
            elsewhere.kill()
            elsewhere.wait()
        by_folder = [sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"]
        for how, argv, cwd in (("its working directory", by_folder, folder / "sub"), ("its working directory is the folder", by_folder, folder), ("its program", [str(folder / "sub" / "sleep"), "60"], "/")):
            with self.subTest(how=how):
                child = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE)
                try:
                    if argv is by_folder:
                        child.stdout.readline()
                    done = self.place('place_free "$1"; rm -rf "$1"', folder, expect=1)
                    comm = Path(f"/proc/{child.pid}/comm").read_text().strip()
                    self.assertEqual(done.stderr, f"error: {folder} is in use by process {child.pid} ({comm}): stop it, then run this again\n")
                    self.assertEqual(files_of(folder), before)
                finally:
                    child.kill()
                    child.communicate()
        self.place('place_free "$1"', folder)

    def test_one_pinned_build_at_a_time(self):
        first = subprocess.Popen(["bash", "-euo", "pipefail", "-c", f"source {PLACE}; place_lock; echo held; read -r"], cwd=self.tmp, env={**GIT_ENV, "CACHE": str(self.tmp / "cache")},
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.assertEqual(first.stdout.readline(), "held\n")
        self.assertEqual(self.place("place_lock", expect=1).stderr, f"error: another build script runs ({self.tmp}/cache/build-place.lock)\n")
        first.communicate("\n")
        self.place("place_lock")

    # ------------------------------------------------------------------ what a folder holds

    def stamped(self, name, **changed):
        folder = self.tmp / name
        (folder / "bin").mkdir(parents=True, exist_ok=True)
        (folder / "bin" / "engine").write_text("#!/bin/sh\n")
        (folder / "bin" / "engine").chmod(0o755)
        os.utime(folder / "bin" / "engine", (1000, 1000))
        (folder / "build-stamp.json").write_text(json.dumps({**STAMP, **changed}, indent=2) + "\n")
        os.utime(folder / "build-stamp.json", (2000, 2000))
        return folder

    def holds(self, folder, *parts, option=None, said="", **env):
        """What `place_holds` answers for the build of STAMP with these parts and this option; `said` is all that it writes on the error output."""
        done = self.place('text="$1"; shift; PARTS=("${@:3}"); if place_holds "$1" "$text" ${2:+"$2"}; then echo yes; else echo no; fi', json.dumps(STAMP, indent=2), folder, option or "", *parts, **env)
        self.assertEqual(done.stderr, said)
        return {"yes\n": True, "no\n": False}[done.stdout]

    def test_a_finished_build_is_known_by_its_stamp(self):
        folder = self.stamped("x.a")
        self.assertTrue(self.holds(folder))
        self.assertTrue(self.holds(folder, "bin/engine"))
        for what, there in (("another pin", {"pin": "9" * 40}), ("other patches", {"patches": "9" * 64}), ("another script", {"script": "9" * 64})):
            with self.subTest(what=what):
                self.assertFalse(self.holds(self.stamped("x.a", **there)))
        for what, there in (("other tools", {"tools": {"cmake": "cmake version 9"}}), ("another time", {"since": "2026-12-22T08:00:00+01:00"})):
            with self.subTest(what=what):
                self.assertTrue(self.holds(self.stamped("x.a", **there)), "a new compiler builds nothing again by itself")
        for what, cache, holds in (("this HIP target", "# x\nGPU_TARGETS:UNINITIALIZED=gfx1100\n", True), ("another one", "GPU_TARGETS:STRING=gfx1100;gfx1036\n", False),
                                   ("none", "X_GPU_TARGETS:STRING=gfx1100\n", False), ("no cache", None, False)):
            with self.subTest(what=what):
                self.stamped("x.a")
                (folder / "CMakeCache.txt").unlink(missing_ok=True)
                if cache is not None:
                    (folder / "CMakeCache.txt").write_text(cache)
                    os.utime(folder / "CMakeCache.txt", (1000, 1000))
                self.assertIs(self.holds(folder, option="GPU_TARGETS=gfx1100"), holds)
                self.assertTrue(self.holds(folder), "a build with no HIP target is not asked for one")
        with self.subTest(what="a file newer than the stamp"):
            os.utime(self.stamped("x.a") / "bin" / "engine", (2000.5, 2000.5))
            self.assertFalse(self.holds(folder), "somebody compiled there by hand after the script: what the stamp says is not what the folder holds")
        with self.subTest(what="the file that a stamp is written through"):
            (self.stamped("x.a") / "build-stamp.json.new").write_text("cut")
            self.assertTrue(self.holds(folder))
        with self.subTest(what="the log of ctest"):
            log = self.stamped("x.a") / "Testing" / "Temporary" / "LastTest.log"
            log.parent.mkdir(parents=True)
            log.write_text("56 of 61 tests passed\n")
            self.assertTrue(self.holds(folder), "the tests of a build were run: nothing of the engine changed")
        with self.subTest(what="no stamp"):
            (folder / "build-stamp.json").unlink()
            self.assertFalse(self.holds(folder))
            self.assertFalse(self.holds(self.tmp / "nothing"))
            self.assertFalse(self.holds(""), "nothing is in use")

    def test_a_build_that_lacks_a_program_or_a_library_is_not_finished(self):
        """The launcher names the build script for an engine whose program is gone, and a system update can take a library away: a script that answered `built already` would leave the engine broken."""
        folder = self.stamped("x.a")
        self.assertFalse(self.holds(folder, "bin/engine", "bin/gone", said=f"{folder}/bin/gone is missing\n"))
        ldd = self.tmp / "bin" / "ldd"
        ldd.parent.mkdir()
        for lost in ("\tlibamdhip64.so.7 => not found", "bin/engine: /usr/lib/libc.so.6: version `GLIBC_2.99' not found (required by bin/engine)"):
            with self.subTest(lost=lost):
                ldd.write_text(f'#!/bin/sh\necho "\tlibc.so.6 => /usr/lib/libc.so.6 (0x00007)"\necho "{lost}" >&2\n'.replace("`", "\\`"))
                ldd.chmod(0o755)
                self.assertFalse(self.holds(folder, "bin/engine", said=f"{folder}/bin/engine does not find its libraries:\n{lost}\n", PATH=f"{ldd.parent}:{os.environ['PATH']}"))
        with self.subTest(lost="nothing, in its own folder"):
            # A build of before the places holds its name as the path of its libraries, and the name leads to the other folder now, whose libraries can have other names.
            ldd.write_text('#!/bin/sh\n[ "$LD_LIBRARY_PATH" = "$WANTED" ] || echo "libllama.so.1 => not found"\n')
            for inherited, wanted in (("", f"{folder}/bin"), ("/opt/rocm/lib", f"{folder}/bin:/opt/rocm/lib")):
                self.assertTrue(self.holds(folder, "bin/engine", PATH=f"{ldd.parent}:{os.environ['PATH']}", LD_LIBRARY_PATH=inherited, WANTED=wanted))

    # ------------------------------------------------------------------ the checkout

    def upstream(self, commits=3):
        """A repository with `commits` commits of `source.txt` (the lines `one`, `two`, `three` and the number of the commit) and the patches that change its first line; the hashes, the oldest first."""
        self.origin = self.tmp / "upstream"
        self.origin.mkdir()
        git(self.origin, "init", "-q")
        found = []
        for number in range(commits):
            (self.origin / "source.txt").write_text(f"one\ntwo\nthree\n{number}\n")
            (self.origin / f"only-{number}.txt").write_text("of this commit alone\n")
            if number:
                (self.origin / f"only-{number - 1}.txt").unlink()
            git(self.origin, "add", "-A")
            git(self.origin, "commit", "-q", "-m", f"commit {number}")
            found.append(git(self.origin, "rev-parse", "HEAD"))
        for name, old, new in (("0001-first.patch", "one", "ONE"), ("0002-second.patch", "ONE", "ONE AND ONLY"), ("0003-wrong.patch", "no such line", "x")):
            (self.tmp / name).write_text(f"--- a/source.txt\n+++ b/source.txt\n@@ -1,3 +1,3 @@\n-{old}\n+{new}\n two\n three\n")
        return found

    def source(self, pin, *patches, digest=DIGEST, upstream=None, expect=0, **env):
        """`place_source` for the checkout `src`; the folder it prints (nothing when it must fail)."""
        done = self.place('folder="$(place_source "$@")"; echo "$folder"', self.tmp / "src", pin, upstream or self.origin, digest, *(self.tmp / name for name in patches), expect=expect, **env)
        return Path(done.stdout.strip()) if not expect else done

    def taken(self, folder):
        self.place('place_change "$1" "$2"', self.tmp / "src", folder)
        return folder

    def test_the_checkout_in_use_is_never_written(self):
        one, two, _ = self.upstream()
        first = self.taken(self.source(one, "0001-first.patch"))
        self.assertEqual(first, self.tmp / "src.a")
        self.assertEqual((first / "source.txt").read_text(), "ONE\ntwo\nthree\n0\n")
        self.assertEqual((first / ".git" / "firemine-source").read_text(), f"{one}\n{DIGEST}\n")
        before = files_of(first)
        for what, pin, patches, digest in (("other patches", one, ("0001-first.patch", "0002-second.patch"), "cd" * 32), ("another pin", two, ("0001-first.patch",), DIGEST),
                                           ("no patch", two, (), "ef" * 32)):
            with self.subTest(what=what):
                folder = self.source(pin, *patches, digest=digest)
                self.assertEqual(folder, self.tmp / "src.b")
                self.assertEqual((git(folder, "rev-parse", "HEAD"), (folder / ".git" / "firemine-source").read_text()), (pin, f"{pin}\n{digest}\n"))
                self.assertEqual(files_of(first), before, "not a file of the checkout in use has another time")
        self.assertEqual((self.tmp / "src.b" / "source.txt").read_text(), "one\ntwo\nthree\n1\n", "what the patches of before changed is put back")
        self.assertEqual(self.source(one, "0001-first.patch"), first, "the one in use is at this pin with these patches: nothing is made")
        self.assertEqual(files_of(first), before)
        self.assertEqual(self.source(one, "0001-first.patch", AGAIN="1"), self.tmp / "src.b", "--again makes the spare whatever the records say")
        self.assertEqual(files_of(first), before)

    def test_a_checkout_that_was_changed_by_hand_is_made_again_in_the_other_folder(self):
        """A run of today puts the checkout back to the pin whatever was edited in it: an edit by hand is never what a stamp calls the pin with firemine's patches."""
        one, _, _ = self.upstream()
        first = self.taken(self.source(one, "0001-first.patch"))
        (first / "__pycache__").mkdir()
        (first / "__pycache__" / "server.pyc").write_text("what a running server writes there")
        os.utime(first / "__pycache__" / "server.pyc", (4e9, 4e9))
        self.assertEqual(self.source(one, "0001-first.patch"), first)
        os.utime(first / "source.txt", (4e9, 4e9))
        (first / "new-by-hand.txt").write_text("x")
        folder = self.source(one, "0001-first.patch")
        self.assertEqual(folder, self.tmp / "src.b")
        self.assertEqual((folder / "source.txt").read_text(), "ONE\ntwo\nthree\n0\n")
        self.assertFalse((folder / "new-by-hand.txt").exists())
        self.assertTrue((first / "new-by-hand.txt").exists(), "what was written by hand is not lost with it")

    def test_a_checkout_that_is_made_again_holds_nothing_of_the_one_before(self):
        one, two, _ = self.upstream()
        folder = self.source(one, "0001-first.patch")
        (folder / "left.txt").write_text("untracked")
        (folder / "sub").mkdir()
        (folder / "sub" / "left.txt").write_text("untracked")
        (folder / ".git" / "info").mkdir(exist_ok=True)
        (folder / ".git" / "info" / "exclude").write_text("ignored.o\n")
        (folder / "ignored.o").write_text("ignored")
        self.assertEqual(self.source(two), folder)
        self.assertEqual(sorted(path.name for path in folder.iterdir()), [".git", "only-1.txt", "source.txt"])

    def test_the_commit_comes_from_the_other_checkout_with_no_upstream(self):
        one, _, _ = self.upstream()
        first = self.taken(self.source(one, "0001-first.patch"))
        folder = self.source(one, "0001-first.patch", "0002-second.patch", digest="cd" * 32, upstream=self.tmp / "nowhere")
        self.assertEqual(folder, self.tmp / "src.b")
        self.assertEqual((folder / "source.txt").read_text(), "ONE AND ONLY\ntwo\nthree\n0\n")
        self.assertNotEqual(os.stat(folder / "source.txt").st_ino, os.stat(first / "source.txt").st_ino)
        shutil.rmtree(first)
        self.assertEqual(git(folder, "fsck"), "", "it has its own objects: the other one can go")

    def test_a_commit_of_before_is_found_in_the_checkout_that_had_it(self):
        one, two, three = self.upstream()
        self.taken(self.source(one))
        self.taken(self.source(two))
        shutil.rmtree(self.origin)
        folder = self.source(one, "0001-first.patch", digest="cd" * 32)
        self.assertEqual((folder, (folder / "source.txt").read_text()), (self.tmp / "src.a", "ONE\ntwo\nthree\n0\n"))
        self.assertIn(three, self.source(three, expect=128).stderr, "a commit that neither has is asked of the upstream, and the log names it")

    def test_a_patch_that_does_not_apply_leaves_no_record(self):
        one, _, _ = self.upstream()
        first = self.taken(self.source(one))
        self.source(one, "0001-first.patch", digest="cd" * 32)
        before = files_of(first)
        done = self.source(one, "0001-first.patch", "0003-wrong.patch", digest="ef" * 32, expect=1)
        self.assertIn(f"{self.tmp}/0003-wrong.patch does not apply", done.stderr)
        self.assertFalse((self.tmp / "src.b" / ".git" / "firemine-source").exists(), "half the patches: it is no checkout of anything")
        self.assertEqual((files_of(first), os.readlink(self.tmp / "src")), (before, "src.a"))
        self.assertEqual((self.source(one, "0001-first.patch", digest="cd" * 32) / "source.txt").read_text(), "ONE\ntwo\nthree\n0\n", "the next run makes it whole")

    def test_a_glob_that_matched_no_patch_is_no_patch(self):
        one, _, _ = self.upstream()
        self.assertEqual((self.source(one, "no-patches/*.patch") / "source.txt").read_text(), "one\ntwo\nthree\n0\n")

    def test_what_a_git_that_was_killed_left_in_the_spare_does_not_stop_the_next_run(self):
        one, two, _ = self.upstream()
        spare = self.tmp / "src.a"
        for what in ("a folder that is no repository", "a repository that git cannot read", "the locks of a killed git"):
            with self.subTest(what=what):
                if what == "a folder that is no repository":
                    self.folder("src.a", "left")
                elif what == "a repository that git cannot read":
                    (spare / ".git" / "HEAD").write_text("")
                    (spare / ".git" / "firemine-source").unlink()
                else:
                    for lock in ("index.lock", "HEAD.lock", "shallow.lock"):
                        (spare / ".git" / lock).write_text("")
                    (spare / ".git" / "firemine-source").unlink()
                folder = self.source(two if what == "the locks of a killed git" else one)
                self.assertEqual((folder, (folder / "source.txt").read_text()[:4], (folder / "file").exists()), (spare, "one\n", False))

    def test_a_checkout_whose_head_a_power_off_emptied_keeps_the_trees_made_from_it(self):
        one, two, _ = self.upstream()
        self.taken(self.source(one))
        tree = self.tree("c1")
        self.taken(self.source(two))
        (self.tmp / "src.a" / ".git" / "HEAD").write_text("")
        (self.tmp / "src.a" / ".git" / "firemine-source").unlink()
        self.assertEqual(self.source(one), self.tmp / "src.a")
        self.assert_alive([tree])

    def test_a_spare_below_another_repository_is_not_taken_for_it(self):
        """`git -C` of a folder that has no `.git` answers for the repository around it: a checkout of the pin there would be made over somebody's work."""
        one, _, _ = self.upstream()
        git(self.tmp, "init", "-q")
        (self.tmp / "work.txt").write_text("somebody's")
        git(self.tmp, "add", "work.txt")
        git(self.tmp, "commit", "-q", "-m", "somebody's work")
        head = git(self.tmp, "rev-parse", "HEAD")
        (self.tmp / "src.a").mkdir()
        self.source(one)
        self.assertEqual((git(self.tmp, "rev-parse", "HEAD"), (self.tmp / "work.txt").read_text()), (head, "somebody's"))
        self.assertEqual(git(self.tmp / "src.a", "rev-parse", "HEAD"), one)

    # ------------------------------------------------------------------ the checkout of before the places

    def test_a_checkout_of_before_gets_its_record_only_when_its_stamps_prove_it(self):
        """The scripts of before the places wrote a stamp in each build and nothing in the checkout: without a record the first way back would be refused, and the engine of before compiled
        again with the tools of that day."""
        one, two, _ = self.upstream()
        checkout = self.old_checkout(one)
        record = checkout / ".git" / "firemine-source"
        server = checkout / "__pycache__" / "server.pyc"
        server.parent.mkdir()
        proved = f"{one}\n{STAMP['patches']}\n"
        source, stamp = checkout / "source.txt", {name: self.tmp / name / "build-stamp.json" for name in ("vulkan", "hip")}
        cases = [("two builds of one pin with one list of patches", [{}, {}], {}, proved), ("the second build prepared the checkout again, after the first stamp", [{}, {}], {source: 2500}, proved),
                 ("and the first one is the later one", [{}, {}], {source: 2500, stamp["vulkan"]: 3000, stamp["hip"]: 2000}, proved),
                 ("what a running server compiled there since", [{}, {}], {server: 4000}, proved), ("one build, the other was never made", [{}], {}, proved),
                 ("a build with no stamp", [{}, None], {}, None), ("the only build has no stamp", [None], {}, None), ("no build", [], {}, None),
                 ("other patches in one", [{}, {"patches": "9" * 64}], {}, None), ("another pin in one", [{}, {"pin": two}], {}, None), ("another HEAD", [{"pin": two}, {"pin": two}], {}, None),
                 ("a file newer than the last stamp", [{}, {}], {source: 3001}, None)]
        for what, stamps, times, expected in cases:
            with self.subTest(what=what):
                record.unlink(missing_ok=True)
                server.write_text("")
                for name, time in (("vulkan", 2000), ("hip", 3000)):
                    shutil.rmtree(self.tmp / name, ignore_errors=True)
                    if stamps:
                        changed, stamps = stamps[0], stamps[1:]
                        self.stamped(name, **{"pin": one, **(changed or {})})
                        os.utime(stamp[name], (time, time))
                        if changed is None:
                            stamp[name].unlink()
                for path in checkout.rglob("*"):
                    os.utime(path, (1500, 1500))
                for path, time in times.items():
                    os.utime(path, (time, time))
                before = {path: seen for path, seen in files_of(checkout).items() if path != ".git"}
                self.place("place_known src vulkan hip")
                self.assertEqual(record.read_text() if record.exists() else None, expected)
                record.unlink(missing_ok=True)
                self.assertEqual({path: seen for path, seen in files_of(checkout).items() if path != ".git"}, before, "nothing else is written there")

    def test_only_a_checkout_of_before_gets_a_record_from_the_stamps(self):
        """A name that is a link leads to a checkout of `place_source`, whose record is missing when it is half made; a record that is there is right, whatever the builds are of."""
        one, _, _ = self.upstream()
        checkout = self.old_checkout(one)
        for path in checkout.rglob("*"):
            os.utime(path, (1000, 1000))
        build = self.stamped("vulkan", pin=one)
        record = checkout / ".git" / "firemine-source"
        for there, after in (("another record\n", "another record\n"), ("", f"{one}\n{STAMP['patches']}\n")):
            with self.subTest(there=there or "what a power-off left of the record"):
                record.write_text(there)
                self.place('place_known "$1" "$2"', checkout, build)
                self.assertEqual(record.read_text(), after)
        record.unlink()
        checkout.rename(self.tmp / "src.a")
        (self.tmp / "src").symlink_to("src.a")
        os.utime(self.tmp / "src", (1000, 1000), follow_symlinks=False)
        self.place("place_known src vulkan; place_known nothing vulkan; place_known vulkan vulkan")
        self.assertEqual((record.exists(), (self.tmp / "nothing").exists(), (build / ".git").exists()), (False, False, False))

    # ------------------------------------------------------------------ the trees made from a checkout

    def old_checkout(self, pin):
        """A checkout as the scripts made it before the places: a real folder under the name itself, with no record."""
        folder = self.tmp / "src"
        git(self.tmp, "init", "-q", str(folder))
        git(folder, "fetch", "-q", "--depth", "1", str(self.origin), pin)
        git(folder, "checkout", "-q", "FETCH_HEAD")
        return folder

    def tree(self, name):
        """The tree of a code job, as `overgear.trees.make_tree` makes it: a detached worktree of the checkout's name, with a commit of its own on it."""
        tree = self.tmp / "lab" / name / "tree"
        git(self.tmp / "src", "worktree", "add", "-q", "--detach", str(tree), "HEAD")
        (tree / "source.txt").write_text(f"{name}\n")
        git(tree, "commit", "-q", "-a", "-m", "overgear base")
        return tree, git(tree, "rev-parse", "HEAD")

    def assert_alive(self, trees):
        for tree, base in trees:
            self.assertEqual(git(tree, "status", "--porcelain"), "", tree)
            self.assertEqual((git(tree, "rev-parse", "HEAD"), git(tree, "cat-file", "-t", base)), (base, "commit"), tree)

    def test_the_tree_of_a_code_job_keeps_its_git_through_three_changes(self):
        pins = self.upstream(4)
        self.old_checkout(pins[0])
        trees = [self.tree("c1"), self.tree("c2")]
        gone, _ = self.tree("c3")
        shutil.rmtree(gone.parent)  # a tree that was deleted without git: its record stays, and it does not stop the others
        for number, pin in enumerate(pins[1:]):
            folder = self.taken(self.source(pin))
            self.assertEqual(self.place('place_settle "$1"', self.tmp / "src").stderr, "")
            self.assert_alive(trees)
            trees.append(self.tree(f"d{number}"))  # a job that begins now has its tree from the checkout that is in use now
            self.assert_alive(trees)
            self.assertEqual(self.source(pin), folder, "what git keeps of a tree is in the checkout's .git: the checkout was not edited")
        self.assertEqual({(tree / ".git").read_text().split("/.git/worktrees/")[0] for tree, _ in trees}, {f"gitdir: {self.tmp}/src.a", f"gitdir: {self.tmp}/src.b"})

    def test_trees_that_a_cut_left_with_the_old_path_are_mended_by_the_next_run(self):
        """Between the renaming of the old folder and the repair of its trees there is no git that finds them: a power-off there is repaired by the next build script, whatever it builds."""
        one, two, _ = self.upstream()
        self.old_checkout(one)
        tree = self.tree("c1")
        self.source(two)
        os.rename(self.tmp / "src", self.tmp / "src.a")
        (self.tmp / "src").symlink_to("src.b")
        with self.assertRaises(AssertionError):
            git(tree[0], "status")
        self.place('place_settle "$1"', self.tmp / "src")
        self.assert_alive([tree])

    def test_a_record_of_a_tree_that_belongs_to_another_repository_now_takes_nothing_away_from_it(self):
        """A tree that was deleted without git leaves its record in the checkout, and its path can be the tree of another repository since (a bump's job has its tree from the scout's mirror)."""
        one, two, _ = self.upstream()
        self.old_checkout(one)
        tree, _ = self.tree("c1")
        other = self.tree("c2")
        shutil.rmtree(tree)
        git(self.origin, "worktree", "add", "-q", "--detach", str(tree), two)
        link = (tree / ".git").read_text()
        self.taken(self.source(two))
        self.assert_alive([other])
        self.assertEqual((tree / ".git").read_text(), link)


# The Python of the system and, once its `-m venv` has copied it, that of an environment: it writes down its folder and what it was asked, and answers. FAKE_PIP: `pinned`, only a list that
# names no version can be installed; `none`, no list can.
FAKE_PYTHON = r'''#!/bin/bash
echo "$(basename "$(dirname "$(dirname "$0")")") $*" >> "$CALLS"
case "$*" in
"-m venv "*) mkdir -p "$3/bin"; cp "$0" "$3/bin/python"; echo "version = 3.15.0" > "$3/pyvenv.cfg" ;;
"-m pip install -q -r "*)
    if [[ "${FAKE_PIP:-}" == none || ( "${FAKE_PIP:-}" == pinned && "$(<"$6")" == *==* ) ]]; then echo "ERROR: No matching distribution found" >&2; exit 1; fi
    cp "$6" "$(dirname "$(dirname "$0")")/installed" ;;
"-m firemine.system missing "*) [[ -z "${FAKE_MISSING:-}" ]] || { printf '%s\n' $FAKE_MISSING; exit 1; } ;;
"-c "*) echo 3.15.0 ;;
*"/server.py --help") echo "usage: server.py"; exit "${FAKE_SERVER:-0}" ;;
*) exit 9 ;;
esac
'''
LIST = """# the packages of the server
fastapi==0.115.6
uvicorn[standard]>=0.34,<1  # with its loop
numpy==2.2.1 ; python_version >= "3.12"
Jinja2
"""


class EnvironmentTest(PlaceBase):
    """The Python environment of a Strata server is a place too: it is made in the folder that is not in use, checked there, and the name leads to it at the end."""

    def setUp(self):
        super().setUp()
        python = self.tmp / "system" / "bin" / "python3"
        python.parent.mkdir(parents=True)
        python.write_text(FAKE_PYTHON)
        python.chmod(0o755)
        self.list = self.tmp / "checkout" / "terminal" / "requirements.txt"
        self.list.parent.mkdir(parents=True)
        self.list.write_text(LIST)
        self.venv, self.calls = self.tmp / "data" / "venv", self.tmp / "calls"
        self.environ = {"PATH": f"{python.parent}:{os.environ['PATH']}", "CALLS": str(self.calls), "REPO": str(self.tmp / "repo")}

    def make(self, expect=0, **env):
        """The environment of the list, made and put in place, as `--python` of a build script does."""
        self.calls.write_text("")
        return self.place('place_python "$1" "$2"; place_finish "$1" "$PLACE_FOLDER"', self.venv, self.list, expect=expect, **self.environ, **env)

    def of_before(self):
        """The environment as a script or a hand made it before the places: a real folder with no record."""
        (self.venv / "bin").mkdir(parents=True)
        (self.venv / "bin" / "python").write_text("the Python of before")
        (self.venv / "pyvenv.cfg").write_text("version = 3.14.2\n")
        return files_of(self.venv)

    def record(self, versions="pinned"):
        return {"requirements": hashlib.sha256(LIST.encode()).hexdigest(), "python": "3.15.0", "versions": versions}

    def test_an_environment_is_made_beside_the_old_one_and_the_name_leads_to_it(self):
        before = self.of_before()
        done = self.make()
        self.assertEqual(self.calls.read_text().splitlines(), [
            f"system -m venv {self.venv}.b", f"venv.b -m pip install -q -r {self.list}", f"system -m firemine.system missing {self.venv}.b/bin/python {self.list}",
            f"venv.b {self.tmp}/checkout/terminal/serve/server.py --help", "venv.b -c import platform; print(platform.python_version())"])
        self.assertEqual((os.readlink(self.venv), files_of(self.tmp / "data" / "venv.a")), ("venv.b", before), "the environment of before is there, as it was")
        self.assertEqual(json.loads((self.venv / "firemine-env.json").read_text()), self.record())
        self.assertIn(f"{self.venv} leads to venv.b now\n", done.stdout)
        self.make()
        self.assertEqual((os.readlink(self.venv), sorted(path.name for path in self.venv.iterdir())), ("venv.a", ["bin", "firemine-env.json", "installed", "pyvenv.cfg"]),
                         "the other folder is emptied first: it holds nothing of the environment of before")
        self.assertEqual(sorted(path.name for path in self.venv.parent.iterdir()), ["venv", "venv.a", "venv.b"])
        shutil.rmtree(self.venv.parent)
        self.make()
        self.assertEqual(os.readlink(self.venv), "venv.a", "where there was none, not even the folder that holds it")

    def test_a_list_that_cannot_be_installed_is_tried_once_with_no_versions(self):
        """The list pins versions, and on the day of a new Python the pinned ones may have no package for it."""
        done = self.make(FAKE_PIP="pinned")
        self.assertIn(f"the versions of {self.list} cannot be installed (above): the same packages once more, with no version\n", done.stderr)
        self.assertEqual([call for call in self.calls.read_text().splitlines() if "pip" in call],
                         [f"venv.a -m pip install -q -r {self.list}", f"venv.a -m pip install -q -r {self.venv}.a/requirements-newest.txt"])
        self.assertEqual([line.split() for line in (self.venv / "installed").read_text().splitlines()],
                         ["# the packages of the server".split(), ["fastapi"], "uvicorn[standard] # with its loop".split(), 'numpy ; python_version >= "3.12"'.split(), ["Jinja2"]])
        self.assertEqual(json.loads((self.venv / "firemine-env.json").read_text()), self.record("newest"))
        before = files_of(self.venv.resolve())
        done = self.make(expect=1, FAKE_PIP="none")
        self.assertIn(f"error: the packages of {self.list} cannot be installed (above)\n", done.stderr)
        self.assertEqual(self.calls.read_text().count(" -m pip "), 2, "once more, and no more")
        self.assertEqual((os.readlink(self.venv), files_of(self.venv.resolve())), ("venv.a", before))

    def test_an_environment_whose_server_does_not_start_leaves_the_old_one_in_use(self):
        before = self.of_before()
        for what, env, said in (("its server ends 1", {"FAKE_SERVER": "1"}, f"error: {self.tmp}/checkout/terminal/serve/server.py does not start in {self.venv}.b (above)\n"),
                                ("a package is not there", {"FAKE_MISSING": "regex jinja2"}, f"{self.venv}.b lacks regex, jinja2\nerror: {self.venv}.b is not whole (above)\n")):
            with self.subTest(what=what):
                done = self.make(expect=1, **env)
                self.assertEqual(done.stderr, f"making {self.venv}.b from {self.list}\n{said}")
                self.assertEqual((self.venv.is_symlink(), files_of(self.venv)), (False, before))
                self.assertEqual((self.tmp / "data" / "venv.b" / "firemine-env.json").read_text(), "", "a record with nothing in it: this one was never finished")

    def test_an_environment_that_a_server_runs_from_is_not_emptied(self):
        """A Strata server runs the system's Python in the checkout: only the compiled files of its packages, which it has mapped, lead to the environment."""
        self.make(), self.make()
        folder = self.tmp / "data" / "venv.a"
        package, other = (path / "lib" / "site-packages" / "regex" / "_regex.so" for path in (folder, self.tmp / "data" / "venv.a-kept"))
        for path in (package, other):
            path.parent.mkdir(parents=True)
            path.write_bytes(b"x" * 8192)
        before = files_of(folder)
        wait = ("import mmap, sys, time\nwith open(sys.argv[2], 'rb') as file:\n    kept = mmap.mmap(file.fileno(), 0, prot=mmap.PROT_READ)\nprint('up', flush=True); time.sleep(60)")
        for what, mapped in (("it names the folder in its words, and has a file of another one whose name begins with the same letters", other), ("it has a file of the folder", package)):
            with self.subTest(what=what):
                child = subprocess.Popen([sys.executable, "-c", wait, str(package), str(mapped)], cwd="/", stdout=subprocess.PIPE)
                try:
                    self.assertEqual(child.stdout.readline(), b"up\n")
                    comm = Path(f"/proc/{child.pid}/comm").read_text().strip()
                    stops = mapped == package
                    said = f"error: {folder} is in use by process {child.pid} ({comm}): stop it, then run this again\n" if stops else ""
                    self.assertEqual(self.place('place_free "$1"', folder, expect=1 if stops else 0).stderr, said)
                    if stops:
                        self.assertEqual(self.make(expect=1).stderr, said)
                        self.assertEqual((os.readlink(self.venv), files_of(folder), self.calls.read_text()), ("venv.b", before, ""), "nothing was made")
                        (folder / "pyvenv.cfg").unlink()
                        self.place('place_free "$1"', folder)  # a checkout or a build: a git of a code job has the packs of its checkout mapped, and does not run from it
                finally:
                    child.kill()
                    child.communicate()


if __name__ == "__main__":
    unittest.main()
