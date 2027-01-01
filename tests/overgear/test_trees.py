"""overgear.trees: worktrees of the pinned engine checkouts, with firemine's patches committed as one base commit.

No test touches ~/.cache/firemine: each builds a temporary "pinned checkout" (a git repository whose one commit is the fake pin, with the
patches applied on top of it as uncommitted changes, like the real ones), a fake build script that holds `PIN=<sha>` and a patch directory
of two patches, the second of which depends on the first, and patches `trees.FAMILIES` to point at them."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from overgear import paths, trees

REPO = Path(__file__).resolve().parents[2]
GIT_ENV = dict(os.environ, LC_ALL="C", GIT_AUTHOR_NAME="test", GIT_AUTHOR_EMAIL="test@localhost", GIT_COMMITTER_NAME="test",
               GIT_COMMITTER_EMAIL="test@localhost")
PATCH_ONE, PATCH_TWO = "0001-add-four.patch", "0002-four-takes-an-int.patch"
# The one patch of the patch directory of a pin bump's job (`write_six_patch`): it adds `src/six.c`.
PATCH_SIX = "0001-add-six.patch"
UPSTREAM_URL = "https://example.invalid/fake.git"
UPSTREAM_FILES = {
    "CLAUDE.md": "upstream rules for agents\n",
    "sub/AGENTS.md": "more rules\n",
    "sub/keep.txt": "stays\n",
    "notes/AGENTS.md.bak": "not an agent file\n",
    "src/core.c": "int one(void);\nint two(void);\nint three(void);\n",
}


def git(cwd, *args, check=True):
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, env=GIT_ENV)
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


def write_six_patch(scratch, line="int six(void);"):
    """The patch directory of a pin bump's job, `<scratch>/bump/patches`, holding `PATCH_SIX` (a new `src/six.c` of the one line `line`); returns the directory. Called again
    with another `line` it writes the patch again, as a change of the file after a job was made from it."""
    directory = os.path.join(scratch, "bump", "patches")
    write(directory, PATCH_SIX, f"diff --git a/src/six.c b/src/six.c\nnew file mode 100644\n--- /dev/null\n+++ b/src/six.c\n@@ -0,0 +1 @@\n+{line}\n")
    return directory


class TreesBase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = os.path.realpath(scratch.name)
        self.checkout = os.path.join(self.scratch, "cache", "firemine", "fake-engine")
        self.patch_dir = os.path.join(self.scratch, "scripts", "fake-patches")
        self.script = os.path.join(self.scratch, "scripts", "build-fake.sh")
        os.makedirs(self.checkout)
        git(self.checkout, "init", "-q")
        for name, text in UPSTREAM_FILES.items():
            write(self.checkout, name, text)
        git(self.checkout, "add", "-A")
        git(self.checkout, "commit", "-q", "-m", "upstream")
        self.pin = git(self.checkout, "rev-parse", "HEAD").strip()
        self.make_patches()
        # Like the real checkouts: the patches are applied and not committed, so the working tree is not the pin.
        for name in (PATCH_ONE, PATCH_TWO):
            git(self.checkout, "apply", os.path.join(self.patch_dir, name))
        write(self.scratch, "scripts/build-fake.sh",
              f"#!/usr/bin/env bash\n# PIN=0123456789abcdef0123456789abcdef01234567 is an old pin\nOLDPIN={'1' * 40}\n"
              f"PIN={self.pin}   # tag fake-1\nUPSTREAM={UPSTREAM_URL}\nGEOMETRY=fake\n")
        family = trees.Family("fake", self.checkout, self.script, self.patch_dir)
        patcher = mock.patch.object(trees, "FAMILIES", {"fake": family})
        patcher.start()
        self.addCleanup(patcher.stop)
        # The lab root of the tests: make_tree and remove_tree work only inside it.
        self.lab = os.path.join(self.scratch, "lab")
        patcher = mock.patch.object(paths, "lab_root", return_value=self.lab)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.dest = os.path.join(self.lab, "code", "t1")

    def make_patches(self):
        """The two patches, made in a clone: the first appends a line to src/core.c and adds src/extra.c, the second changes the
        line that the first appended (so it applies after the first and not before)."""
        clone = os.path.join(self.scratch, "clone")
        git(self.scratch, "clone", "-q", self.checkout, clone)
        write(clone, "src/core.c", UPSTREAM_FILES["src/core.c"] + "int four(void);\n")
        write(clone, "src/extra.c", "int extra(void) { return 4; }\n")
        git(clone, "add", "-A")
        one = git(clone, "diff", "--cached")
        git(clone, "commit", "-q", "-m", "one")
        write(clone, "src/core.c", UPSTREAM_FILES["src/core.c"] + "int four(int);\n")
        two = git(clone, "diff")
        write(self.scratch, f"scripts/fake-patches/{PATCH_ONE}", one)
        write(self.scratch, f"scripts/fake-patches/{PATCH_TWO}", two)
        shutil.rmtree(clone)

    def make(self, patches=(PATCH_ONE, PATCH_TWO), dest=None):
        return trees.make_tree("fake", dest or self.dest, list(patches))

    def worktrees(self, repository=None):
        return re.findall(r"(?m)^worktree (.*)$", git(repository or self.checkout, "worktree", "list", "--porcelain"))

    def make_mirror(self):
        """What `scout.mirror` makes, from a fake upstream of two commits: a bare clone without file contents (`--filter=blob:none`) in the lab, whose
        blobs a worktree fetches when it checks them out. The second commit changes `sub/keep.txt` and adds `src/second.c`, so both patches still apply
        to it. Returns the mirror's path and the second commit; the checkout stays at the first, which is the pin of the build script."""
        upstream = os.path.join(self.scratch, "upstream")
        git(self.scratch, "clone", "-q", self.checkout, upstream)  # the commits of the checkout, not its uncommitted patches
        git(upstream, "config", "uploadpack.allowFilter", "true")  # what GitHub allows: a blobless clone and the blobs asked for by id
        write(upstream, "sub/keep.txt", "stays\nand moves on\n")
        write(upstream, "src/second.c", "int second(void);\n")
        git(upstream, "add", "-A")
        git(upstream, "commit", "-q", "-m", "second")
        mirror = os.path.join(self.lab, "upstream", "fake.git")
        os.makedirs(os.path.dirname(mirror), exist_ok=True)
        git(self.scratch, "clone", "-q", "--bare", "--filter=blob:none", f"file://{upstream}", mirror)
        return mirror, git(upstream, "rev-parse", "HEAD").strip()

    def outside_the_lab(self):
        """Paths that are not strictly inside the lab root, with what is in them: the checkout and its subdirectory, the directory that
        holds the checkout, the scratch directory (a home directory), a directory with the lab's name as a prefix, the lab root itself and
        the paths that leave the lab by `..` or through a symbolic link."""
        link = os.path.join(self.lab, "code", "link-to-checkout")
        os.makedirs(os.path.dirname(link), exist_ok=True)
        os.symlink(self.checkout, link)
        plain = os.path.join(self.scratch, "plain")
        sibling = os.path.join(self.scratch, "lab-other")
        for directory in (plain, sibling):
            write(directory, "precious.txt", "x\n")
        return [self.checkout, os.path.join(self.checkout, "src"), os.path.join(self.checkout, "lab", "t1"), os.path.dirname(self.checkout),
                self.scratch, plain, sibling, os.path.join(sibling, "t1"), self.lab, os.path.join(self.lab, "..", "plain"),
                os.path.join(self.lab, "code", ".."), link, os.path.join(link, "t1")]


class MakeTreeTest(TreesBase):
    def test_make_tree_applies_the_patches_in_order_and_commits_them(self):
        info = self.make()
        self.assertEqual(sorted(info), ["base_commit", "dest", "family", "patch_dir", "patches", "pin", "source"])
        self.assertEqual((info["family"], info["pin"], info["dest"]), ("fake", self.pin, self.dest))
        self.assertEqual((info["source"], info["patch_dir"]), (self.checkout, self.patch_dir))  # the defaults: the family's checkout and patches
        names = [PATCH_ONE, PATCH_TWO]
        digests = [hashlib.sha256(Path(self.patch_dir, name).read_bytes()).hexdigest() for name in names]
        self.assertEqual(info["patches"], [{"name": n, "sha256": d} for n, d in zip(names, digests)])
        self.assertEqual(read(self.dest, "src/core.c"), UPSTREAM_FILES["src/core.c"] + "int four(int);\n")
        self.assertEqual(read(self.dest, "src/extra.c"), "int extra(void) { return 4; }\n")
        self.assertEqual(git(self.dest, "rev-parse", "HEAD").strip(), info["base_commit"])
        self.assertEqual(git(self.dest, "rev-parse", "HEAD^").strip(), self.pin)
        self.assertEqual(git(self.dest, "log", "-1", "--format=%s|%an <%ae>|%cn <%ce>", info["base_commit"]).strip(),
                         "overgear base|overgear <overgear@localhost>|overgear <overgear@localhost>")
        self.assertEqual(git(self.dest, "status", "--porcelain"), "")
        self.assertEqual(trees.diff(self.dest, info["base_commit"]), "")

    def test_the_patches_are_applied_in_the_given_order(self):
        with self.assertRaisesRegex(trees.TreeError, re.escape(PATCH_TWO)):
            self.make([PATCH_TWO, PATCH_ONE])

    def test_the_checkouts_uncommitted_patches_do_not_reach_the_tree(self):
        self.make(patches=[])
        self.assertEqual(read(self.dest, "src/core.c"), UPSTREAM_FILES["src/core.c"])
        self.assertFalse(os.path.exists(os.path.join(self.dest, "src", "extra.c")))
        # The checkout itself is untouched: its patches are still uncommitted there.
        self.assertEqual(git(self.checkout, "status", "--porcelain"), " M src/core.c\n?? src/extra.c\n")
        self.assertEqual(read(self.checkout, "src/core.c"), UPSTREAM_FILES["src/core.c"] + "int four(int);\n")

    def test_a_patch_that_does_not_apply_names_itself(self):
        with self.assertRaises(trees.TreeError) as caught:
            self.make([PATCH_TWO])
        self.assertIn(PATCH_TWO, str(caught.exception))
        self.assertIsInstance(caught.exception, ValueError)
        # Nothing is left behind: no directory, no registered worktree, so the same call can be made again.
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(self.worktrees(), [self.checkout])
        self.make()

    def test_a_patch_file_that_is_not_in_the_patch_directory_is_refused_before_anything_is_made(self):
        for bad in ("0009-nothing.patch", "../fake-patches/" + PATCH_ONE, os.path.join(self.patch_dir, PATCH_ONE)):
            with self.subTest(patch=bad):
                with self.assertRaisesRegex(trees.TreeError, "patch"):
                    self.make([PATCH_ONE, bad])
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(self.worktrees(), [self.checkout])

    def test_an_existing_dest_is_refused_and_left_alone(self):
        write(self.dest, "mine.txt", "keep\n")
        with self.assertRaisesRegex(trees.TreeError, "exists"):
            self.make()
        self.assertEqual(read(self.dest, "mine.txt"), "keep\n")
        self.assertEqual(self.worktrees(), [self.checkout])

    def test_a_checkout_that_is_not_at_its_pin_is_refused(self):
        git(self.checkout, "checkout", "-q", "-f", "--detach", "HEAD")
        write(self.checkout, "newer.txt", "x\n")
        git(self.checkout, "add", "-A")
        git(self.checkout, "commit", "-q", "-m", "newer")
        with self.assertRaisesRegex(trees.TreeError, "pin"):
            self.make()
        self.assertFalse(os.path.exists(self.dest))

    def test_a_missing_checkout_is_refused(self):
        shutil.rmtree(self.checkout)
        with self.assertRaisesRegex(trees.TreeError, "is not at the pin"):
            self.make()
        self.assertFalse(os.path.exists(self.dest))

    def test_a_dest_that_is_not_strictly_inside_the_lab_is_refused_before_anything_is_made(self):
        status = git(self.checkout, "status", "--porcelain")
        for dest in self.outside_the_lab():
            with self.subTest(dest=dest):
                with self.assertRaisesRegex(trees.TreeError, "not inside the lab"):
                    self.make(dest=dest)
        self.assertFalse(os.path.exists(os.path.join(self.checkout, "lab")))
        self.assertFalse(os.path.exists(os.path.join(self.scratch, "lab-other", "t1")))
        self.assertEqual(git(self.checkout, "status", "--porcelain"), status)
        self.assertEqual(self.worktrees(), [self.checkout])

    def test_an_unknown_family_is_refused(self):
        with self.assertRaisesRegex(trees.TreeError, "nothing"):
            trees.make_tree("nothing", self.dest, [])

    def test_a_relative_dest_is_made_where_the_caller_is(self):
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        os.makedirs(self.lab)
        os.chdir(self.lab)
        info = trees.make_tree("fake", os.path.join("rel", "t"), [PATCH_ONE])
        self.assertEqual(info["dest"], os.path.join(self.lab, "rel", "t"))
        self.assertTrue(os.path.isfile(os.path.join(self.lab, "rel", "t", "src", "extra.c")))
        self.assertFalse(os.path.exists(os.path.join(self.checkout, "rel")))


class BaseCommitTest(TreesBase):
    """Strata's `ggml-version.h` and llama.cpp's `build-info.cpp` print the commit of the tree they are built from, so two trees of one source whose `overgear base` commits differ
    have a translation unit that differs, and a compiler cache cannot find the one's object in the other's build: the commit is a function of the pin and the patches, not of the time."""

    def test_the_base_commit_of_a_tree_is_made_at_a_time_of_its_own_and_not_the_time_it_was_made(self):
        tree = self.make()
        self.assertEqual(git(tree["dest"], "log", "-1", "--format=%aI %cI", tree["base_commit"]).split(), ["2000-01-01T00:00:00Z"] * 2)
        self.assertEqual(trees.COMMIT_DATE, "2000-01-01T00:00:00+0000")

    def test_two_trees_of_one_pin_and_patches_have_one_base_commit_and_other_patches_another(self):
        first = self.make(dest=os.path.join(self.lab, "code", "t1"))
        second = self.make(dest=os.path.join(self.lab, "variants", "t2", "tree"))
        self.assertEqual(first["base_commit"], second["base_commit"])
        self.assertNotEqual(self.make((PATCH_ONE,), dest=os.path.join(self.lab, "code", "t3"))["base_commit"], first["base_commit"])

    def test_a_date_in_the_callers_environment_does_not_reach_the_tree(self):
        with mock.patch.dict(os.environ, {"GIT_COMMITTER_DATE": "2026-12-19T01:02:03+0100", "GIT_AUTHOR_DATE": "2026-12-19T01:02:03+0100"}):
            first = self.make(dest=os.path.join(self.lab, "code", "t1"))
        self.assertEqual(first["base_commit"], self.make(dest=os.path.join(self.lab, "code", "t2"))["base_commit"])


class StaleTest(TreesBase):
    """A tree or a variant made before a pin moved or a patch changed is not what a tree made now would be: a result that compares the two compares two sources."""

    def test_a_tree_made_from_the_scripts_pin_and_the_patch_files_as_they_are_is_not_stale(self):
        self.assertIsNone(trees.stale(self.make()))
        self.assertIsNone(trees.stale(self.make((PATCH_ONE,), dest=os.path.join(self.lab, "code", "t2"))), "a tree of some of the patches: each is still the file it was made with")

    def test_a_pin_that_moved_makes_it_stale(self):
        tree = self.make()
        write(self.scratch, "scripts/build-fake.sh", f"PIN={'2' * 40}   # tag fake-2\nUPSTREAM={UPSTREAM_URL}\n")
        why = trees.stale(tree)
        self.assertIn(f"made at {tree['pin'][:12]}", why)
        self.assertIn(f"pins {'2' * 12} now", why)

    def test_an_edited_or_removed_patch_makes_it_stale(self):
        tree = self.make()
        original = read(self.patch_dir, PATCH_TWO)
        write(self.patch_dir, PATCH_TWO, original + "\n")
        self.assertRegex(trees.stale(tree), rf"its patch {PATCH_TWO} is not the file it was made with .*fake-patches has")
        write(self.patch_dir, PATCH_TWO, original)
        self.assertIsNone(trees.stale(tree))
        os.unlink(os.path.join(self.patch_dir, PATCH_ONE))
        self.assertIn(f"its patch {PATCH_ONE} is not a file of fake-patches any more", trees.stale(tree))

    def test_a_family_that_does_not_exist_is_refused(self):
        with self.assertRaises(trees.TreeError):
            trees.stale({"family": "nope", "pin": "a" * 40, "patches": []})


class AnotherCommitTest(TreesBase):
    """A tree at a commit other than the pin of the build script, from a repository of the lab (the scout's mirror), with the patches of another directory:
    what a pin bump needs, because the checkout has only the pin of today."""

    def test_a_tree_from_a_mirror_at_another_commit(self):
        mirror, second = self.make_mirror()
        info = trees.make_tree("fake", self.dest, [PATCH_ONE, PATCH_TWO], pin=second, source=mirror)
        self.assertNotEqual(second, trees.pin("fake"))
        self.assertEqual((info["pin"], info["source"], info["patch_dir"]), (second, mirror, self.patch_dir))
        self.assertEqual(git(self.dest, "rev-parse", "HEAD").strip(), info["base_commit"])
        self.assertEqual(git(self.dest, "rev-parse", "HEAD^").strip(), second)
        self.assertEqual(read(self.dest, "sub/keep.txt"), "stays\nand moves on\n")  # the second commit, whose contents the mirror did not have
        self.assertEqual(read(self.dest, "src/second.c"), "int second(void);\n")
        self.assertEqual(read(self.dest, "src/core.c"), UPSTREAM_FILES["src/core.c"] + "int four(int);\n")  # and the patches on it
        self.assertEqual(trees.diff(self.dest, info["base_commit"]), "")
        self.assertFalse(os.path.exists(os.path.join(self.dest, "CLAUDE.md")))  # upstream's agent rules are hidden as in any tree
        # The worktree belongs to the mirror and the checkout does not know it; the tree is looked after as any other.
        self.assertEqual(self.worktrees(mirror), [mirror, self.dest])
        self.assertEqual(self.worktrees(), [self.checkout])
        self.assertEqual(git(self.checkout, "status", "--porcelain"), " M src/core.c\n?? src/extra.c\n")
        trees.check_tree(self.dest, info["base_commit"])
        trees.remove_tree(self.dest)
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(self.worktrees(mirror), [mirror])

    def test_the_default_commit_is_the_pin_of_the_script_and_the_default_source_is_the_checkout(self):
        mirror, _ = self.make_mirror()
        info = trees.make_tree("fake", self.dest, [PATCH_ONE], source=mirror)  # the pin of the script, from the mirror
        self.assertEqual((info["pin"], info["source"]), (self.pin, mirror))
        self.assertEqual(git(self.dest, "rev-parse", "HEAD^").strip(), self.pin)
        other = trees.make_tree("fake", os.path.join(self.lab, "code", "t2"), [PATCH_ONE], pin=self.pin)  # the checkout, at the pin it was asked for
        self.assertEqual((other["pin"], other["source"]), (self.pin, self.checkout))

    def test_the_checkout_must_be_at_its_pin_only_when_it_is_the_source(self):
        mirror, second = self.make_mirror()
        git(self.checkout, "checkout", "-q", "-f", "--detach", "HEAD")
        write(self.checkout, "newer.txt", "x\n")
        git(self.checkout, "add", "-A")
        git(self.checkout, "commit", "-q", "-m", "newer")  # the checkout has moved away from the pin of the build script
        newer = git(self.checkout, "rev-parse", "HEAD").strip()
        with self.assertRaisesRegex(trees.TreeError, "is not at the pin"):
            self.make()  # as it has always been: the default source is the checkout
        with self.assertRaisesRegex(trees.TreeError, f"not at {second}"):
            trees.make_tree("fake", self.dest, [], pin=second, source=self.checkout)  # asked for by name, it is still the checkout
        self.assertFalse(os.path.exists(self.dest))
        # A mirror is asked for the commit and for nothing else: where the checkout is does not matter to it.
        info = trees.make_tree("fake", self.dest, [PATCH_ONE], source=mirror)
        self.assertEqual((info["pin"], info["source"]), (self.pin, mirror))
        trees.remove_tree(self.dest)
        info = trees.make_tree("fake", self.dest, [], pin=second, source=mirror)
        self.assertEqual(git(self.dest, "rev-parse", "HEAD^").strip(), second)
        trees.remove_tree(self.dest)
        # The checkout, whose one commit is the commit that is asked for, is a source as it always was.
        info = trees.make_tree("fake", self.dest, [], pin=newer)
        self.assertEqual((info["pin"], info["source"]), (newer, self.checkout))

    def test_patches_from_another_directory(self):
        other = write_six_patch(self.scratch)
        info = trees.make_tree("fake", self.dest, [PATCH_SIX], patch_dir=other)
        self.assertEqual(info["patch_dir"], other)
        self.assertEqual(info["patches"], [{"name": PATCH_SIX, "sha256": hashlib.sha256(Path(other, PATCH_SIX).read_bytes()).hexdigest()}])
        self.assertEqual(read(self.dest, "src/six.c"), "int six(void);\n")
        self.assertFalse(os.path.exists(os.path.join(self.dest, "src", "extra.c")))  # the family's patches are not read when another directory is named
        # The names are those of the directory that was named: the family's are not found there, nor the other's in the family's.
        second = os.path.join(self.lab, "code", "t2")
        with self.assertRaisesRegex(trees.TreeError, f"patch {PATCH_ONE!r} is not a file of {re.escape(other)}"):
            trees.make_tree("fake", second, [PATCH_ONE], patch_dir=other)
        with self.assertRaisesRegex(trees.TreeError, f"patch {PATCH_SIX!r} is not a file of {re.escape(self.patch_dir)}"):
            trees.make_tree("fake", second, [PATCH_SIX])
        self.assertFalse(os.path.exists(second))
        self.assertEqual(self.worktrees(), [self.checkout, self.dest])

    def test_a_relative_patch_directory_and_source_are_recorded_as_absolute_paths(self):
        mirror, second = self.make_mirror()
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        os.chdir(self.scratch)
        info = trees.make_tree("fake", self.dest, [PATCH_ONE], pin=second, source=os.path.relpath(mirror), patch_dir=os.path.relpath(self.patch_dir))
        self.assertEqual((info["source"], info["patch_dir"]), (mirror, self.patch_dir))

    def test_a_source_outside_the_lab_is_refused(self):
        outside = os.path.join(self.scratch, "outside.git")
        git(self.scratch, "clone", "-q", "--bare", self.checkout, outside)
        link = os.path.join(self.lab, "upstream", "link.git")
        os.makedirs(os.path.dirname(link), exist_ok=True)
        os.symlink(outside, link)
        for source in (outside, link, self.scratch, self.lab, os.path.join(self.lab, "..", "outside.git"), os.path.dirname(self.checkout)):
            with self.subTest(source=source):
                with self.assertRaisesRegex(trees.TreeError, "not inside the lab"):
                    trees.make_tree("fake", self.dest, [], source=source)
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(self.worktrees(outside), [outside])  # nothing was registered in the repository that was named
        self.assertEqual(self.worktrees(), [self.checkout])

    def test_a_repository_that_is_not_bare_is_a_source_too(self):
        clone = os.path.join(self.lab, "upstream", "clone")
        git(self.scratch, "clone", "-q", self.checkout, clone)  # one commit, the pin, with its own .git directory
        info = trees.make_tree("fake", self.dest, [PATCH_ONE], source=clone)
        self.assertEqual((info["pin"], info["source"]), (self.pin, clone))
        self.assertEqual(self.worktrees(clone), [clone, self.dest])
        self.assertEqual(self.worktrees(), [self.checkout])

    def test_a_source_in_the_lab_must_be_a_repository_of_its_own(self):
        mirror, _ = self.make_mirror()
        plain = os.path.join(self.lab, "upstream", "plain")
        os.makedirs(plain)
        tree = self.make(dest=os.path.join(self.lab, "code", "t0"))["dest"]  # a worktree of the checkout: its git directory is the checkout's
        for source in (plain, tree, os.path.join(mirror, "objects"), os.path.join(self.lab, "upstream", "nothing.git")):
            with self.subTest(source=source):
                with self.assertRaisesRegex(trees.TreeError, "is not a git repository of its own"):
                    trees.make_tree("fake", self.dest, [], source=source)
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(self.worktrees(), [self.checkout, tree])  # the tree that was named did not get a sibling in the checkout
        self.assertEqual(self.worktrees(mirror), [mirror])

    def test_a_commit_that_is_not_40_hex_digits_or_that_the_source_does_not_have_is_refused(self):
        mirror, second = self.make_mirror()
        for bad in ("", "abc", second[:39], second + "0", second.upper(), f"--{second[2:]}", 17):
            with self.subTest(pin=bad):
                with self.assertRaisesRegex(trees.TreeError, "40 hexadecimal digits"):
                    trees.make_tree("fake", self.dest, [], pin=bad, source=mirror)
        with self.assertRaisesRegex(trees.TreeError, "worktree add"):
            trees.make_tree("fake", self.dest, [], pin="1" * 40, source=mirror)
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(self.worktrees(mirror), [mirror])

    def test_a_mirror_whose_blobs_cannot_be_fetched_leaves_nothing_behind(self):
        mirror, second = self.make_mirror()
        git(mirror, "remote", "set-url", "origin", f"file://{self.scratch}/nowhere")  # the checkout needs the blobs of the second commit, which the mirror lacks
        with self.assertRaisesRegex(trees.TreeError, "worktree add"):
            trees.make_tree("fake", self.dest, [], pin=second, source=mirror)
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(self.worktrees(mirror), [mirror])


class AgentFilesTest(TreesBase):
    def test_upstream_agent_files_are_hidden_and_not_in_the_diff(self):
        info = self.make()
        base = info["base_commit"]
        for name in ("CLAUDE.md", "sub/AGENTS.md"):
            self.assertFalse(os.path.exists(os.path.join(self.dest, name)), name)
            self.assertIn(name, git(self.dest, "ls-tree", "-r", "--name-only", base).split())  # the base commit still holds them
        self.assertEqual(trees.diff(self.dest, base), "")
        self.assertEqual(git(self.dest, "status", "--porcelain"), "")
        # Other files, and files whose name only contains the name of an agent file, stay.
        self.assertEqual(read(self.dest, "sub/keep.txt"), "stays\n")
        self.assertEqual(read(self.dest, "notes/AGENTS.md.bak"), "not an agent file\n")
        # A change made afterwards is the only thing the diff shows.
        write(self.dest, "src/core.c", read(self.dest, "src/core.c") + "int five(void);\n")
        text = trees.diff(self.dest, base)
        self.assertEqual(re.findall(r"(?m)^diff --git a/(\S+)", text), ["src/core.c"])
        self.assertNotIn("CLAUDE.md", text)
        self.assertNotIn("AGENTS.md", text)

    def test_a_patch_that_changes_an_agent_file_is_committed_and_then_hidden_like_the_others(self):
        write(self.scratch, "scripts/fake-patches/0003-rules.patch",
              "diff --git a/CLAUDE.md b/CLAUDE.md\n--- a/CLAUDE.md\n+++ b/CLAUDE.md\n@@ -1 +1,2 @@\n upstream rules for agents\n+one more\n")
        info = self.make([PATCH_ONE, "0003-rules.patch"])
        self.assertFalse(os.path.exists(os.path.join(self.dest, "CLAUDE.md")))
        self.assertEqual(git(self.dest, "show", f"{info['base_commit']}:CLAUDE.md"), "upstream rules for agents\none more\n")
        self.assertEqual(trees.diff(self.dest, info["base_commit"]), "")


class ApplyChangeTest(TreesBase):
    def setUp(self):
        super().setUp()
        self.info = self.make()

    def test_apply_change_applies_a_clean_patch(self):
        patch = ("diff --git a/src/core.c b/src/core.c\n--- a/src/core.c\n+++ b/src/core.c\n@@ -1,3 +1,3 @@\n int one(void);\n"
                 "-int two(void);\n+int two(int);\n int three(void);\n")
        result = trees.apply_change(self.dest, patch)
        self.assertEqual((result["clean"], result["rejected"]), (True, []))
        self.assertIsInstance(result["report"], str)
        self.assertIn("int two(int);", read(self.dest, "src/core.c"))

    def test_apply_change_reports_rejected_hunks(self):
        patch = ("diff --git a/src/core.c b/src/core.c\n--- a/src/core.c\n+++ b/src/core.c\n@@ -1,3 +1,3 @@\n int one(void);\n"
                 "-int zwei(void);\n+int two(int);\n int three(void);\n"
                 "diff --git a/sub/keep.txt b/sub/keep.txt\n--- a/sub/keep.txt\n+++ b/sub/keep.txt\n@@ -1 +1 @@\n-stays\n+moved\n")
        result = trees.apply_change(self.dest, patch)
        self.assertFalse(result["clean"])
        self.assertEqual(result["rejected"], [os.path.join(self.dest, "src", "core.c.rej")])
        self.assertTrue(os.path.isfile(result["rejected"][0]))
        self.assertIn("core.c", result["report"])
        # What applied stays applied (git apply --reject is not atomic), and the rejected file is untouched.
        self.assertEqual(read(self.dest, "sub/keep.txt"), "moved\n")
        self.assertEqual(read(self.dest, "src/core.c"), UPSTREAM_FILES["src/core.c"] + "int four(int);\n")

    def test_a_stale_reject_file_is_not_reported_by_a_later_clean_change(self):
        bad = ("diff --git a/src/core.c b/src/core.c\n--- a/src/core.c\n+++ b/src/core.c\n@@ -1,3 +1,3 @@\n int one(void);\n"
               "-int zwei(void);\n+int two(int);\n int three(void);\n")
        trees.apply_change(self.dest, bad)
        good = ("diff --git a/sub/keep.txt b/sub/keep.txt\n--- a/sub/keep.txt\n+++ b/sub/keep.txt\n@@ -1 +1 @@\n-stays\n+moved\n")
        result = trees.apply_change(self.dest, good)
        self.assertEqual((result["clean"], result["rejected"]), (True, []))

    def test_a_patch_that_names_a_missing_file_is_not_clean_and_has_no_reject_file(self):
        patch = "diff --git a/src/none.c b/src/none.c\n--- a/src/none.c\n+++ b/src/none.c\n@@ -1 +1 @@\n-a\n+b\n"
        result = trees.apply_change(self.dest, patch)
        self.assertEqual((result["clean"], result["rejected"]), (False, []))
        self.assertIn("none.c", result["report"])

    def test_the_reject_file_of_a_path_with_a_space_and_a_non_ascii_name_is_reported(self):
        write(self.dest, "d d/è.txt", "x1\nx2\nx3\n")
        patch = ("diff --git \"a/d d/\\303\\250.txt\" \"b/d d/\\303\\250.txt\"\n--- \"a/d d/\\303\\250.txt\"\n+++ \"b/d d/\\303\\250.txt\"\n"
                 "@@ -1,3 +1,3 @@\n x1\n-xQ\n+x2b\n x3\n")
        git(self.dest, "add", "-A")
        result = trees.apply_change(self.dest, patch)
        self.assertEqual(result["rejected"], [os.path.join(self.dest, "d d", "è.txt.rej")])
        self.assertTrue(os.path.isfile(result["rejected"][0]))

    def test_the_reject_file_of_a_path_that_git_prints_in_quotes_is_reported(self):
        write(self.dest, "t\tab.txt", "x1\nx2\nx3\n")
        git(self.dest, "add", "-A")
        patch = ('diff --git "a/t\\tab.txt" "b/t\\tab.txt"\n--- "a/t\\tab.txt"\n+++ "b/t\\tab.txt"\n@@ -1,3 +1,3 @@\n x1\n-xQ\n+x2b\n x3\n')
        result = trees.apply_change(self.dest, patch)
        self.assertEqual(result["rejected"], [os.path.join(self.dest, "t\tab.txt.rej")])

    def test_upstreams_agent_files_are_left_out_of_a_change_and_the_rest_of_it_is_clean(self):
        """The tree has none of them (`make_tree` hides them): a commit that edits one beside its source was `clean` for the scout, which leaves them out, and a conflict with no rejected hunk here, and one
        that adds one would put rules written for another project where a headless driver reads them. A file that only ends in the name is a file like any other."""
        patch = ("diff --git a/CLAUDE.md b/CLAUDE.md\n--- a/CLAUDE.md\n+++ b/CLAUDE.md\n@@ -1 +1 @@\n-upstream rules for agents\n+new rules\n"
                 "diff --git a/docs/AGENTS.md b/docs/AGENTS.md\nnew file mode 100644\n--- /dev/null\n+++ b/docs/AGENTS.md\n@@ -0,0 +1 @@\n+rules of a new directory\n"
                 "diff --git a/notes/AGENTS.md.bak b/notes/AGENTS.md.bak\n--- a/notes/AGENTS.md.bak\n+++ b/notes/AGENTS.md.bak\n@@ -1 +1 @@\n-not an agent file\n+changed\n"
                 "diff --git a/src/core.c b/src/core.c\n--- a/src/core.c\n+++ b/src/core.c\n@@ -1,3 +1,3 @@\n int one(void);\n-int two(void);\n+int two(int);\n int three(void);\n"
                 "diff --git a/sub/AGENTS.md b/sub/AGENTS.md\n--- a/sub/AGENTS.md\n+++ b/sub/AGENTS.md\n@@ -1 +1 @@\n-more rules\n+other rules\n")
        result = trees.apply_change(self.dest, patch)
        self.assertEqual((result["clean"], result["rejected"]), (True, []), result["report"])
        self.assertEqual(re.findall(r"(?m)^diff --git a/(\S+)", trees.diff(self.dest, self.info["base_commit"])), ["notes/AGENTS.md.bak", "src/core.c"])
        for name in ("CLAUDE.md", "docs/AGENTS.md", "sub/AGENTS.md"):
            self.assertFalse(os.path.exists(os.path.join(self.dest, name)), name)


class RejectNameTest(unittest.TestCase):
    def test_unquote_reads_the_names_git_puts_in_quotes(self):
        self.assertEqual(trees._unquote("src/core.c"), "src/core.c")
        self.assertEqual(trees._unquote('"d d/\\303\\250.txt"'), "d d/\u00e8.txt")
        self.assertEqual(trees._unquote('"a\\tb\\"c\\\\d\\n"'), 'a\tb"c\\d\n')
        self.assertEqual(trees._unquote('"x\\'), '"x\\')


class DiffTest(TreesBase):
    def setUp(self):
        super().setUp()
        self.info = self.make()
        self.base = self.info["base_commit"]

    def test_diff_includes_new_files(self):
        write(self.dest, "src/new.c", "int added(void);\n")
        write(self.dest, "src/core.c", read(self.dest, "src/core.c").replace("int one(void);", "int uno(void);"))
        os.remove(os.path.join(self.dest, "sub", "keep.txt"))
        text = trees.diff(self.dest, self.base)
        self.assertEqual(sorted(re.findall(r"(?m)^diff --git a/(\S+)", text)), ["src/core.c", "src/new.c", "sub/keep.txt"])
        self.assertIn("new file mode", text)
        self.assertIn("+int added(void);", text)
        self.assertIn("deleted file mode", text)

    def test_diff_does_not_include_ignored_files(self):
        write(self.dest, ".gitignore", "*.o\n")
        write(self.dest, "src/core.o", "object\n")
        self.assertEqual(re.findall(r"(?m)^diff --git a/(\S+)", trees.diff(self.dest, self.base)), [".gitignore"])

    def test_the_diff_of_text_and_binary_files_applies_to_a_second_tree(self):
        blob = bytes(range(256)) * 4
        write(self.dest, "src/new.c", "int added(void);\n")
        write(self.dest, "src/core.c", read(self.dest, "src/core.c") + "int five(void);\n")
        Path(self.dest, "src", "blob.bin").write_bytes(blob)
        text = trees.diff(self.dest, self.base)
        self.assertIn("GIT binary patch", text)
        other = trees.make_tree("fake", os.path.join(self.scratch, "lab", "code", "t2"), [PATCH_ONE, PATCH_TWO])
        result = trees.apply_change(other["dest"], text)
        self.assertEqual((result["clean"], result["rejected"]), (True, []), result["report"])
        for name in ("src/new.c", "src/core.c"):
            self.assertEqual(read(other["dest"], name), read(self.dest, name))
        self.assertEqual(Path(other["dest"], "src", "blob.bin").read_bytes(), blob)

    def test_a_diff_with_bytes_that_are_not_utf8_round_trips(self):
        data = b"caf\xe9\n"
        Path(self.dest, "src", "latin.txt").write_bytes(data)
        text = trees.diff(self.dest, self.base)
        other = trees.make_tree("fake", os.path.join(self.scratch, "lab", "code", "t2"), [PATCH_ONE, PATCH_TWO])
        self.assertTrue(trees.apply_change(other["dest"], text)["clean"])
        self.assertEqual(Path(other["dest"], "src", "latin.txt").read_bytes(), data)

    def test_a_diff_of_files_with_carriage_returns_round_trips(self):
        """Upstream has files with CRLF line ends and files that mix them (`git ls-files --eol`). A diff whose carriage returns were turned into line feeds finds its context in none of them."""
        before = {"src/crlf.h": b"one\r\ntwo\r\nthree\r\nfour\r\n", "src/mixed.h": b"one\ntwo\r\nthree\rstill three\nfour\n"}
        after = {"src/crlf.h": b"one\r\ntwo\r\n3\r\nfour\r\n", "src/mixed.h": b"one\n2\r\nthree\rstill three\nfour\r\n", "src/new.h": b"new\r\n"}
        other = trees.make_tree("fake", os.path.join(self.scratch, "lab", "code", "t2"), [PATCH_ONE, PATCH_TWO])
        for tree in (self.dest, other["dest"]):
            for name, data in before.items():
                Path(tree, name).write_bytes(data)
            git(tree, "add", "-A")
            git(tree, "commit", "-q", "-m", "files with carriage returns")
        for name, data in after.items():
            Path(self.dest, name).write_bytes(data)
        text = trees.diff(self.dest, git(self.dest, "rev-parse", "HEAD").strip())
        self.assertIn("-three\r\n+3\r\n", text)
        result = trees.apply_change(other["dest"], text)
        self.assertEqual((result["clean"], result["rejected"]), (True, []), result["report"])
        self.assertEqual({name: Path(other["dest"], name).read_bytes() for name in after}, after)

    def test_diff_is_the_same_when_asked_twice(self):
        write(self.dest, "src/new.c", "int added(void);\n")
        self.assertEqual(trees.diff(self.dest, self.base), trees.diff(self.dest, self.base))

    def test_diff_prefixes_do_not_follow_the_users_git_configuration(self):
        write(self.dest, "src/new.c", "int added(void);\n")
        git(self.dest, "config", "diff.noprefix", "true")
        self.assertIn("diff --git a/src/new.c b/src/new.c", trees.diff(self.dest, self.base))


class CheckAndRemoveTest(TreesBase):
    def setUp(self):
        super().setUp()
        self.info = self.make()
        self.base = self.info["base_commit"]

    def test_check_tree_accepts_a_good_tree(self):
        self.assertIsNone(trees.check_tree(self.dest, self.base))

    def test_a_removed_checkout_makes_check_tree_fail(self):
        shutil.rmtree(self.checkout)
        with self.assertRaises(trees.TreeError) as caught:
            trees.check_tree(self.dest, self.base)
        self.assertEqual(str(caught.exception), f"tree {self.dest} is gone (its directory, or the repository that it was made from)")

    def test_a_missing_directory_a_missing_git_link_or_an_unknown_commit_makes_check_tree_fail(self):
        with self.assertRaisesRegex(trees.TreeError, "is gone"):
            trees.check_tree(self.dest, "0" * 40)
        with self.assertRaisesRegex(trees.TreeError, "is gone"):
            trees.check_tree(os.path.join(self.scratch, "nowhere"), self.base)
        os.remove(os.path.join(self.dest, ".git"))
        with self.assertRaisesRegex(trees.TreeError, "is gone"):
            trees.check_tree(self.dest, self.base)

    def test_remove_tree_removes_the_directory_and_the_worktree(self):
        self.assertIn(self.dest, self.worktrees())
        write(self.dest, "src/dirty.c", "x\n")  # --force: changes in the tree do not stop it
        trees.remove_tree(self.dest)
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(self.worktrees(), [self.checkout])

    def test_remove_tree_is_quiet_when_there_is_nothing_to_remove(self):
        trees.remove_tree(self.dest)
        trees.remove_tree(self.dest)
        trees.remove_tree(os.path.join(self.lab, "code", "nowhere"))

    def test_remove_tree_removes_a_tree_whose_checkout_is_gone(self):
        shutil.rmtree(self.checkout)
        trees.remove_tree(self.dest)
        self.assertFalse(os.path.exists(self.dest))

    def test_remove_tree_removes_a_tree_that_its_checkout_does_not_know_any_more(self):
        shutil.rmtree(os.path.join(self.checkout, ".git", "worktrees"))
        trees.remove_tree(self.dest)
        self.assertFalse(os.path.exists(self.dest))

    def test_remove_tree_removes_a_tree_whose_name_git_has_given_to_another(self):
        """A checkout that was made again knows none of the old trees and calls its own ones as they were called (`tree`, `tree1`, ...): the link of an old tree leads to the directory of a new one then."""
        shutil.rmtree(os.path.join(self.checkout, ".git", "worktrees"))
        new = self.make(dest=os.path.join(self.lab, "variants", os.path.basename(self.dest)))
        write(new["dest"], "src/work.c", "int work(void);\n")
        self.assertEqual(read(self.dest, ".git"), read(new["dest"], ".git"))
        git(self.checkout, "worktree", "lock", new["dest"])  # which says nothing of the old one
        change = trees.diff(new["dest"], new["base_commit"])
        trees.remove_tree(self.dest)
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(self.worktrees(), [self.checkout, new["dest"]])
        self.assertEqual((git(new["dest"], "status", "--porcelain"), trees.diff(new["dest"], new["base_commit"])), (" A src/work.c\n", change))

    def test_remove_tree_removes_a_tree_that_was_moved_by_hand(self):
        """Git knows it at its old place, and says that this one is no tree of its own."""
        moved = os.path.join(self.lab, "code", "moved")
        os.rename(self.dest, moved)
        trees.remove_tree(moved)
        self.assertFalse(os.path.exists(moved))

    def test_remove_tree_leaves_to_git_a_tree_that_it_knows_however_its_paths_are_written(self):
        """Git deletes the tree and forgets it. The links can be relative to each other (`worktree.useRelativePaths`), and the lab can be on another disk, behind a link."""
        git(self.checkout, "config", "worktree.useRelativePaths", "true")
        relative = self.make(dest=os.path.join(self.lab, "code", "t2"))["dest"]
        self.assertIn("gitdir: ../", read(relative, ".git"))
        os.rename(self.lab, self.lab + "-moved")
        os.symlink(self.lab + "-moved", self.lab)
        real = self.make(dest=os.path.join(self.lab, "code", "t3"))["dest"]  # git writes where it is, not the words that it was given
        for tree in (self.dest, relative, real):
            with self.subTest(tree=tree):
                trees.remove_tree(tree)
                self.assertFalse(os.path.exists(tree))
                self.assertNotIn(tree, self.worktrees())
        self.assertEqual(self.worktrees(), [self.checkout])

    def test_remove_tree_deletes_a_directory_inside_the_lab_that_has_no_git_link(self):
        write(self.lab, "code/stray/file.txt", "x\n")
        trees.remove_tree(os.path.join(self.lab, "code", "stray"))
        self.assertFalse(os.path.exists(os.path.join(self.lab, "code", "stray")))
        self.assertTrue(os.path.isdir(os.path.join(self.lab, "code")))

    def test_remove_tree_deletes_nothing_outside_the_lab(self):
        # An ancestor of the checkout, the scratch directory (a home directory), a plain directory, the lab root itself: refused with
        # their content intact, and the checkout with its uncommitted patches and its worktree.
        status = git(self.checkout, "status", "--porcelain")
        for target in self.outside_the_lab():
            with self.subTest(target=target):
                with self.assertRaisesRegex(trees.TreeError, "not inside the lab"):
                    trees.remove_tree(target)
        for name in ("plain/precious.txt", "lab-other/precious.txt"):
            self.assertEqual(read(self.scratch, name), "x\n")
        self.assertEqual(git(self.checkout, "status", "--porcelain"), status)
        self.assertEqual(read(self.checkout, "src/core.c"), UPSTREAM_FILES["src/core.c"] + "int four(int);\n")
        self.assertTrue(os.path.isdir(os.path.join(self.checkout, ".git")))
        self.assertTrue(os.path.isfile(os.path.join(self.lab, "code", "link-to-checkout", "src", "core.c")))
        self.assertIn(self.dest, self.worktrees())
        self.assertTrue(os.path.isdir(self.dest))

    def test_remove_tree_never_deletes_a_git_checkout_inside_the_lab(self):
        # A repository with an uncommitted change that someone cloned into the lab: `.git` is a directory.
        other = os.path.join(self.lab, "code", "other")
        git(self.scratch, "clone", "-q", self.checkout, other)
        write(other, "src/core.c", "changed and not committed\n")
        with self.assertRaisesRegex(trees.TreeError, "git checkout"):
            trees.remove_tree(other)
        self.assertEqual(read(other, "src/core.c"), "changed and not committed\n")
        self.assertTrue(os.path.isdir(os.path.join(other, ".git")))

    def test_remove_tree_never_deletes_a_main_working_tree_whose_git_is_a_file(self):
        # `git init --separate-git-dir`: `.git` is a file that points to an existing directory, and the tree has uncommitted work.
        main = os.path.join(self.lab, "code", "separate")
        git(self.scratch, "init", "-q", f"--separate-git-dir={os.path.join(self.scratch, 'separate.git')}", main)
        write(main, "work.txt", "uncommitted\n")
        self.assertTrue(os.path.isfile(os.path.join(main, ".git")))
        with self.assertRaisesRegex(trees.TreeError, "left as it is"):
            trees.remove_tree(main)
        self.assertEqual(read(main, "work.txt"), "uncommitted\n")
        self.assertTrue(os.path.isdir(os.path.join(self.scratch, "separate.git")))

    def test_remove_tree_never_deletes_a_locked_worktree(self):
        write(self.dest, "work.txt", "uncommitted\n")
        git(self.checkout, "worktree", "lock", "--reason", "test", self.dest)
        with self.assertRaisesRegex(trees.TreeError, "left as it is"):
            trees.remove_tree(self.dest)
        self.assertEqual(read(self.dest, "work.txt"), "uncommitted\n")
        self.assertIn(self.dest, self.worktrees())
        git(self.checkout, "worktree", "unlock", self.dest)
        trees.remove_tree(self.dest)
        self.assertFalse(os.path.exists(self.dest))

    def test_remove_tree_does_not_delete_what_is_not_a_git_link_or_a_directory(self):
        write(self.lab, "code/bad/.git", "not a link\n")
        write(self.lab, "code/bad/work.txt", "x\n")
        with self.assertRaisesRegex(trees.TreeError, "not a git link"):
            trees.remove_tree(os.path.join(self.lab, "code", "bad"))
        self.assertEqual(read(self.lab, "code/bad/work.txt"), "x\n")
        os.symlink(self.dest, os.path.join(self.lab, "code", "to-t1"))
        with self.assertRaisesRegex(trees.TreeError, "symbolic link"):
            trees.remove_tree(os.path.join(self.lab, "code", "to-t1"))
        self.assertTrue(os.path.isdir(self.dest))


class OwnTreeTest(TreesBase):
    """firemine's own source as the tree of a code job: a worktree of the repository that overgear runs from, for which the tests put a temporary one."""

    RULES = "the rules of this project\n"

    def setUp(self):
        super().setUp()
        self.repo = os.path.join(self.scratch, "firemine-repo")
        self.first = self.commit({"AGENTS.md": self.RULES, "overgear/a.py": "A = 1\n"})
        patcher = mock.patch.object(trees, "REPO_ROOT", self.repo)
        patcher.start()
        self.addCleanup(patcher.stop)

    def commit(self, files):
        for name, text in files.items():
            write(self.repo, name, text)
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "one")
        return git(self.repo, "rev-parse", "HEAD").strip()

    def test_an_own_tree_is_a_worktree_at_the_commit_with_its_agent_rules(self):
        second = self.commit({"overgear/a.py": "A = 2\n"})
        write(self.repo, "overgear/a.py", "not committed\n")
        made = trees.make_own_tree(self.dest)
        self.assertEqual(made, {"family": "firemine", "pin": second, "patches": [], "base_commit": second, "dest": self.dest, "source": self.repo, "patch_dir": None})
        self.assertEqual(sorted(made), sorted(self.make(dest=os.path.join(self.lab, "code", "engine"))))  # the keys of an engine's tree
        self.assertEqual((read(self.dest, "overgear/a.py"), read(self.dest, "AGENTS.md")), ("A = 2\n", self.RULES))  # the commit, and the rules that are this project's and not an upstream's
        self.assertEqual(git(self.dest, "rev-parse", "HEAD").strip(), second)  # no `overgear base` commit is made on it
        self.assertEqual(self.worktrees(self.repo), [self.repo, self.dest])
        self.assertEqual((git(self.dest, "status", "--porcelain"), trees.diff(self.dest, second)), ("", ""))
        write(self.dest, "AGENTS.md", "other rules\n")
        self.assertIn("+other rules", trees.diff(self.dest, second))  # seen like any other file
        older = os.path.join(self.lab, "code", "t2")
        self.assertEqual(trees.make_own_tree(older, self.first)["pin"], self.first)
        self.assertEqual(read(older, "overgear/a.py"), "A = 1\n")
        trees.check_tree(self.dest, second)
        trees.remove_tree(self.dest)
        self.assertEqual(self.worktrees(self.repo), [self.repo, older])
        self.assertEqual(read(self.repo, "overgear/a.py"), "not committed\n")  # the repository's own work is as it was

    def test_an_own_tree_outside_the_lab_is_refused(self):
        for dest in self.outside_the_lab():
            with self.subTest(dest=dest), self.assertRaisesRegex(trees.TreeError, "is not inside the lab"):
                trees.make_own_tree(dest)
        self.assertEqual(self.worktrees(self.repo), [self.repo])

    def test_an_own_tree_that_cannot_be_made_leaves_nothing(self):
        for commit, words in ((self.first[:12], "40 hexadecimal digits"), ("HEAD", "40 hexadecimal digits"), ("a" * 40, "worktree add")):
            with self.subTest(commit=commit), self.assertRaisesRegex(trees.TreeError, words):
                trees.make_own_tree(self.dest, commit)
            self.assertFalse(os.path.lexists(self.dest))
        write(self.dest, "precious.txt", "x\n")
        with self.assertRaisesRegex(trees.TreeError, "exists"):
            trees.make_own_tree(self.dest)
        self.assertEqual(read(self.dest, "precious.txt"), "x\n")
        self.assertEqual(self.worktrees(self.repo), [self.repo])

    def test_firemine_is_no_engine_family(self):
        self.assertEqual(trees.OWN, "firemine")
        self.assertNotIn(trees.OWN, trees._families())
        self.assertEqual([name for name in (*trees._families(), trees.OWN, None) if trees.is_own(name)], [trees.OWN])
        self.assertFalse(trees.is_llama(trees.OWN))
        for use in (lambda: trees.make_tree(trees.OWN, self.dest, []), lambda: trees.pin(trees.OWN), lambda: trees.mirror_name(trees.OWN)):
            with self.assertRaisesRegex(trees.TreeError, "unknown engine family 'firemine'"):
                use()


class PinAndFamiliesTest(TreesBase):
    def test_pin_is_read_from_the_script(self):
        self.assertEqual(trees.pin("fake"), self.pin)

    def test_upstream_is_the_first_upstream_line_of_the_script(self):
        self.assertEqual(trees.upstream("fake"), UPSTREAM_URL)
        # Only a line that starts with UPSTREAM= counts, and the first one; what follows the URL on the line is a comment.
        write(self.scratch, "scripts/build-fake.sh", "# UPSTREAM=https://example.invalid/comment.git\n  UPSTREAM=https://example.invalid/indented.git\n"
                                                      "OLDUPSTREAM=https://example.invalid/old.git\nUPSTREAM=file:///srv/first   # mirror\n"
                                                      "UPSTREAM=https://example.invalid/second.git\n")
        self.assertEqual(trees.upstream("fake"), "file:///srv/first")

    def test_a_script_without_an_upstream_is_refused(self):
        write(self.scratch, "scripts/build-fake.sh", "# UPSTREAM=https://example.invalid/comment.git\nUPSTREAM=\nOLDUPSTREAM=x\n")
        with self.assertRaisesRegex(trees.TreeError, "UPSTREAM"):
            trees.upstream("fake")

    def test_a_script_without_a_pin_is_refused(self):
        write(self.scratch, "scripts/build-fake.sh", "# PIN=abc\nOLDPIN=" + "1" * 40 + "\nPIN=short\n")
        with self.assertRaisesRegex(trees.TreeError, "PIN"):
            trees.pin("fake")

    def test_the_real_families_name_their_checkouts_scripts_and_patches(self):
        env = {"XDG_CACHE_HOME": "/x/cache", "HOME": "/h"}
        real = trees._families(env)
        self.assertEqual(sorted(real), ["llama", "llama-fm", "llama-next", "strata", "strata-nemochonk", "strata-q4"])
        self.assertEqual({name: (f.name, f.checkout) for name, f in real.items()},
                         {"llama": ("llama", "/x/cache/firemine/llama.cpp-upstream"), "llama-next": ("llama-next", "/x/cache/firemine/llama.cpp-next"),
                          "llama-fm": ("llama-fm", "/x/cache/firemine/llama.cpp-fm"),
                          "strata": ("strata", "/x/cache/firemine/strata"), "strata-q4": ("strata-q4", "/x/cache/firemine/strata-q4"),
                          "strata-nemochonk": ("strata-nemochonk", "/x/cache/firemine/strata-nemochonk")})
        self.assertEqual({name: (f.build_script, f.patch_dir) for name, f in real.items()},
                         {"llama": (str(REPO / "scripts/build-llama.sh"), str(REPO / "scripts/llama-patches")),
                          "llama-next": (str(REPO / "scripts/build-llama-next.sh"), str(REPO / "scripts/llama-next-patches")),
                          "llama-fm": (str(REPO / "scripts/build-llama-fm.sh"), str(REPO / "scripts/llama-fm-patches")),
                          "strata": (str(REPO / "scripts/build-strata.sh"), str(REPO / "scripts/strata-patches")),
                          "strata-q4": (str(REPO / "scripts/build-strata-q4.sh"), str(REPO / "scripts/strata-q4-patches")),
                          "strata-nemochonk": (str(REPO / "scripts/build-strata-nemochonk.sh"), str(REPO / "scripts/strata-nemochonk-patches"))})
        for family in real.values():
            with self.subTest(family=family.name):
                self.assertTrue(os.path.isfile(family.build_script))
                # llama-next may have none: its directory holds the README with the table of its patches, and git keeps the directory
                if family.name != "llama-next":
                    self.assertTrue(glob_patches(family.patch_dir))
                self.assertTrue(os.path.isfile(os.path.join(family.patch_dir, "README.md")) or family.name == "llama")
                text = Path(family.build_script).read_text(encoding="utf-8")
                with mock.patch.object(trees, "FAMILIES", real):
                    self.assertEqual(trees.pin(family.name), re.search(r"(?m)^PIN=([0-9a-f]{40})", text).group(1))

    def test_the_real_build_scripts_name_the_upstreams_of_their_pins(self):
        with mock.patch.object(trees, "FAMILIES", trees._families({"XDG_CACHE_HOME": "/x/cache", "HOME": "/h"})):
            self.assertEqual({name: trees.upstream(name) for name in trees.FAMILIES},
                             {"llama": "https://github.com/ggml-org/llama.cpp.git", "llama-next": "https://github.com/ggml-org/llama.cpp.git",
                              "llama-fm": "https://github.com/ggml-org/llama.cpp.git",
                              "strata": "https://github.com/Niko1221/Strata.git", "strata-q4": "https://github.com/Niko1221/Strata.git",
                          "strata-nemochonk": "https://github.com/RubenTorney/Strata.git"})

    def test_the_llama_families_share_one_mirror_and_so_one_upstream(self):
        with mock.patch.object(trees, "FAMILIES", trees._families({"XDG_CACHE_HOME": "/x/cache", "HOME": "/h"})):
            self.assertEqual({name: trees.mirror_name(name) for name in trees.FAMILIES},
                             {"llama": "llama", "llama-next": "llama", "llama-fm": "llama", "strata": "strata", "strata-q4": "strata-q4", "strata-nemochonk": "strata-nemochonk"})
            for family in trees.LLAMA_FAMILIES:
                self.assertEqual(trees.upstream(family), trees.upstream("llama"), "one mirror has one origin: `scout.mirror` sets it from the family's script")

    def test_the_families_of_the_module_follow_the_cache_of_the_process(self):
        self.assertEqual(trees._families()["strata"].checkout, os.path.join(os.path.dirname(paths.campaign_root()), "strata"))


def glob_patches(directory):
    return sorted(name for name in os.listdir(directory) if name.endswith(".patch"))


class LlamaEnginesTest(unittest.TestCase):
    """The one table of which family and which build runs each llama.cpp engine (`trees.LLAMA_ENGINES`), the places that tested a name or a prefix use."""

    def test_each_llama_engine_has_its_family_and_its_backend(self):
        self.assertEqual(trees.LLAMA_ENGINES, {"llama-vulkan": ("llama", "vulkan"), "llama-hip": ("llama", "hip"),
                                               "llama-next-vulkan": ("llama-next", "vulkan"), "llama-next-hip": ("llama-next", "hip"),
                                               "llama-fm-vulkan": ("llama-fm", "vulkan"), "llama-fm-hip": ("llama-fm", "hip")})
        self.assertEqual(trees.LLAMA_FAMILIES, ("llama", "llama-next", "llama-fm"))

    def test_the_table_and_the_families_agree(self):
        self.assertEqual({family for family, _ in trees.LLAMA_ENGINES.values()}, set(trees.LLAMA_FAMILIES))
        for family in trees.LLAMA_FAMILIES:
            self.assertIn(family, trees._families({"XDG_CACHE_HOME": "/x/cache", "HOME": "/h"}))

    def test_the_table_knows_every_llama_engine_of_the_launcher(self):
        from firemine.engines.llama import FLAVOURS
        self.assertLessEqual(set(FLAVOURS), set(trees.LLAMA_ENGINES), "an engine the launcher runs that the table does not name would be judged by no family")

    def test_is_llama_says_which_families_are_llama_cpp(self):
        self.assertEqual([trees.is_llama(name) for name in ("llama", "llama-next", "llama-fm", "strata", "strata-q4", "llama-vulkan", "fake")], [True, True, True, False, False, False, False])

    def test_the_family_of_the_written_engines_is_frozen_at_its_release(self):
        """Its patches are overgear's own, written against the model interface of that release: the pin of its script is the commit that they were made on, and no other family is frozen."""
        self.assertEqual([trees.is_frozen(name) for name in trees._families({"XDG_CACHE_HOME": "/x/cache", "HOME": "/h"})], [False, False, True, False, False, False])
        with mock.patch.object(trees, "FAMILIES", trees._families({"XDG_CACHE_HOME": "/x/cache", "HOME": "/h"})):
            self.assertEqual(trees.pin("llama-fm"), "3ea58b123c87a5a9f414fd9cd7476092655e6b8f")
            self.assertIn(trees.pin("llama-fm"), (REPO / "scripts/llama-fm-patches/README.md").read_text(encoding="utf-8"), "the README says which commit the patches are for")


class LabRootTest(unittest.TestCase):
    def test_lab_root_is_under_the_campaign_root(self):
        env = {"XDG_CACHE_HOME": "/x/cache", "HOME": "/h"}
        self.assertEqual(paths.lab_root(env), "/x/cache/firemine/overgear/lab")
        self.assertEqual(paths.lab_root({"HOME": "/h"}), "/h/.cache/firemine/overgear/lab")
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": "/p/cache"}):
            self.assertEqual(paths.lab_root(), "/p/cache/firemine/overgear/lab")


if __name__ == "__main__":
    unittest.main()
