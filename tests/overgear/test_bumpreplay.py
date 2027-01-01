"""overgear.bumpreplay: the patches on the new commit, and the port jobs of those that conflict."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import unittest
from unittest import mock

from overgear import batch, bump, bumpfile, bumpfinal, bumpreplay, code, scout, trees

from .bumpbase import AUTHOR, GIT_ENV, LATIN, LINES, LONG_SUBJECT, OTHER, PortBase, ReplayBase, THIRD, VULKAN, digest, git, headers, read, with_line, write
from .test_scout import TABLE


class ReplayTest(ReplayBase):
    def test_a_clean_patch_is_replayed_and_written(self):
        """Upstream put three lines above the first patch's line: it applies at another place (a shifted line is no conflict), and its file is the patch as the
        replay committed it, with the author, the date, the subject and the message of the original."""
        self.three_patches()
        self.moves_on("b101", {OTHER: "top 1\ntop 2\ntop 3\n" + LINES})
        self.moves_on("b102", {THIRD: with_line(LINES, 1, "a first line that upstream changed")})
        originals = {name: digest(os.path.join(self.patch_dir, name)) for name in (self.a, self.b, self.c)}
        bump_id = self.new(to="b102")
        data = bumpfile.load(bump_id)
        self.assertEqual(data["state"], "replayed")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "clean"), (self.c, "clean")])
        self.assertEqual(self.written(bump_id), [self.a, self.b, self.c])
        directory = os.path.join(bumpfile.bump_dir(bump_id), "patches")
        for number, name in enumerate((self.a, self.b, self.c), 1):
            with self.subTest(name):
                old, new = headers(read(self.patch_dir, name)), headers(read(directory, name))
                self.assertEqual((new["From"], new["Date"], new["message"]), (old["From"], old["Date"], old["message"]))
                self.assertTrue(old["Subject"].startswith(f"[PATCH {number}/3] "), old)  # the original has the counts of a series that is stale
                self.assertTrue(new["Subject"].startswith("[PATCH] "), new)
                self.assertEqual(new["Subject"][len("[PATCH] "):], old["Subject"][len(f"[PATCH {number}/3] "):])
                self.assertEqual(digest(os.path.join(self.patch_dir, name)), originals[name])  # the patches of firemine are never written
        self.assertEqual(headers(read(directory, self.a))["From"], AUTHOR)
        self.assertEqual(headers(read(directory, self.a))["Subject"], "[PATCH] " + LONG_SUBJECT)  # a folded subject is the same subject
        self.assertIn("Why this patch exists", headers(read(directory, self.a))["message"])
        self.assertEqual(headers(read(directory, self.c))["From"], "Claude <noreply@anthropic.com>")
        # What is written is what the build script would apply to the new commit, one on top of the other.
        tree = self.target("b102")
        for name in (self.a, self.b, self.c):
            self.assertTrue(self.applies(tree, os.path.join(directory, name)), name)
        info = trees.make_tree("llama", os.path.join(self.lab, "again"), [self.a, self.b, self.c], pin=data["pin_to"], source=scout.mirror_path("llama"), patch_dir=directory)
        self.addCleanup(trees.remove_tree, info["dest"])
        self.assertEqual(read(info["dest"], OTHER).splitlines()[7], "line 5 by firemine")  # line 5, three lines further down
        self.assertEqual(read(info["dest"], VULKAN).splitlines()[9], "line 10 by firemine")
        self.assertEqual(read(info["dest"], THIRD).splitlines()[19], "line 20 by firemine")

    def test_a_patch_with_bytes_that_are_not_utf8_is_replayed_as_it_was(self):
        self.commit("a file of another encoding", {LATIN: b"caf\xe9 one\ncaf\xe9 two\ncaf\xe9 three\ncaf\xe9 four\ncaf\xe9 five\n"})
        git(self.patch_repo, "pull", "-q")
        self.make_patch(self.a, {LATIN: b"caf\xe9 one\ncaf\xe9 two\ncaf\xe9 three\ncaf\xe9 FOUR by firemine\ncaf\xe9 five\n"}, "latin: the fourth")
        self.moves_on("b101", {"README.md": "newer\n"})
        bump_id = self.new(to="b101")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean")])
        with open(os.path.join(bumpfile.bump_dir(bump_id), "patches", self.a), "rb") as handle:
            self.assertIn(b"-caf\xe9 four\n", handle.read())
        self.assertTrue(self.applies(self.target("b101"), os.path.join(bumpfile.bump_dir(bump_id), "patches", self.a)))

    def test_a_patch_upstream_has_is_dropped(self):
        """Upstream made the second patch's change itself (the same hunk): the patch does not apply, it applies in reverse. The one after it is replayed."""
        self.three_patches()
        self.moves_on("b101", {VULKAN: with_line(LINES, 10, "line 10 by firemine")}, "upstream has the second patch's change")
        bump_id = self.new(to="b101")
        data = bumpfile.load(bump_id)
        self.assertEqual(data["state"], "replayed")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "upstream"), (self.c, "clean")])
        self.assertEqual(self.written(bump_id), [self.a, self.c])
        self.assertIn("applies in reverse", data["patches"][1]["why"])
        self.assertTrue(self.applies(self.target("b101"), os.path.join(bumpfile.bump_dir(bump_id), "patches", self.c)))

    def test_a_conflict_stops_the_replay(self):
        """The second patch changes line 10 of a file and carries three lines of context on each side. Upstream changed line 8, a line of that context: git
        applies it with `-C1`, and `patch` with a fuzz, but the build scripts apply with git's full context, so it is a conflict, and nothing after it is tried."""
        self.three_patches()
        self.upstream_changes_the_context_of_the_second()
        bump_id = self.new(to="b101")
        data = bumpfile.load(bump_id)
        self.assertEqual(data["state"], "conflict")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "conflict"), (self.c, "pending")])  # the third would apply, and is not tried
        self.assertEqual(self.written(bump_id), [self.a])
        self.assertIn(VULKAN, data["patches"][1]["why"])
        self.assertIn("does not apply", data["patches"][1]["why"])
        original = os.path.join(self.patch_dir, self.b)
        tree = self.target("b101")
        self.assertFalse(self.applies(tree, original))
        self.assertTrue(self.applies(tree, original, "-C1"), "the test means to show a patch that only a fuzz applies")
        self.assertTrue(self.applies(tree, os.path.join(self.patch_dir, self.c)))
        # Said again, with the same answer and nothing changed.
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "conflict")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "conflict"), (self.c, "pending")])

    def test_a_patch_upstream_has_in_part_is_a_conflict(self):
        """The patch has two hunks and upstream made the first only: it does not apply and it does not apply in reverse."""
        self.make_patch(self.a, {OTHER: with_line(with_line(read(self.patch_repo, OTHER), 5, "line 5 by firemine"), 25, "line 25 by firemine")}, "other: two hunks")
        self.moves_on("b101", {OTHER: with_line(LINES, 5, "line 5 by firemine")}, "upstream has the first hunk")
        bump_id = self.new(to="b101")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "conflict")])
        self.assertEqual(bumpfile.load(bump_id)["state"], "conflict")
        self.assertEqual(self.written(bump_id), [])
        tree = self.target("b101")
        self.assertFalse(subprocess.run(["git", "-C", tree, "apply", "--check", "-R", os.path.join(self.patch_dir, self.a)], capture_output=True, env=GIT_ENV).returncode == 0)

    def test_a_patch_that_depends_on_an_earlier_one_is_tried_on_the_earlier_one_replayed(self):
        """The second patch changes the line the first one changed: it applies only on top of it."""
        self.make_patch(self.a, {OTHER: self.patch_text(OTHER, 5, "line 5 by firemine")}, "other: the first")
        self.make_patch(self.b, {OTHER: self.patch_text(OTHER, 5, "line 5 by firemine, then again")}, "other: the second, on the first")
        self.assertFalse(self.applies(self.target("b99", "base"), os.path.join(self.patch_dir, self.b)))
        self.moves_on("b101", {OTHER: "top\n" + LINES})
        bump_id = self.new(to="b101")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "clean")])

    def test_replay_continues_where_it_stopped(self):
        """A replay that dies after it committed a patch and before it wrote the record: the next one finds the tree ahead of the record, makes it again from the
        patches written and does not take the committed patch for a patch upstream has."""
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        real, calls = bumpreplay._export, []

        def killed(*args):
            calls.append(args)
            if len(calls) == 2:
                raise KeyboardInterrupt("killed after the commit of the second patch")
            return real(*args)

        with mock.patch.object(bumpreplay, "_export", killed), self.assertRaises(KeyboardInterrupt):
            self.new(to="b101")
        self.assertEqual(self.patches_of("p1"), [(self.a, "clean"), (self.b, "pending"), (self.c, "pending")])
        self.assertEqual(bumpreplay.replay("p1", note=self.notes.append), "replayed")
        self.assertEqual(self.patches_of("p1"), [(self.a, "clean"), (self.b, "clean"), (self.c, "clean")])
        self.assertEqual(self.written("p1"), [self.a, self.b, self.c])
        tree = self.target("b101")
        for name in (self.a, self.b, self.c):
            self.assertTrue(self.applies(tree, os.path.join(bumpfile.bump_dir("p1"), "patches", name)), name)
        replay = os.path.join(bumpfile.bump_dir("p1"), "replay")
        self.assertEqual(git(replay, "rev-list", "--count", f"{self.sha_of('b101')}..HEAD").strip(), "4")  # the base, and one for each patch
        self.assertEqual(git(replay, "status", "--porcelain"), "")

    def test_replay_goes_on_after_a_conflict_was_settled_on_the_same_tree(self):
        """Once the conflict's status is `upstream` (a port that came to nothing) the next replay goes on from the third patch, on the tree it has."""
        self.three_patches()
        self.upstream_changes_the_context_of_the_second()
        bump_id = self.new(to="b101")
        self.assertEqual(bumpfile.load(bump_id)["state"], "conflict")
        replay = os.path.join(bumpfile.bump_dir(bump_id), "replay")
        head = git(replay, "rev-parse", "HEAD").strip()
        data = bumpfile.load(bump_id)
        data["patches"][1]["status"] = "upstream"
        bumpfile.save(data)
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "upstream"), (self.c, "clean")])
        self.assertEqual(git(replay, "rev-list", "--count", f"{head}..HEAD").strip(), "1")  # on top of the commit it left, not a tree made again
        git(replay, "merge-base", "--is-ancestor", head, "HEAD")

    def test_replay_makes_the_tree_again_from_the_patches_written_and_a_later_patch_follows_a_ported_one(self):
        """The third patch changes line 12, whose context holds line 10, the line the second changes: it applies only when the second is in the tree. The second
        conflicts, and a port of it is a file of `patches/` with the status `ported`: the tree that is made again holds the first patch and the port."""
        self.make_patch(self.a, {OTHER: self.patch_text(OTHER, 5, "line 5 by firemine")}, "other: the first")
        self.make_patch(self.b, {VULKAN: self.patch_text(VULKAN, 10, "line 10 by firemine")}, "vulkan: the second")
        self.make_patch(self.c, {VULKAN: self.patch_text(VULKAN, 12, "line 12 by firemine")}, "vulkan: the third, on the second")
        self.upstream_changes_the_context_of_the_second()
        bump_id = self.new(to="b101")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "conflict"), (self.c, "pending")])
        directory = os.path.join(bumpfile.bump_dir(bump_id), "patches")
        with open(os.path.join(directory, self.b), "w", encoding="utf-8") as handle:  # what the port leaves: the second patch with the context upstream changed
            handle.write(read(self.patch_dir, self.b).replace("\n line 8\n", "\n line 8 changed upstream\n"))
        data = bumpfile.load(bump_id)
        data["patches"][1]["status"] = "ported"
        bumpfile.save(data)
        trees.remove_tree(os.path.join(bumpfile.bump_dir(bump_id), "replay"))
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "ported"), (self.c, "clean")])
        info = trees.make_tree("llama", os.path.join(self.lab, "again"), [self.a, self.b, self.c], pin=data["pin_to"], source=scout.mirror_path("llama"), patch_dir=directory)
        self.addCleanup(trees.remove_tree, info["dest"])
        lines = read(info["dest"], VULKAN).splitlines()
        self.assertEqual((lines[7], lines[9], lines[11]), ("line 8 changed upstream", "line 10 by firemine", "line 12 by firemine"))

    def test_a_tree_that_was_deleted_by_hand_is_made_again(self):
        """`rm -rf <dossier>/replay`, the natural cleanup, leaves the tree registered in the mirror: git refuses a new worktree at that path until the registration
        is pruned, so the replay prunes it first."""
        self.three_patches()
        self.upstream_changes_the_context_of_the_second()
        bump_id = self.new(to="b101")
        self.assertEqual(bumpfile.load(bump_id)["state"], "conflict")
        replay = os.path.join(bumpfile.bump_dir(bump_id), "replay")
        shutil.rmtree(replay)
        data = bumpfile.load(bump_id)
        data["patches"][1]["status"] = "upstream"
        bumpfile.save(data)
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "upstream"), (self.c, "clean")])
        self.assertEqual(git(replay, "rev-list", "--count", f"{self.sha_of('b101')}..HEAD").strip(), "3")  # the base, and one for each patch that applies
        self.assertEqual(git(replay, "status", "--porcelain"), "")

    def test_a_tree_with_uncommitted_work_is_made_again(self):
        self.three_patches()
        self.upstream_changes_the_context_of_the_second()
        bump_id = self.new(to="b101")
        replay = os.path.join(bumpfile.bump_dir(bump_id), "replay")
        write(replay, THIRD, "junk that a replay that was killed in the middle of a patch could leave\n")
        data = bumpfile.load(bump_id)
        data["patches"][1]["status"] = "upstream"
        bumpfile.save(data)
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")
        directory = os.path.join(bumpfile.bump_dir(bump_id), "patches")
        self.assertEqual(self.written(bump_id), [self.a, self.c])
        for name in self.written(bump_id):
            self.assertNotIn("junk", read(directory, name))
        self.assertTrue(self.applies(self.target("b101"), os.path.join(directory, self.c)))
        self.assertEqual(git(os.path.join(bumpfile.bump_dir(bump_id), "replay"), "status", "--porcelain"), "")

    def test_a_replayed_bump_is_replayed_again_with_no_change(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        bump_id = self.new(to="b101")
        trees.remove_tree(os.path.join(bumpfile.bump_dir(bump_id), "replay"))
        before = {name: digest(os.path.join(bumpfile.bump_dir(bump_id), "patches", name)) for name in self.written(bump_id)}
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")
        self.assertFalse(os.path.exists(os.path.join(bumpfile.bump_dir(bump_id), "replay")))  # nothing is left to replay: no tree is made
        self.assertEqual(before, {name: digest(os.path.join(bumpfile.bump_dir(bump_id), "patches", name)) for name in self.written(bump_id)})

    def test_a_family_with_no_patch_is_replayed_at_once(self):
        self.moves_on("b101", {"README.md": "newer\n"})
        bump_id = self.new()
        self.assertEqual((bumpfile.load(bump_id)["state"], bumpfile.load(bump_id)["patches"]), ("replayed", []))

    def test_a_patch_that_is_no_format_patch_file_is_refused_with_the_tree_left_as_it_was(self):
        with open(os.path.join(self.patch_dir, "0001-no-header.patch"), "w", encoding="utf-8") as handle:
            handle.write("--- a/src/other.cpp\n+++ b/src/other.cpp\n@@ -2,7 +2,7 @@\n line 2\n line 3\n line 4\n-line 5\n+line five\n line 6\n line 7\n line 8\n")
        self.moves_on("b101", {"README.md": "newer\n"})
        with self.assertRaisesRegex(bumpfile.BumpError, "0001-no-header.patch is not the output of git format-patch"):
            self.new(to="b101")
        replay = os.path.join(bumpfile.bump_dir("p1"), "replay")
        self.assertEqual(git(replay, "status", "--porcelain"), "")
        self.assertFalse(os.path.exists(os.path.join(git(replay, "rev-parse", "--absolute-git-dir").strip(), "rebase-apply")))
        self.assertEqual(self.patches_of("p1"), [("0001-no-header.patch", "pending")])


class PortJobTest(PortBase):
    def test_a_conflict_makes_a_port_job_on_the_replayed_base(self):
        bump_id = self.first_conflict()
        data = bumpfile.load(bump_id)
        job_id = bumpreplay.port_job(bump_id)
        job = code.load(job_id)
        self.assertEqual((job["kind"], job["family"], job["flavour"], job["state"], job["driverless"]), ("port", "llama", "vulkan", "new", False))
        self.assertEqual(job["label"], f"bump-{bump_id}-{self.b}")
        self.assertTrue(job["goal"].startswith(f"Port firemine's patch {self.b} (vulkan: the second) to llama b101 ({data['pin_to'][:12]})"), job["goal"])
        self.assertEqual(job["checks"], [dict(code._checks.validate(check)) for check in TABLE["checks"]])
        self.assertEqual(job["files_hint"], [VULKAN])
        # The base: the new commit and the patch before this one, with the same file as the dossier has it; not the pin, not the launcher's checkout.
        tree = job["tree"]
        self.assertEqual((tree["pin"], tree["source"], tree["patch_dir"]), (data["pin_to"], scout.mirror_path("llama"), os.path.join(bumpfile.bump_dir(bump_id), "patches")))
        self.assertEqual([patch["name"] for patch in tree["patches"]], [self.a])
        self.assertEqual([patch["sha256"] for patch in tree["patches"]], [digest(os.path.join(bumpfile.bump_dir(bump_id), "patches", self.a))])
        self.assertEqual(self.job_tree_text(job_id, OTHER).splitlines()[4], "line 5 by firemine")
        self.assertEqual(self.job_tree_text(job_id, VULKAN).splitlines()[7], "line 8 changed upstream")
        self.assertEqual(self.job_tree_text(job_id, VULKAN).splitlines()[9], "line 10")  # the hunk that conflicts is not in the tree
        with open(os.path.join(code.job_dir(job_id), "CHANGE.patch"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), read(self.patch_dir, self.b))  # the change is firemine's patch as the family has it
        # The record: the patch has its job, and the bump lists it.
        self.assertEqual(self.entry(bump_id, self.b)["job"], job_id)
        self.assertEqual(bumpfile.load(bump_id)["jobs"], [job_id])
        self.assertEqual(bumpfile.load(bump_id)["state"], "conflict")
        self.assertIn(f"| {self.b} | conflict | {job_id} |", read(bumpfile.bump_dir(bump_id), "BUMP.md"))
        with self.assertRaisesRegex(bumpfile.BumpError, f"{self.b} has the job {job_id} already"):
            bumpreplay.port_job(bump_id)

    def test_a_port_job_is_refused_without_a_conflict_and_leaves_nothing(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        bump_id = self.new(to="b101")
        with self.assertRaisesRegex(bumpfile.BumpError, "has no patch in conflict"):
            bumpreplay.port_job(bump_id)
        self.assertFalse(os.path.exists(code.code_root()))
        self.assertEqual(bumpfile.load(bump_id)["jobs"], [])

    def test_the_task_of_a_bump_job_says_what_the_base_is(self):
        """The port task says that the commit is a newer one and the patches are those before this one; a port job made on the pin does not say it."""
        bump_id = self.first_conflict()
        job_id = bumpreplay.port_job(bump_id)
        with open(os.path.join(code.job_dir(job_id), "TASK.md"), encoding="utf-8") as handle:
            task = handle.read()
        self.assertIn(f"a newer upstream commit ({bumpfile.load(bump_id)['pin_to'][:12]}) that a pin bump is moving to", task)
        self.assertIn("the change you port is the next one", task)
        self.assertIn(f"Port firemine's patch {self.b}", task)
        self.assertIn("a newer upstream commit", code._task(code.load(job_id), "fix", 2, failure="the build failed"))  # the task of a later attempt says it too
        plain = code.new(kind="port", family="llama", flavour="vulkan", patches=[], goal="port a change", checks=TABLE["checks"], files_hint=[],
                         change=read(self.patch_dir, self.c))
        self.assertEqual(plain["tree"]["pin"], bumpfile.load(bump_id)["pin_from"])
        for template in ("port", "fix"):
            self.assertNotIn("pin bump", code._task(plain, template, 1, failure="the build failed"))

    def test_driver_local_gives_the_jobs_the_brain_only(self):
        """`driver="local"` is the job's whole order, and the batch gives Claude no attempt: the way `scout make --driver local` does."""
        bump_id = self.first_conflict()
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], driver="local", note=self.notes.append), "replayed")
        job_id = self.entry(bump_id, self.b)["job"]
        self.assertEqual(code.load(job_id)["drivers"], ["local"])
        found = batch.Batch.open(self.entry(bump_id, self.b)["batch"]).read()
        self.assertEqual((found["codes"], found["claude_cap"], found["speed"]), ([job_id], 0, []))

    def test_driver_claude_gives_the_batch_the_attempts_one_job_may_make(self):
        bump_id = self.first_conflict()
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        bumpfinal.run(bump_id, [self.MODEL], driver="claude", note=self.notes.append)
        self.assertEqual(code.load(self.entry(bump_id, self.b)["job"])["drivers"], ["claude"])
        self.assertEqual(batch.Batch.open(self.entry(bump_id, self.b)["batch"]).read()["claude_cap"], 3)

    def test_without_a_driver_the_configuration_decides(self):
        bump_id = self.first_conflict()
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        self.assertEqual(bumpfinal.run(bump_id, [self.MODEL], note=self.notes.append), "replayed")
        job_id = self.entry(bump_id, self.b)["job"]
        self.assertIsNone(code.load(job_id)["drivers"])
        self.assertEqual(batch.Batch.open(self.entry(bump_id, self.b)["batch"]).read()["claude_cap"], 2)


class TakePortTest(PortBase):
    def settle(self, bump_id, outcome):
        job_id = bumpreplay.port_job(bump_id)
        outcome(code.load(job_id))
        return job_id

    def test_a_passed_port_becomes_the_patch_file(self):
        bump_id = self.first_conflict()
        job_id = self.settle(bump_id, self.passes(VULKAN, self.ported_second()))
        self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "replaying")
        data = bumpfile.load(bump_id)
        entry = self.entry(bump_id, self.b)
        self.assertEqual((entry["status"], entry["job"], data["state"], data["why"]), ("ported", job_id, "replaying", None))
        self.assertIn(f"ported by job {job_id}", entry["why"])
        self.assertIn(VULKAN, entry["why"])  # what the conflict was
        self.assertEqual(self.written(bump_id), [self.a, self.b])
        # The file keeps the original's header and message, and its diff is the port's: it applies on the new commit after the patch before it, not before.
        original, written = read(self.patch_dir, self.b), read(os.path.join(bumpfile.bump_dir(bump_id), "patches"), self.b)
        for key in ("From", "Date", "message"):
            self.assertEqual(headers(written)[key], headers(original)[key], key)
        self.assertEqual(headers(written)["Subject"], "[PATCH] vulkan: the second")  # without the counts
        self.assertNotIn("/3]", written)
        self.assertIn("+line 10 by firemine\n", written)
        tree = self.replayed_tree(bump_id, [self.a, self.b])
        self.assertEqual(read(tree, VULKAN).splitlines()[7:10], ["line 8 changed upstream", "line 9", "line 10 by firemine"])
        target = self.target("b101")
        self.assertFalse(self.applies(target, os.path.join(self.patch_dir, self.b)))  # firemine's patch does not apply on the new commit
        self.assertTrue(self.applies(target, os.path.join(bumpfile.bump_dir(bump_id), "patches", self.b)))  # the port does
        # The scratch tree holds the port as a commit of the original's author, on the tree it had.
        replay = os.path.join(bumpfile.bump_dir(bump_id), "replay")
        self.assertEqual(git(replay, "rev-list", "--count", f"{self.sha_of('b101')}..HEAD").strip(), "3")
        self.assertEqual(git(replay, "log", "-1", "--format=%an <%ae>%n%s").splitlines(), [AUTHOR, "vulkan: the second"])
        self.assertEqual(git(replay, "status", "--porcelain"), "")
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")  # the third goes on, on the same tree
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "ported"), (self.c, "clean")])
        self.assertEqual(git(replay, "rev-list", "--count", f"{self.sha_of('b101')}..HEAD").strip(), "4")

    def test_a_port_that_touches_a_file_with_crlf_line_ends_is_taken(self):
        """Strata has such files (`rope_yarn_math.hpp`): the port was built and had passed its checks, and `git am` found no context for a diff that had lost its carriage returns, which failed the whole bump."""
        header, lines = "src/crlf.h", b"".join(b"row %d\r\n" % number for number in range(1, 11))
        ours = lines.replace(b"row 5\r\n", b"row 5 by firemine\r\n")
        self.make_patch(self.a, {header: lines}, "other: a header with CRLF")
        self.make_patch(self.b, {VULKAN: self.patch_text(VULKAN, 10, "line 10 by firemine"), header: ours}, "vulkan: the second")
        self.upstream_changes_the_context_of_the_second()
        bump_id = self.new(to="b101")

        def ported(job):
            write(job["tree"]["dest"], header, ours)
            self.passes(VULKAN, self.ported_second())(job)

        job_id = self.settle(bump_id, ported)
        self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "replaying", bumpfile.load(bump_id)["why"])
        self.assertEqual(self.entry(bump_id, self.b)["status"], "ported")
        with open(os.path.join(self.replayed_tree(bump_id, [self.a, self.b]), header), "rb") as handle:
            self.assertEqual(handle.read(), ours)

    def test_a_port_with_no_change_drops_the_patch(self):
        """Review Focus 2: the driver found that the new commit has the change and left the tree as it was: `upstream`, no file, and the note is the evidence."""
        bump_id = self.first_conflict()
        job_id = self.settle(bump_id, self.changes_nothing(note="Upstream moved this change into the vulkan helper: line 8 and line 10 are as the patch wants."))
        self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "replaying")
        entry = self.entry(bump_id, self.b)
        self.assertEqual(entry["status"], "upstream")
        self.assertIn(f"the port job {job_id} ended with no change", entry["why"])
        self.assertIn("the driver's note: Upstream moved this change into the vulkan helper", entry["why"])
        self.assertEqual(self.written(bump_id), [self.a])
        self.assertEqual(bumpfile.load(bump_id)["state"], "replaying")
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "upstream"), (self.c, "clean")])
        self.assertEqual(self.written(bump_id), [self.a, self.c])

    def test_a_port_with_no_change_and_no_evidence_is_not_dropped(self):
        """A tree equal to its base is also what a crashed session leaves: with every hunk of the patch rejected (`new` applied none), a session that exited with an error, one that
        ended with no exit code, one that left no note or an empty one, and one whose result is unreadable all leave the patch a conflict and fail the bump, with the reason."""
        note = "Upstream moved this change into the vulkan helper."
        self.conflicting_upstream()
        for label, outcome, why in (("an error exit", self.changes_nothing(note=note, exit_code=1), "ended with the exit code 1"),
                                    ("a crash of the brain", self.changes_nothing(exit_code=1), "ended with the exit code 1"),
                                    ("no exit code", self.changes_nothing(note=note, exit_code=None), "ended with no exit code"),
                                    ("no note", self.changes_nothing(), "left no note (OVERGEAR_DONE.md) or an empty one"),
                                    ("an empty note", self.changes_nothing(note="  \n"), "left no note (OVERGEAR_DONE.md) or an empty one")):
            with self.subTest(label):
                bump_id = self.new(to="b101")
                job_id = self.settle(bump_id, outcome)
                self.assertEqual(code.load(job_id)["tree"]["patches"][0]["name"], self.a)
                self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "failed")
                data = bumpfile.load(bump_id)
                self.assertEqual((data["state"], self.entry(bump_id, self.b)["status"]), ("failed", "conflict"))
                self.assertIn(f"the port job {job_id} of {self.b} ended with no change and a tree equal to its base, and nothing says that the new commit has the change", data["why"])
                self.assertIn(f"the session of attempt 1 {why}", data["why"])
                self.assertIn("the patch is not dropped", data["why"])
                self.assertEqual(self.written(bump_id), [self.a])
        bump_id = self.new(to="b101")
        job_id = self.settle(bump_id, self.changes_nothing(note=note))
        os.unlink(os.path.join(code.job_dir(job_id), "attempts", "1", "result.json"))
        self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "failed")
        self.assertIn("left no readable result", bumpfile.load(bump_id)["why"])

    def test_a_crashed_session_does_not_drop_a_patch_whose_hunks_were_all_rejected(self):
        """The case that matters: the whole patch is rejected (nothing of it applied), every attempt of the job crashed with exit code 1 and wrote no note, and the tree is its base.
        Before the evidence was asked for, this dropped the patch as `upstream`, and `adopt` would have removed a patch file that upstream does not have."""
        bump_id = self.first_conflict()
        job_id = bumpreplay.port_job(bump_id)
        job = code.load(job_id)
        self.assertEqual(trees.diff(job["tree"]["dest"], job["tree"]["base_commit"]), "")  # nothing of the patch applied: the tree is its base before any session runs
        for n in (1, 2, 3):
            directory = os.path.join(code.job_dir(job_id), "attempts", str(n))
            os.makedirs(directory)
            write(directory, "result.json", json.dumps({"n": n, "driver": "local", "exit": 1, "outcome": "failed", "why": "no change"}))
            job["attempts"].append({"n": n, "driver": "local", "outcome": "failed", "why": "no change"})
        code.set_state(job, "failed", "no driver has attempts left; the last attempt: no change")
        self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "failed")
        self.assertEqual((bumpfile.load(bump_id)["state"], self.entry(bump_id, self.b)["status"], self.written(bump_id)), ("failed", "conflict", [self.a]))

    def test_the_goal_keeps_the_hunks_that_are_still_needed_when_upstream_has_the_change_in_part(self):
        goal = code.load(bumpreplay.port_job(self.first_conflict()))["goal"]
        for words in ("If the new commit already has the whole change", "and say in the note you end with where the new commit has the change",
                      "(a tree equal to its base with no note is no answer, and the bump fails)", "If the new commit has the change only in part, keep every hunk that is still needed",
                      "undo a hunk only when the new commit has it", "If the hunks that applied are all that is still needed",
                      "leave the tree as the task gave it to you, change nothing, and say in the note you end with where the new commit has the rest",
                      "the bump takes the hunks that applied as the patch"):
            self.assertIn(words, goal)

    def partly_upstream(self):
        """The patch has two hunks (line 5 and line 25 of one file) and upstream made the first only: the second applies as it is, so `new` applies it to the job's tree."""
        self.make_patch(self.a, {OTHER: with_line(with_line(read(self.patch_repo, OTHER), 5, "line 5 by firemine"), 25, "line 25 by firemine")}, "other: two hunks",
                        body="Why the two hunks go together.")
        self.moves_on("b101", {OTHER: with_line(LINES, 5, "line 5 by firemine")}, "upstream has the first hunk")

    def test_a_patch_upstream_has_in_part_is_dropped_only_when_the_tree_is_its_base_and_ported_from_the_hunks_that_applied_when_it_is_not(self):
        """The tree of a job that ended with no change is either its base (the session undid the hunks `new` applied: upstream has the whole change, so the patch is `upstream`) or
        what `new` applied (the session kept the hunks that applied and changed nothing else: upstream has the rest, so those hunks are the port). Either way only on evidence: the
        last session ended with the exit code 0 and left a note. Without it the same trees are what a crashed or idle session leaves, and the bump fails."""
        note = "The new commit has the first hunk at line 5 already: the hunk at line 25 is all that is left."
        self.partly_upstream()
        for label, outcome, state, status, why in (
                ("kept, with a note", self.changes_nothing(note=note), "replaying", "ported", None),
                ("kept, with no note", self.changes_nothing(), "failed", "conflict", "is failed"),
                ("kept, an error exit", self.changes_nothing(note=note, exit_code=1), "failed", "conflict", "is failed"),
                ("kept, no exit code", self.changes_nothing(note=note, exit_code=None), "failed", "conflict", "is failed"),
                ("undone, with a note", self.changes_nothing(undo=True, note="The new commit has the second hunk too."), "replaying", "upstream", None),
                ("undone, with no note", self.changes_nothing(undo=True), "failed", "conflict", "ended with no change and a tree equal to its base, and nothing says")):
            with self.subTest(label):
                bump_id = self.new(to="b101")
                self.assertEqual(self.patches_of(bump_id), [(self.a, "conflict")])
                job_id = self.settle(bump_id, outcome)
                undone = "undone" in label
                self.assertEqual(self.job_tree_text(job_id, OTHER).splitlines()[24], "line 25" if undone else "line 25 by firemine")
                self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), state)
                self.assertEqual(self.entry(bump_id, self.a)["status"], status)
                if why:
                    self.assertIn(why, bumpfile.load(bump_id)["why"])
                    self.assertEqual(self.written(bump_id), [])
                elif status == "upstream":
                    self.assertEqual(self.written(bump_id), [])
                    self.assertIn("the driver's note: The new commit has the second hunk too.", self.entry(bump_id, self.a)["why"])
                else:
                    self.assertEqual(self.written(bump_id), [self.a])
                    reason = self.entry(bump_id, self.a)["why"]
                    self.assertTrue(reason.startswith(f"ported by job {job_id} from the hunks of the patch that applied (it did not apply whole: "), reason)
                    self.assertIn(f"the job ended with no change, so the new commit has the rest (the driver's note: {note})", reason)

    def test_the_hunks_that_applied_are_the_patch_when_upstream_has_the_rest(self):
        """The file is firemine's patch as the job's tree has it: the hunk that applied (line 25) and not the one upstream has (line 5), with the original's author, date and message;
        the next patches follow on the scratch tree that holds it, and the final change carries it."""
        self.partly_upstream()
        bump_id = self.new(to="b101")
        job_id = self.settle(bump_id, self.changes_nothing(note="Line 5 is upstream's already."))
        self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "replaying")
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["why"]), ("replaying", None))
        original, written = read(self.patch_dir, self.a), read(os.path.join(bumpfile.bump_dir(bump_id), "patches"), self.a)
        for key in ("From", "Date", "message"):
            self.assertEqual(headers(written)[key], headers(original)[key], key)
        self.assertEqual((headers(written)["Subject"], headers(written)["message"]), ("[PATCH] other: two hunks", "Why the two hunks go together."))
        self.assertIn("+line 25 by firemine\n", written)
        self.assertNotIn("line 5 by firemine", written)
        self.assertTrue(self.applies(self.target("b101"), os.path.join(bumpfile.bump_dir(bump_id), "patches", self.a)))
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "ported")])
        replay = os.path.join(bumpfile.bump_dir(bump_id), "replay")
        self.assertEqual(git(replay, "rev-list", "--count", f"{self.sha_of('b101')}..HEAD").strip(), "2")
        lines = read(replay, OTHER).splitlines()
        self.assertEqual((lines[4], lines[24]), ("line 5 by firemine", "line 25 by firemine"))  # upstream's line 5 and the port's line 25
        self.assertEqual(git(replay, "log", "-1", "--format=%an <%ae>%n%s").splitlines(), [AUTHOR, "other: two hunks"])

    def test_a_failed_port_fails_the_bump(self):
        self.conflicting_upstream()
        for state, why in (("failed", "no driver has attempts left; the last attempt: the build failed"), ("refused", "the base variant is not there to try the checks on: the build failed"),
                           ("escaped", "a session changed files outside its tree (firemine changed: x)")):
            with self.subTest(state):
                bump_id = self.new(to="b101")
                job_id = self.settle(bump_id, self.ends(state, why))
                self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "failed")
                data = bumpfile.load(bump_id)
                self.assertEqual(data["state"], "failed")
                self.assertEqual(data["why"], f"the port job {job_id} of {self.b} is {state}: {why}")
                self.assertEqual(self.entry(bump_id, self.b)["status"], "conflict")
                self.assertEqual(self.written(bump_id), [self.a])
                self.assertIn("State: failed.", read(bumpfile.bump_dir(bump_id), "BUMP.md"))
                with self.assertRaisesRegex(bumpfile.BumpError, "is failed"):
                    bumpreplay.replay(bump_id, note=self.notes.append)
                with self.assertRaisesRegex(bumpfile.BumpError, "is failed"):
                    bumpreplay.port_job(bump_id)
                with self.assertRaisesRegex(bumpfile.BumpError, "is failed"):
                    bumpreplay.take_port(bump_id, job_id, note=self.notes.append)

    def test_a_job_that_failed_with_no_change_and_a_tree_that_is_gone_fails_the_bump(self):
        bump_id = self.first_conflict()
        job_id = self.settle(bump_id, self.changes_nothing())
        trees.remove_tree(code.load(job_id)["tree"]["dest"])
        self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "failed")
        self.assertIn(f"the port job {job_id} of {self.b} is failed", bumpfile.load(bump_id)["why"])

    def test_a_job_with_no_verdict_the_wrong_job_and_another_base_are_refused_and_change_nothing(self):
        bump_id = self.first_conflict()
        job_id = bumpreplay.port_job(bump_id)
        before = bumpfile.load(bump_id)
        for state in ("new", "ready", "built"):
            with self.subTest(state):
                job = code.load(job_id)
                code.set_state(job, state)
                with self.assertRaisesRegex(bumpfile.BumpError, f"job {job_id} is {state}: it has no verdict yet"):
                    bumpreplay.take_port(bump_id, job_id, note=self.notes.append)
        other = code.new(kind="port", family="llama", flavour="vulkan", patches=[], goal="port a change", checks=TABLE["checks"], files_hint=[],
                         change=read(self.patch_dir, self.c))["id"]
        with self.assertRaisesRegex(bumpfile.BumpError, f"{other} is not the job of {self.b}"):
            bumpreplay.take_port(bump_id, other, note=self.notes.append)
        data = bumpfile.load(bump_id)
        data["patches"][0]["name"] = "0000-renamed.patch"  # the bump's base is no longer the one the job was made on
        bumpfile.save(data)
        code.set_state(code.load(job_id), "passed")
        with self.assertRaisesRegex(bumpfile.BumpError, r"was made on the commit .*no command makes the job of a patch again.*so make the bump again \(`scripts/overgear bump new llama --to b101`\)"):
            bumpreplay.take_port(bump_id, job_id, note=self.notes.append)
        data["patches"][0]["name"] = before["patches"][0]["name"]
        bumpfile.save(data)
        self.assertEqual(bumpfile.load(bump_id)["patches"], before["patches"])

    def test_the_next_patch_is_tried_on_the_ported_text(self):
        """Review Focus 3. The third patch has line 10, which the second changes, in its context: it applies only on the port of the second, and a port job for it is
        made on the new commit, the first patch and the second's port, in that order."""
        self.dependent_patches()
        self.moves_on("b101", {VULKAN: with_line(with_line(LINES, 8, "line 8 changed upstream"), 14, "line 14 changed upstream")}, "upstream changes both contexts")
        bump_id = self.new(to="b101")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "conflict"), (self.c, "pending")])
        first = self.settle(bump_id, self.passes(VULKAN, with_line(with_line(with_line(LINES, 8, "line 8 changed upstream"), 14, "line 14 changed upstream"), 10, "line 10 by firemine")))
        self.assertEqual(bumpreplay.take_port(bump_id, first, note=self.notes.append), "replaying")
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "conflict")  # line 14 is context of the third one too
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "ported"), (self.c, "conflict")])
        second = bumpreplay.port_job(bump_id)
        job = code.load(second)
        self.assertEqual([patch["name"] for patch in job["tree"]["patches"]], [self.a, self.b])
        self.assertEqual([patch["sha256"] for patch in job["tree"]["patches"]],
                         [digest(os.path.join(bumpfile.bump_dir(bump_id), "patches", name)) for name in (self.a, self.b)])  # the port, not firemine's second patch
        lines = self.job_tree_text(second, VULKAN).splitlines()
        self.assertEqual((lines[7], lines[9], lines[13]), ("line 8 changed upstream", "line 10 by firemine", "line 14 changed upstream"))
        self.assertEqual(bumpfile.load(bump_id)["jobs"], [first, second])
        self.assertNotEqual(first, second)

    def test_a_patch_that_depends_on_a_ported_one_applies_on_it(self):
        """The same, when the third patch applies as it is on the second's port: the replay goes on and writes it."""
        self.dependent_patches()
        self.upstream_changes_the_context_of_the_second()
        bump_id = self.new(to="b101")
        job_id = self.settle(bump_id, self.passes(VULKAN, self.ported_second()))
        bumpreplay.take_port(bump_id, job_id, note=self.notes.append)
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "ported"), (self.c, "clean")])
        tree = self.replayed_tree(bump_id, [self.a, self.b, self.c])
        lines = read(tree, VULKAN).splitlines()
        self.assertEqual((lines[7], lines[9], lines[11]), ("line 8 changed upstream", "line 10 by firemine", "line 12 by firemine"))

    def test_a_port_that_does_not_apply_to_the_scratch_tree_fails_the_bump(self):
        """The port job passed and its diff is not for the tree the replay has (the scratch tree's last commit is not the tree the job was made on): `git am` refuses it, for real,
        the bump fails with the reason, and `git am --abort` leaves the scratch tree as it was: no half-applied mail, nothing uncommitted, the same commit."""
        bump_id = self.first_conflict()
        job_id = self.settle(bump_id, self.passes(VULKAN, self.ported_second()))
        replay = os.path.join(bumpfile.bump_dir(bump_id), "replay")
        write(replay, VULKAN, with_line(read(replay, VULKAN), 9, "line 9 by someone else"))  # line 9 is context of the port's hunk (line 10); the record's count of commits stays
        git(replay, "commit", "-q", "-a", "--amend", "--no-edit")
        head, text = git(replay, "rev-parse", "HEAD").strip(), read(replay, VULKAN)
        self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "failed")
        data = bumpfile.load(bump_id)
        self.assertEqual(data["state"], "failed")
        self.assertRegex(data["why"], rf"^the port of {re.escape(self.b)} \(job {job_id}\) passed, and it cannot be taken: {re.escape(self.b)} is not the output of git format-patch "
                                      r"\(or git could not commit it\): .*(patch does not apply|patch failed)")
        self.assertEqual(self.entry(bump_id, self.b)["status"], "conflict")
        self.assertEqual(self.written(bump_id), [self.a])
        self.assertEqual([name for name in os.listdir(bumpfile.bump_dir(bump_id)) if name.startswith(".port.")], [])  # the temporary file is gone
        git_dir = git(replay, "rev-parse", "--absolute-git-dir").strip()
        self.assertFalse(os.path.exists(os.path.join(git_dir, "rebase-apply")))  # `git am --abort` ran
        self.assertEqual((git(replay, "rev-parse", "HEAD").strip(), git(replay, "status", "--porcelain"), read(replay, VULKAN)), (head, "", text))

    def test_a_killed_take_is_made_again(self):
        """Killed after the port was committed on the scratch tree and before the record: the tree is ahead of the record, so it is made again and the port is taken
        once, not twice."""
        bump_id = self.first_conflict()
        job_id = self.settle(bump_id, self.passes(VULKAN, self.ported_second()))

        def killed(*args):
            raise KeyboardInterrupt("killed after the commit")

        with mock.patch.object(bumpreplay, "_export", killed), self.assertRaises(KeyboardInterrupt):
            bumpreplay.take_port(bump_id, job_id, note=self.notes.append)
        self.assertEqual(self.entry(bump_id, self.b)["status"], "conflict")
        self.assertEqual(bumpreplay.take_port(bump_id, job_id, note=self.notes.append), "replaying")
        self.assertEqual(bumpreplay.replay(bump_id, note=self.notes.append), "replayed")
        replay = os.path.join(bumpfile.bump_dir(bump_id), "replay")
        self.assertEqual(git(replay, "rev-list", "--count", f"{self.sha_of('b101')}..HEAD").strip(), "4")  # the base and each of the three patches once


class PatchEditedBeforePortTest(PortBase):
    def test_a_patch_edited_after_the_bump_was_made_is_not_ported_in_its_new_form_by_a_job_made_of_the_old(self):
        bump_id = self.first_conflict()
        path = os.path.join(self.patch_dir, self.b)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(bumpfile.BumpError, rf"patch {self.b} is not the file that the bump was made with .*edited after the bump was made; make the bump again"):
            bumpreplay.port_job(bump_id)
        self.assertEqual(bumpfile.load(bump_id)["jobs"], [])

    def test_a_replay_that_goes_on_reads_the_file_it_recorded(self):
        self.three_patches()
        self.moves_on("b101", {"README.md": "newer\n"})
        bump_id = bump.new("llama", to="b101", note=self.notes.append)
        data = bumpfile.load(bump_id)
        data["patches"][2].update(status="pending")  # as if the replay had been broken off before the third
        data["state"] = "replaying"
        bumpfile.save(data)
        with open(os.path.join(self.patch_dir, self.c), "a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(bumpfile.BumpError, rf"patch {self.c} is not the file that the bump was made with"):
            bumpreplay.replay(bump_id, note=self.notes.append)


if __name__ == "__main__":
    unittest.main()
