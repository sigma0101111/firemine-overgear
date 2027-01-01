"""overgear.bumpadopt: a bump becomes the engine of the launcher, and is taken back."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import subprocess
import unittest
from unittest import mock

from firemine.engines import strata_q4
from overgear import adopt, batch, bump, bumpadopt, bumpdocs, bumpfile, bumpfinal, bumpjudge, bumpreplay, campaign, gate, jobs, paths, powerlog, trees

from .bumpbase import AdoptBase, Killed, LLAMA_DOC, STRATA_README, TwoFolders, VULKAN, git, read, write
from .test_scout import TABLE


class AdoptTest(AdoptBase):
    def test_adopt_refuses_while_a_batch_runs(self):
        bump_id = self.mixed_bump()
        with open(os.path.join(batch.batch_root(), "RUN.lock"), "a+", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(bumpfile.BumpError, f"^bump {bump_id} is not adopted while another batch is being run: the build script replaces the engine that it measures"):
                self.adopt(bump_id)
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))
        final = batch.Batch.open(bumpfile.load(bump_id)["final"]["batch"])
        with batch._one_runner(final):  # a runner that wrote its batch's id is named by it
            with self.assertRaisesRegex(bumpfile.BumpError, f"^bump {bump_id} is not adopted while batch {final.id} is being run"):
                self.adopt(bump_id)
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))
        self.adopt(bump_id)  # the lock is gone: the same call works
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")

    def test_adopt_holds_the_lab_lock_for_the_whole_run_so_that_no_batch_starts_beside_the_build(self):
        bump_id = self.mixed_bump()
        final = batch.Batch.open(bumpfile.load(bump_id)["final"]["batch"])
        held, refused = [], []

        def note(text):
            if text.startswith("step "):
                held.append((text, batch._holder()))
            self.notes.append(text)

        def start_a_batch():
            try:
                with batch._one_runner(final):
                    refused.append(None)
            except batch.BatchError as error:
                refused.append(str(error))

        self.on_build = start_a_batch
        self.adopt(bump_id, note=note)
        self.assertEqual([text for text, _ in held], [f"step {name}" for name in bumpfile.ADOPT_STEPS])
        self.assertEqual({holder for _, holder in held}, {f"the adoption of bump {bump_id}"})  # every step, the build script's among them
        self.assertEqual(len(refused), 1)
        self.assertRegex(refused[0], rf"^the adoption of bump {bump_id} is being run by another process: the lab runs one batch at a time, so batch {final.id} waits for it$")
        self.assertIsNone(batch._holder())  # an adopted bump holds nothing
        with batch._one_runner(final):  # and a batch can run again
            pass

    def test_a_refused_or_failed_adoption_lets_the_lab_lock_go(self):
        bump_id = self.mixed_bump()
        write(self.repo, "docs/notes.md", "an edit of the user's\n")
        with self.assertRaisesRegex(bumpfile.BumpError, "have uncommitted changes"):
            self.adopt(bump_id)
        self.assertIsNone(batch._holder())
        self.repo_git("checkout", "--", "docs/notes.md")
        self.build_error = "the script failed"
        with self.assertRaisesRegex(bumpfile.BumpError, "the script failed"):
            self.adopt(bump_id)
        self.assertIsNone(batch._holder())

    def test_adopt_refuses_while_a_series_runs(self):
        bump_id = self.mixed_bump()
        with self.series_lock(bump_id):
            with self.assertRaisesRegex(bumpfile.BumpError, f"series bump of campaign bump-{bump_id}-v is being run"):
                self.adopt(bump_id)
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))

    def test_a_series_that_begins_before_the_build_stops_the_adoption_there_and_the_next_call_builds(self):
        bump_id = self.mixed_bump()
        taken = []
        original = bumpadopt._Adopting.step_readme

        def readme_then_a_series(working):
            original(working)
            taken.append(self.series_lock(bump_id))

        with mock.patch.object(bumpadopt._Adopting, "step_readme", readme_then_a_series):
            with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not adopted while series bump of campaign bump-{bump_id}-v is being run: it began after the adoption did"):
                self.adopt(bump_id)
        taken[0].close()
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["adopt"]["steps"], self.builds), ("adopting", ["pin", "patches", "readme"], []))
        self.assertIsNone(batch._holder())
        self.adopt(bump_id)
        self.assertEqual((bumpfile.load(bump_id)["state"], len(self.builds)), ("adopted", 1))

    def test_a_series_that_begins_while_the_build_runs_leaves_the_build_not_done(self):
        bump_id = self.mixed_bump()
        taken = []
        self.on_build = lambda: taken.append(self.series_lock(bump_id))
        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not adopted while series bump of campaign bump-{bump_id}-v is being run: it began while the build script ran, "
                                                    r"so it may measure an engine that was replaced under it; the build is not noted as done"):
            self.adopt(bump_id)
        taken[0].close()
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["adopt"]["steps"], len(self.builds)), ("adopting", ["pin", "patches", "readme"], 1))
        self.assertNotIn("moved to", read(self.repo, "docs/amd-rdna3.md"))  # the record is made after the build
        self.on_build = None
        self.adopt(bump_id)  # the build runs again
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["adopt"]["steps"], len(self.builds)), ("adopted", list(bumpfile.ADOPT_STEPS), 2))

    def test_adopt_refuses_while_a_job_of_a_campaign_or_of_a_duel_runs(self):
        """The numerics of a campaign and a duel score their reference for hours on the CPU with no lock held, one process of `ref_tool` after the other, and each loads the library that the build script links again: the
        steps before the build were one engine's and the ones after another's, and the gate judged a pair that never existed."""
        bump_id = self.mixed_bump()
        for dossier, argv, said in ((("t1",), ("numerics-run", "t1"), r"job j3 of campaign t1 \(overgear numerics-run t1\) runs"),
                                    (("duels", "nano3"), ("duel-run", "nano3"), r"job j3 of duel nano3 \(overgear duel-run nano3\) runs")):
            with self.subTest(dossier=dossier):
                path = self.job(*dossier, argv=argv)
                with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not adopted while {said}: the build script replaces the engine that they measure; wait for them to end"):
                    self.adopt(bump_id)
                self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))
                os.unlink(path)
        self.adopt(bump_id)
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")

    def test_a_job_whose_process_is_gone_and_the_job_that_adopts_are_no_reason_to_wait(self):
        bump_id = self.mixed_bump()
        gone = subprocess.Popen(["true"])
        gone.wait()
        path = self.job("t1", pid=gone.pid)  # killed, or cut by a reboot: its file goes on saying `running`
        own = self.job("t2", pid=os.getpid(), argv=("bump", "adopt", bump_id))
        with mock.patch.object(jobs, "LOST_GRACE_S", 0.0), mock.patch.dict(os.environ, {"OVERGEAR_JOB": own}):
            self.adopt(bump_id)
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")
        self.assertEqual(json.loads(read(os.path.dirname(path), "j3.json"))["state"], "failed")

    def test_a_job_that_begins_while_the_build_runs_leaves_the_build_not_done(self):
        bump_id = self.mixed_bump()
        begun = []
        self.on_build = lambda: begun.append(self.job("t1"))
        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not adopted while job j3 of campaign t1 \(overgear numerics-run t1\) runs: it began while the build script ran"):
            self.adopt(bump_id)
        self.assertEqual(bumpfile.load(bump_id)["adopt"]["steps"], ["pin", "patches", "readme"])
        os.unlink(begun[0])
        self.on_build = None
        self.adopt(bump_id)
        self.assertEqual((bumpfile.load(bump_id)["state"], len(self.builds)), ("adopted", 2))

    def test_the_build_holds_the_gpu_lock_so_that_what_measures_by_hand_waits_for_it(self):
        """A probe or an exploration that is run in the foreground is no job and no series: the lock is what it holds while its engine runs. It is the build's step in the load log too."""
        bump_id = self.mixed_bump()
        held, steps = [], []

        def free() -> bool:
            os.makedirs(os.path.dirname(paths.gpu_lock_path()), exist_ok=True)
            with open(paths.gpu_lock_path(), "a", encoding="utf-8") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
            return True

        @contextlib.contextmanager
        def watching(step, campaign=None, note=print, **more):
            steps.append(step)
            yield

        self.on_build = lambda: held.append(not free())
        with mock.patch.object(powerlog, "watching", watching):
            self.adopt(bump_id)
        self.assertEqual((held, steps, free()), ([True], [f"bump build {bump_id}"], True))

    def test_a_job_that_begins_while_the_build_waits_for_the_gpu_lock_stops_the_adoption_before_the_build(self):
        """The wait has no limit: a probe holds the lock, or any program that takes the card with it. The look that was made before the wait is hours old when the lock comes free, and a numerics that began meanwhile scores its
        reference with the library that the build script would link again."""
        bump_id = self.mixed_bump()
        os.makedirs(os.path.dirname(paths.gpu_lock_path()), exist_ok=True)
        holder = open(paths.gpu_lock_path(), "a", encoding="utf-8")
        self.addCleanup(holder.close)
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        begun = []

        def note(text):
            if text == gate.LOCK_WAIT_NOTE:  # nothing ran when the wait began
                begun.append(self.job("t1"))
                holder.close()
            self.notes.append(text)

        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not adopted while job j3 of campaign t1 \(overgear numerics-run t1\) runs: it began after the adoption did, and the build script replaces the engine"):
            self.adopt(bump_id, note=note)
        data = bumpfile.load(bump_id)
        self.assertEqual((len(begun), self.builds, data["state"], data["adopt"]["steps"]), (1, [], "adopting", ["pin", "patches", "readme"]))
        os.unlink(begun[0])
        self.adopt(bump_id)
        self.assertEqual((bumpfile.load(bump_id)["state"], len(self.builds)), ("adopted", 1))

    def test_tracked_files_that_the_notes_step_reads_with_uncommitted_changes_are_refused_and_named(self):
        bump_id = self.mixed_bump()
        write(self.repo, "docs/notes.md", "line one\nthe pin b100 is old, and the user is editing it\n")
        write(self.repo, "overgear/code.py", "# the user's work\n")
        with self.assertRaisesRegex(bumpfile.BumpError, r"tracked files that the `notes` step reads .*have uncommitted changes: docs/notes.md, overgear/code.py: `commit` takes the whole file"):
            self.adopt(bump_id)
        self.assertEqual((self.builds, bumpfile.load(bump_id)["adopt"], bumpfile.load(bump_id)["state"]), ([], None, "replayed"))
        self.assertEqual(self.status(), [" M docs/notes.md", " M overgear/code.py"])  # nothing of the adoption was written
        self.assertIsNone(batch._holder())
        self.repo_git("checkout", "--", "docs/notes.md", "overgear/code.py")
        self.adopt(bump_id)
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")

    def test_untracked_files_and_files_outside_the_paths_are_no_reason_to_refuse(self):
        bump_id = self.mixed_bump()
        write(self.repo, "docs/untracked.md", "a new document of the user's, b100\n")
        write(self.repo, "other.md", "unrelated, changed\n")  # tracked, outside the search paths
        self.adopt(bump_id)
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")
        listed = [entry["path"] for entry in bumpfile.load(bump_id)["adopt"]["mentions"]]
        self.assertNotIn("docs/untracked.md", listed)  # git grep reads tracked files only
        sha = bumpadopt.commit(bump_id, repo=self.repo)
        self.assertNotIn("other.md", self.repo_git("show", "--name-only", "--format=", sha).splitlines())
        self.assertIn(" M other.md", self.status())

    def test_commit_takes_the_edits_made_after_the_adoption_and_nothing_made_before_it(self):
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        write(self.repo, "docs/notes.md", "line one\nthe pin b101 is current\n")  # the driver, after the adoption
        sha = bumpadopt.commit(bump_id, repo=self.repo)
        self.assertIn("docs/notes.md", self.repo_git("show", "--name-only", "--format=", sha).splitlines())
        self.assertEqual(self.status(), [])

    def test_adopt_refuses_a_second_adopter_and_a_second_adoption(self):
        bump_id = self.mixed_bump()
        with open(os.path.join(bumpfile.bump_dir(bump_id), "ADOPT.lock"), "a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(bumpfile.BumpError, "^this bump is being adopted or undone by another process$"):
                self.adopt(bump_id)
        self.assertEqual(self.status(), [])
        self.adopt(bump_id)
        before = (self.status(), len(self.builds))
        with self.assertRaisesRegex(bumpfile.BumpError, f"bump {bump_id} is adopted already: `scripts/overgear bump commit {bump_id}` is next"):
            self.adopt(bump_id)
        self.assertEqual((self.status(), len(self.builds)), before)

    def test_adopt_moves_the_pin_line_only(self):
        bump_id = self.mixed_bump()
        data = bumpfile.load(bump_id)
        self.adopt(bump_id)
        after = read(self.repo, "scripts/build-fake.sh")
        old, new = self.script_text.splitlines(), after.splitlines()
        self.assertEqual(len(old), len(new))
        self.assertEqual([(before, now) for before, now in zip(old, new) if before != now],
                         [(f"PIN={self.pin}   # tag b100, 2026-12-01", f"PIN={data['pin_to']}   # tag b101, {data['date'][:10]}")])
        self.assertTrue(os.access(self.script, os.X_OK))
        self.assertEqual(os.stat(self.script).st_mode & 0o777, 0o755)
        self.assertEqual(trees.pin("llama"), data["pin_to"])
        self.assertEqual(self.repo_git("diff", "--numstat", "--", "scripts/build-fake.sh").split()[:2], ["1", "1"])

    def test_a_script_whose_pin_has_no_comment_gets_none(self):
        text = self.script_text.replace("   # tag b100, 2026-12-01", "")
        data = {"pin_to": "f" * 40, "family": "llama", "ref": "b101", "date": "2026-12-05T10:00:00+00:00"}
        self.assertEqual(bumpdocs._pin_text(data, text).splitlines()[2], "PIN=" + "f" * 40)
        self.assertEqual(bumpdocs._pin_text({**data, "ref": "master"}, self.script_text).splitlines()[2], "PIN=" + "f" * 40 + "   # master, 2026-12-05")
        self.assertEqual(bumpdocs._pin_text({**data, "ref": "a" * 40}, self.script_text).splitlines()[2], "PIN=" + "f" * 40 + "   # " + "a" * 12 + ", 2026-12-05")
        with self.assertRaisesRegex(bumpfile.BumpError, "no PIN="):
            bumpdocs._pin_text(data, "no pin here\n")

    def test_adopt_replaces_the_patch_files_and_the_readme_rows(self):
        bump_id = self.mixed_bump()
        data = bumpfile.load(bump_id)
        self.adopt(bump_id)
        directory = os.path.join(bumpfile.bump_dir(bump_id), "patches")
        self.assertEqual(sorted(os.listdir(self.patch_dir)), [self.a, self.b])
        for name in (self.a, self.b):
            self.assertEqual(read(self.patch_dir, name), read(directory, name))
        # every kept patch is written again by the replay (its `From` line names the replay's commit, its `index` lines the new blobs), the dropped one is gone
        self.assertEqual(self.status(), sorted(["D  scripts/fake-patches/" + self.c, "M  scripts/fake-patches/" + self.a, "M  scripts/fake-patches/" + self.b, " M docs/amd-rdna3.md",
                                                " M docs/multi-engine.md", " M scripts/build-fake.sh"]))
        document = read(self.repo, "docs/multi-engine.md")
        self.assertNotIn("| 0003 |", document)
        self.assertIn("| 0001 | other: the first |", document)
        self.assertIn("| 0002 | vulkan: the second |", document)  # no Checked column in llama.cpp's table: the ported patch is told below it
        date = bumpfile.load(bump_id)["adopt"]["date"]
        self.assertIn(f"Dropped at the move from b100 to b101 ({date}), because upstream has them: {self.c[:-6]}.", " ".join(document.split()))
        self.assertIn(f"Ported at the move from b100 to b101 ({date}) by overgear bump {bump_id}, because upstream changed what they touch: {self.b[:-6]} (job {self.entry(bump_id, self.b)["job"]}).",
                      " ".join(document.split()))
        self.assertIn("Build, differs, backend-ops, adapter passed, numerics passed.", " ".join(document.split()))
        self.assertEqual(document.count("## llama.cpp patches"), 1)
        self.assertTrue(document.endswith("## After the patches\n\nNothing about the pin.\n"))
        self.assertEqual(data["adopt"], None)

    def test_adopt_copies_the_repair_patch_and_its_row_says_what_it_repairs(self):
        """A repair patch is a patch like the others for `adopt`: its file is copied with theirs, the patch table has a row for it that says what it repairs (llama.cpp's table has no `Checked`
        column, so the sentence that a ported patch's cell has ends the second cell), the record names the campaign of the final that passed, and a second pass changes nothing."""
        bump_id = self.repaired_bump()
        data = bumpfile.load(bump_id)
        self.assertEqual(bumpjudge.adoptable(data), [])
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "ported"), (self.c, "upstream"), ("0004-repair-hip.patch", "repair")])
        self.adopt(bump_id)
        repair = "0004-repair-hip.patch"
        self.assertEqual(sorted(os.listdir(self.patch_dir)), [self.a, self.b, repair])
        self.assertEqual(read(self.patch_dir, repair), read(os.path.join(bumpfile.bump_dir(bump_id), "patches"), repair))
        self.assertEqual(self.status(), sorted(["D  scripts/fake-patches/" + self.c, "M  scripts/fake-patches/" + self.a, "M  scripts/fake-patches/" + self.b, "A  scripts/fake-patches/" + repair,
                                                " M docs/amd-rdna3.md", " M docs/multi-engine.md", " M scripts/build-fake.sh"]))
        document, date = read(self.repo, "docs/multi-engine.md"), bumpfile.load(bump_id)["adopt"]["date"]
        job = self.entry(bump_id, repair)["job"]
        rows = [line for line in document.splitlines() if line.startswith("| 000")]
        self.assertEqual(rows, ["| 0001 | other: the first |", "| 0002 | vulkan: the second |",
                                f"| 0004 | repairs the series at b101 for hip: checks failed: backend-ops; ported to b101 on {date} (overgear bump {bump_id}, job {job}): "
                                "build, differs, backend-ops, adapter passed, numerics passed |"])
        self.assertLess(document.index("| 0002 |"), document.index("| 0004 |"))
        self.assertLess(document.index("| 0004 |"), document.index("Dropped at the move from b100 to b101"))
        self.assertEqual(read(self.repo, "docs/multi-engine.md").count("| 0004 |"), 1)
        record = read(self.repo, "docs/amd-rdna3.md")
        self.assertIn(f"series `bump` of the campaign `bump-{bump_id}-2-v`", record)  # the second final's campaign: the first one measured the series that failed
        self.assertIn(f"| {repair} | repair | {job} |", record)
        again, flagged = bumpdocs._patch_table_text(bumpfile.load(bump_id), document)
        self.assertEqual((again, flagged), (document, []))  # done once

    def test_a_strata_readme_gets_the_ported_text_in_the_checked_cell(self):
        text = STRATA_README
        data = {"id": "p7", "ref": "v0.2.2", "family": "strata-q4", "adopt": {"ref_from": "v0.2.1", "date": "2026-12-20", "basis": {"s": "passed"}},
                "final": {"jobs": {"strata-q4": "c1"}},
                "patches": [{"name": "0001-other-first.patch", "status": "clean"}, {"name": "0002-vulkan-second.patch", "status": "ported", "job": "c3"},
                            {"name": "0003-third-third.patch", "status": "upstream"}]}
        with mock.patch.object(bumpdocs, "_patch_words", lambda found: {"all": [entry["name"] for entry in found["patches"]], "dropped": ["0003-third-third.patch"],
                                                                      "ported": [("0002-vulkan-second.patch", "c3")], "repaired": [], "tail": "build, differs, parity, adapter passed, numerics passed"}):
            edited, flagged = bumpdocs._patch_table_text(data, text)
            again, _ = bumpdocs._patch_table_text(data, edited)
        self.assertEqual((flagged, again), ([], edited))  # done once
        rows = [line for line in edited.splitlines() if line.startswith("| 000")]
        self.assertEqual(rows, ["| 0001-other-first | the first, with a pipe \\| in it | first checked |",
                                "| 0002-vulkan-second | the second | second checked (docs/amd-rdna3.md); ported to v0.2.2 on 2026-12-20 (overgear bump p7, job c3): "
                                "build, differs, parity, adapter passed, numerics passed |"])
        self.assertIn("Dropped at the move from v0.2.1 to v0.2.2 (2026-12-20), because upstream has them: 0003-third-third.", " ".join(edited.split()))
        self.assertLess(edited.index("Dropped at the move from v0.2.1 to v0.2.2"), edited.index("Dropped at the move from v0.2.0 to v0.2.1"))  # the newest first, after the table
        self.assertNotIn("Ported at the move", edited)
        self.assertTrue(edited.endswith("Data and tools that stay beside the engine are not patches.\n"))

    def test_a_row_that_names_dropped_and_kept_patches_is_for_the_driver(self):
        text = LLAMA_DOC.replace("| 0002 | vulkan: the second |\n| 0003 | third: the third |", "| 0002, 0003 | both |")
        data = {"id": "p7", "ref": "b101", "family": "llama", "adopt": {"ref_from": "b100", "date": "2026-12-20", "basis": {"v": "passed"}}, "final": {"jobs": {"vulkan": "c1"}},
                "patches": [{"name": self.a, "status": "clean"}, {"name": self.b, "status": "clean"}, {"name": self.c, "status": "upstream"}]}
        with mock.patch.object(bumpdocs, "_patch_words", lambda found: {"all": [entry["name"] for entry in found["patches"]], "dropped": [self.c], "ported": [], "repaired": [], "tail": "x"}):
            edited, flagged = bumpdocs._patch_table_text(data, text)
        self.assertEqual(flagged, ["0002, 0003"])
        self.assertIn("| 0002, 0003 | both |", edited)
        self.assertIn("because upstream has them: 0003-third-third.", " ".join(edited.split()))

    def test_row_names_read_numbers_ranges_and_file_names(self):
        names = [f"{number:04d}-x-{number}.patch" for number in range(1, 13)]
        for key, wanted in (("0002", {2}), ("0001, 0007, 0008", {1, 7, 8}), ("0009 to 0011", {9, 10, 11}), ("0001, 0004 to 0005", {1, 4, 5}), ("`0003-x-3`", {3}),
                            ("0013", set()), ("the first", set()), ("0001 and 0002", set())):
            with self.subTest(key):
                self.assertEqual(bumpdocs._row_patches(key, names), {names[number - 1] for number in wanted})

    def test_adopt_runs_the_build_after_the_files_and_writes_the_record(self):
        bump_id = self.mixed_bump()
        data = bumpfile.load(bump_id)
        self.adopt(bump_id)
        (family, repo, log, script) = self.builds[0]
        self.assertEqual((len(self.builds), family, repo, log), (1, "llama", self.repo, os.path.join(bumpfile.bump_dir(bump_id), "adopt-build.log")))
        self.assertIn(f"PIN={data['pin_to']}", script)  # the script that is built is the one with the new pin
        self.assertEqual(sorted(os.listdir(self.patch_dir)), [self.a, self.b])
        record = read(self.repo, "docs/amd-rdna3.md")
        date = bumpfile.load(bump_id)["adopt"]["date"]
        heading = f"## llama moved to b101 by overgear ({date})"
        self.assertEqual(record.count(heading), 1)
        self.assertLess(record.index(heading), record.index("## What would make the models faster here"))
        section = record[record.index(heading):record.index("## What would make the models faster here")]
        for words in (f"bump `{bump_id}`", f"from `{self.pin}` (b100) to `{data['pin_to']}` (b101, committed {data['date'][:10]})", f"| {self.a} | clean |  |  |", f"| {self.b} | ported | {self.entry(bump_id, self.b)['job']} |",
                      f"| {self.c} | upstream |  |", f"`differs`, `backend-ops`, `adapter` passed on every final job: vulkan (job {self.final_job(bump_id)}), hip (job {self.final_job(bump_id, 'hip')})", "Model `v`, measured as the launcher starts it",
                      "| u2 | faster |", "| u5 | no difference measured |", "Numerics of the model: passed."):
            self.assertIn(words, section)
        self.assertEqual(record.count("# Record\n\nearlier text that names b100\n"), 1)
        done = bumpfile.load(bump_id)
        self.assertEqual((done["state"], done["adopt"]["steps"], done["adopt"]["commit"]), ("adopted", list(bumpfile.ADOPT_STEPS), None))
        report = read(bumpfile.bump_dir(bump_id), "BUMP.md")
        self.assertIn("## The adoption", report)
        self.assertIn(f"No commit yet: the driver rewrites the lines below, then `scripts/overgear bump commit {bump_id}` makes it.", report)
        self.assertIn("Steps done, of pin, patches, readme, build, record, notes: pin, patches, readme, build, record, notes.", report)

    def test_adopt_twice_resumes_after_a_failed_build(self):
        bump_id = self.mixed_bump()
        self.build_error = "the script failed with exit code 1"
        with self.assertRaisesRegex(bumpfile.BumpError, "the script failed"):
            self.adopt(bump_id)
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["adopt"]["steps"], len(self.builds)), ("adopting", ["pin", "patches", "readme"], 1))
        after_first = self.status()
        pin = read(self.repo, "scripts/build-fake.sh")
        self.assertEqual(sorted(os.listdir(self.patch_dir)), [self.a, self.b])
        self.assertNotIn("moved to", read(self.repo, "docs/amd-rdna3.md"))  # the record is made after the build
        self.notes.clear()
        self.build_error = None
        self.adopt(bump_id)  # no argument: the first call judged the bump
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["adopt"]["steps"], len(self.builds)), ("adopted", list(bumpfile.ADOPT_STEPS), 2))
        for name in ("pin", "patches", "readme"):
            self.assertIn(f"step {name}: done before, skipped", self.notes)
        for name in ("build", "record", "notes"):
            self.assertIn(f"step {name}", self.notes)
        self.assertEqual(read(self.repo, "scripts/build-fake.sh"), pin)
        self.assertEqual([line for line in self.status() if "amd-rdna3" not in line], after_first)
        self.assertEqual(self.builds[0][3], self.builds[1][3])  # the script that failed and the one that ran again are the same
        self.assertEqual(read(self.repo, "docs/multi-engine.md").count("Dropped at the move from"), 1)
        with self.assertRaisesRegex(bumpfile.BumpError, "is adopted already"):
            self.adopt(bump_id)

    def test_the_real_build_step_runs_the_script_with_no_option_and_keeps_its_log(self):
        """Not `scripts/build-*.sh`: a script of the test that says what it was given. llama.cpp's script builds both backends when it gets no `--backend` (two would build the last)."""
        write(self.repo, "scripts/build-fake.sh", '#!/usr/bin/env bash\necho "arguments: $#"\npwd\necho "a message of stderr" >&2\nexit "${FAKE_EXIT:-0}"\n')
        log = os.path.join(self.scratch, "build.log")
        self.real_build("llama", self.repo, log, self.notes.append)
        self.assertEqual(read(self.scratch, "build.log"), f"arguments: 0\n{self.repo}\na message of stderr\n")
        self.assertEqual(self.notes[-1], f"building with {self.script}: its output is in {log}")
        write(self.repo, "scripts/build-fake.sh", '#!/usr/bin/env bash\nfor line in $(seq 1 80); do echo "line $line"; done\nexit 3\n')
        with self.assertRaises(bumpfile.BumpError) as caught:
            self.real_build("llama", self.repo, log, self.notes.append)
        text = str(caught.exception)
        self.assertIn("failed with exit code 3; the last lines of", text)
        self.assertIn("line 80", text)
        self.assertNotIn("line 20\n", text)  # the last 60 lines
        self.assertIn("the same `scripts/overgear bump` command again runs the script again", text)

    def test_the_build_script_gets_the_option_of_an_undo_and_nothing_else(self):
        write(self.repo, "scripts/build-fake.sh", '#!/usr/bin/env bash\necho "arguments: $*"\n')
        log = os.path.join(self.scratch, "back.log")
        self.real_build("llama", self.repo, log, self.notes.append, "--back")
        self.assertEqual((read(self.scratch, "back.log"), self.notes[-1]), ("arguments: --back\n", f"building with {self.script} --back: its output is in {log}"))

    def test_a_killed_record_step_is_not_written_twice(self):
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        data = bumpfile.load(bump_id)
        data["state"], data["adopt"]["steps"] = "adopting", ["pin", "patches", "readme", "build"]  # killed after the record was written and before it was noted
        bumpfile.save(data)
        before = read(self.repo, "docs/amd-rdna3.md")
        self.adopt(bump_id)
        self.assertEqual(read(self.repo, "docs/amd-rdna3.md"), before)
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")

    def test_a_repository_that_is_not_what_the_bump_replayed_is_refused_before_anything_is_written(self):
        bump_id = self.mixed_bump()
        original = self.script_text
        cases = []
        write(self.repo, "scripts/build-fake.sh", original.replace(self.pin, "e" * 40))
        cases.append(("the pin of scripts/build-fake.sh is eeeeeeeeeeee", lambda: write(self.repo, "scripts/build-fake.sh", original)))
        write(self.repo, "scripts/fake-patches/0009-new.patch", "x\n")
        for words, undo in cases:
            with self.subTest(words), self.assertRaisesRegex(bumpfile.BumpError, words):
                self.adopt(bump_id)
            undo()
        with self.assertRaisesRegex(bumpfile.BumpError, "the patches were changed after the bump was made"):
            self.adopt(bump_id)
        os.unlink(os.path.join(self.patch_dir, "0009-new.patch"))
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))

    def test_files_with_uncommitted_changes_are_refused(self):
        bump_id = self.mixed_bump()
        for name in ("docs/amd-rdna3.md", "docs/multi-engine.md", "scripts/build-fake.sh"):
            with self.subTest(name):
                path = os.path.join(self.repo, name)
                text = read(self.repo, name)
                write(self.repo, name, text + "\nthe user's work\n")
                with self.assertRaisesRegex(bumpfile.BumpError, "have uncommitted changes"):
                    self.adopt(bump_id)
                write(self.repo, name, text)
                os.chmod(path, 0o755 if name.endswith(".sh") else 0o644)
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"]), ([], [], None))

    def test_a_document_that_cannot_take_the_adoption_is_refused_before_the_first_step(self):
        bump_id = self.mixed_bump()
        for name, text, words in (("docs/multi-engine.md", "# nothing\n", "has no section `## llama.cpp patches`"),
                                  ("docs/multi-engine.md", LLAMA_DOC.replace("| Patch |", "| Name |"), "patch table"),
                                  ("docs/amd-rdna3.md", "# no anchor\n", "is not a line in docs/amd-rdna3.md")):
            with self.subTest(words):
                original = read(self.repo, name)
                write(self.repo, name, text)
                self.commit_repo("a document that cannot take it")
                with self.assertRaisesRegex(Exception, words):
                    self.adopt(bump_id)
                write(self.repo, name, original)
                self.commit_repo("restored")
                self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"], bumpfile.load(bump_id)["state"]), ([], [], None, "replayed"))

    def test_adopt_lists_the_lines_that_name_the_old_ref(self):
        write(self.repo, "scripts/other.sh", "# an old note about b100\n")
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        found = bumpfile.load(bump_id)["adopt"]["mentions"]
        listed = sorted((entry["path"], entry["line"]) for entry in found)
        self.assertEqual(listed, [("README.md", 1), ("docs/multi-engine.md", 5), ("docs/multi-engine.md", 9), ("docs/notes.md", 2), ("overgear/code.py", 1), ("scripts/build-fake.sh", 2), ("scripts/other.sh", 1)])
        text = {(entry["path"], entry["line"]): entry["text"] for entry in found}
        self.assertEqual(text[("docs/notes.md", 2)], "the pin b100 is old")
        self.assertNotIn("docs/amd-rdna3.md", [entry["path"] for entry in found])
        self.assertFalse([entry for entry in found if "Dropped at the move" in entry["text"] or "overgear bump" in entry["text"]])  # what the adoption wrote is not a line to rewrite
        report = read(bumpfile.bump_dir(bump_id), "BUMP.md")
        self.assertIn("### Lines that still name `b100`", report)
        self.assertIn("- `docs/notes.md:2`: the pin b100 is old", report)
        self.assertIn("### Data that is coupled to the pin, to read again", report)

    def test_the_lines_that_name_the_old_ref_are_found_by_whole_word(self):
        """`v9.9.1` is not in the lines of `v9.9.10`, and `b100` is not in those of `b1000` or `xb100`: a prefix of a longer ref is not a mention."""
        write(self.repo, "docs/refs.md", "b1000 is a newer tag\nthe tag b100, with a comma\nxb100 is another word\nb100\n(b100) and b100.\nb100x is another word\n")
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        found = [(entry["line"], entry["text"]) for entry in bumpfile.load(bump_id)["adopt"]["mentions"] if entry["path"] == "docs/refs.md"]
        self.assertEqual(found, [(2, "the tag b100, with a comma"), (4, "b100"), (5, "(b100) and b100.")])

    def test_a_pin_with_no_tag_is_found_by_its_twelve_digits_and_by_every_longer_form_of_the_commit(self):
        """The ref of an untagged pin is the first 12 digits of the commit (`_ref_from`): `-w` alone would not find the whole 40 digits, whose 12 are followed by more word characters, and
        a plain `-w -F` of the 12 would list a line that has a longer hash that only starts with them (a sha-256, a word that goes on) as a mention."""
        sha = self.pin
        write(self.repo, "docs/refs.md", f"the pin {sha[:12]}\nthe commit {sha}\nthe abbreviation {sha[:20]}\n({sha[:12]}) and {sha[:12]}.\nanother word {sha[:12]}x\nglued x{sha[:12]}\n"
                                         f"a sha-256 {sha[:12]}{'0' * 52}\nthe 41 digits {sha}0\n")
        bump_id = self.mixed_bump()
        found = bumpdocs._mentions({"id": bump_id, "adopt": {"ref_from": sha[:12]}}, self.repo)
        self.assertEqual([(entry["line"], entry["text"]) for entry in found if entry["path"] == "docs/refs.md"],
                         [(1, f"the pin {sha[:12]}"), (2, f"the commit {sha}"), (3, f"the abbreviation {sha[:20]}"), (4, f"({sha[:12]}) and {sha[:12]}.")])
        self.assertEqual(bumpdocs._mentions({"id": bump_id, "adopt": {"ref_from": "b100"}}, self.repo)[0]["path"], "README.md")  # a tag is still a fixed string, whole word

    def test_adopt_lists_the_data_that_is_coupled_to_the_pin(self):
        write(self.repo, "overgear/exams/gone.json", json.dumps({"id": "gone", "family": "llama", "base_patches": [self.a, self.c]}))
        write(self.repo, "overgear/exams/stays.json", json.dumps({"id": "stays", "family": "llama", "base_patches": [self.a]}))
        write(self.repo, "overgear/exams/other.json", json.dumps({"id": "other", "family": "strata", "base_patches": [self.c]}))
        write(self.repo, "overgear/exams/broken.json", "not json")
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        found = bumpfile.load(bump_id)["adopt"]["reread"]
        by_path = {entry["path"]: entry["text"] for entry in found}
        self.assertEqual(sorted(by_path), ["overgear/arms.py", "overgear/exams/gone.json"])
        self.assertIn("common/arg.cpp changed between b100 and b101", by_path["overgear/arms.py"])
        self.assertIn(f"`base_patches` names {self.c}, which this bump dropped", by_path["overgear/exams/gone.json"])
        self.assertIn("- `overgear/arms.py`: common/arg.cpp changed", read(bumpfile.bump_dir(bump_id), "BUMP.md"))

    def test_a_pin_that_moves_no_coupled_file_lists_none(self):
        bump_id = self.mixed_bump()
        data = bumpfile.load(bump_id)
        adoption = {"started": "", "date": "2026-12-20", "ref_from": "b100", "steps": [], "basis": {}, "mentions": [], "reread": [], "commit": None}
        same = {**data, "adopt": adoption, "pin_from": data["pin_to"]}  # no file differs between a commit and itself
        self.assertEqual([entry["path"] for entry in bumpdocs._reread(same, self.repo, bumpdocs._family_files(same, self.repo))], [])


class AdoptedBumpTest(AdoptBase):
    def test_an_adopted_bump_is_not_run_replayed_or_finalised_again(self):
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        for call, words in ((lambda: bumpfinal.run(bump_id, ["v"], note=self.notes.append), "is adopted: only a bump that is replaying, in conflict or replayed is run"),
                            (lambda: bumpreplay.replay(bump_id, self.notes.append), "is adopted: only a bump that is replaying, in conflict or replayed is replayed"),
                            (lambda: bumpfinal.final(bump_id, ["v"], note=self.notes.append), "is adopted: its final jobs are made when every patch has an answer")):
            with self.subTest(words), self.assertRaisesRegex(bumpfile.BumpError, words):
                call()

    def test_the_adoption_is_checked_on_load_and_shown(self):
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        text = bump.summary(bump_id)
        self.assertIn(f"adopt: steps done {', '.join(bumpfile.ADOPT_STEPS)}; ", text)
        self.assertIn("; not committed\n", text)
        data = bumpfile.load(bump_id)
        for bad in ({"steps": []}, {**data["adopt"], "steps": "pin"}, {**data["adopt"], "basis": []}, "adopted"):
            with self.subTest(adopt=bad):
                data["adopt"] = bad
                with open(os.path.join(bumpfile.bump_dir(bump_id), "BUMP.json"), "w", encoding="utf-8") as handle:
                    json.dump(data, handle)
                with self.assertRaisesRegex(bumpfile.BumpError, "has an adopt that is not null or an object"):
                    bumpfile.load(bump_id)

    def test_a_bump_that_is_not_replayed_is_refused_by_adopt_and_by_adoptable(self):
        bump_id = self.first_conflict()
        with self.assertRaisesRegex(bumpfile.BumpError, f"bump {bump_id} is not adoptable: bump {bump_id} is conflict"):
            self.adopt(bump_id)
        self.assertEqual(self.builds, [])


class CommitTest(AdoptBase):
    def adopted(self):
        bump_id = self.mixed_bump()
        write(self.repo, "overgear/exams/gone.json", json.dumps({"id": "gone", "family": "llama", "base_patches": [self.c]}))
        self.commit_repo("an exam")
        self.adopt(bump_id)
        return bump_id

    def test_commit_takes_only_its_paths(self):
        bump_id = self.adopted()
        write(self.repo, "other.md", "unrelated, changed\n")  # the user's work: not listed by the adoption
        write(self.repo, "staged.txt", "staged\n")
        self.repo_git("add", "staged.txt")
        write(self.repo, "docs/notes.md", "line one\nthe pin b101 is current\n")  # the driver rewrote a line that BUMP.md lists
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")
        sha = bumpadopt.commit(bump_id, repo=self.repo)
        self.assertEqual(sha, self.repo_git("rev-parse", "HEAD").strip())
        self.assertEqual(self.repo_git("log", "-1", "--format=%an <%ae>|%cn <%ce>|%s|%b", sha).strip(),
                         f"overgear <overgear@localhost>|overgear <overgear@localhost>|build(llama): move the pin to b101 (overgear bump {bump_id})|")
        changed = sorted(self.repo_git("show", "--name-status", "--format=", sha).splitlines())
        self.assertEqual(changed, sorted(["D\tscripts/fake-patches/" + self.c, "M\tscripts/fake-patches/" + self.a, "M\tscripts/fake-patches/" + self.b, "M\tdocs/amd-rdna3.md", "M\tdocs/multi-engine.md", "M\tdocs/notes.md",
                                         "M\tscripts/build-fake.sh"]))
        self.assertEqual(self.status(), sorted(["A  staged.txt", " M other.md"]))  # what else was changed or staged is as it was
        self.assertEqual(bumpfile.load(bump_id)["adopt"]["commit"], sha)
        self.assertIn(f"The commit is `{sha}`", read(bumpfile.bump_dir(bump_id), "BUMP.md"))
        with self.assertRaisesRegex(bumpfile.BumpError, f"bump {bump_id} is committed already: {sha}"):
            bumpadopt.commit(bump_id, repo=self.repo)
        with self.assertRaisesRegex(bumpfile.BumpError, f"bump {bump_id} is adopted already and committed .{sha}."):
            self.adopt(bump_id)

    def test_a_file_of_the_lists_that_the_driver_did_not_change_is_not_committed(self):
        bump_id = self.adopted()
        sha = bumpadopt.commit(bump_id, repo=self.repo)
        changed = self.repo_git("show", "--name-only", "--format=", sha).splitlines()
        self.assertNotIn("README.md", changed)
        self.assertNotIn("overgear/code.py", changed)
        self.assertNotIn("overgear/exams/gone.json", changed)

    def test_the_exam_and_the_arms_file_of_the_coupled_lists_are_committed_when_changed(self):
        bump_id = self.adopted()
        write(self.repo, "overgear/exams/gone.json", json.dumps({"id": "gone", "family": "llama", "base_patches": []}))
        write(self.repo, "README.md", "Readme: the engines run b101.\n")
        sha = bumpadopt.commit(bump_id, repo=self.repo)
        changed = self.repo_git("show", "--name-only", "--format=", sha).splitlines()
        self.assertIn("overgear/exams/gone.json", changed)
        self.assertIn("README.md", changed)

    def test_commit_is_refused_before_the_adoption_and_while_it_is_not_done(self):
        bump_id = self.mixed_bump()
        with self.assertRaisesRegex(bumpfile.BumpError, f"bump {bump_id} is replayed: only an adopted bump is committed"):
            bumpadopt.commit(bump_id, repo=self.repo)
        self.build_error = "the build failed"
        with self.assertRaisesRegex(bumpfile.BumpError, "the build failed"):
            self.adopt(bump_id)
        with self.assertRaisesRegex(bumpfile.BumpError, f"bump {bump_id} is adopting: only an adopted bump is committed"):
            bumpadopt.commit(bump_id, repo=self.repo)
        self.assertEqual(self.repo_git("log", "--oneline").count("\n"), 1)  # no commit was made

    def test_the_old_ref_is_the_tag_of_the_pin_in_the_mirror_else_its_digits(self):
        bump_id = self.mixed_bump()
        data = bumpfile.load(bump_id)
        self.assertEqual(bumpdocs._ref_from(data), "b100")
        self.assertEqual(bumpdocs._ref_from({**data, "pin_from": self.before}), "b99")
        untagged = self.commit("no tag here")  # a commit that the mirror has not got (no fetch since)
        self.assertEqual(bumpdocs._ref_from({**data, "pin_from": untagged}), untagged[:12])
        self.assertEqual(bumpdocs._ref_from({**data, "pin_from": "0" * 40}), "0" * 12)


class AdoptStrataTest(AdoptBase):
    """A Strata family: the table is the README of the patch directory, with its Checked column; the old ref is a tag of the pattern."""

    FAMILY, OLD_TAG, NEW_TAG, MEASURED = "strata-q4", "v0.2.1", "v0.2.2", "s"

    def setUp(self):
        super().setUp()
        family = trees.Family("strata-q4", self.checkout, self.script, self.patch_dir)
        patcher = mock.patch.dict(trees.FAMILIES, {"strata-q4": family})
        patcher.start()
        self.addCleanup(patcher.stop)
        table = {**TABLE, "workloads": ["u2"], "checks": [*TABLE["checks"], {"name": "parity", "argv": ["ctest", "--test-dir", "{build}"], "gpu": True}]}
        write(self.tables, "strata-q4.json", json.dumps(table))
        self.add_model("s", "strata-q4", 524288)
        git(self.up, "tag", self.OLD_TAG, self.pin)
        write(self.repo, "scripts/fake-patches/README.md", STRATA_README)
        write(self.repo, "docs/multi-engine.md", "# Multi-engine\n\nnothing about the patches here\n")

    def test_a_strata_bump_is_adopted_with_the_checked_cell_and_the_old_tag(self):
        self.numerics = {}
        bump_id = self.mixed_bump()
        data = bumpfile.load(bump_id)
        self.assertEqual(data["family"], "strata-q4")
        self.adopt(bump_id)
        readme = read(self.patch_dir, "README.md")
        date = bumpfile.load(bump_id)["adopt"]["date"]
        row = next(line for line in readme.splitlines() if line.startswith("| 0002-vulkan-second"))
        self.assertEqual(row, f"| 0002-vulkan-second | the second | second checked (docs/amd-rdna3.md); ported to v0.2.2 on {date} (overgear bump {bump_id}, job {self.entry(bump_id, self.b)['job']}): "
                              "build, differs, parity, adapter passed, numerics passed |")
        self.assertNotIn("| 0003-third-third |", readme)
        self.assertIn(f"Dropped at the move from v0.2.1 to v0.2.2 ({date}), because upstream has them: 0003-third-third.", " ".join(readme.split()))
        self.assertEqual(sorted(os.listdir(self.patch_dir)), ["0001-other-first.patch", "0002-vulkan-second.patch", "README.md"])
        self.assertEqual(self.builds[0][0], "strata-q4")
        self.assertIn("# Patches to upstream Strata v0.2.1", readme)  # the title that names the old ref is the driver's (listed)
        mentions = [(entry["path"], entry["text"]) for entry in bumpfile.load(bump_id)["adopt"]["mentions"]]
        self.assertIn(("scripts/fake-patches/README.md", "# Patches to upstream Strata v0.2.1 for `strata-q4`"), mentions)
        self.assertIn(("scripts/fake-patches/README.md", "Dropped at the move from v0.2.0 to v0.2.1 (2026-11-01), because upstream has them: an old one."), mentions)  # the move before
        self.assertFalse([path for path, text in mentions if "v0.2.1 to v0.2.2" in text])  # the move this adoption wrote is not a line to rewrite
        self.assertEqual(bumpfile.load(bump_id)["adopt"]["ref_from"], "v0.2.1")

    def reread(self, bump_id):
        return {entry["path"]: entry["text"] for entry in bumpfile.load(bump_id)["adopt"]["reread"]}

    def test_a_requirements_file_that_the_new_commit_changed_is_listed_for_the_build_script(self):
        self.upstream_extra = {"terminal/requirements.txt": "numpy\n"}
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        self.assertEqual(self.reread(bump_id)["scripts/build-fake.sh"], "terminal/requirements.txt changed between v0.2.1 and v0.2.2: the build installed the new one into the engine's "
                                                                        "virtual environment; read what changed")
        data = bumpfile.load(bump_id)
        same = {**data, "pin_from": data["pin_to"]}  # no file differs between a commit and itself
        self.assertNotIn("scripts/build-fake.sh", [entry["path"] for entry in bumpdocs._reread(same, self.repo, bumpdocs._family_files(same, self.repo))])

    def test_a_requirements_file_that_is_in_neither_commit_is_not_listed(self):
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        self.assertNotIn("scripts/build-fake.sh", self.reread(bump_id))

    def mtp_entry(self, fetch):
        """What the adoption lists for `strata_q4.MTP_REVISION` when the new commit's `terminal/tools/mtp_fetch.py` is `fetch` (None: the commit has no such file)."""
        self.upstream_extra = {} if fetch is None else {"terminal/tools/mtp_fetch.py": fetch}
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        return self.reread(bump_id).get("firemine/engines/strata_q4.py")

    def test_an_mtp_revision_that_the_new_fetch_tool_names_is_not_listed(self):
        self.assertIsNone(self.mtp_entry(f'REVISION = "{strata_q4.MTP_REVISION}"\n'))

    def test_an_mtp_revision_that_the_new_fetch_tool_does_not_name_is_listed(self):
        self.assertEqual(self.mtp_entry('REVISION = "0123456789abcdef"\n'),
                         f"terminal/tools/mtp_fetch.py of v0.2.2 does not name `MTP_REVISION` {strata_q4.MTP_REVISION[:8]}, so `strata-q4-prep` refuses to prepare: move it with the "
                         "checkout, after a new measurement")

    def test_an_mtp_revision_that_cannot_be_checked_is_listed_with_the_reason(self):
        self.assertRegex(self.mtp_entry(None), rf"^cannot check `MTP_REVISION` {strata_q4.MTP_REVISION[:8]} against terminal/tools/mtp_fetch.py of v0.2.2: cannot read .*mtp_fetch.py")

    def test_a_strata_repair_patch_has_a_row_with_a_checked_cell(self):
        bump_id = self.repaired_bump()
        self.adopt(bump_id)
        readme, date = read(self.patch_dir, "README.md"), bumpfile.load(bump_id)["adopt"]["date"]
        name = "0004-repair-strata-q4.patch"
        job = self.entry(bump_id, name)["job"]
        row = next(line for line in readme.splitlines() if line.startswith("| 0004-repair-strata-q4"))
        self.assertEqual(row, f"| 0004-repair-strata-q4 | repairs the series at v0.2.2 for strata-q4: checks failed: backend-ops | ported to v0.2.2 on {date} (overgear bump {bump_id}, job {job}): "
                              "build, differs, parity, adapter passed, numerics passed |")
        self.assertEqual(sorted(os.listdir(self.patch_dir)), ["0001-other-first.patch", "0002-vulkan-second.patch", name, "README.md"])
        self.assertLess(readme.index("| 0002-vulkan-second"), readme.index("| 0004-repair-strata-q4"))
        self.assertLess(readme.index("| 0004-repair-strata-q4"), readme.index("Dropped at the move from v0.2.1 to v0.2.2"))

    def test_a_strata_numerics_that_was_skipped_takes_only_the_owners_words(self):
        self.numerics = {"s": ("skipped", "the plan was refused: strata-q4 has no numerics here")}
        bump_id = self.mixed_bump()
        slug = f"bump-{bump_id}-s"
        for name, variant in (("pinned", None), ("variant", self.final_job(bump_id))):  # the server is a file of the engine's tree, and so another word in each
            self.arm(slug, name, variant, engine="strata-q4", model_id="s", options={"max_context": 524288, "spec": 3}, argv=["python3", f"/trees/{variant or 'pinned'}/server.py", "--port", "18100"])
        probes = [(slug, "probes/pinned", "probes/variant")]
        with self.assertRaisesRegex(bumpfile.BumpError, r"^[^;]*only the user's words[^;]*$"):  # a probe stands in for a llama.cpp numerics alone, and this one is no reason of its own
            self.adopt(bump_id, probes=probes)
        self.adopt(bump_id, probes=probes, numerics_skipped_ok="the user accepts it")
        self.assertIn("accepted on the user's words", bumpfile.load(bump_id)["adopt"]["basis"]["s"])
        self.assertIn("numerics s skipped (the plan was refused: strata-q4 has no numerics here); accepted on the user's words", read(self.patch_dir, "README.md").replace("\n", " "))


    def test_a_strata_adoption_goes_back_with_its_whole_readme(self):
        """The README is about the patches from its first line to its last, so what the driver rewrote in it for the new version goes back with the table. A Strata engine has no list of
        architectures: a model on it is no reason to keep it."""
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        git(self.checkout, "commit", "-q", "--allow-empty", "-m", "the new version")  # as the build script does; the configuration here names no build, so the checkout alone says that the engine moved
        write(self.patch_dir, "README.md", read(self.patch_dir, "README.md").replace("# Patches to upstream Strata v0.2.1", "# Patches to upstream Strata v0.2.2"))
        bumpadopt.commit(bump_id, repo=self.repo)
        self.add_model("t", "strata-q4", 524288, arch="newarch")
        self.assertEqual(bumpadopt.undo(bump_id, note=self.notes.append, repo=self.repo)["state"], "undone")
        self.assertEqual((read(self.patch_dir, "README.md"), sorted(os.listdir(self.patch_dir)), self.status()), (STRATA_README, [self.a, self.b, self.c, "README.md"], []))
        self.assertEqual((read(self.repo, "scripts/build-fake.sh"), self.options), (self.script_text, [[], ["--back"]]))
        self.assertEqual(self.repo_git("log", "-1", "--format=%s").strip(), f"build(strata-q4): back to v0.2.1 (overgear bump {bump_id} undone)")
        self.assertFalse([note for note in self.notes if "not taken back" in note])


class UndoTest(TwoFolders, AdoptBase):
    """`undo` takes an adoption back: the files, the engine and, when it was committed, one commit that says so."""

    # ---- an adoption

    def ready(self, bump_id=None):
        """A bump that can be adopted, on an engine that was built at the old pin; `self.before` is the repository as it is before the adoption."""
        bump_id = bump_id or self.mixed_bump()
        self.build_in("a")
        self.lead_to("a")
        self.before = self.files()
        return bump_id

    def adopted(self, commit=False, bump_id=None):
        bump_id = self.ready(bump_id)
        self.adopt(bump_id)
        if commit:
            bumpadopt.commit(bump_id, repo=self.repo)
        return bump_id

    def failed_adoption(self, bump_id=None):
        """An adoption whose build failed: the files are written, and no name changed place."""
        bump_id = self.ready(bump_id)
        self.build_error = "the script failed"
        with self.assertRaisesRegex(bumpfile.BumpError, "the script failed"):
            self.adopt(bump_id)
        self.build_error = None
        return bump_id

    def again(self):
        """The same move once more, after an undo: a new bump, run to its end."""
        bump_id = bump.new(self.FAMILY, to=self.NEW_TAG, note=self.notes.append)
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        self.assertEqual(bumpfinal.run(bump_id, [self.MEASURED], "local", note=self.notes.append), "replayed")
        return bump_id

    # ---- what it gives back

    def test_undo_before_the_commit_gives_back_the_files_and_a_clean_status(self):
        bump_id = self.adopted()
        data, adopted = bumpfile.load(bump_id), self.files()
        self.assertEqual(self.in_use(), ("vulkan.b", data["pin_to"]))
        found = self.undo(bump_id, "a model does not start on it")
        self.assertEqual((self.files(), self.status(), self.subjects()), (self.before, [], ["the repository"]))
        self.assertTrue(os.access(self.script, os.X_OK))
        self.assertEqual((self.options, self.in_use()), ([[], ["--back"]], ("vulkan.a", data["pin_from"])))
        self.assertEqual(found, bumpfile.load(bump_id))
        self.assertEqual((found["state"], sorted(found["undo"])), ("undone", sorted(bumpfile.UNDO_KEYS)))
        self.assertEqual([found["undo"][key] for key in ("steps", "why", "rebuilt", "commit")], [list(bumpfile.UNDO_STEPS), "a model does not start on it", False, None])
        kept = os.path.join(bumpfile.bump_dir(bump_id), "undone.patch")
        self.assertIn(f"\n+PIN={data['pin_to']} ", read(os.path.dirname(kept), "undone.patch"))
        self.repo_git("apply", kept)  # nothing of the adoption is lost: the difference makes it again
        self.assertEqual(self.files(), adopted)

    def test_undo_after_the_commit_makes_one_commit_that_moves_pin_and_patches_back(self):
        bump_id = self.adopted(commit=True)
        moved = read(self.repo, self.RECORD)
        data = self.undo(bump_id, "it does not start")
        self.assertEqual(self.subjects(), [f"build(llama): back to b100 (overgear bump {bump_id} undone)", f"build(llama): move the pin to b101 (overgear bump {bump_id})", "the repository"])
        self.assertEqual(data["undo"]["commit"], self.repo_git("rev-parse", "HEAD").strip())
        self.assertEqual(self.repo_git("log", "-1", "--format=%an <%ae>|%cn <%ce>").strip(), "overgear <overgear@localhost>|overgear <overgear@localhost>")
        self.assertEqual(self.status(), [])
        after = self.files()
        self.assertEqual({name: content for name, content in after.items() if name != self.RECORD}, {name: content for name, content in self.before.items() if name != self.RECORD})
        self.assertIn(f"\nPIN={self.pin}   # tag b100, 2026-12-01\n", read(self.repo, "scripts/build-fake.sh"))
        self.assertEqual(sorted(os.listdir(self.patch_dir)), [self.a, self.b, self.c])
        to, back = f"## llama moved to b101 by overgear ({data['adopt']['date']})", f"## llama moved back to b100 by overgear ({data['undo']['date']})"
        record = read(self.repo, self.RECORD)
        self.assertEqual([line for line in record.splitlines() if line.startswith("## ")], [to, back, "## What would make the models faster here"])
        section = self.section(back)
        for words in (f"bump `{bump_id}`", data["adopt"]["commit"], f"from `{data['pin_to']}` (b101) back to `{self.pin}` (b100)", "it does not start", "the build of before was still there"):
            self.assertIn(words, section)
        self.assertNotIn("{{", section)
        self.assertEqual(record.replace(section + "\n", ""), moved)  # the record of the move is history: it stays, as everything else does
        self.assertEqual((self.options, self.in_use(), data["undo"]["rebuilt"]), ([[], ["--back"]], ("vulkan.a", data["pin_from"]), False))
        self.assertFalse(os.path.exists(os.path.join(bumpfile.bump_dir(bump_id), "undone.patch")))  # git has it

    def test_undo_leaves_a_script_that_changed_since_as_it_is_but_for_its_pin(self):
        bump_id = self.adopted(commit=True)
        changed = read(self.repo, "scripts/build-fake.sh").replace("GEOMETRY=none", "GEOMETRY=q4").replace("before it: b100", "before it: b101")
        write(self.repo, "scripts/build-fake.sh", changed)
        self.commit_repo("a flag of the build")
        self.undo(bump_id)
        self.assertEqual(read(self.repo, "scripts/build-fake.sh"), re.sub(r"(?m)^PIN=.*$", f"PIN={self.pin}   # tag b100, 2026-12-01", changed))
        self.assertEqual(self.status(), [])

    def test_a_table_that_changed_since_stays_and_is_named(self):
        bump_id = self.adopted(commit=True)
        changed = read(self.repo, "docs/multi-engine.md").replace("| 0001 | other: the first |", "| 0001 | other: the first, measured again |")
        write(self.repo, "docs/multi-engine.md", changed)
        self.commit_repo("a row of the table")
        data = self.undo(bump_id)
        self.assertEqual(read(self.repo, "docs/multi-engine.md"), changed)
        self.assertEqual(sorted(os.listdir(self.patch_dir)), [self.a, self.b, self.c])
        said = "the patch table of docs/multi-engine.md was changed after the adoption"
        self.assertIn(f"not taken back, read it again: {said}", self.notes)
        self.assertIn(f"it may speak of b101:\n\n- {said}\n", self.section(f"## llama moved back to b100 by overgear ({data['undo']['date']})"))
        self.assertNotIn("docs/multi-engine.md", self.repo_git("show", "--name-only", "--format=").splitlines())

    def test_of_a_document_that_changed_elsewhere_the_section_of_the_patches_goes_back(self):
        bump_id = self.adopted(commit=True)
        write(self.repo, "docs/multi-engine.md", read(self.repo, "docs/multi-engine.md").replace("Nothing about the pin.", "A sentence of after."))
        self.commit_repo("another section")
        self.undo(bump_id)
        self.assertEqual(read(self.repo, "docs/multi-engine.md"), LLAMA_DOC.replace("Nothing about the pin.", "A sentence of after."))
        self.assertFalse([note for note in self.notes if "not taken back" in note])

    def test_what_the_driver_changed_with_the_adoption_stays_and_is_named(self):
        """The driver rewrote the lines that named the old version: after the undo they name the version that is gone, and nobody would look. An adoption with no commit gives the four paths back
        whole, one with a commit only the parts that it wrote, because the rest may have been changed again since."""
        for commit in (False, True):
            with self.subTest(commit=commit):
                self.notes.clear()
                bump_id = self.ready(self.again() if commit else None)
                self.adopt(bump_id)
                for name, old, new in (("docs/notes.md", "b100 is old", "b101 is current"), ("scripts/build-fake.sh", "before it: b100", "before it: b101"),
                                       ("docs/multi-engine.md", "Nothing about the pin.", "The pin is b101.")):
                    write(self.repo, name, read(self.repo, name).replace(old, new))
                if commit:
                    bumpadopt.commit(bump_id, repo=self.repo)
                data = self.undo(bump_id)
                named = [note.removeprefix("not taken back, read it again: ") for note in self.notes if note.startswith("not taken back")]
                self.assertEqual(read(self.repo, "docs/notes.md"), "line one\nthe pin b101 is current\n")
                if commit:
                    self.assertEqual(named, ["docs/notes.md was changed with the adoption", "scripts/build-fake.sh was changed with the adoption in more than its `PIN=` line",
                                             "docs/multi-engine.md was changed with the adoption in more than its patch table"])
                    self.assertIn("it may speak of b101:\n\n" + "\n".join(f"- {each}" for each in named) + "\n", self.section(f"## llama moved back to b100 by overgear ({data['undo']['date']})"))
                    self.assertEqual((self.status(), read(self.repo, "docs/multi-engine.md")), ([], LLAMA_DOC.replace("Nothing about the pin.", "The pin is b101.")))
                    self.assertEqual(read(self.repo, "scripts/build-fake.sh"), self.script_text.replace("before it: b100", "before it: b101"))
                else:
                    self.assertEqual((named, self.status()), (["docs/notes.md was changed with the adoption"], [" M docs/notes.md"]))
                    self.assertEqual((read(self.repo, "docs/multi-engine.md"), read(self.repo, "scripts/build-fake.sh")), (LLAMA_DOC, self.script_text))
                    self.repo_git("checkout", "--", "docs/notes.md")

    def test_an_adoption_that_was_killed_anywhere_is_taken_back_whole(self):
        """After any of its steps, and in the middle of the change of the patch files, where the old ones are gone (with their directory) and the new ones are not all there yet."""
        def after(step):
            original = getattr(bumpadopt._Adopting, "step_" + step)

            def killed(working):
                original(working)
                raise Killed

            return mock.patch.object(bumpadopt._Adopting, "step_" + step, killed)

        def after_copies(count):
            original, made = shutil.copyfile, []

            def killed(source, target):
                if len(made) == count:
                    raise Killed
                made.append(target)
                return original(source, target)

            return mock.patch.object(shutil, "copyfile", killed)

        cuts = {"nothing written": mock.patch.object(bumpadopt._Adopting, "step_pin", side_effect=Killed), "no copy": after_copies(0), "one copy": after_copies(1), **{step: after(step) for step in bumpfile.ADOPT_STEPS}}
        for number, (where, cut) in enumerate(cuts.items()):
            with self.subTest(where):
                bump_id = self.ready(self.again() if number else None)
                with cut, self.assertRaises(Killed):
                    self.adopt(bump_id)
                self.assertEqual(bumpfile.load(bump_id)["state"], "adopting")
                data = self.undo(bump_id)
                self.assertEqual((data["state"], self.files(), self.status(), self.in_use()), ("undone", self.before, [], ("vulkan.a", data["pin_from"])))
                kept = os.path.exists(os.path.join(bumpfile.bump_dir(bump_id), "undone.patch"))
                self.assertEqual(kept, where != "nothing written")
                self.assertIn("The adoption had no commit, so the undo makes none" + (": what it had written is in `undone.patch`.\n" if kept else ".\n"), read(bumpfile.bump_dir(bump_id), "BUMP.md"))

    # ---- the engine

    def test_undo_after_a_build_that_failed_changes_no_engine(self):
        """The script is not even run: when the other folder is of the old pin too (the engine was built twice at that pin, and the build that failed did not get as far as that folder), `--back` may lead
        the name there, to an older build than the one that was in use before the adoption."""
        bump_id = self.failed_adoption()
        data = self.undo(bump_id)
        self.assertEqual((self.options, data["undo"]["rebuilt"]), ([[]], False))
        self.assertEqual((self.in_use(), sorted(os.listdir(os.path.dirname(self.engine)))), (("vulkan.a", data["pin_from"]), ["vulkan", "vulkan.a"]))
        self.assertEqual((self.files(), self.status()), (self.before, []))
        self.assertIn("the engine is at b100 already: the build script is not run", self.notes)
        self.build_in("b")
        bump_id = self.failed_adoption(self.again())
        data = self.undo(bump_id)
        self.assertEqual((self.in_use(), data["undo"]["rebuilt"], data["state"]), (("vulkan.a", data["pin_from"]), False, "undone"))

    def test_a_checkout_that_changed_place_without_its_engine_goes_back(self):
        """The names change place one after the other, the checkout's first: a PC that went off between two of them left the engine of before with the checkout of the new version, from which the server of a
        Strata engine runs."""
        bump_id = self.failed_adoption()
        git(self.checkout, "commit", "-q", "--allow-empty", "-m", "the new version")
        self.undo(bump_id)
        self.assertEqual((self.options, self.in_use()[0]), ([[], ["--back"]], "vulkan.a"))

    def test_an_undo_does_not_end_while_a_build_script_still_runs(self):
        """The script of an adoption that was killed goes on, and leads the names to the new version when it ends: that the engine is the one of before now is not enough."""
        bump_id = self.failed_adoption()
        lock = os.path.join(os.path.dirname(self.checkout), "build-place.lock")
        self.build_error = f"scripts/build-fake.sh failed with exit code 1; the last lines of undo-back.log:\nerror: another build script runs ({lock})"
        with open(lock, "w", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(bumpfile.BumpError, "another build script runs"):
                self.undo(bump_id)
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["undo"]["steps"], data["undo"]["rebuilt"], self.options), ("undoing", ["files"], None, [[], ["--back"]]))
        self.build_error = None
        self.assertEqual((self.undo(bump_id)["state"], len(self.options), self.in_use()[0]), ("undone", 2, "vulkan.a"))

    def test_undo_builds_the_old_pin_when_the_other_folder_is_another_build(self):
        bump_id = self.adopted(commit=True)
        self.build_in("a", pin="e" * 40)
        data = self.undo(bump_id)
        self.assertEqual((self.options, data["undo"]["rebuilt"], self.in_use()), ([[], ["--back"], []], True, ("vulkan.a", data["pin_from"])))
        self.assertEqual([os.path.basename(log) for _, _, log, _ in self.builds], ["adopt-build.log", "undo-back.log", "undo-build.log"])  # the refusal stays to be read
        self.assertIn("built again", self.section(f"## llama moved back to b100 by overgear ({data['undo']['date']})"))

    def test_an_old_pin_that_was_built_again_is_said_when_it_is_there_also_by_the_undo_that_goes_on(self):
        bump_id = self.adopted(commit=True)
        self.build_in("a", pin="e" * 40)

        def failing(family, repo, log, note, *options):
            if not options:
                raise bumpfile.BumpError("the compiler failed")
            self.fake_build(family, repo, log, note, *options)

        def killed(family, repo, log, note, *options):
            self.fake_build(family, repo, log, note, *options)
            if not options:
                raise Killed

        for build, end, folder in ((failing, bumpfile.BumpError, "vulkan.b"), (killed, Killed, "vulkan.a")):
            with self.subTest(end=end), mock.patch.object(bumpadopt, "_run_build", build), self.assertRaises(end):
                self.undo(bump_id)
            self.assertEqual((bumpfile.load(bump_id)["undo"]["steps"], self.in_use()[0]), (["files"], folder))
            self.assertIn("undo: steps done files; the engine has not gone back yet; no commit\n", bump.summary(bump_id))
            self.assertIn("Steps done, of files, build, record: files; the engine has not gone back yet. No commit yet.", read(bumpfile.bump_dir(bump_id), "BUMP.md"))
        data = self.undo(bump_id)
        self.assertEqual((data["undo"]["rebuilt"], self.options), (True, [[], ["--back"], ["--back"], []]))  # and it is not built a second time
        self.assertIn("built again", self.section(f"## llama moved back to b100 by overgear ({data['undo']['date']})"))

    def test_a_way_back_that_fails_for_another_reason_builds_nothing_and_the_next_undo_goes_on(self):
        """A build of an hour is no answer to another build script that runs: only the script's own word that the folder of before is not there is."""
        bump_id = self.adopted()
        self.build_error = "scripts/build-fake.sh failed with exit code 1; the last lines of undo-back.log:\nerror: another build script runs (build-place.lock)"
        with self.assertRaisesRegex(bumpfile.BumpError, "another build script runs"):
            self.undo(bump_id)
        data = bumpfile.load(bump_id)
        self.assertEqual((self.options[1:], data["state"], data["undo"]["steps"], data["undo"]["rebuilt"]), ([["--back"]], "undoing", ["files"], None))
        self.build_error = None
        self.assertEqual((self.undo(bump_id)["state"], self.options[2:], self.in_use()[1]), ("undone", [["--back"]], data["pin_from"]))
        with open(os.path.join(trees.REPO_ROOT, "scripts", "build-place.sh"), encoding="utf-8") as handle:
            script = handle.read()
        self.assertIn(bumpadopt.NOTHING_TO_GO_BACK_TO, script)  # the two texts are one
        self.assertIn(f'"$CACHE/{bumpadopt.PLACE_LOCK}"', script)

    def test_an_engine_that_is_not_the_old_one_after_the_script_ends_the_undo_there(self):
        bump_id = self.adopted()
        new = bumpfile.load(bump_id)["pin_to"][:12]
        with mock.patch.object(bumpadopt, "_run_build"), \
                self.assertRaisesRegex(bumpfile.BumpError, rf"the build script ran and the llama-vulkan it left is not provably llama {self.pin[:12]} with the old patches: .* was built at {new}"):
            self.undo(bump_id)
        self.assertEqual((bumpfile.load(bump_id)["state"], bumpfile.load(bump_id)["undo"]["steps"]), ("undoing", ["files"]))

    def test_an_engine_that_still_runs_from_the_undone_build_is_said(self):
        bump_id = self.ready()
        self.adopt(bump_id)
        program = os.path.join(self.engine + ".b", "bin", "llama-server")
        shutil.copy2(shutil.which("sleep"), program)
        os.utime(program, (1000, 1000))  # not newer than the stamp
        child = subprocess.Popen([program, "60"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        said = "llama-vulkan still runs from the build that was undone: it changes at its next start"
        self.undo(bump_id)
        self.assertIn(said, self.notes)
        self.assertIsNone(child.poll())  # nothing stops it

    # ---- an undo that is cut

    def cut(self, bump_id, step, commit):
        """An undo whose process ended after `step` and before the record had it, then the one that goes on."""
        original = getattr(bumpadopt._Undoing, "step_" + step)

        def killed(working):
            original(working)
            raise Killed

        with mock.patch.object(bumpadopt._Undoing, "step_" + step, killed), self.assertRaises(Killed):
            self.undo(bump_id, "the first words")
        done = list(bumpfile.UNDO_STEPS[:bumpfile.UNDO_STEPS.index(step)])
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["undo"]["steps"]), ("undoing", done))
        self.notes.clear()
        data = self.undo(bump_id)
        self.assertEqual((data["state"], data["undo"]["steps"], data["undo"]["why"], data["undo"]["rebuilt"]), ("undone", list(bumpfile.UNDO_STEPS), "the first words", False))
        self.assertEqual([note for note in self.notes if note.endswith("done before, skipped")], [f"step {name}: done before, skipped" for name in done])
        self.assertEqual((self.status(), self.in_use()[1]), ([], data["pin_from"]))
        return data

    def test_an_undo_that_was_killed_goes_on_with_the_step_that_is_left(self):
        for number, step in enumerate(bumpfile.UNDO_STEPS):
            with self.subTest(step=step, commit=False):
                bump_id = self.adopted(bump_id=self.again() if number else None)
                self.cut(bump_id, step, commit=False)
                self.assertEqual((self.files(), self.subjects()), (self.before, ["the repository"]))
                self.assertIn(f"\n+PIN={bumpfile.load(bump_id)['pin_to']} ", read(bumpfile.bump_dir(bump_id), "undone.patch"))  # of the adoption, not of the restored tree
        for step in bumpfile.UNDO_STEPS:
            with self.subTest(step=step, commit=True):
                bump_id, commits = self.adopted(commit=True, bump_id=self.again()), len(self.subjects())
                data = self.cut(bump_id, step, commit=True)
                self.assertEqual((len(self.subjects()), self.subjects()[0]), (commits + 1, f"build(llama): back to b100 (overgear bump {bump_id} undone)"))
                self.assertEqual(data["undo"]["commit"], self.repo_git("rev-parse", "HEAD").strip())
                self.assertEqual(read(self.repo, self.RECORD).count(f"bump `{bump_id}` (commit"), 1)

    def test_an_undo_that_was_killed_while_the_files_went_back_still_has_the_whole_difference(self):
        """The script is back and the patches are not when the step is done again: by then what the adoption had written to the script is nowhere but in the file of the first try."""
        bump_id, restore = self.adopted(), bumpadopt._Undoing.restore

        def killed(working, *paths):
            restore(working, paths[0])
            raise Killed

        with mock.patch.object(bumpadopt._Undoing, "restore", killed), self.assertRaises(Killed):
            self.undo(bump_id)
        self.assertIn(f"PIN={self.pin} ", read(self.repo, "scripts/build-fake.sh"))
        self.assertNotEqual(self.status(), [])
        kept = read(bumpfile.bump_dir(bump_id), "undone.patch")
        self.assertIn(f"\n+PIN={bumpfile.load(bump_id)['pin_to']} ", kept)
        self.undo(bump_id)
        self.assertEqual((self.files(), self.status(), read(bumpfile.bump_dir(bump_id), "undone.patch")), (self.before, [], kept))

    def test_an_undo_that_was_killed_between_its_record_and_its_commit_makes_the_commit(self):
        bump_id = self.adopted(commit=True)
        with mock.patch.object(adopt, "_commit", side_effect=Killed), self.assertRaises(Killed):
            self.undo(bump_id)
        self.assertIn(f" M {self.RECORD}", self.status())
        data = self.undo(bump_id)
        self.assertEqual((self.status(), len(self.subjects()), data["undo"]["commit"]), ([], 3, self.repo_git("rev-parse", "HEAD").strip()))
        self.section(f"## llama moved back to b100 by overgear ({data['undo']['date']})")  # once

    def stands_still(self, bump_id):
        """An undo that stopped after its files went back."""
        with mock.patch.object(bumpadopt._Undoing, "step_build", side_effect=Killed), self.assertRaises(Killed):
            self.undo(bump_id)
        self.assertEqual(bumpfile.load(bump_id)["undo"]["steps"], ["files"])

    def cut_before_its_commit(self, bump_id):
        """An undo that ended between its record and its commit."""
        with mock.patch.object(adopt, "_commit", side_effect=Killed), self.assertRaises(Killed):
            self.undo(bump_id)
        self.assertIn(f" M {self.RECORD}", self.status())

    def test_work_that_came_into_its_files_while_an_undo_stood_still_is_not_committed(self):
        """The files are looked at when it begins, and its commit, which takes them whole, can be a day later. What is taken back with `git checkout`, as the refusal asks, has the undo's own change in it, which is made again."""
        MINE = "WORK OF THE USER"
        cases = (("docs/multi-engine.md", self.stands_still, lambda text: text.replace("Nothing about the pin.", MINE)), ("scripts/build-fake.sh", self.stands_still, lambda text: f"{text}# {MINE}\n"),
                 (f"scripts/fake-patches/{self.a}", self.stands_still, lambda text: f"{MINE}\n{text}"), ("scripts/fake-patches/0009-new.patch", self.stands_still, lambda text: f"{MINE}\n"),
                 ("scripts/fake-patches/notes.txt", self.stands_still, lambda text: f"{MINE}\n"), (self.RECORD, self.stands_still, lambda text: f"{text}\n{MINE}\n"),
                 (self.RECORD, self.cut_before_its_commit, lambda text: f"{text}\n{MINE}\n"))
        for number, (name, stop, edit) in enumerate(cases):
            with self.subTest(file=name, stop=stop.__name__):
                bump_id = self.adopted(commit=True, bump_id=self.again() if number else None)
                stop(bump_id)
                there = os.path.exists(os.path.join(self.repo, name))
                edited = edit(read(self.repo, name) if there else "")
                self.assertIn(MINE, edited)
                write(self.repo, name, edited)
                was = self.files(), self.status(), self.subjects()
                state = self.repo_git("status", "--porcelain", "--", name).strip()
                with self.assertRaises(bumpfile.ERRORS) as caught:
                    self.undo(bump_id)
                self.assertEqual(str(caught.exception), f"bump {bump_id} is not undone: files that it writes have uncommitted changes (git status: {state}): its commit takes the whole files, so work of the "
                                                        "user's in them would go with it; commit or undo them first")
                self.assertEqual((self.files(), self.status(), self.subjects()), was)
                self.assertEqual(self.in_use()[0], "vulkan.b" if name.endswith(".patch") else "vulkan.a")  # no engine is built with a patch that somebody works on, and nothing else keeps it from going back
                if there:
                    self.repo_git("checkout", "HEAD", "--", name)
                else:
                    os.unlink(os.path.join(self.repo, name))
                data = self.undo(bump_id)
                self.assertEqual((data["state"], self.status(), self.subjects()), ("undone", [], [f"build(llama): back to b100 (overgear bump {bump_id} undone)", *was[2]]))
                self.assertEqual({path: content for path, content in self.files().items() if path != self.RECORD}, {path: content for path, content in self.before.items() if path != self.RECORD})
                self.assertEqual(read(self.repo, self.RECORD).count(f"bump `{bump_id}` (commit"), 1)

    def test_an_undo_whose_own_changes_were_taken_back_makes_them_again_before_its_build(self):
        """Who finds changes in no commit may answer with `git reset`. The script would then lead the engine to the pin that it has, the new one, and every undo after it would end the same way."""
        bump_id = self.adopted(commit=True)
        self.stands_still(bump_id)
        self.repo_git("reset", "-q", "--hard")
        data = self.undo(bump_id)
        self.assertEqual((data["state"], self.in_use(), data["undo"]["rebuilt"], self.options), ("undone", ("vulkan.a", data["pin_from"]), False, [[], ["--back"]]))
        self.assertEqual((self.status(), read(self.repo, "scripts/build-fake.sh")), ([], self.script_text))

    def test_an_undo_that_stood_still_while_the_pin_moved_again_does_not_take_the_later_move_back(self):
        bump_id = self.adopted(commit=True)
        self.stands_still(bump_id)
        self.repo_git("reset", "-q", "--hard")
        write(self.repo, "scripts/build-fake.sh", re.sub(r"(?m)^PIN=[0-9a-f]+", "PIN=" + "f" * 40, read(self.repo, "scripts/build-fake.sh")))
        self.commit_repo("a later bump")
        was = self.files(), self.subjects(), self.options[:]
        with self.assertRaisesRegex(bumpfile.BumpError, f"^bump {bump_id} is not undone: the last commit has the pin ffffffffffff in scripts/build-fake.sh, .*: undo first what moved it since, the latest bump first$"):
            self.undo(bump_id)
        self.assertEqual((self.files(), self.subjects(), self.options), was)

    def test_a_patch_that_was_committed_while_an_undo_stood_still_stays(self):
        """Only the patch files of the adoption go back. Before its build, the engine is built with the patch too, as the repository has it; after it, the undo has nothing more to do with the engine."""
        for number, step in enumerate(("build", "record")):
            with self.subTest(before=step):
                bump_id = self.adopted(commit=True, bump_id=self.again() if number else None)
                with mock.patch.object(bumpadopt._Undoing, "step_" + step, side_effect=Killed), self.assertRaises(Killed):
                    self.undo(bump_id)
                name = "scripts/fake-patches/0009-mine.patch"
                write(self.repo, name, "work of the user's\n")
                self.repo_git("add", "--", name)
                self.repo_git("commit", "-q", "-m", "a patch of the user's", "--", name)
                data = self.undo(bump_id)
                self.assertEqual((data["state"], self.status(), data["undo"]["rebuilt"], self.in_use()[1]), ("undone", [], step == "build", data["pin_from"]))
                self.assertEqual((read(self.repo, name), sorted(os.listdir(self.patch_dir))), ("work of the user's\n", [self.a, self.b, self.c, os.path.basename(name)]))
                self.repo_git("rm", "-q", "--", name)
                self.commit_repo("without it")

    def test_work_that_was_committed_while_an_undo_stood_still_stays(self):
        """The other answer to the refusal: with `git commit -a` the undo's own changes go too, and what is left of them, which may be nothing, is what it commits."""
        edited = LLAMA_DOC.replace("Nothing about the pin.", "A sentence of after.")
        for number, (stop, whole) in enumerate(((self.stands_still, True), (self.stands_still, False), (self.cut_before_its_commit, True))):
            with self.subTest(stop=stop.__name__, whole=whole):
                bump_id = self.adopted(commit=True, bump_id=self.again() if number else None)
                stop(bump_id)
                if whole:
                    write(self.repo, "docs/multi-engine.md", edited)
                    self.repo_git("commit", "-q", "-a", "-m", "the work of the day")
                else:  # `git add -p`: the sentence alone
                    committed = self.repo_git("show", "HEAD:docs/multi-engine.md")
                    write(self.repo, "docs/multi-engine.md", committed.replace("Nothing about the pin.", "A sentence of after."))
                    self.repo_git("commit", "-q", "-m", "the work of the day", "--", "docs/multi-engine.md")
                    write(self.repo, "docs/multi-engine.md", edited)
                commits = self.subjects()
                data = self.undo(bump_id)
                own = [] if stop == self.cut_before_its_commit else [f"build(llama): back to b100 (overgear bump {bump_id} undone)"]
                self.assertEqual((data["state"], self.status(), self.subjects(), data["undo"]["commit"]), ("undone", [], own + commits, self.repo_git("rev-parse", "HEAD").strip()))
                self.assertEqual((read(self.repo, "docs/multi-engine.md"), read(self.repo, "scripts/build-fake.sh"), sorted(os.listdir(self.patch_dir))), (edited, self.script_text, [self.a, self.b, self.c]))
                self.section(f"## llama moved back to b100 by overgear ({data['undo']['date']}" + (f", bump {bump_id})" if number else ")"))
                write(self.repo, "docs/multi-engine.md", LLAMA_DOC)
                if self.status():
                    self.commit_repo("the document as it was")

    def test_a_copy_of_the_adoption_that_git_does_not_have_goes_and_a_foreign_patch_stops_the_undo(self):
        """An adoption that was killed between the copy of the patch files and their `git add` left one that is in no commit and no index: the engine of before was not built with it."""
        bump_id, repair = self.failed_adoption(self.repaired_bump()), "0004-repair-hip.patch"
        self.repo_git("rm", "-q", "--cached", "--", f"scripts/fake-patches/{repair}")
        write(self.repo, "scripts/fake-patches/0009-mine.patch", "work of the user's\n")
        was = self.files()
        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not undone: scripts/fake-patches has patches that are neither of before nor of the adoption \(0009-mine.patch\), and the engine of "
                                                    r"before was built without them: take them out of the folder first$"):
            self.undo(bump_id)
        self.assertEqual((self.files(), bumpfile.load(bump_id)["undo"]), (was, None))
        os.unlink(os.path.join(self.patch_dir, "0009-mine.patch"))
        self.undo(bump_id)
        self.assertEqual((self.files(), self.status()), (self.before, []))

    # ---- what it is refused for

    def refused(self, bump_id, words):
        """The undo is refused with these words (whole), and nothing has changed: no file, no engine, no step."""
        def now():
            return self.files(), self.status(), len(self.subjects()), self.in_use(), len(self.options), bumpfile.load(bump_id)
        before = now()
        with self.assertRaises(bumpfile.ERRORS) as caught:
            self.undo(bump_id)
        self.assertEqual((str(caught.exception), now()), (words, before))

    def test_a_bump_that_was_never_adopted_is_not_undone(self):
        bump_id = self.ready()
        for state in ("replayed", "replaying", "conflict", "failed"):
            data = bumpfile.load(bump_id)
            data["state"] = state
            bumpfile.save(data)
            with self.subTest(state):
                self.refused(bump_id, f"bump {bump_id} is {state}: nothing of it was adopted, so there is nothing to undo")
        with self.assertRaisesRegex(bumpfile.BumpError, "no bump p9"):
            self.undo("p9")

    def test_adopt_run_and_commit_refuse_a_bump_that_is_undoing_or_undone(self):
        bump_id = self.adopted()
        calls = (lambda: bumpfinal.run(bump_id, [self.MEASURED], note=self.notes.append), lambda: self.adopt(bump_id), lambda: bumpadopt.commit(bump_id, repo=self.repo))
        with mock.patch.object(bumpadopt._Undoing, "step_build", side_effect=Killed), self.assertRaises(Killed):
            self.undo(bump_id)
        for state, words in (("undoing", f"bump {bump_id} is undoing: `scripts/overgear bump undo {bump_id}` goes on"),
                             ("undone", f"bump {bump_id} is undone: the next try is `scripts/overgear bump new llama`")):
            was = self.files(), len(self.options)
            for number, call in enumerate(calls):
                with self.subTest(state=state, call=number):
                    with self.assertRaises(bumpfile.BumpError) as caught:
                        call()
                    self.assertEqual((str(caught.exception), bumpfile.load(bump_id)["state"], (self.files(), len(self.options))), (words, state, was))
            if state == "undoing":
                self.undo(bump_id)
        self.refused(bump_id, f"bump {bump_id} is undone: the next try is `scripts/overgear bump new llama`")

    def test_an_undo_that_ended_while_an_adoption_waited_for_its_turn_is_not_adopted_over(self):
        """The state is read again once the lock is held: the adoption that failed was taken back in between, and going on with its build would leave the new engine on the old files."""
        bump_id = self.failed_adoption()
        original, undone = bumpfile._OneProcess.__enter__, []

        def enter(lock):
            if not undone:
                undone.append(True)
                self.undo(bump_id)
            return original(lock)

        with mock.patch.object(bumpfile._OneProcess, "__enter__", enter), self.assertRaisesRegex(bumpfile.BumpError, f"^bump {bump_id} is undone: the next try is"):
            self.adopt(bump_id)
        self.assertEqual((self.files(), self.options), (self.before, [[]]))

    def test_undo_is_refused_for_a_model_whose_architecture_the_old_pin_does_not_read(self):
        bump_id = self.adopted(commit=True)
        self.add_model("fresh", "llama-vulkan", arch="newarch")
        words = (f"bump {bump_id} is not undone: fresh (newarch) runs on llama, and b100 does not read it; keep this engine, or move to a later one with scripts/overgear bump new llama")
        self.refused(bump_id, words)
        self.build_in("a", pin="e" * 40)  # the build of before is gone: upstream's source at the old pin says what it read
        self.refused(bump_id, words)
        self.add_model("second", "llama-hip", arch="otherarch")
        self.refused(bump_id, words.replace("fresh (newarch) runs", "fresh (newarch) and second (otherarch) run").replace("does not read it", "does not read them"))
        self.build_in("a", pin=self.pin)
        write(self.engine + ".a", "architectures.txt", "llama\nqwen35\nnewarch\notherarch\n")  # and the list of the build is what counts while it is there
        self.assertEqual(self.undo(bump_id)["state"], "undone")

    def test_undo_is_refused_when_a_patch_was_added_after_the_adoption(self):
        bump_id = self.adopted(commit=True)
        write(self.repo, "scripts/fake-patches/0009-new.patch", "a patch of after\n")
        state = "?? scripts/fake-patches/0009-new.patch"
        self.refused(bump_id, f"bump {bump_id} is not undone: files that it writes have uncommitted changes (git status: {state}): its commit takes the whole files, so work of the user's in them would go "
                              "with it; commit or undo them first")
        self.commit_repo("a patch of after")
        self.refused(bump_id, f"bump {bump_id} is not undone: scripts/fake-patches changed after it (0009-new.patch), and going back would lose them; make a new bump instead")

    def test_undo_is_refused_when_its_record_has_no_place(self):
        bump_id = self.adopted(commit=True)
        write(self.repo, self.RECORD, read(self.repo, self.RECORD).replace("## What would make the models faster here", "## What comes next"))
        self.commit_repo("a heading")
        self.refused(bump_id, "the anchor of the record, the line `## What would make the models faster here` (overgear/templates/bump-undo-record.md), is not a line in docs/amd-rdna3.md")

    def test_an_adoption_that_was_taken_back_by_hand_gives_the_engine_back_too(self):
        """`git revert`, as the procedure had it until now: the files are those of before already, and the engine is still the new one."""
        bump_id = self.adopted(commit=True)
        self.repo_git("revert", "--no-edit", "HEAD")
        data = self.undo(bump_id)
        self.assertEqual((self.in_use(), self.status(), len(self.subjects())), (("vulkan.a", data["pin_from"]), [], 4))
        self.assertEqual(self.repo_git("show", "--name-only", "--format=").split(), [self.RECORD])

    def test_an_adoption_that_was_committed_by_hand_is_refused_with_the_way_out(self):
        """The bump does not know that commit, so nothing tells its files from what else it has."""
        bump_id = self.adopted()
        self.commit_repo("the move, by hand")
        self.refused(bump_id, f"bump {bump_id} is not undone: what it wrote was committed by hand, not with `scripts/overgear bump commit`: take that commit back first (`git revert <hash>`)")
        self.repo_git("revert", "--no-edit", "HEAD")
        data = self.undo(bump_id)
        self.assertEqual((data["state"], data["undo"]["commit"], self.in_use(), self.files(), self.status()), ("undone", None, ("vulkan.a", data["pin_from"]), self.before, []))

    def test_a_pin_that_moved_again_since_is_not_undone(self):
        bump_id = self.adopted(commit=True)
        write(self.repo, "scripts/build-fake.sh", re.sub(r"(?m)^PIN=[0-9a-f]+", "PIN=" + "f" * 40, read(self.repo, "scripts/build-fake.sh")))
        self.commit_repo("a later bump")
        data = bumpfile.load(bump_id)
        self.refused(bump_id, f"bump {bump_id} is not undone: the last commit has the pin ffffffffffff in scripts/build-fake.sh, and this bump moved {data['pin_from'][:12]} to {data['pin_to'][:12]}: "
                              "undo first what moved it since, the latest bump first")

    def test_undo_is_refused_while_a_series_or_a_batch_runs(self):
        bump_id = self.adopted()
        final = batch.Batch.open(bumpfile.load(bump_id)["final"]["batch"])
        ending = "the build script replaces the engine that"
        with self.series_lock(bump_id):
            self.refused(bump_id, f"bump {bump_id} is not undone while series bump of campaign bump-{bump_id}-v is being run: {ending} they measure; wait for them to end")
        with batch._one_runner(final):
            self.refused(bump_id, f"bump {bump_id} is not undone while batch {final.id} is being run: {ending} it measures; wait for it to end")
        job = self.job("t1")
        self.refused(bump_id, f"bump {bump_id} is not undone while job j3 of campaign t1 (overgear numerics-run t1) runs: {ending} they measure; wait for them to end")
        os.unlink(job)
        with open(os.path.join(bumpfile.bump_dir(bump_id), "ADOPT.lock"), "a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.refused(bump_id, "this bump is being adopted or undone by another process")
        # one that begins after the files went back stops it before the engine changes, and the next call goes on with the engine
        original = bumpadopt._Undoing.step_files

        def files_then_a_job(working):
            original(working)
            self.job("t1")

        with mock.patch.object(bumpadopt._Undoing, "step_files", files_then_a_job), \
                self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not undone while job j3 .* runs: it began after the undo did, .*`scripts/overgear bump undo {bump_id}` goes on with the build$"):
            self.undo(bump_id)
        self.assertEqual((bumpfile.load(bump_id)["undo"]["steps"], len(self.options), self.in_use()[0]), (["files"], 1, "vulkan.b"))
        os.unlink(job)
        self.assertEqual((self.undo(bump_id)["state"], self.options[1:]), ("undone", [["--back"]]))

    def test_a_job_that_began_while_the_engine_changed_place_is_said(self):
        bump_id, started = self.adopted(), []
        self.on_build = lambda: started.append(self.job("t1"))
        with self.assertRaisesRegex(bumpfile.BumpError, rf"^bump {bump_id} is not undone while job j3 of campaign t1 \(overgear numerics-run t1\) runs: it began while the build script ran, so it may measure an "
                                                     rf"engine that was replaced under it; the build is not noted as done: .* `scripts/overgear bump undo {bump_id}` does the build again$"):
            self.undo(bump_id)
        self.assertEqual((bumpfile.load(bump_id)["state"], bumpfile.load(bump_id)["undo"]["steps"]), ("undoing", ["files"]))
        os.unlink(started[0])
        self.on_build = None
        self.assertEqual((self.undo(bump_id)["state"], self.options, self.in_use()[0]), ("undone", [[], ["--back"]], "vulkan.a"))

    def test_undo_holds_the_lab_and_the_card_while_the_engine_changes_place(self):
        bump_id = self.adopted()
        held, steps = [], []

        @contextlib.contextmanager
        def watching(step, campaign=None, note=print, **more):
            steps.append(step)
            yield

        self.on_build = lambda: held.append((batch._holder(), bumpfile._locked(paths.gpu_lock_path())))
        with mock.patch.object(powerlog, "watching", watching):
            self.undo(bump_id)
        self.assertEqual((held, steps), ([(f"the undo of bump {bump_id}", True)], [f"bump undo {bump_id}"]))
        self.assertEqual((batch._holder(), bumpfile._locked(paths.gpu_lock_path())), (None, False))

    def test_the_executor_does_not_undo(self):
        bump_id = self.adopted()
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}), mock.patch.object(bumpadopt, "undo") as undo:
            code_, out, err = self.run_command("bump", "undo", bump_id)
        self.assertEqual((code_, out, undo.called), (1, "", False))
        self.assertRegex(err, "^overgear: bump is a call of Claude's: the executor of `exec` may not run it")

    # ---- what is said of it

    def test_the_same_move_made_and_taken_back_twice_on_one_day_has_a_record_for_each(self):
        """The heading of a record has the version and the day: the second try of a day would find the first one's and take it for its own, or be refused for it until midnight."""
        first = self.adopted(commit=True)
        self.undo(first)
        second = self.adopted(commit=True, bump_id=self.again())
        data = self.undo(second)
        date = data["undo"]["date"]
        for heading, bump_id in ((f"## llama moved to b101 by overgear ({date})", first), (f"## llama moved back to b100 by overgear ({date})", first),
                                 (f"## llama moved to b101 by overgear ({date}, bump {second})", second), (f"## llama moved back to b100 by overgear ({date}, bump {second})", second)):
            self.assertIn(f"bump `{bump_id}`", self.section(heading))
        self.assertEqual((len(self.subjects()), self.status()), (5, []))

    def test_an_undo_is_shown_and_checked_on_load(self):
        bump_id = self.adopted()
        self.assertIn("No commit yet: the driver rewrites the lines below", read(bumpfile.bump_dir(bump_id), "BUMP.md"))
        self.undo(bump_id, "a model does not start on it")
        text, report = bump.summary(bump_id), read(bumpfile.bump_dir(bump_id), "BUMP.md")
        self.assertIn(f"-> b101 ({bumpfile.load(bump_id)['pin_to'][:12]}", text)
        self.assertIn("): undone\n", text)
        self.assertIn("undo: steps done files, build, record; the build of before was still there; no commit\n", text)
        self.assertIn("## The undo", report)
        self.assertIn("a model does not start on it", report)
        self.assertNotIn("No commit yet", report)  # nothing commits it any more
        data = bumpfile.load(bump_id)
        for bad in ({"steps": []}, {**data["undo"], "steps": "files"}, "undone"):
            with self.subTest(undo=bad):
                data["undo"] = bad
                with open(os.path.join(bumpfile.bump_dir(bump_id), "BUMP.json"), "w", encoding="utf-8") as handle:
                    json.dump(data, handle)
                with self.assertRaisesRegex(bumpfile.BumpError, "has an undo that is not null or an object"):
                    bumpfile.load(bump_id)

    def test_undo_through_the_command_prints_the_bump_and_keeps_the_words(self):
        bump_id = self.adopted(commit=True)
        with mock.patch.object(trees, "REPO_ROOT", self.repo):
            code_, out, err = self.run_command("bump", "undo", bump_id, "--why", "it does not start")
        self.assertEqual((code_, err), (0, ""), out)
        data = bumpfile.load(bump_id)
        self.assertEqual((data["state"], data["undo"]["why"]), ("undone", "it does not start"))
        for words in ("step files\n", "step build\n", "step record\n", f"bump {bump_id} is undone: llama is at b100 again\n", f"commit {data['undo']['commit']}\n", f"bump {bump_id}: llama {self.pin[:12]} -> b101"):
            self.assertIn(words, out)
        self.assertEqual(self.run_command("bump", "undo")[0], 2)


if __name__ == "__main__":
    unittest.main()
