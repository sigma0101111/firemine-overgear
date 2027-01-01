"""overgear.bumpdocs: the patch table that an adoption edits."""

from __future__ import annotations

import json
import os
import unittest

from overgear import bumpfile

from .bumpbase import AdoptBase, digest, read, write


class PatchContentTest(AdoptBase):
    """`bump adopt` deletes the family's patch files and copies the dossier's, which are what the replay made of the files as they were when the bump was made: a patch edited in
    the days between `new` and `adopt` (port jobs, the final batch) vanished, because only the names were compared."""

    def test_a_patch_edited_after_the_bump_was_made_refuses_the_adoption_and_writes_nothing(self):
        bump_id = self.mixed_bump()
        original = read(self.repo, f"scripts/fake-patches/{self.a}")
        write(self.repo, f"scripts/fake-patches/{self.a}", original.replace("line 5 by firemine", "line 5 by firemine, then edited"))
        self.commit_repo("a patch edited after the bump was made")
        before = self.status()
        with self.assertRaisesRegex(bumpfile.BumpError, rf"{self.a} is not the file that bump {bump_id} replayed \(their content changed after the bump was made"):
            self.adopt(bump_id)
        self.assertEqual((self.status(), self.builds, bumpfile.load(bump_id)["adopt"], bumpfile.load(bump_id)["state"]), (before, [], None, "replayed"))
        self.assertEqual(read(self.repo, "scripts/build-fake.sh"), self.script_text)

    def test_a_patch_that_is_the_file_of_the_bump_is_no_reason(self):
        bump_id = self.mixed_bump()
        self.adopt(bump_id)
        self.assertEqual(bumpfile.load(bump_id)["state"], "adopted")

    def test_every_patch_of_a_new_bump_records_the_digest_of_the_file_it_replays(self):
        bump_id = self.mixed_bump()
        for entry in bumpfile.load(bump_id)["patches"]:
            self.assertEqual(entry["sha256"], digest(os.path.join(self.patch_dir, entry["name"])))

    def test_a_record_with_a_patch_that_has_no_digest_is_refused(self):
        bump_id = self.mixed_bump()
        data = bumpfile.load(bump_id)
        del data["patches"][0]["sha256"]
        with open(os.path.join(bumpfile.bump_dir(bump_id), "BUMP.json"), "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        with self.assertRaisesRegex(bumpfile.BumpError, "a patch of the family with no sha256"):
            bumpfile.load(bump_id)


if __name__ == "__main__":
    unittest.main()
