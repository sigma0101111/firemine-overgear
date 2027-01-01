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

from firemine import config as firemine_config, engines as firemine_engines
from firemine.registry import Registry
from overgear import adopt, arms, brain, campaign, cli, cluefix, clues, findings, fsio, gate, improve, jobs, paths, stats, workloads
from tests.launcher import fixtures

from .test_launcher import refused_url


def slurp(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def a_recorded_file(path="/m/a.gguf"):
    """One entry of `Campaign.record_files`: what an intake leaves in `invariants["files"]`."""
    return {"path": path, "size": 1, "mtime_ns": 1, "sha256": "0" * 64}


def write_report(c, phase):
    """The report of `phase` (`campaign.REPORT_STEPS`) that a phase has before its decision, for a phase that has one."""
    report = campaign.REPORT_STEPS.get(phase)
    if report:
        os.makedirs(os.path.dirname(os.path.join(c.dir, report[0])), exist_ok=True)
        with open(os.path.join(c.dir, report[0]), "w", encoding="utf-8") as handle:
            json.dump({}, handle)


def finish(c, name, text="ok"):
    """Start `name` and close it with a decision, as a driver does once its job and its report are done."""
    c.start_phase(name)
    write_report(c, name)
    c.decide(name, text)


class CampaignTestCase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = os.path.join(scratch.name, "overgear")

    def read(self, c, name):
        return slurp(os.path.join(c.dir, name))


class CreateTest(CampaignTestCase):
    def test_create_writes_three_files(self):
        c = campaign.Campaign.create(self.root, "/m/Gemma-4-E4B-Q8_0.gguf", "Q8_0", 131072)
        self.assertEqual(sorted(os.listdir(c.dir)), ["DIARIO.md", "PIANO.md", "stato.json"])
        self.assertEqual(c.state["slug"], "gemma-4-e4b-q8-0")
        self.assertEqual(c.state["phases"]["intake"]["status"], "pending")
        self.assertEqual(c.state["invariants"]["context"], 131072)
        for name in campaign.PHASES:
            self.assertIn("## " + name, self.read(c, "PIANO.md"))

    def test_state_has_the_documented_keys(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        self.assertEqual(
            sorted(c.state),
            ["best", "created", "hours", "invariants", "jobs", "model_path", "phases", "repo_files", "schema", "slug"],
        )
        self.assertEqual(c.state["schema"], 1)
        self.assertEqual(c.state["model_path"], "/m/a.gguf")
        self.assertEqual(
            c.state["invariants"], {"model": "/m/a.gguf", "quant": "Q8_0", "context": 32768, "files": None}
        )
        self.assertEqual(c.state["jobs"], [])
        self.assertEqual(c.state["best"], {})
        self.assertEqual(c.state["repo_files"], [])
        self.assertEqual(c.state["hours"], [])
        self.assertEqual(list(c.state["phases"]), list(campaign.PHASES))
        for phase in c.state["phases"].values():
            self.assertEqual(phase, {"status": "pending", "decision": None, "skip_reason": None})
        self.assertEqual(c.dir, os.path.join(self.root, "t1"))
        self.assertEqual(json.loads(self.read(c, "stato.json")), c.state)

    def test_create_records_no_files_and_no_hash_key(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t2")
        self.assertEqual(c.state["invariants"], {"model": "/m/a.gguf", "quant": "Q8_0", "context": 32768, "files": None})
        self.assertNotIn("sha256", c.state["invariants"])

    def test_phases_follow_the_spec_order(self):
        self.assertEqual(
            campaign.PHASES,
            ("intake", "quality", "engines", "drafters", "baseline", "profile", "screen", "confirm", "numerics", "adopt"),
        )

    def test_relative_model_path_is_stored_absolute(self):
        c = campaign.Campaign.create(self.root, "models/a.gguf", "Q8_0", 32768, slug="t1")
        self.assertEqual(c.state["model_path"], os.path.abspath("models/a.gguf"))
        self.assertEqual(c.state["invariants"]["model"], os.path.abspath("models/a.gguf"))

    def test_create_refuses_existing_slug(self):
        campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        with self.assertRaisesRegex(campaign.CampaignError, "exists"):
            campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")

    def test_refused_create_leaves_the_existing_dossier_alone(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        c.journal("note", "kept")
        with self.assertRaises(campaign.CampaignError):
            campaign.Campaign.create(self.root, "/m/b.gguf", "Q4_0", 1024, slug="t1")
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["model_path"], "/m/a.gguf")
        self.assertIn("kept", self.read(c, "DIARIO.md"))

    def test_invariants_are_validated(self):
        for quant, context in (("", 32768), ("  ", 32768), ("Q8_0", 0), ("Q8_0", -1), ("Q8_0", "32768"), ("Q8_0", True)):
            with self.subTest(quant=quant, context=context):
                with self.assertRaises(campaign.CampaignError):
                    campaign.Campaign.create(self.root, "/m/a.gguf", quant, context, slug="t1")
        self.assertFalse(os.path.exists(os.path.join(self.root, "t1")))

    def test_piano_is_the_plan_with_empty_headings(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        headings = re.findall(r"^## (.+)$", self.read(c, "PIANO.md"), re.M)
        self.assertEqual(headings, list(campaign.PHASES))

    def test_diario_starts_with_the_creation_entry(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        text = self.read(c, "DIARIO.md")
        self.assertRegex(text, r"(?m)^## \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d created$")
        self.assertIn("/m/a.gguf", text)
        self.assertIn("Q8_0", text)
        self.assertIn("32768", text)


class SlugTest(CampaignTestCase):
    def slug(self, path):
        return campaign.Campaign.create(self.root, path, "Q8_0", 4096).state["slug"]

    def test_slug_is_the_lowercase_stem_with_dashes(self):
        self.assertEqual(self.slug("/m/Gemma-4-E4B-Q8_0.gguf"), "gemma-4-e4b-q8-0")
        self.assertEqual(self.slug("/m/Qwen3.5__4B (abliterated)--Q8_0.gguf"), "qwen3-5-4b-abliterated-q8-0")

    def test_shard_suffix_is_removed(self):
        self.assertEqual(self.slug("/m/Big-Model-Q8_0-00001-of-00004.gguf"), "big-model-q8-0")

    def test_slug_without_alphanumerics_is_refused(self):
        with self.assertRaisesRegex(campaign.CampaignError, "slug"):
            self.slug("/m/---.gguf")

    def test_explicit_slug_must_be_a_plain_name(self):
        for bad in ("", "../x", "a/b", "A b", "-a", "a-", "a--b", "."):
            with self.subTest(slug=bad):
                with self.assertRaisesRegex(campaign.CampaignError, "slug"):
                    campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 4096, slug=bad)
        self.assertFalse(os.path.exists(self.root))

    def test_open_applies_the_same_slug_rule(self):
        with self.assertRaisesRegex(campaign.CampaignError, "slug"):
            campaign.Campaign.open(self.root, "../x")

    def test_lab_and_duels_are_not_campaign_slugs(self):
        # `lab` and `duels` are directories of the campaign root that hold the code jobs' trees and the duels: no campaign may take either.
        for reserved in ("lab", "duels"):
            with self.subTest(slug=reserved):
                with self.assertRaisesRegex(campaign.CampaignError, "reserved"):
                    campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 4096, slug=reserved)
                with self.assertRaisesRegex(campaign.CampaignError, "reserved"):
                    campaign.Campaign.create(self.root, f"/m/{reserved}.gguf", "Q8_0", 4096)  # the slug made from the file name
                with self.assertRaisesRegex(campaign.CampaignError, "reserved"):
                    campaign.Campaign.open(self.root, reserved)
        self.assertFalse(os.path.exists(self.root))
        self.assertEqual(self.slug("/m/lab-2.gguf"), "lab-2")


class PhaseTest(CampaignTestCase):
    def make(self, slug="t1"):
        return campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug=slug)

    def test_phase_needs_previous_decision(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768)
        c.start_phase("intake")
        with self.assertRaisesRegex(campaign.CampaignError, "intake has no decision"):
            c.start_phase("quality")
        c.decide("intake", "pursue llama-vulkan only")
        c.start_phase("quality")
        self.assertEqual(c.state["phases"]["intake"]["status"], "done")

    def test_start_marks_the_phase_running_and_journals_it(self):
        c = self.make()
        c.start_phase("intake")
        self.assertEqual(c.state["phases"]["intake"]["status"], "running")
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state, c.state)
        self.assertRegex(self.read(c, "DIARIO.md"), r"(?m)^## \S+ phase\nintake started\n")

    def test_start_is_refused_while_an_earlier_phase_was_never_run(self):
        c = self.make()
        with self.assertRaisesRegex(campaign.CampaignError, r"intake has no decision.*scripts/overgear intake t1"):
            c.start_phase("baseline")
        self.assertEqual(c.state["phases"]["baseline"]["status"], "pending")

    def test_starting_a_running_phase_changes_nothing(self):
        c = self.make()
        c.start_phase("intake")
        before = self.read(c, "DIARIO.md")
        c.start_phase("intake")
        self.assertEqual(c.state["phases"]["intake"]["status"], "running")
        self.assertEqual(self.read(c, "DIARIO.md"), before)

    def test_require_startable_says_what_start_would_say_and_changes_nothing(self):
        c = self.make()
        c.require_startable("intake")
        c.start_phase("intake")
        c.require_startable("intake")  # running: start is allowed (it changes nothing)
        before = (self.read(c, "stato.json"), self.read(c, "DIARIO.md"))
        with self.assertRaisesRegex(campaign.CampaignError, r"intake has no decision.*scripts/overgear decide t1 intake"):
            c.require_startable("quality")
        c.decide("intake", "go")
        with self.assertRaisesRegex(campaign.CampaignError, "intake is done"):
            c.require_startable("intake")
        c.skip("quality", "x")
        with self.assertRaisesRegex(campaign.CampaignError, "quality is skipped"):
            c.require_startable("quality")
        with self.assertRaisesRegex(campaign.CampaignError, "unknown phase"):
            c.require_startable("nope")
        self.assertEqual(c.state["phases"]["engines"]["status"], "pending")
        self.assertNotEqual(before, (self.read(c, "stato.json"), self.read(c, "DIARIO.md")))  # decide and skip did write; the checks did not
        pending = self.make("t2")
        before = (self.read(pending, "stato.json"), self.read(pending, "DIARIO.md"))
        pending.require_startable("intake")
        self.assertEqual((self.read(pending, "stato.json"), self.read(pending, "DIARIO.md")), before)
        self.assertEqual(pending.state["phases"]["intake"]["status"], "pending")

    def test_a_finished_phase_cannot_be_started_again(self):
        c = self.make()
        c.start_phase("intake")
        c.decide("intake", "go")
        with self.assertRaisesRegex(campaign.CampaignError, "intake is done"):
            c.start_phase("intake")

    def test_unknown_phase_is_refused_everywhere(self):
        c = self.make()
        for call in (
            lambda: c.start_phase("frobnicate"),
            lambda: c.decide("frobnicate", "x"),
            lambda: c.skip("frobnicate", "x"),
        ):
            with self.assertRaisesRegex(campaign.CampaignError, "unknown phase 'frobnicate'"):
                call()

    def test_decide_records_the_text_and_finishes_the_phase(self):
        c = self.make()
        c.start_phase("intake")
        c.decide("intake", "pursue llama-vulkan only")
        self.assertEqual(
            c.state["phases"]["intake"],
            {"status": "done", "decision": "pursue llama-vulkan only", "skip_reason": None},
        )
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state, c.state)
        self.assertRegex(self.read(c, "DIARIO.md"), r"(?m)^## \S+ decision\nintake: pursue llama-vulkan only\n")

    def test_decide_needs_a_running_phase_and_a_text(self):
        c = self.make()
        with self.assertRaisesRegex(campaign.CampaignError, "intake has not started"):
            c.decide("intake", "x")
        c.start_phase("intake")
        for empty in ("", "  \n"):
            with self.assertRaisesRegex(campaign.CampaignError, "decision"):
                c.decide("intake", empty)
        c.decide("intake", "x")
        with self.assertRaisesRegex(campaign.CampaignError, "intake is done"):
            c.decide("intake", "y")
        self.assertEqual(c.state["phases"]["intake"]["decision"], "x")

    def test_skip_needs_reason_and_counts_as_done(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768)
        with self.assertRaises(campaign.CampaignError):
            c.skip("intake", "")
        c.skip("intake", "already classified by the user")
        c.start_phase("quality")

    def test_skip_records_the_reason_and_journals_it(self):
        c = self.make()
        c.skip("intake", "already classified by the user")
        self.assertEqual(
            c.state["phases"]["intake"],
            {"status": "skipped", "decision": None, "skip_reason": "already classified by the user"},
        )
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state, c.state)
        self.assertRegex(self.read(c, "DIARIO.md"), r"(?m)^## \S+ skip\nintake: already classified by the user\n")

    def test_blank_reason_is_refused(self):
        c = self.make()
        with self.assertRaisesRegex(campaign.CampaignError, "reason"):
            c.skip("intake", "   ")
        self.assertEqual(c.state["phases"]["intake"]["status"], "pending")

    def test_skip_follows_the_phase_order_and_refuses_finished_phases(self):
        c = self.make()
        with self.assertRaisesRegex(campaign.CampaignError, "intake has no decision"):
            c.skip("quality", "later")
        c.skip("intake", "x")
        with self.assertRaisesRegex(campaign.CampaignError, "intake is skipped"):
            c.skip("intake", "again")

    def test_a_running_phase_can_be_skipped(self):
        c = self.make()
        c.start_phase("intake")
        c.skip("intake", "owner changed his mind")
        self.assertEqual(c.state["phases"]["intake"]["status"], "skipped")
        c.start_phase("quality")

    def test_every_phase_can_run_in_order(self):
        c = self.make()
        for name in campaign.PHASES:
            finish(c, name, "ok " + name)
        self.assertEqual({p["status"] for p in c.state["phases"].values()}, {"done"})

    def test_a_stale_object_does_not_overwrite_a_newer_decision(self):
        c = self.make()
        other = campaign.Campaign.open(self.root, "t1")
        c.start_phase("intake")
        c.decide("intake", "pursue llama-vulkan only")
        # `other` was opened before the phase ran: its next change must start from the disk, not from its snapshot.
        other.start_phase("quality")
        saved = campaign.Campaign.open(self.root, "t1").state["phases"]
        self.assertEqual(saved["intake"]["decision"], "pursue llama-vulkan only")
        self.assertEqual(saved["quality"]["status"], "running")
        self.assertEqual(other.state, campaign.Campaign.open(self.root, "t1").state)


class JobsTest(CampaignTestCase):
    def test_add_job_lists_the_id_and_a_stale_object_does_not_lose_the_other_one(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        other = campaign.Campaign.open(self.root, "t1")
        c.add_job("j1")
        other.add_job("j2")  # `other` was opened before j1: it must start from the disk
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["jobs"], ["j1", "j2"])
        self.assertEqual(other.state["jobs"], ["j1", "j2"])

    def test_a_blank_id_is_refused(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        with self.assertRaises(campaign.CampaignError):
            c.add_job(" ")
        self.assertEqual(c.state["jobs"], [])


class HoursTest(CampaignTestCase):
    """The ledger of the GPU holds (`overgear.hours` makes the entries)."""

    def test_add_hold_keeps_the_entry_and_a_stale_object_does_not_lose_the_other_one(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        other = campaign.Campaign.open(self.root, "t1")
        first, second = ({"started": "2026-12-22T10:00:00+01:00", "minutes": minutes, "phase": "baseline", "part": "-", "step": "series baseline of t1", "job": "j1", "cut": False} for minutes in (12.5, 3.0))
        c.add_hold(first)
        other.add_hold(second)  # `other` was opened before the first: it must start from the disk
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["hours"], [first, second])

    def test_a_dossier_of_before_the_ledger_opens_and_takes_a_hold(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        state = {key: value for key, value in c.state.items() if key != "hours"}
        with open(os.path.join(c.dir, "stato.json"), "w", encoding="utf-8") as handle:
            json.dump(state, handle)
        opened = campaign.Campaign.open(self.root, "t1")
        self.assertEqual(opened.state["hours"], [])
        opened.add_hold({"minutes": 1.0})
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["hours"], [{"minutes": 1.0}])


class RecordFilesTest(CampaignTestCase):
    FILES = [{"path": "/m/a-00001-of-00002.gguf", "size": 10, "mtime_ns": 5, "sha256": "ab" * 32},
             {"path": "/m/a-00002-of-00002.gguf", "size": 20, "mtime_ns": 6, "sha256": "cd" * 32}]

    def setUp(self):
        super().setUp()
        self.c = campaign.Campaign.create(self.root, "/m/a-00001-of-00002.gguf", "Q8_0", 32768, slug="t1")

    def test_record_files_writes_and_journals(self):
        files = [{"path": "/m/a.gguf", "size": 10, "mtime_ns": 5, "sha256": "ab" * 32}]
        self.c.record_files(files)
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["invariants"]["files"], files)
        self.assertIn("files", self.read(self.c, "DIARIO.md"))

    def test_the_journal_has_the_count_and_the_total_bytes(self):
        self.c.record_files(self.FILES)
        self.assertRegex(self.read(self.c, "DIARIO.md"), r"## \S+ files\n2 files, 30 bytes\n\Z")
        self.c.record_files(self.FILES[:1])
        self.assertRegex(self.read(self.c, "DIARIO.md"), r"## \S+ files\n1 file, 10 bytes\n\Z")

    def test_the_shards_are_kept_in_the_order_given_and_the_other_invariants_are_untouched(self):
        self.c.record_files(self.FILES)
        invariants = campaign.Campaign.open(self.root, "t1").state["invariants"]
        self.assertEqual([f["path"] for f in invariants["files"]], [f["path"] for f in self.FILES])
        self.assertEqual({key: invariants[key] for key in ("model", "quant", "context")},
                         {"model": "/m/a-00001-of-00002.gguf", "quant": "Q8_0", "context": 32768})
        self.assertEqual(list(invariants), ["model", "quant", "context", "files"])

    def test_the_keys_of_an_entry_are_kept_in_one_order(self):
        self.c.record_files([dict(reversed(list(self.FILES[0].items())))])
        self.assertEqual(list(campaign.Campaign.open(self.root, "t1").state["invariants"]["files"][0]), ["path", "size", "mtime_ns", "sha256"])

    def test_a_second_record_replaces_the_first(self):
        self.c.record_files(self.FILES)
        self.c.record_files(self.FILES[:1])
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["invariants"]["files"], self.FILES[:1])

    def test_a_stale_object_does_not_lose_what_another_wrote(self):
        other = campaign.Campaign.open(self.root, "t1")
        self.c.add_job("j1")
        other.record_files(self.FILES)  # `other` was opened before j1: it must start from the disk
        state = campaign.Campaign.open(self.root, "t1").state
        self.assertEqual((state["jobs"], state["invariants"]["files"]), (["j1"], self.FILES))

    def test_what_is_not_a_list_of_complete_files_is_refused_and_nothing_is_written(self):
        before = (self.read(self.c, "stato.json"), self.read(self.c, "DIARIO.md"))
        cases = [None, [], "x", [{"path": "/m/a.gguf", "size": 10, "mtime_ns": 5}], [{**self.FILES[0], "extra": 1}],
                 [{**self.FILES[0], "size": "10"}], [{**self.FILES[0], "path": ""}], [{**self.FILES[0], "sha256": "ab"}],
                 [{**self.FILES[0], "size": True}], ["/m/a.gguf"]]
        for files in cases:
            with self.subTest(files=files):
                with self.assertRaisesRegex(campaign.CampaignError, "files"):
                    self.c.record_files(files)
        self.assertEqual((self.read(self.c, "stato.json"), self.read(self.c, "DIARIO.md")), before)


class PersistenceTest(CampaignTestCase):
    def test_state_survives_reopen_and_journal_appends(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        c.journal("command", "overgear new /m/a.gguf")
        c2 = campaign.Campaign.open(self.root, "t1")
        self.assertEqual(c2.state, c.state)
        self.assertIn("overgear new /m/a.gguf", self.read(c2, "DIARIO.md"))

    def test_journal_entry_format_and_order(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        c.journal("command", "first\nsecond line")
        c.journal("driver", "third\n")
        text = self.read(c, "DIARIO.md")
        self.assertRegex(text, r"(?s)## \S+ command\nfirst\nsecond line\n## \S+ driver\nthird\n\Z")

    def test_journal_refuses_a_kind_that_would_break_the_heading(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        for kind in ("", " ", "two\nlines"):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(campaign.CampaignError, "kind"):
                    c.journal(kind, "x")

    def test_a_note_of_the_plan_is_the_last_item_under_its_phase(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        c.plan_note("quality", "4 refusals\n  of 100")
        c.plan_note("adopt", "the base")
        c.plan_note("quality", "KL20 0.011")
        c.plan_note("quality", "4 refusals of 100")  # a program that was cut between its note and its decision writes both again
        text = self.read(c, "PIANO.md")
        self.assertIn("\n## quality\n- 4 refusals of 100\n- KL20 0.011\n\n## engines\n", text)
        self.assertTrue(text.endswith("\n## adopt\n- the base\n"), text)
        self.assertEqual(re.findall(r"^## (.+)$", text, re.M), list(campaign.PHASES))

    def test_a_note_leaves_what_a_driver_wrote_where_it_is(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        with open(os.path.join(c.dir, "PIANO.md"), "w", encoding="utf-8") as handle:
            handle.write("# PIANO t1\n\nfirst the speed\n\n## quality\nas the card says\n\n\n## engines\nboth\n")
        c.plan_note("quality", "KL20 0.011")
        self.assertEqual(self.read(c, "PIANO.md"), "# PIANO t1\n\nfirst the speed\n\n## quality\nas the card says\n- KL20 0.011\n\n\n## engines\nboth\n")
        c.plan_note("adopt", "the base")  # a heading that he took away
        self.assertTrue(self.read(c, "PIANO.md").endswith("## engines\nboth\n\n## adopt\n- the base\n"))

    def test_a_note_is_of_a_phase_and_has_words(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        before = self.read(c, "PIANO.md")
        for phase, note in (("improve", "x"), ("quality", " \n")):
            with self.subTest(phase=phase), self.assertRaises(campaign.CampaignError):
                c.plan_note(phase, note)
        self.assertEqual(self.read(c, "PIANO.md"), before)

    def test_save_writes_the_state_as_it_is_and_leaves_no_temporary_file(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        c.state["jobs"].append("j1")
        c.state["best"]["w2"] = 101.5
        c.save()
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["jobs"], ["j1"])
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["best"], {"w2": 101.5})
        self.assertEqual(sorted(os.listdir(c.dir)), ["DIARIO.md", "PIANO.md", "stato.json"])

    def test_a_failed_save_keeps_the_old_file(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        before = self.read(c, "stato.json")
        c.state["best"]["bad"] = object()
        with self.assertRaises(TypeError):
            c.save()
        self.assertEqual(self.read(c, "stato.json"), before)
        self.assertEqual(sorted(os.listdir(c.dir)), ["DIARIO.md", "PIANO.md", "stato.json"])

    def test_open_missing_campaign_names_the_slug_and_root(self):
        with self.assertRaisesRegex(campaign.CampaignError, "no campaign 'nope'"):
            campaign.Campaign.open(self.root, "nope")

    def test_open_refuses_an_unreadable_or_foreign_state(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        path = os.path.join(c.dir, "stato.json")
        with open(path, "w") as handle:
            handle.write("{not json")
        with self.assertRaisesRegex(campaign.CampaignError, "stato.json"):
            campaign.Campaign.open(self.root, "t1")
        with open(path, "w") as handle:
            json.dump({"schema": 2, "slug": "t1"}, handle)
        with self.assertRaisesRegex(campaign.CampaignError, "schema"):
            campaign.Campaign.open(self.root, "t1")


class ImproveStepBase(CampaignTestCase):
    """A campaign that adopted an arm of strata-nemochonk."""

    def setUp(self):
        super().setUp()
        self.c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        for name in campaign.PHASES:
            self.c.skip(name, "test")
        self.c.state["phases"]["adopt"].update(status="done", decision="adopted")
        self.c.save()
        self.adopted("strata-nemochonk")
        patch = mock.patch.object(firemine_config, "load", return_value={"data_dir": self.root})
        patch.start()
        self.addCleanup(patch.stop)

    def put(self, *names, data):
        path = os.path.join(self.c.dir, *names)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def adopted(self, engine: str) -> None:
        self.put("adopt", "ADOPT.json", data={"start": {"engine": engine, "options": {}}})

    def ran(self, **last) -> None:
        self.put("improve", "IMPROVE.json", data={"runs": [{"finished": True, "stopped": False, "ended": "x"}, {"finished": False, "stopped": False, "ended": "x", **last}]})


class ImproveStepTest(ImproveStepBase):
    """After the adoption `next` offers the loop of `improve` while it has something to do, for an engine that has a table of findings."""

    def test_it_is_offered_until_it_has_finished_or_was_stopped(self):
        line, complete = "scripts/overgear improve t1", "campaign complete: every phase is done or skipped"
        self.assertEqual(self.c.next_step(), line)
        self.ran()  # the budget ended it
        self.assertEqual(self.c.next_step(), line)
        self.ran(ended=None)  # killed
        self.assertEqual(self.c.next_step(), line)
        self.ran(finished=True)
        self.assertEqual(self.c.next_step(), complete)
        self.ran(stopped=True)  # a person ended it: a driver that follows `next` does not start it again
        self.assertEqual(self.c.next_step(), complete)

    def test_the_job_of_the_loop_is_waited_for(self):
        with mock.patch.object(campaign.Campaign, "_running_job", return_value="j9"):
            self.assertEqual(self.c.next_step(), "scripts/overgear wait t1 j9")

    def test_a_finished_loop_is_offered_again_when_its_table_changed(self):
        line, last = "scripts/overgear improve t1", {"finished": True, "stopped": False, "ended": "x"}
        table, waits = findings.digest("strata-nemochonk"), {"kind": "upstream", "state": "waiting"}
        for round_, run, again in (({"table": table}, last, False), ({"table": "another"}, last, True), ({}, last, True), ({"table": table, "plan": [waits]}, last, True),
                                   ({"table": table, "plan": [{**waits, "state": "job"}]}, last, False), ({"table": "another"}, {**last, "finished": False, "stopped": True}, False)):
            with self.subTest(round_, run=run):
                self.put("improve", "IMPROVE.json", data={"schema": 1, "runs": [run], "start_rounds": 0, "workloads": ["u2"], "rounds": [{"table": "before", "winner": None, "ended": "x"}, {"winner": None, "ended": "x", **round_}]})
                self.assertEqual(self.c.next_step() == line, again)

    def test_a_finished_loop_is_offered_again_for_what_was_closed_under_other_conditions(self):
        """`improve.reopened` says what; a loop that a person stopped is not offered for it."""
        line, table = "scripts/overgear improve t1", findings.digest("strata-nemochonk")
        for reopened, run, again in (([], {"finished": True, "stopped": False}, False), ([{"lever": "threads16"}], {"finished": True, "stopped": False}, True), ([{"lever": "threads16"}], {"finished": False, "stopped": True}, False)):
            with self.subTest(reopened, run=run), mock.patch.object(improve, "reopened", return_value=reopened) as asked:
                self.put("improve", "IMPROVE.json", data={"schema": 1, "runs": [{**run, "ended": "x"}], "start_rounds": 0, "workloads": ["u2"], "rounds": [{"winner": None, "ended": "x", "table": table}]})
                self.assertEqual(self.c.next_step() == line, again)
                if run["finished"]:
                    asked.assert_called_once_with(self.c, "strata-nemochonk", {"data_dir": self.root})

    def test_every_engine_has_a_loop_and_a_campaign_that_adopted_nothing_is_complete(self):
        for engine in ("llama-vulkan", "llama-next-vulkan", "llama-fm-vulkan", "llama-hip", "strata-q4", "strata-inkling", "strata"):
            self.adopted(engine)
            self.assertEqual(self.c.next_step(), "scripts/overgear improve t1")
        self.adopted("strata-nemochonk")
        self.c.state["phases"]["adopt"].update(status="skipped", decision=None, skip_reason="no arm was better")
        self.c.save()
        self.assertTrue(self.c.next_step().startswith("campaign complete"))


class AdoptionStepTest(ImproveStepBase):
    """After the loop `next` names what is left to adopt what it kept: the numbers that miss, then `adopt --again`, for as long as the launcher does not start the arm that the loop stands at."""

    COMPLETE = "campaign complete: every phase is done or skipped"
    ADOPT = "scripts/firemine stop && scripts/overgear adopt t1 --again --arm %s"
    ARMS = {name: {"name": name, "model_id": "m", "engine": "strata-nemochonk", "options": options, "extra_argv": [], "env": {}, "workloads": ["u2"], "sampled": False, "draft_route": None, "config_patch": None, "variant": None}
            for name, options in (("start", {"max_context": 1}), ("improve-r1-best", {"max_context": 1, "lookup": 3}))}

    def setUp(self):
        super().setUp()
        self.binary, self.has = "b1", self.start("start")
        self.arm = os.path.join(self.c.dir, "improve", "ARM.json")
        self.stands = {"start": arms.ArmSpec(**self.ARMS["start"]), "arm": arms.ArmSpec(**self.ARMS["improve-r1-best"]), "series": ["improve-r1-best"], "enough": True, "needs": []}
        for target, name, value in ((firemine_config, "load", lambda: {"data_dir": self.root, "strata_nemochonk": {}}), (improve, "standing", lambda *_: self.stands), (adopt, "start_of", lambda *_: self.has),
                                    (firemine_engines, "from_config", lambda config: {"strata-nemochonk": object()}), (arms, "_binary_sha256", lambda adapter: self.binary), (arms, "server_sha256", lambda adapter: None)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def start(self, name: str, **options) -> dict:
        return {"engine": "strata-nemochonk", "options": {**self.ARMS[name]["options"], **options}, "config_patch": None}

    def kept(self, winner: bool = True) -> None:
        """The loop finished, with a winner that its series on the disk judged against the start, or with none."""
        round_ = {"winner": {"sid": "improve-r1-best"} if winner else None, "base_checks": [], "ended": "x", "table": findings.digest("strata-nemochonk")}
        self.put("improve", "IMPROVE.json", data={"schema": 1, "workloads": ["u2", "u5"], "start_rounds": 0, "rounds": [round_], "runs": [{"finished": True, "stopped": False, "ended": "x"}]})
        self.put("improve", "ARM.json", data=self.ARMS["improve-r1-best"])
        self.put("improve", "START.arm.json", data=self.ARMS["start"])
        self.judged("improve-r1-best")

    def judged(self, sid: str, word: str = "faster", other: str = "no difference measured", old: str = "start") -> None:
        sides = {"%s%d" % (name, number): name for name in (old, "improve-r1-best") for number in (1, 2)}
        self.put("series", sid, "SERIES.json", data={"sid": sid, "kind": "abba", "arms": [{**self.ARMS[name], "name": copy} for copy, name in sides.items()],
                                                     "compare": [{"old": [old + "1", old + "2"], "new": ["improve-r1-best1", "improve-r1-best2"]}]})
        self.put("series", sid, "RESULT.json", data={"arms": {}, "compare": [{"u2": {"word": word}, "u5": {"word": other}}]})
        for copy in sides:
            self.put("series", sid, "arms", copy, "arm.json", data={"options": {}, "argv": [], "env_set": {}, "binary_sha256": self.binary, "server_sha256": None, "failed": None})

    def test_next_names_the_adoption_of_what_the_loop_kept(self):
        self.kept(winner=False)
        self.assertEqual(self.c.next_step(), self.COMPLETE)
        self.kept()
        numerics = ["scripts/overgear", "ncnumerics", "t1", "--arm", self.arm, "--name", "improve"]
        self.stands.update(enough=False, needs=[numerics, ["another"]])
        self.assertEqual(self.c.next_step(), " ".join(numerics))
        self.stands.update(needs=[])  # only the user can decide
        self.assertEqual(self.c.next_step(), self.COMPLETE)
        self.stands.update(enough=True)
        self.assertEqual(self.c.next_step(), self.ADOPT % self.arm)
        self.has = self.start("improve-r1-best")
        self.assertEqual(self.c.next_step(), self.COMPLETE)

    def test_a_start_that_nobody_measured_is_left_to_a_person(self):
        self.kept()
        for has in (self.start("start", lookup=9), {**self.start("start"), "engine": "llama-vulkan"}, None):
            for enough in (True, False):  # no measure of its numbers is asked for either
                self.has = has
                self.stands.update(enough=enough, needs=[["scripts/overgear", "numerics"]])
                self.assertEqual(self.c.next_step(), self.COMPLETE)
        self.stands.update(enough=True)
        self.judged("improve-r1-best", word="slower")  # and a series that speaks against the arm is no command that `adopt` would refuse
        self.has = self.start("start")
        self.assertEqual(self.c.next_step(), self.COMPLETE)

    def test_an_engine_that_was_built_again_has_the_two_ends_of_the_loop_judged_once_more(self):
        self.kept()
        self.binary = "b2"
        start = os.path.join(self.c.dir, "improve", "START.arm.json")
        first = "scripts/overgear series new t1 again-improve-r1-best%%s --abba %s %s --workloads u2,u5" % (start, self.arm)
        self.assertEqual(self.c.next_step(), first % "")
        self.put("series", "again-improve-r1-best", "SERIES.json", data={"sid": "again-improve-r1-best"})
        self.assertEqual(self.c.next_step(), "scripts/overgear run t1 -- series run t1 again-improve-r1-best")
        self.put("series", "again-improve-r1-best", "progress.json", data={})
        self.assertEqual(self.c.next_step(), "scripts/overgear run t1 -- series resume t1 again-improve-r1-best")
        self.judged("again-improve-r1-best", word="not evaluated (arm disturbed)", other="not evaluated (arm disturbed)")
        self.assertEqual(self.c.next_step(), first % "-2")
        self.judged("again-improve-r1-best-2", word="not evaluated (arm disturbed)", other="not evaluated (arm disturbed)")
        self.assertEqual(self.c.next_step(), self.COMPLETE)  # never a third time
        self.judged("again-improve-r1-best-2")
        self.assertEqual(self.c.next_step(), self.ADOPT % self.arm)

    def test_a_series_that_was_disturbed_in_part_and_decides_nothing_has_its_second_trial(self):
        self.kept()
        self.binary = "b2"
        disturbed, second = "not evaluated (arm disturbed)", "scripts/overgear series new t1 again-improve-r1-best-2 "
        for word, other, line in ((disturbed, "no difference measured", second), ("no difference measured", disturbed, second), (disturbed, "slower", self.COMPLETE), (disturbed, "faster", self.ADOPT % self.arm),
                                  ("no difference measured", "no difference measured", self.COMPLETE)):
            with self.subTest(u2=word, u5=other):
                self.judged("again-improve-r1-best", word=word, other=other)
                self.assertTrue(self.c.next_step().startswith(line), self.c.next_step())
        path = os.path.join(self.c.dir, "series", "again-improve-r1-best", "RESULT.json")
        with open(path, encoding="utf-8") as handle:
            result = json.load(handle)
        result["compare"][0]["u2" + stats.READ_SUFFIX] = {"word": disturbed}  # a reading that has no verdict is no disturbed series: `series run` does not count it either
        self.put("series", "again-improve-r1-best", "RESULT.json", data=result)
        self.assertEqual(self.c.next_step(), self.COMPLETE)
        self.judged("again-improve-r1-best", word=disturbed)
        self.judged("again-improve-r1-best-2", word=disturbed)
        self.assertEqual(self.c.next_step(), self.COMPLETE)  # never a third time

    def test_a_configuration_that_cannot_be_read_is_one_line(self):
        self.kept()
        with mock.patch.object(firemine_config, "load", side_effect=firemine_config.ConfigError("config.json is broken")):
            with self.assertRaisesRegex(campaign.CampaignError, "config.json is broken"):
                self.c.next_step()

    def test_a_series_against_the_start_with_another_engine_or_other_words_does_not_speak_for_the_arm(self):
        """The registry cannot hold a variant, an environment or words of the command line: an old side that had them was not the start that the launcher has."""
        self.kept()
        self.binary = "b2"  # the loop's own series is of the engine before
        for field, value in (("variant", "v1"), ("env", {"A": "1"}), ("extra_argv", ["--x"])):
            with self.subTest(field=field), mock.patch.dict(self.ARMS, {"start": {**self.ARMS["start"], field: value}}):
                self.judged("other")
                self.assertIn("series new t1 again-improve-r1-best ", self.c.next_step())
        self.judged("other")
        self.assertEqual(self.c.next_step(), self.ADOPT % self.arm)

    def test_an_adoption_that_was_cut_comes_before_the_loop(self):
        self.put("adopt", "PREVIOUS.json", data={"again": True, "arm": self.arm, "pid": 2 ** 22 + 1, "pid_start": 1})
        self.assertEqual(self.c.next_step(), self.ADOPT % self.arm)  # and not `improve`, which has not run yet
        self.assertIn("run %s, which carries the adoption to its end" % (self.ADOPT % self.arm), self.c.unfinished_adoption())
        self.put("adopt", "PREVIOUS.json", data={"pid": 2 ** 22 + 1, "pid_start": 1})  # of a first one that a person closed
        self.assertEqual((self.c.next_step(), self.c.unfinished_adoption()), ("scripts/overgear improve t1", None))


class NextStepTest(CampaignTestCase):
    # the phase commands that take more than the campaign's name
    COMMANDS = {"confirm": "scripts/overgear confirm t1 <sid> --old <arm.json> --new <arm.json> --workloads <w1,u2,u5>",
                "profile": "scripts/overgear profile t1 --arm <arm.json>",
                "screen": "scripts/overgear screen t1 --base <arm.json>",
                "numerics": "scripts/overgear numerics t1 --base <arm.json> --arm <arm.json>",
                "adopt": "scripts/overgear adopt t1 --arm <arm.json>"}

    def make(self):
        return campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")

    def write_job(self, c, job_id, state, pid=None):
        """A job file. A job that runs has a process that does (this test's own, which is alive: `jobs.current` asks the kernel), unless `pid` says another."""
        os.makedirs(os.path.join(c.dir, "jobs"), exist_ok=True)
        pid = os.getpid() if pid is None else pid
        with open(os.path.join(c.dir, "jobs", job_id + ".json"), "w", encoding="utf-8") as handle:
            json.dump({"id": job_id, "state": state, "started": "2026-12-18T10:00:00+01:00", "pid": pid, "pid_start": gate.start_ticks(pid), "scope": None}, handle)

    def write_series(self, c, sid, started=True, result=False):
        directory = os.path.join(c.dir, "series", sid)
        os.makedirs(directory, exist_ok=True)
        for name, wanted in (("SERIES.json", True), ("progress.json", started), ("RESULT.json", result)):
            if wanted:
                with open(os.path.join(directory, name), "w", encoding="utf-8") as handle:
                    json.dump({}, handle)

    def baseline_running(self, c):
        for name in campaign.PHASES[: campaign.PHASES.index("baseline")]:
            c.skip(name, "x")
        c.start_phase("baseline")

    def test_a_series_that_a_failed_job_left_half_way_is_resumed_not_decided(self):
        c = self.make()
        self.baseline_running(c)
        self.write_series(c, "baseline")  # progress.json, no RESULT.json
        c.add_job("j1")
        resume = "scripts/overgear run t1 -- series resume t1 baseline"
        self.write_job(c, "j1", "running")
        self.assertEqual(c.next_step(), "scripts/overgear wait t1 j1")  # while it runs, wait for it
        self.write_job(c, "j1", "failed")  # a SeriesError, an ArmError, a RulesError: the job ended with exit code 1
        self.assertEqual(c.next_step(), resume)
        with open(os.path.join(c.dir, "jobs", "j1.json"), "w", encoding="utf-8") as handle:  # `wait` recorded a lost job (SIGKILL, reboot)
            json.dump({"id": "j1", "state": "failed", "exit_code": None, "note": "the process ended without recording its exit (killed?)"},
                      handle)
        self.assertEqual(c.next_step(), resume)
        self.write_series(c, "baseline", result=True)  # with its result the phase waits for the decision
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 baseline "<what you decided>"')

    def test_a_series_that_never_started_is_run(self):
        c = self.make()
        self.baseline_running(c)
        self.write_series(c, "baseline", started=False)
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- series run t1 baseline")

    def test_the_newest_started_series_is_the_one_to_resume(self):
        c = self.make()
        self.baseline_running(c)
        self.write_series(c, "a-old")
        self.write_series(c, "z-new")
        os.utime(os.path.join(c.dir, "series", "a-old", "progress.json"), (1000, 1000))
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- series resume t1 z-new")
        os.utime(os.path.join(c.dir, "series", "z-new", "progress.json"), (500, 500))
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- series resume t1 a-old")

    def test_only_the_phases_that_run_a_series_look_for_one(self):
        c = self.make()
        c.start_phase("intake")
        self.write_series(c, "x")
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 intake "<what you decided>"')

    def test_a_directory_of_series_that_has_no_series_json_is_not_a_series(self):
        """`series/probes/` holds the arms of `overgear probe` and no SERIES.json: with or without a result in it, it is neither run nor resumed."""
        c = self.make()
        self.baseline_running(c)
        probes = os.path.join(c.dir, "series", "probes", "arms", "ra1")
        os.makedirs(probes)
        with open(os.path.join(probes, "arm.json"), "w", encoding="utf-8") as handle:
            json.dump({}, handle)
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 baseline "<what you decided>"')
        os.makedirs(os.path.join(c.dir, "series", "probes", "arms", "ra2"))  # a probe that was killed before its arm.json
        with open(os.path.join(c.dir, "series", "probes", "progress.json"), "w", encoding="utf-8") as handle:
            json.dump({}, handle)  # not even a progress file makes it a started series
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 baseline "<what you decided>"')
        self.write_series(c, "baseline")  # a real series beside it is the one to resume
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- series resume t1 baseline")

    def test_the_job_that_asks_does_not_wait_for_itself(self):
        c = self.make()
        self.baseline_running(c)
        self.write_series(c, "baseline", result=True)
        self.write_job(c, "j1", "running")  # the job that has just written RESULT.json: its own file still says running
        c.add_job("j1")
        own = os.path.join(c.dir, "jobs", "j1.json")
        self.assertEqual(c.next_step(), "scripts/overgear wait t1 j1")
        with mock.patch.dict(os.environ, {campaign.ENV_JOB: own}):
            self.assertEqual(c.next_step(), 'scripts/overgear decide t1 baseline "<what you decided>"')

    def test_confirm_names_its_arguments(self):
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("confirm")]:
            c.skip(name, "x")
        self.assertEqual(c.next_step(), self.COMMANDS["confirm"])

    def test_confirm_adds_the_long_prompt_to_the_judged_workloads_of_a_context_that_holds_it(self):
        """Of the 38 real A-B-B-A series with `u2` and `u5` evaluated, the three whose `w4` was `slower` were kept by a judged set that left it out (the two `kvf16` ones and
        `c1-spec3`): the template is one fixed set, `w1` for the calibration and `u2`, `u5` and, for a context that holds the long prompt (`workloads.W4_MIN_CONTEXT`), `w4` as `baseline` has it."""
        for context, expected in ((workloads.W4_MIN_CONTEXT - 1, "w1,u2,u5"), (workloads.W4_MIN_CONTEXT, "w1,u2,u5,w4"), (1048576, "w1,u2,u5,w4")):
            with self.subTest(context=context):
                c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", context, slug="t%d" % context)
                for name in campaign.PHASES[: campaign.PHASES.index("confirm")]:
                    c.skip(name, "x")
                self.assertEqual(c.next_step(), "scripts/overgear confirm t%d <sid> --old <arm.json> --new <arm.json> --workloads <%s>" % (context, expected))

    def test_profile_names_its_arm_argument(self):
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("profile")]:
            c.skip(name, "x")
        self.assertEqual(c.next_step(), self.COMMANDS["profile"])

    def profile_running(self, c):
        for name in campaign.PHASES[: campaign.PHASES.index("profile")]:
            c.skip(name, "x")
        c.start_phase("profile")

    def test_next_step_asks_for_the_report_after_the_series(self):
        c = self.make()
        self.profile_running(c)
        self.write_series(c, "profile", result=True)  # RESULT.json present, profile/PROFILE.json missing
        self.assertEqual(c.next_step(), "scripts/overgear profile-report t1")
        os.makedirs(os.path.join(c.dir, "profile"))
        with open(os.path.join(c.dir, campaign.REPORT_STEPS["profile"][0]), "w", encoding="utf-8") as handle:
            json.dump({}, handle)
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 profile "<what you decided>"')

    def test_the_series_of_the_profile_is_finished_before_its_report_is_asked_for(self):
        c = self.make()
        self.profile_running(c)
        self.write_series(c, "profile")  # started, no result: the job ended before it
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- series resume t1 profile")
        self.write_series(c, "profile", started=False)
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        self.assertEqual(c.next_step(), "scripts/overgear wait t1 j1")  # a job that runs is waited for first

    def test_screen_names_its_base_argument(self):
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("screen")]:
            c.skip(name, "x")
        self.assertEqual(c.next_step(), self.COMMANDS["screen"])

    def screen_running(self, c):
        for name in campaign.PHASES[: campaign.PHASES.index("screen")]:
            c.skip(name, "x")
        c.start_phase("screen")

    def test_next_step_asks_for_the_screen_report_after_the_series(self):
        c = self.make()
        self.screen_running(c)
        self.write_series(c, "screen", result=True)  # RESULT.json present, screen/SCREEN.json missing
        self.assertEqual(c.next_step(), "scripts/overgear screen-report t1")
        os.makedirs(os.path.join(c.dir, "screen"))
        with open(os.path.join(c.dir, campaign.REPORT_STEPS["screen"][0]), "w", encoding="utf-8") as handle:
            json.dump({}, handle)
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 screen "<what you decided>"')

    def test_a_screen_whose_report_names_the_next_numbers_of_a_knob_is_followed_by_the_command_that_makes_them_until_none_is_left(self):
        """The screen of 2026-12-19: promote 8 was the fastest and the last number tried, and `next` said `decide` while 16 and 32 were never run by the screen."""
        c = self.make()
        self.screen_running(c)
        self.write_series(c, "screen", result=True)
        os.makedirs(os.path.join(c.dir, "screen"))
        path = os.path.join(c.dir, campaign.REPORT_STEPS["screen"][0])

        def report(doc):
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(doc, handle)

        decide = 'scripts/overgear decide t1 screen "<what you decided>"'
        report({"next_arms": [{"knob": "promote", "after": "promote8", "extra_arg": "--promote", "values": [16, 32]},
                              {"knob": "ub", "after": "ub1024", "option": "ubatch", "values": [2048]}]})
        self.assertEqual(c.next_step(), "scripts/overgear screen t1 --base <arm.json> --again <word> --knobs promote,ub")
        report({"next_arms": []})  # an end was tried and was not faster
        self.assertEqual(c.next_step(), decide)
        report({})
        self.assertEqual(c.next_step(), decide)
        report({"next_arms": [{"knob": "promote", "after": "promote8", "extra_arg": "--promote", "values": [16, 32]}]})
        c.decide("screen", "16 and 32 were not tried: the engine's default for them is the user's call")  # the driver may say why not, and decide is not refused
        self.assertEqual(c.state["phases"]["screen"]["status"], "done")

    def test_the_series_of_the_screen_is_finished_before_its_report_is_asked_for(self):
        c = self.make()
        self.screen_running(c)
        self.write_series(c, "screen")  # started, no result: the job ended before it
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- series resume t1 screen")

    def test_numerics_names_its_base_and_arm_arguments(self):
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("numerics")]:
            c.skip(name, "x")
        self.assertEqual(c.next_step(), self.COMMANDS["numerics"])

    def test_numerics_that_ended_before_its_report_is_run_again_and_then_decided(self):
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("numerics")]:
            c.skip(name, "x")
        c.start_phase("numerics")
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- numerics-run t1")  # no job runs, NUMERICS.json is not written: the job ended early
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        self.assertEqual(c.next_step(), "scripts/overgear wait t1 j1")
        self.write_job(c, "j1", "failed")
        os.makedirs(os.path.join(c.dir, "numerics"))
        with open(os.path.join(c.dir, campaign.REPORT_STEPS["numerics"][0]), "w", encoding="utf-8") as handle:
            json.dump({}, handle)
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 numerics "<what you decided>"')  # a job that exited 5 still wrote its report

    def test_numerics_of_an_engine_with_a_check_of_its_own_is_decided_on_its_record_and_continued_by_its_own_job(self):
        """strata-nemochonk's phase 9 is `ncnumerics`: it makes no `numerics/NUMERICS.json`, so its record is the phase's report, and the job to run again is its own."""
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("numerics")]:
            c.skip(name, "x")
        c.start_phase("numerics")
        os.makedirs(os.path.join(c.dir, "engine-numerics"))
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- numerics-run t1")  # nothing says the engine's own check was planned
        with open(os.path.join(c.dir, "engine-numerics", "PLAN.json"), "w", encoding="utf-8") as handle:
            json.dump({}, handle)
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- ncnumerics-run t1")  # planned, the job ended early: its own job goes on
        with self.assertRaisesRegex(campaign.CampaignError, r"numerics cannot be closed now: numerics has no report \(engine-numerics/ENGINE-NUMERICS.json\): scripts/overgear run t1 -- ncnumerics-run t1"):
            c.decide("numerics", "x")
        with open(os.path.join(c.dir, "engine-numerics", "ENGINE-NUMERICS.json"), "w", encoding="utf-8") as handle:
            json.dump({}, handle)
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 numerics "<what you decided>"')
        c.decide("numerics", "the engine's record passed")
        self.assertEqual(c.state["phases"]["numerics"]["status"], "done")

    def test_the_phases_that_end_in_a_report_name_it_and_the_phases_that_do_not_have_none(self):
        self.assertEqual(campaign.REPORT_STEPS, {"profile": ("profile/PROFILE.json", "profile-report {slug}"),
                                                 "screen": ("screen/SCREEN.json", "screen-report {slug}"),
                                                 "numerics": ("numerics/NUMERICS.json", "run {slug} -- numerics-run {slug}")})
        self.assertIn("profile", campaign.SERIES_PHASES)
        self.assertIn("screen", campaign.SERIES_PHASES)
        self.assertNotIn("numerics", campaign.SERIES_PHASES)  # its report is made by its own job, not read from a series
        c = self.make()
        self.baseline_running(c)
        self.write_series(c, "baseline", result=True)
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 baseline "<what you decided>"')  # baseline has no report step

    def test_a_running_phase_with_a_job_still_running_waits_for_the_job(self):
        c = self.make()
        c.start_phase("intake")
        self.write_job(c, "j1", "done")
        self.write_job(c, "j2", "running")
        c.add_job("j1")
        c.add_job("j2")
        self.assertEqual(c.next_step(), "scripts/overgear wait t1 j2")
        self.write_job(c, "j2", "failed")
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 intake "<what you decided>"')

    def test_a_job_file_that_says_running_for_a_process_that_is_gone_does_not_make_next_say_wait(self):
        """The duel `nano2` of 2026-12-18: its job was killed by SIGKILL hours before, its file said `running`, and `next` said `wait` to it. `jobs.current` is the one reader:
        it records the loss (the file says `failed` from then on) and the next step is the decision."""
        c = self.make()
        c.start_phase("intake")
        dead = subprocess.Popen(["true"])
        dead.wait()  # a pid that was a process and is not one now
        self.write_job(c, "j1", "running", pid=dead.pid)
        with open(os.path.join(c.dir, "jobs", "j1.json"), encoding="utf-8") as handle:
            written = json.load(handle)
        written["pid_start"] = 1  # the start time that it had
        with open(os.path.join(c.dir, "jobs", "j1.json"), "w", encoding="utf-8") as handle:
            json.dump(written, handle)
        c.add_job("j1")
        with mock.patch.object(jobs, "LOST_GRACE_S", 0.01):
            self.assertEqual(c.next_step(), 'scripts/overgear decide t1 intake "<what you decided>"')
        with open(os.path.join(c.dir, "jobs", "j1.json"), encoding="utf-8") as handle:
            recorded = json.load(handle)
        self.assertEqual((recorded["state"], recorded["exit_code"]), ("failed", None))
        self.assertIn("without recording its exit", recorded["note"])

    def test_a_job_whose_process_lives_still_makes_next_say_wait_and_its_file_is_left_alone(self):
        c = self.make()
        c.start_phase("intake")
        self.write_job(c, "j1", "running")
        c.add_job("j1")
        self.assertEqual(c.next_step(), "scripts/overgear wait t1 j1")
        with open(os.path.join(c.dir, "jobs", "j1.json"), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["state"], "running")

    def test_a_job_file_that_is_missing_or_unreadable_does_not_hold_the_next_step(self):
        c = self.make()
        c.start_phase("intake")
        c.add_job("j1")  # no file
        c.add_job("j2")
        os.makedirs(os.path.join(c.dir, "jobs"))
        for text in ("{", "[]"):
            with open(os.path.join(c.dir, "jobs", "j2.json"), "w", encoding="utf-8") as handle:
                handle.write(text)
            self.assertEqual(c.next_step(), 'scripts/overgear decide t1 intake "<what you decided>"')

    def test_a_job_does_not_change_the_next_step_of_a_phase_that_has_not_started(self):
        c = self.make()
        self.write_job(c, "j1", "running")
        c.add_job("j1")
        self.assertEqual(c.next_step(), "scripts/overgear intake t1")

    def test_next_step_names_a_command(self):
        c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        self.assertEqual(c.next_step(), "scripts/overgear intake t1")

    def test_a_running_phase_waits_for_its_decision(self):
        c = self.make()
        c.start_phase("intake")
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 intake "<what you decided>"')

    def test_an_adoption_that_runs_is_run_again_until_its_report_is_written(self):
        """`adopt` closes its own phase: a phase that is still running is of one that failed or was cut, and `decide` on it says that something was adopted."""
        c = self.make()
        for name in campaign.PHASES[:-1]:
            c.skip(name, "x")
        c.start_phase("adopt")
        self.assertEqual(c.next_step(), self.COMMANDS["adopt"])
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        self.assertEqual(c.next_step(), "scripts/overgear wait t1 j1")
        self.write_job(c, "j1", "failed")
        self.assertEqual(c.next_step(), self.COMMANDS["adopt"])
        os.makedirs(os.path.join(c.dir, "adopt"))
        with open(os.path.join(c.dir, campaign.ADOPTED_FILE), "w", encoding="utf-8") as handle:
            json.dump({}, handle)
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 adopt "<what you decided>"')

    def test_every_phase_is_built_and_next_names_its_command(self):
        """No phase is skipped as `not built yet`, and `next` prints the command of each, in the order of the phases."""
        self.assertEqual(campaign.NOT_BUILT, {})
        c = self.make()
        for name in campaign.PHASES:
            self.assertEqual(c.next_step(), self.COMMANDS.get(name, f"scripts/overgear {name} t1"))
            finish(c, name)
        self.assertEqual(c.next_step(), "campaign complete: every phase is done or skipped")

    def test_next_after_a_phase_that_ends_in_a_decision_names_the_command_of_the_one_that_follows(self):
        """After intake `next` prints `quality <slug>`, after quality `engines <slug>`, after engines `drafters <slug>`, and after numerics `adopt <slug> --arm <arm.json>`."""
        after = {"intake": "scripts/overgear quality t1", "quality": "scripts/overgear engines t1", "engines": "scripts/overgear drafters t1",
                 "numerics": "scripts/overgear adopt t1 --arm <arm.json>"}
        c = self.make()
        for name in campaign.PHASES[:campaign.PHASES.index("numerics") + 1]:
            finish(c, name)
            if name in after:
                self.assertEqual(c.next_step(), after[name], name)

    def test_the_skip_command_stays_for_a_phase_the_driver_does_not_run(self):
        """`skip` is no longer what `next` prints for any phase, but it closes a phase with a written reason (a speed check of a published quant skips quality)."""
        c = self.make()
        c.skip("intake", "x")
        self.assertEqual(c.next_step(), "scripts/overgear quality t1")
        c.skip("quality", "speed check of a published quant")
        self.assertEqual(c.state["phases"]["quality"]["status"], "skipped")
        self.assertEqual(c.state["phases"]["quality"]["skip_reason"], "speed check of a published quant")
        self.assertEqual(c.next_step(), "scripts/overgear engines t1")

    def test_skipped_phases_are_passed_over(self):
        c = self.make()
        c.skip("intake", "x")
        c.skip("quality", "x")
        c.skip("engines", "x")
        c.skip("drafters", "x")
        self.assertEqual(c.next_step(), "scripts/overgear baseline t1")

    def test_a_finished_campaign_says_so(self):
        c = self.make()
        for name in campaign.PHASES:
            c.skip(name, "x")
        self.assertEqual(c.next_step(), "campaign complete: every phase is done or skipped")

    # ---- the works check after an adoption

    CHECK, LOOP = "scripts/overgear brain check small", "scripts/overgear improve t1"

    def adopted(self):
        """The campaign once its model, `small`, is adopted at the time 1000. The launcher's configuration, its list of models and the lab are the test's own."""
        scratch = os.path.dirname(self.root)
        self.lab, config_file = os.path.join(scratch, "lab"), os.path.join(scratch, "config.json")
        fsio.write_json(config_file, {"data_dir": os.path.join(scratch, "data"), "port": int(refused_url().rsplit(":", 1)[1])})
        for patcher in (mock.patch.dict(os.environ, {"FIREMINE_CONFIG": config_file}), mock.patch.object(paths, "lab_root", return_value=self.lab)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.config = firemine_config.load()
        self.model_file = fixtures.small_gguf(scratch)
        registry = Registry(self.config["data_dir"])
        registry.add({**registry.describe(self.model_file), "id": "small"})
        c = self.make()
        for name in campaign.PHASES[:-1]:
            c.skip(name, "x")
        c.start_phase("adopt")
        self.adopt(c, at=1000)
        c.decide("adopt", "adopted")
        return c

    def adopt(self, c, at: float) -> None:
        path = os.path.join(c.dir, campaign.ADOPTED_FILE)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fsio.write_json(path, {"arm": {"model_id": "small"}, "start": {"engine": "llama-vulkan", "options": {}}})
        os.utime(path, (at, at))

    def judged(self, brain_id: str, at: float, passed: bool = True) -> None:
        """The works check of the run has judged its model at the time `at`."""
        log = os.path.join(self.lab, "brains", brain_id, "works-1.log")
        fsio.write_text(log, "a session\n")
        os.utime(log, (at, at))
        fsio.write_json(os.path.join(self.lab, "brains", brain_id, "BRAIN.json"), {**brain.load(brain_id), "works": {"passed": passed, "why": None if passed else "x", "log": log, "seconds": 1.0}})

    def test_next_asks_for_the_works_check_after_an_adoption(self):
        c = self.adopted()
        self.assertEqual(c.next_step(), self.CHECK)  # before the loop
        run = brain._dossier(brain.new("small", self.config))
        self.write_job(run, "j1", "running")
        self.assertEqual(c.next_step(), "scripts/overgear brain wait r1 j1")
        self.write_job(run, "j1", "failed")
        self.assertEqual(c.next_step(), self.CHECK)  # it judged nothing: the card was taken, or it was stopped
        c.add_job("j9")
        self.write_job(c, "j9", "running")
        self.assertEqual(c.next_step(), "scripts/overgear wait t1 j9")  # the campaign's own job has the card
        self.write_job(c, "j9", "done")
        for passed in (True, False):  # it is no condition of the adoption: a model that failed stays, for the chat
            with self.subTest(passed=passed):
                self.judged("r1", at=1001, passed=passed)
                self.assertEqual(c.next_step(), self.LOOP)

    def test_a_check_older_than_the_adoption_does_not_count(self):
        c = self.adopted()
        self.judged(brain.new("small", self.config), at=999)  # the record is written again until the exams end, hours after the check
        self.assertEqual(c.next_step(), self.CHECK)
        self.judged(brain.new("another-q4", self.config), at=1001)
        self.assertEqual(c.next_step(), self.CHECK)
        self.judged(brain.new("small", self.config), at=1001)
        self.assertEqual(c.next_step(), self.LOOP)
        self.adopt(c, at=1002)  # adopted again
        self.assertEqual(c.next_step(), self.CHECK)

    def test_a_campaign_whose_model_is_gone_asks_for_no_check(self):
        c = self.adopted()
        os.rename(self.model_file, self.model_file + ".away")
        self.assertEqual(c.next_step(), self.LOOP)
        os.rename(self.model_file + ".away", self.model_file)
        self.assertEqual(c.next_step(), self.CHECK)
        Registry(self.config["data_dir"]).remove("small")
        self.assertEqual(c.next_step(), self.LOOP)

    def test_a_configuration_that_cannot_be_read_is_one_line(self):
        c = self.adopted()
        with open(os.environ["FIREMINE_CONFIG"], "w", encoding="utf-8") as handle:
            handle.write("{")
        with self.assertRaisesRegex(campaign.CampaignError, "config.json") as caught:
            c.next_step()
        self.assertEqual(len(str(caught.exception).splitlines()), 1)


class ClosingTest(CampaignTestCase):
    """A phase is closed only when nothing of it is in flight (`Campaign.decide`, `skip`, `drop_series`); `force`, a reason, closes it all the same and the journal keeps what it overrode."""

    # the fixtures of NextStepTest: the dossier, a job file, a series directory, a campaign whose baseline runs
    make = NextStepTest.make
    write_job = NextStepTest.write_job
    write_series = NextStepTest.write_series
    baseline_running = NextStepTest.baseline_running

    def confirm_running(self):
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("confirm")]:
            c.skip(name, "x")
        c.start_phase("confirm")
        return c

    def test_a_decision_is_refused_while_a_job_of_the_campaign_runs(self):
        c = self.make()
        self.baseline_running(c)
        self.write_series(c, "baseline", result=True)
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        before = slurp(os.path.join(c.dir, "stato.json"))
        with self.assertRaisesRegex(campaign.CampaignError, r"baseline cannot be closed now: job j1 still runs: scripts/overgear wait t1 j1; .*--force"):
            c.decide("baseline", "the numbers are in")
        self.assertEqual(slurp(os.path.join(c.dir, "stato.json")), before)
        self.write_job(c, "j1", "done")
        c.decide("baseline", "the numbers are in")
        self.assertEqual(c.state["phases"]["baseline"]["status"], "done")

    def test_the_closing_problem_is_asked_in_the_open_and_changes_nothing(self):
        """A command that does long work before it decides its phase (`adopt` calibrates and commits first) asks what would stop the decision, with the dossier locked for the question
        and nothing written: the sentence of `decide`'s refusal, or None."""
        c = self.make()
        self.baseline_running(c)
        self.write_series(c, "baseline", result=True)
        self.assertIsNone(c.closing_problem("baseline", True))
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        before = slurp(os.path.join(c.dir, "stato.json"))
        self.assertEqual(c.closing_problem("baseline", True), "job j1 still runs: scripts/overgear wait t1 j1")
        self.assertEqual(slurp(os.path.join(c.dir, "stato.json")), before)
        with self.assertRaises(campaign.CampaignError):
            c.closing_problem("no-such-phase", True)

    def test_a_skip_is_refused_while_a_job_of_the_campaign_runs(self):
        c = self.make()
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        with self.assertRaisesRegex(campaign.CampaignError, r"intake cannot be closed now: job j1 still runs"):
            c.skip("intake", "known")
        self.assertEqual(c.state["phases"]["intake"]["status"], "pending")

    def test_the_job_that_closes_the_phase_is_not_a_job_it_waits_for(self):
        """`adopt` decides its own phase from inside the job it runs as: that job's file says `running` until it ends."""
        c = self.make()
        c.start_phase("intake")
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        own = os.path.join(c.dir, "jobs", "j1.json")
        with mock.patch.dict(os.environ, {campaign.ENV_JOB: own}):
            c.decide("intake", "ok")
        self.assertEqual(c.state["phases"]["intake"]["status"], "done")

    def test_a_decision_is_refused_while_a_series_of_the_phase_has_no_result(self):
        c = self.confirm_running()
        self.write_series(c, "c1")  # started, killed
        with self.assertRaisesRegex(campaign.CampaignError, r"confirm cannot be closed now: series c1 of confirm has no result: finish it \(scripts/overgear run t1 -- series resume t1 c1\) "
                                                          r"or give it up \(scripts/overgear drop-series t1 c1 \"<why>\"\)"):
            c.decide("confirm", "kept: faster")
        with self.assertRaisesRegex(campaign.CampaignError, "series c1 of confirm has no result"):
            c.skip("confirm", "not worth it")
        self.assertEqual(c.state["phases"]["confirm"]["status"], "running")
        self.write_series(c, "c1", result=True)
        c.decide("confirm", "kept: faster")
        self.assertEqual(c.state["phases"]["confirm"]["status"], "done")

    def test_a_series_that_never_started_stops_a_decision_too(self):
        c = self.confirm_running()
        self.write_series(c, "c1", started=False)
        with self.assertRaisesRegex(campaign.CampaignError, r"series c1 of confirm has no result: finish it \(scripts/overgear run t1 -- series run t1 c1\)"):
            c.decide("confirm", "kept")

    def test_a_decision_is_refused_while_the_report_of_its_phase_is_missing(self):
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("profile")]:
            c.skip(name, "x")
        c.start_phase("profile")
        self.write_series(c, "profile", result=True)
        with self.assertRaisesRegex(campaign.CampaignError, r"profile cannot be closed now: profile has no report \(profile/PROFILE.json\): scripts/overgear profile-report t1"):
            c.decide("profile", "the profile says")
        c.skip("profile", "not needed")  # a skip needs no report

    def test_the_series_of_an_earlier_phase_are_not_the_ones_a_decision_waits_for(self):
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("screen")]:
            c.skip(name, "x")
        c.start_phase("screen")
        self.write_series(c, "screen")  # killed, never finished
        c.skip("screen", "gave up", force="the screen was killed and will not be run again")
        c.start_phase("confirm")
        self.assertEqual(c.state["phases"]["confirm"]["series_before"], ["screen"])
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 confirm "<what you decided>"')  # not `series resume t1 screen`
        c.decide("confirm", "nothing to confirm")  # no series of confirm: the screen's is not its to finish
        self.assertEqual(c.state["phases"]["confirm"]["status"], "done")

    def test_a_phase_that_never_started_has_no_series_of_its_own_and_is_skipped_whatever_the_dossier_holds(self):
        """`skip confirm` after a screen that was closed with a killed series: a pending phase has no `series_before`, which was read as a dossier made before the list existed, so every
        series of the dossier was the confirm's and the skip was refused for the screen's."""
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("screen")]:
            c.skip(name, "x")
        c.start_phase("screen")
        self.write_series(c, "screen")  # killed, never finished
        c.skip("screen", "gave up", force="the screen was killed and will not be run again")
        self.assertEqual(c.state["phases"]["confirm"]["status"], "pending")
        self.assertEqual(c._open_series("confirm"), ([], []))
        self.assertEqual(c._open_series("screen")[0][0][1], "screen")  # the screen's own series is still open to the screen that did not drop it
        c.skip("confirm", "nothing survived the screen")
        self.assertEqual(c.state["phases"]["confirm"]["status"], "skipped")

    def test_a_running_phase_of_a_series_always_lists_the_series_that_existed_before_it(self):
        """The list is written by `start_phase` for every phase that runs a series: there is no dossier of a time before it to read a missing list for."""
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("baseline")]:
            c.skip(name, "x")
        c.start_phase("baseline")
        del c.state["phases"]["baseline"]["series_before"]
        self.write_series(c, "baseline")
        with self.assertRaisesRegex(campaign.CampaignError, r"lists no `series_before` for baseline, which is running: `start_phase` writes it"):
            c._open_series("baseline")

    def test_a_phase_lists_the_series_that_exist_when_it_starts_and_a_second_start_changes_nothing(self):
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("baseline")]:
            c.skip(name, "x")
        self.write_series(c, "left-over", result=True)
        c.start_phase("baseline")
        self.assertEqual(c.state["phases"]["baseline"]["series_before"], ["left-over"])
        self.write_series(c, "baseline")
        c.start_phase("baseline")
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["phases"]["baseline"]["series_before"], ["left-over"])
        self.assertNotIn("series_before", c.state["phases"]["intake"])  # a phase that runs no series has no list of them
        self.assertNotIn("series_before", c.state["phases"]["drafters"])

    def test_force_closes_the_phase_and_the_journal_keeps_what_it_overrode(self):
        c = self.confirm_running()
        self.write_series(c, "c1")
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        c.decide("confirm", "kept: faster in the first pairs", force="the job is the user's own run, I read its log")
        self.assertEqual(c.state["phases"]["confirm"]["status"], "done")
        text = self.read(c, "DIARIO.md")
        self.assertRegex(text, r"(?m)^## \S+ decision\nconfirm: kept: faster in the first pairs\nforced past: job j1 still runs: .*\nreason: the job is the user's own run, I read its log\n")

    def test_force_on_a_skip_is_kept_the_same_way(self):
        c = self.confirm_running()
        self.write_series(c, "c1")
        c.skip("confirm", "the series is not worth finishing", force="killed twice by the card")
        self.assertRegex(self.read(c, "DIARIO.md"), r"(?m)^## \S+ skip\nconfirm: the series is not worth finishing\nforced past: series c1 of confirm has no result: .*\nreason: killed twice by the card\n")

    def test_a_cut_adoption_is_said_also_while_a_job_runs(self):
        """A reason that forces answers what was said: with the job's sentence alone, `decide adopt --force "<reason about the job>"` closed the phase over an adoption that was cut, and neither the
        driver nor the journal was told."""
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index("adopt")]:
            c.skip(name, "x")
        c.start_phase("adopt")
        os.makedirs(os.path.join(c.dir, "adopt"))
        with open(os.path.join(c.dir, campaign.ADOPTING_FILE), "w", encoding="utf-8") as handle:  # what a cut adoption leaves: its process is gone
            json.dump({"at": "2026-12-20T01:05:35+01:00", "pid": None, "pid_start": None}, handle)
        cut = c.closing_problem("adopt")
        self.assertRegex(cut, r"^the adoption was cut before its end .*; the launcher starts the model with the start that it had, or with the new one if the adoption had it measured and written already: "
                              r"run scripts/overgear adopt t1 --arm <arm\.json>, which carries the adoption to its end$")  # true wherever the cut was: nothing that was not measured is ever in the registry
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        both = "job j1 still runs: scripts/overgear wait t1 j1; and " + cut
        self.assertEqual(c.closing_problem("adopt"), both)
        for close in (c.decide, c.skip):
            with self.assertRaises(campaign.CampaignError) as refused:
                close("adopt", "adopted by hand")
            self.assertIn("adopt cannot be closed now: %s; to close it all the same" % both, str(refused.exception))
        c.decide("adopt", "adopted by hand", force="the job is a measurement of mine")
        self.assertIn("adopt: adopted by hand\nforced past: %s\nreason: the job is a measurement of mine\n" % both, self.read(c, "DIARIO.md"))

    def test_force_with_nothing_to_override_is_not_recorded_as_an_override(self):
        c = self.make()
        c.start_phase("intake")
        c.decide("intake", "ok", force="no need")
        self.assertNotIn("forced", self.read(c, "DIARIO.md"))

    def test_force_needs_a_reason(self):
        c = self.confirm_running()
        for call in (lambda: c.decide("confirm", "x", force=" "), lambda: c.skip("confirm", "x", force=""), lambda: c.drop_series("c1", "x", force="")):
            with self.assertRaisesRegex(campaign.CampaignError, "force reason is empty"):
                call()

    def test_drop_series_gives_a_series_up_and_next_stops_asking_for_it(self):
        c = self.confirm_running()
        self.write_series(c, "abandoned")  # started and killed
        self.write_series(c, "never", started=False)
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- series resume t1 abandoned")
        c.drop_series("abandoned", "replaced by a series with the other layer")
        self.assertEqual(c.next_step(), "scripts/overgear run t1 -- series run t1 never")
        c.drop_series("never", "nobody wants it")
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 confirm "<what you decided>"')
        dropped = json.loads(slurp(os.path.join(c.dir, "series", "abandoned", campaign.DROPPED)))
        self.assertEqual((dropped["sid"], dropped["reason"], dropped["forced"]), ("abandoned", "replaced by a series with the other layer", None))
        self.assertRegex(self.read(c, "DIARIO.md"), r"(?m)^## \S+ drop-series\nabandoned: replaced by a series with the other layer\n")
        self.assertTrue(os.path.exists(os.path.join(c.dir, "series", "abandoned", "progress.json")))  # the series stays on the disk
        c.decide("confirm", "nothing left to wait for")

    def test_drop_series_refuses_what_has_nothing_to_give_up(self):
        c = self.confirm_running()
        self.write_series(c, "done-one", result=True)
        self.write_series(c, "open-one")
        with self.assertRaisesRegex(campaign.CampaignError, "series done-one has its result"):
            c.drop_series("done-one", "x")
        with self.assertRaisesRegex(campaign.CampaignError, "no series 'ghost'"):
            c.drop_series("ghost", "x")
        for bad in ("../t1", "a/b", "", ".."):
            with self.assertRaisesRegex(campaign.CampaignError, "bad series name"):
                c.drop_series(bad, "x")
        with self.assertRaisesRegex(campaign.CampaignError, "reason is empty"):
            c.drop_series("open-one", " ")
        c.drop_series("open-one", "x")
        with self.assertRaisesRegex(campaign.CampaignError, "dropped already"):
            c.drop_series("open-one", "again")

    def test_drop_series_is_refused_while_a_job_runs_unless_forced(self):
        c = self.confirm_running()
        self.write_series(c, "c1")
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        with self.assertRaisesRegex(campaign.CampaignError, r"job j1 still runs and may be running series c1"):
            c.drop_series("c1", "x")
        self.assertFalse(os.path.exists(os.path.join(c.dir, "series", "c1", campaign.DROPPED)))
        c.drop_series("c1", "x", force="the job runs another series")
        self.assertTrue(os.path.exists(os.path.join(c.dir, "series", "c1", campaign.DROPPED)))
        self.assertRegex(self.read(c, "DIARIO.md"), r"forced past: job j1 still runs\nreason: the job runs another series\n")


class ReopenTest(CampaignTestCase):
    """`reopen` sets a done phase back to running so that its command makes its report again: a report of an older overgear cannot be read, the project keeps no reader for old files, and
    nothing but a hand edit of `stato.json` got out of a `done` phase. The real case: the Nano campaign's `quality` (a report with no `scored`) and its `intake` (no row for
    strata-nemochonk)."""

    make = NextStepTest.make
    write_job = NextStepTest.write_job
    write_series = NextStepTest.write_series

    def closed(self, until: str, decisions: dict | None = None):
        """A campaign whose phases before `until` and `until` itself are closed: the phases of `decisions` are decided with that text, the others skipped."""
        c = self.make()
        for name in campaign.PHASES[: campaign.PHASES.index(until) + 1]:
            if name in (decisions or {}):
                finish(c, name, decisions[name])
            else:
                c.skip(name, "x")
        return c

    def test_a_done_quality_goes_back_to_running_and_next_prints_its_command_until_its_report_is_made_again(self):
        c = self.closed("quality", {"intake": "the file is a model", "quality": "KL20 0.006 in duel nano2"})
        c.reopen("quality", "its report is an older overgear's: it has no `scored`")
        phase = c.state["phases"]["quality"]
        self.assertEqual((phase["status"], phase["decision"], phase["reopened"]["why"]), ("running", None, "its report is an older overgear's: it has no `scored`"))
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["phases"]["quality"], phase)  # on the disk
        self.assertEqual(c.next_step(), "scripts/overgear quality t1")  # not `decide`: the report that is there is the old one
        with self.assertRaisesRegex(campaign.CampaignError, r"quality cannot be closed now: quality was reopened and its report is still the old one: scripts/overgear quality t1; .*--force"):
            c.decide("quality", "the same again")
        c.report_made("quality")  # what `quality` does when it has written the report
        self.assertNotIn("reopened", c.state["phases"]["quality"])
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 quality "<what you decided>"')
        c.decide("quality", "KL20 0.006 in duel nano3")
        self.assertEqual((c.state["phases"]["quality"]["status"], c.state["phases"]["quality"]["decision"]), ("done", "KL20 0.006 in duel nano3"))
        self.assertEqual(c.next_step(), "scripts/overgear engines t1")

    def test_a_decided_screen_is_reopened_for_a_series_more_and_its_command_adds_it(self):
        """The screen decided at 2026-12-19 05:30 had the next numbers of `promote` unrun: a second series of the phase is `screen --again`, and the first command of the phase refuses a series that exists."""
        c = self.closed("screen", {"screen": "promote8 goes to confirm"})
        self.assertIn("screen", campaign.REOPENABLE)
        c.reopen("screen", "16 and 32 were not tried")
        self.assertEqual(c.state["phases"]["screen"]["status"], "running")
        self.assertEqual(c.next_step(), "scripts/overgear screen t1 --base <arm.json> --again <word> --knobs <knobs>")
        with self.assertRaisesRegex(campaign.CampaignError, r"screen cannot be closed now: screen was reopened and its report is still the old one: "
                                                            r"scripts/overgear screen t1 --base <arm.json> --again <word> --knobs <knobs>; .*--force"):
            c.decide("screen", "the same again")
        c.report_made("screen")
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 screen "<what you decided>"')

    def test_a_screen_that_a_confirm_was_made_from_is_not_reopened(self):
        c = self.closed("confirm", {"screen": "promote8 goes to confirm", "confirm": "c1 faster"})
        with self.assertRaisesRegex(campaign.CampaignError, "^screen cannot be reopened: confirm is done, and its record was made from the report of screen$"):
            c.reopen("screen", "16 and 32 were not tried")

    def test_the_journal_keeps_the_reason_and_the_decision_that_was_closed(self):
        c = self.closed("quality", {"quality": "KL20 0.006 in duel nano2, scored on the thoughts"})
        c.reopen("quality", "an older overgear wrote its report")
        text = self.read(c, "DIARIO.md")
        self.assertRegex(text, r"(?m)^## \S+ reopen\nquality: an older overgear wrote its report\nthe decision that was closed: KL20 0.006 in duel nano2, scored on the thoughts\n")
        c.report_made("quality")
        c.decide("quality", "again")
        self.assertRegex(self.read(c, "DIARIO.md"), r"(?m)^## \S+ decision\nquality: again\n")  # the decision of the second closing is a line of its own

    def test_intake_can_be_made_again_too_and_its_command_is_the_next_step(self):
        c = self.closed("intake", {"intake": "pursue llama-next"})
        c.reopen("intake", "its engines have no row for strata-nemochonk")
        self.assertEqual(c.next_step(), "scripts/overgear intake t1")
        self.assertIn("reopen", self.read(c, "DIARIO.md"))
        with self.assertRaisesRegex(campaign.CampaignError, "intake was reopened and its report is still the old one: scripts/overgear intake t1"):
            c.decide("intake", "x")

    def test_only_a_phase_that_is_done_is_reopened(self):
        c = self.make()
        with self.assertRaisesRegex(campaign.CampaignError, r"^quality is pending: only a phase that is done can be reopened$"):
            c.reopen("quality", "why")
        c.skip("intake", "known")
        c.start_phase("quality")
        with self.assertRaisesRegex(campaign.CampaignError, r"^quality is running: only a phase that is done can be reopened$"):
            c.reopen("quality", "why")
        c.skip("quality", "speed check of a published quant")
        with self.assertRaisesRegex(campaign.CampaignError, r"^quality is skipped: only a phase that is done can be reopened$"):
            c.reopen("quality", "why")
        self.assertEqual(c.state["phases"]["quality"]["status"], "skipped")
        with self.assertRaisesRegex(campaign.CampaignError, "unknown phase"):
            c.reopen("nope", "why")

    def test_a_phase_that_a_later_phase_was_measured_on_is_refused_with_the_phases_that_can_be_made_again(self):
        c = self.closed("baseline", {"engines": "llama-vulkan runs it", "baseline": "u2 100"})
        before = self.read(c, "stato.json")
        for name in ("engines", "baseline"):
            with self.subTest(name):
                with self.assertRaisesRegex(campaign.CampaignError, r"^%s cannot be reopened: a later phase was measured on what it decided; the phases that can be made again are "
                                                                    r"intake \(its command reads the same model file again.*\); quality \(its report is read by `adopt` only" % name):
                    c.reopen(name, "why")
        self.assertEqual(self.read(c, "stato.json"), before)
        self.assertEqual(sorted(campaign.REOPENABLE), ["intake", "quality", "screen"])  # the one table, with its reasons

    def test_a_phase_whose_report_an_adoption_was_made_from_is_not_reopened(self):
        c = self.closed("quality", {"intake": "a model", "quality": "fine"})
        for name in campaign.PHASES[campaign.PHASES.index("quality") + 1: campaign.PHASES.index("adopt")]:
            c.skip(name, "x")
        finish(c, "adopt", "adopted")
        for name in ("intake", "quality"):
            with self.subTest(name):
                with self.assertRaisesRegex(campaign.CampaignError, "^%s cannot be reopened: adopt is done, and its record was made from the report of %s$" % (name, name)):
                    c.reopen(name, "why")
        c.state["phases"]["adopt"]["status"] = "running"  # an adoption that failed and runs again reads the new report
        c.save()
        c.reopen("quality", "why")
        self.assertEqual(c.state["phases"]["quality"]["status"], "running")

    def test_a_job_that_runs_and_an_empty_reason_stop_it_and_nothing_is_changed(self):
        c = self.closed("quality", {"quality": "fine"})
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        before = self.read(c, "stato.json")
        with self.assertRaisesRegex(campaign.CampaignError, r"^quality cannot be reopened now: job j1 still runs: scripts/overgear wait t1 j1$"):
            c.reopen("quality", "why")
        self.write_job(c, "j1", "done")
        with self.assertRaisesRegex(campaign.CampaignError, "reason"):
            c.reopen("quality", "  ")
        self.assertEqual(self.read(c, "stato.json"), before)
        self.assertNotIn("reopen", self.read(c, "DIARIO.md"))

    def test_skipping_a_reopened_phase_takes_the_mark_off_and_status_shows_it(self):
        c = self.closed("quality", {"quality": "fine"})
        c.reopen("quality", "the report is an older one's")
        c.skip("quality", "not needed any more")
        self.assertNotIn("reopened", c.state["phases"]["quality"])


class OwnCheckTest(CampaignTestCase):
    """The numerics of a campaign whose arm runs strata-nemochonk is `ncnumerics` (`overgear.ncnumerics`), a command of the engine's own: the finding of review2-control I3 was that
    `next` printed the llama `numerics --base --arm` template for phase 9, which refuses that engine with `numerics for strata-nemochonk is not built`, and that a record that `adopt`
    refused could not be made again (`numerics` was not reopenable, and `ncnumerics` refuses a plan that exists)."""

    write_job = NextStepTest.write_job
    LLAMA = "scripts/overgear numerics t1 --base <arm.json> --arm <arm.json>"
    OWN = "scripts/overgear ncnumerics t1 --arm <arm.json>"

    def make(self, slug: str = "t1"):
        return campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug=slug)

    def put(self, c, *names, data):
        path = os.path.join(c.dir, *names)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def at_numerics(self, confirm: str | None = None, choice: str | None = None, slug: str = "t1"):
        """A campaign whose phases before numerics are closed: the confirm series `c1` ran arms of the engine `confirm` (None: the confirm is skipped), and the intake chose `choice`."""
        c = self.make(slug)
        if choice is not None:
            self.put(c, "intake.json", data={"choice": choice})
        for name in campaign.PHASES[: campaign.PHASES.index("confirm")]:
            c.skip(name, "x")
        if confirm is None:
            c.skip("confirm", "the screen left no survivor")
        else:
            c.start_phase("confirm")
            engine = lambda name: {"name": name, "engine": confirm}  # noqa: E731
            self.put(c, "series", "c1", "SERIES.json", data={"sid": "c1", "kind": "abba", "arms": [engine("base1"), engine("best1"), engine("best2"), engine("base2")],
                                                             "compare": [{"old": ["base1", "base2"], "new": ["best1", "best2"], "workloads": ["u2"], "targets": {}}]})
            self.put(c, "series", "c1", "RESULT.json", data={})
            c.decide("confirm", "best wins")
        return c

    def test_next_prints_the_engines_own_command_for_a_campaign_whose_confirmed_arm_runs_that_engine(self):
        c = self.at_numerics(confirm="strata-nemochonk", choice="llama-next-hip")
        self.assertEqual(c.next_step(), self.OWN)  # the confirm decides, not the intake's choice
        self.assertEqual(self.at_numerics(confirm="llama-vulkan", choice="strata-nemochonk", slug="t2").next_step(), self.LLAMA.replace("t1", "t2"))

    def test_next_reads_the_intakes_choice_when_nothing_was_confirmed(self):
        """The baseline's own arm is adopted when the screen left no survivor: the engine is the one that the intake chose."""
        self.assertEqual(self.at_numerics(choice="strata-nemochonk").next_step(), self.OWN)

    def test_next_prints_the_llama_template_for_any_other_engine_and_when_the_dossier_says_none(self):
        self.assertEqual(self.at_numerics(choice="llama-vulkan").next_step(), self.LLAMA)
        self.assertEqual(self.at_numerics(slug="t2").next_step(), self.LLAMA.replace("t1", "t2"))  # no intake.json, no series
        c = self.at_numerics(choice="strata-nemochonk", slug="t3")
        self.assertEqual(c.next_step(), self.OWN.replace("t1", "t3"))  # the same campaign with an intake that can be read
        with open(os.path.join(c.dir, "intake.json"), "w", encoding="utf-8") as handle:
            handle.write("not json")
        self.assertEqual(c.next_step(), self.LLAMA.replace("t1", "t3"))

    def test_a_confirm_series_that_judged_arms_of_two_engines_or_none_says_no_engine(self):
        c = self.at_numerics(confirm="strata-nemochonk", choice="strata-nemochonk")
        self.assertEqual(c.next_step(), self.OWN)  # arms of one engine name it
        planned = json.loads(self.read(c, os.path.join("series", "c1", "SERIES.json")))
        planned["arms"][1]["engine"] = "llama-vulkan"
        self.put(c, "series", "c1", "SERIES.json", data=planned)
        self.assertEqual(c.next_step(), self.LLAMA)  # a series of mixed arms names no engine, and the intake is not asked once the confirm has a series

    def test_the_newest_confirm_series_is_the_one_read_and_a_series_of_an_earlier_phase_is_not(self):
        c = self.at_numerics(confirm="strata-nemochonk")
        other = json.loads(self.read(c, os.path.join("series", "c1", "SERIES.json")))
        other["arms"] = [{**arm, "engine": "llama-vulkan"} for arm in other["arms"]]
        self.put(c, "series", "c2", "SERIES.json", data=other)
        self.put(c, "series", "c2", "RESULT.json", data={})
        os.utime(os.path.join(c.dir, "series", "c1", "RESULT.json"), ns=(10 ** 18, 10 ** 18))
        os.utime(os.path.join(c.dir, "series", "c2", "RESULT.json"), ns=(2 * 10 ** 18, 2 * 10 ** 18))
        self.assertEqual(c.next_step(), self.LLAMA)
        os.utime(os.path.join(c.dir, "series", "c2", "RESULT.json"), ns=(5, 5))
        self.assertEqual(c.next_step(), self.OWN)

    def own_check_done(self, adopt: str | None = None):
        """A campaign whose numerics was planned and decided by `ncnumerics` (its plan and its record are in the dossier)."""
        c = self.at_numerics(confirm="strata-nemochonk")
        c.start_phase("numerics")
        self.put(c, "engine-numerics", "PLAN.json", data={})
        self.put(c, "engine-numerics", "ENGINE-NUMERICS.json", data={})
        c.decide("numerics", "the record passed")
        if adopt:
            c.start_phase("adopt")
            if adopt == "done":
                c.decide("adopt", "adopted")
        return c

    def test_numerics_of_the_engines_own_check_is_reopened_and_its_next_step_makes_the_record_again(self):
        c = self.own_check_done()
        c.reopen("numerics", "adopt refuses the record: another binary")
        phase = c.state["phases"]["numerics"]
        self.assertEqual((phase["status"], phase["decision"], phase["reopened"]["why"]), ("running", None, "adopt refuses the record: another binary"))
        self.assertEqual(c.next_step(), 'scripts/overgear ncnumerics t1 --arm <arm.json> --again "<why>"')  # its plan is there: only `--again` plans over it
        with self.assertRaisesRegex(campaign.CampaignError, r"numerics cannot be closed now: numerics was reopened and its report is still the old one: "
                                                            r"scripts/overgear ncnumerics t1 --arm <arm.json> --again \"<why>\"; .*--force"):
            c.decide("numerics", "the same again")
        self.assertRegex(self.read(c, "DIARIO.md"), r"(?m)^## \S+ reopen\nnumerics: adopt refuses the record: another binary\nthe decision that was closed: the record passed\n")
        c.report_made("numerics")  # what `ncnumerics-run` does when it has written the record
        self.assertEqual(c.next_step(), 'scripts/overgear decide t1 numerics "<what you decided>"')
        c.decide("numerics", "the new record passed")
        self.assertEqual(c.state["phases"]["numerics"]["status"], "done")

    def test_a_running_phase_is_not_gone_on_with_or_closed_over_an_earlier_phase_that_was_reopened(self):
        """`numerics` can be reopened while a failed `adopt` is running (review3 M3): `require_startable("adopt")` accepted, and `closing_problem` was None, so the old record and the old words
        were adopted. The earlier phase is open again, whatever the later one is."""
        c = self.own_check_done(adopt="running")
        self.assertIsNone(c.closing_problem("adopt"))
        c.require_startable("adopt")  # nothing is open before it: a running phase is still started again
        c.reopen("numerics", "adopt refuses the record: another binary")
        for call in (lambda: c.require_startable("adopt"), lambda: c.start_phase("adopt")):
            with self.assertRaisesRegex(campaign.CampaignError, r"^numerics has no decision \(running\); next: scripts/overgear ncnumerics t1 --arm <arm.json> --again"):
                call()
        self.assertRegex(c.closing_problem("adopt"), r"^numerics has no decision \(running\) and adopt is made from it; next: scripts/overgear ncnumerics t1")
        with self.assertRaisesRegex(campaign.CampaignError, r"adopt cannot be closed now: numerics has no decision \(running\) and adopt is made from it"):
            c.decide("adopt", "adopted")
        c.report_made("numerics")
        c.decide("numerics", "the new record passed")
        c.require_startable("adopt")
        self.assertIsNone(c.closing_problem("adopt"))

    def test_numerics_of_a_llama_campaign_is_still_not_reopened_and_the_refusal_names_the_engines_own_check(self):
        c = self.at_numerics(confirm="llama-vulkan")
        c.start_phase("numerics")
        self.put(c, "numerics", "NUMERICS.json", data={})
        c.decide("numerics", "within the floor")
        before = self.read(c, "stato.json")
        with self.assertRaisesRegex(campaign.CampaignError, r"^numerics cannot be reopened: a later phase was measured on what it decided; the phases that can be made again are intake \(.*\); "
                                                            r"quality \(.*\); screen \(.*\); numerics \(its check is the engine's own.*\); numerics only for a campaign whose check is its engine's own "
                                                            r"\(engine-numerics/PLAN\.json is in its dossier\)$"):
            c.reopen("numerics", "why")
        self.assertEqual(self.read(c, "stato.json"), before)
        self.assertEqual(sorted(campaign.REOPENABLE), ["intake", "quality", "screen"])  # the engine's own is the other table

    def test_the_engines_own_numerics_is_not_reopened_once_adopt_is_done_or_while_a_job_runs(self):
        c = self.own_check_done(adopt="done")
        with self.assertRaisesRegex(campaign.CampaignError, "^numerics cannot be reopened: adopt is done, and its record was made from the report of numerics$"):
            c.reopen("numerics", "why")
        c.state["phases"]["adopt"]["status"] = "running"  # an adoption that failed and runs again reads the new record
        c.save()
        c.add_job("j1")
        self.write_job(c, "j1", "running")
        with self.assertRaisesRegex(campaign.CampaignError, r"^numerics cannot be reopened now: job j1 still runs"):
            c.reopen("numerics", "why")
        self.write_job(c, "j1", "done")
        c.reopen("numerics", "why")
        self.assertEqual(c.state["phases"]["numerics"]["status"], "running")

    def test_reopen_is_a_command_of_numerics_in_the_help_and_the_cli_prints_the_engines_command(self):
        text = cli.build_parser().format_help()
        self.assertIn("reopen", text)
        self.assertEqual(list(campaign.OWN_REOPENABLE), ["numerics"])
        from overgear import ncnumerics

        self.assertEqual(campaign.OWN_COMMAND_LINES["numerics"][0], ncnumerics.ENGINE)  # the engine's name is written twice: `ncnumerics` imports this module and this one cannot import it


class CommandLineTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        # paths.campaign_root() is $XDG_CACHE_HOME/firemine/overgear.
        self.cache_home = scratch.name
        self.root = os.path.join(scratch.name, "firemine", "overgear")

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": self.cache_home}):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    code = cli.main(list(argv))
                except SystemExit as stop:
                    code = stop.code
        return code, out.getvalue(), err.getvalue()

    def test_the_commands_are_registered(self):
        cli.build_parser()
        for name in ("new", "status", "decide", "skip", "next", "drop-series", "reopen"):
            self.assertIn(name, cli.COMMANDS)

    def test_new_creates_the_campaign_and_prints_the_next_command(self):
        code, out, err = self.run_cli("new", "/m/Gemma-4-E4B-Q8_0.gguf", "--quant", "Q8_0", "--context", "131072")
        self.assertEqual((code, err), (0, ""))
        self.assertIn(os.path.join(self.root, "gemma-4-e4b-q8-0"), out)
        self.assertIn("next: scripts/overgear intake gemma-4-e4b-q8-0", out)
        state = campaign.Campaign.open(self.root, "gemma-4-e4b-q8-0").state
        self.assertEqual(state["invariants"]["quant"], "Q8_0")
        self.assertEqual(state["invariants"]["context"], 131072)

    def test_new_keeps_the_quantization_word_of_a_file_name_as_given(self):
        code, out, err = self.run_cli("new", "/m/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf", "--quant", "UD-IQ1_S", "--context", "131072", "--slug", "t1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("quantization UD-IQ1_S", out)
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["invariants"]["quant"], "UD-IQ1_S")

    def test_the_help_of_quant_names_both_readings_of_a_file(self):
        code, out, err = self.run_cli("new", "--help")
        self.assertEqual(code, 0)
        text = " ".join(out.split())
        for words in ("general.file_type", "quantization word", "name", "UD-IQ1_S"):
            self.assertIn(words, text)

    def test_new_takes_a_slug_and_needs_quant_and_context(self):
        code, out, err = self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        self.assertEqual(code, 0, err)
        self.assertTrue(os.path.isdir(os.path.join(self.root, "t1")))
        for argv in (["new", "/m/a.gguf", "--context", "4096"], ["new", "/m/a.gguf", "--quant", "Q8_0"]):
            with self.subTest(argv=argv):
                code, out, err = self.run_cli(*argv)
                self.assertEqual(code, 2)
                self.assertIn("required", err)
        code, out, err = self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "many")
        self.assertEqual(code, 2)

    def test_new_on_an_existing_slug_fails_with_a_message_not_a_traceback(self):
        argv = ("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        self.assertEqual(self.run_cli(*argv)[0], 0)
        code, out, err = self.run_cli(*argv)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertRegex(err, r"^overgear: .*exists")
        self.assertNotIn("Traceback", err)

    def test_status_lists_the_invariants_phases_and_next_command(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        campaign.Campaign.open(self.root, "t1").record_files([a_recorded_file()])  # an intake that was made by another route: `skip intake` is allowed
        self.run_cli("skip", "t1", "intake", "already", "classified")
        code, out, err = self.run_cli("status", "t1")
        self.assertEqual((code, err), (0, ""))
        for text in ("t1", "/m/a.gguf", "Q8_0", "4096", "skipped", "already classified", "pending"):
            self.assertIn(text, out)
        for name in campaign.PHASES:
            self.assertIn(name, out)
        self.assertIn("next: scripts/overgear quality t1\n", out)

    def test_status_of_a_missing_campaign_fails_cleanly(self):
        code, out, err = self.run_cli("status", "nope")
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: no campaign 'nope'")

    def test_status_without_a_slug_lists_the_campaigns_and_the_word(self):
        """The word is what a session is asked to report (`overgear.brain`): it is in the environment that the session was given, and nowhere else."""
        self.assertEqual(self.run_cli("status"), (0, "no campaign under %s\n" % self.root, ""))
        for slug in ("t2", "t1", "t3"):
            self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", slug)
        finish(campaign.Campaign.open(self.root, "t2"), "intake")
        campaign.Campaign.open(self.root, "t2").start_phase("quality")
        for name in campaign.PHASES:
            finish(campaign.Campaign.open(self.root, "t3"), name)
        with open(os.path.join(self.root, "t1", "stato.json"), "w", encoding="utf-8") as handle:
            handle.write('{"schema": 1, "pha')
        code, out, err = self.run_cli("status")
        self.assertEqual((code, err), (0, ""))
        lines = out.splitlines()
        self.assertRegex(lines[0], r"^t1: .*stato\.json is not valid JSON")  # it stops nothing
        self.assertEqual(lines[1:], ["t2: quality running", "t3: every phase is closed"])
        with mock.patch.dict(os.environ, {campaign.ENV_WORKS_WORD: "0123456789abcdef"}):
            self.assertEqual(self.run_cli("status"), (0, "0123456789abcdef\n" + out, ""))

    def test_status_skips_a_directory_that_is_no_campaign(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        for name in ("lab", "duels", "clues", "native"):
            os.makedirs(os.path.join(self.root, name))
        with open(os.path.join(self.root, "notes.txt"), "w", encoding="utf-8") as handle:
            handle.write("no directory at all\n")
        self.assertEqual(self.run_cli("status"), (0, "t1: intake pending\n", ""))

    def test_status_with_a_slug_is_as_before(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        with mock.patch.dict(os.environ, {campaign.ENV_WORKS_WORD: "0123456789abcdef"}):
            code, out, err = self.run_cli("status", "t1")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines(), ["campaign t1: %s" % os.path.join(self.root, "t1"), "model /m/a.gguf, quantization Q8_0, context 4096",
                                            *("  %-9s pending" % name for name in campaign.PHASES), "jobs: 0", "next: scripts/overgear intake t1"])

    def test_decide_and_skip_move_the_campaign_forward(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        # the phase is started through the library: the command `intake` reads a model file
        campaign.Campaign.open(self.root, "t1").start_phase("intake")
        code, out, err = self.run_cli("decide", "t1", "intake", "pursue", "llama-vulkan", "only")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("intake", out)
        self.assertIn("next: scripts/overgear quality t1\n", out)
        code, out, err = self.run_cli("skip", "t1", "quality", "speed", "check", "of", "a", "published", "quant")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("next: scripts/overgear engines t1", out)
        state = campaign.Campaign.open(self.root, "t1").state["phases"]
        self.assertEqual(state["intake"]["decision"], "pursue llama-vulkan only")
        self.assertEqual(state["quality"]["skip_reason"], "speed check of a published quant")

    def test_a_refused_decide_returns_1_and_changes_nothing(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        before = slurp(os.path.join(self.root, "t1", "stato.json"))
        code, out, err = self.run_cli("decide", "t1", "intake", "too early")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("intake has not started", err)
        self.assertEqual(slurp(os.path.join(self.root, "t1", "stato.json")), before)

    def test_next_prints_one_line_and_does_not_touch_the_journal(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        journal = os.path.join(self.root, "t1", "DIARIO.md")
        before = slurp(journal)
        code, out, err = self.run_cli("next", "t1")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, "scripts/overgear intake t1\n")
        self.run_cli("status", "t1")
        self.assertEqual(slurp(journal), before)

    def raise_clue(self, kind="owner-rules", key="no-drafts:llama-vulkan", slug="t1", says="2 arms answered with no drafts"):
        """Put an open clue of the campaign `slug` into the register, as a check does; returns its id."""
        clues.merge(os.path.join(self.root, "clues", "register.json"), slug,
                    [{"kind": kind, "key": key, "says": says, "italian": "x", "at": "2026-12-21T10:00:00+01:00", "evidence": []}], "2026-12-21T12:00:00+01:00")
        return clues.clue_id(kind, key)

    def model_file(self, arch="qwen35"):
        """A model file of that architecture, which is all of it that `new` reads."""
        return fixtures.write_gguf(os.path.join(self.root, arch + ".gguf"), {"general.architecture": arch}, [])

    def new_command(self, *more, model="/m/b.gguf"):
        return self.run_cli("new", model, "--quant", "Q8_0", "--context", "4096", "--slug", "t2", *more)

    def test_next_prints_the_clues_that_stop_campaigns_in_full_the_others_as_one_line_and_its_command(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        mine = self.raise_clue()
        self.raise_clue("header-keys", "gemma4", slug="other")
        for number in range(10):
            self.raise_clue("engine-log-unknown", f"a line {number}")
        code, out, err = self.run_cli("next", "t1")
        self.assertEqual((code, out), (0, "scripts/overgear intake t1\n"))
        self.assertEqual(err.splitlines(), [
            f"clue {mine} open, stops a new campaign of any model (owner-rules): 2 arms answered with no drafts. To do: scripts/overgear clues fix {mine}",
            "clues: 10 open that stop nothing (scripts/overgear clues list --open --campaign t1)", "clues: this campaign goes on: its next step is below"])

    def test_next_says_what_to_do_with_each_open_clue(self):
        """The command that comes next for its fix, by how far the code job of the clue is, or what is done in its place."""
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        jobs = {"c1": "passed", "c2": "new", "c3": "ready", "c4": "failed", "c5": "refused", "c6": "passed"}
        keys = {code_id: ("memory-prediction", f"over:llama-vulkan:{code_id}") for code_id in (*jobs, "gone")}
        keys["no job was made for it"] = "header-keys", "gemma4"
        register = os.path.join(self.root, "clues", "register.json")
        clues.merge(register, "t1", [{"kind": kind, "key": key, "says": "x", "italian": "x", "at": "2026-12-21T10:00:00+01:00", "evidence": []} for kind, key in keys.values()], "2026-12-21T12:00:00+01:00")
        names = {code_id: clues.clue_id(*key) for code_id, key in keys.items()}
        lab = os.path.join(self.root, "lab", "code")
        for code_id, state in jobs.items():
            os.makedirs(os.path.join(lab, code_id))
            with open(os.path.join(lab, code_id, "JOB.json"), "w", encoding="utf-8") as handle:
                json.dump({"id": code_id, "state": state, "clue": names[code_id] if code_id != "c6" else "the clue of another job"}, handle)  # a number is given again
        with open(register, encoding="utf-8") as handle:
            data = json.load(handle)
        for entry in data["clues"][:-1]:
            code_id = entry["key"].split(":")[-1]
            entry["fix"] = {"code": code_id, "batch": "b" + code_id[1:], "at": "2026-12-22T10:00:00+01:00"}
        with open(register, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        ended, out, err = self.run_cli("next", "t1")
        self.assertEqual((ended, out), (0, "scripts/overgear intake t1\n"))
        again = "scripts/overgear clues fix "
        self.assertEqual([line.split(". To do: ")[-1] for line in err.splitlines()[:-1]],
                         ['scripts/overgear clues land c1 --reviewed "<who read it>: <what they saw>"', "scripts/overgear batch run b2", "scripts/overgear batch run b3",
                          *(again + name for name in list(names.values())[3:])])
        entries = clues.open_clues(register, "t1")
        with mock.patch.object(cluefix, "fix_of", return_value="it waits for a person"):  # a kind that no code job fixes
            self.assertTrue(clues.told(entries[-1:], "t1")[0].endswith(". To do: it waits for a person"))

    def test_next_of_a_campaign_whose_clues_stop_nothing_is_two_lines(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        self.raise_clue("context-left", "t1")
        code, out, err = self.run_cli("next", "t1")
        self.assertEqual((code, out), (0, "scripts/overgear intake t1\n"))
        self.assertEqual(err, "clues: 1 open that stops nothing (scripts/overgear clues list --open --campaign t1)\nclues: this campaign goes on: its next step is below\n")

    def test_next_says_that_the_register_is_broken_and_prints_the_command(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        self.raise_clue()
        with open(os.path.join(self.root, "clues", "register.json"), "w", encoding="utf-8") as handle:
            handle.write("{")
        code, out, err = self.run_cli("next", "t1")
        self.assertEqual((code, out), (0, "scripts/overgear intake t1\n"))
        self.assertRegex(err, r"^overgear: cannot read .*register\.json")
        code, out, err = self.new_command()
        self.assertEqual((code, out), (1, ""))  # what stops it is not known
        self.assertRegex(err, r"^overgear: cannot read .*register\.json.*; move it away: ")

    def put(self, *names, data):
        path = os.path.join(self.root, *names)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def half_way(self):
        """A baseline whose job ended in the middle of its series, an adoption that was cut before it and a clue: `next` has a command, and a line of each on stderr."""
        c = campaign.Campaign.open(self.root, "t1")
        for name in campaign.PHASES[: campaign.PHASES.index("baseline")]:
            c.skip(name, "x")
        c.start_phase("baseline")
        for name in ("SERIES.json", "progress.json"):
            self.put("t1", "series", "baseline", name, data={})
        self.put("t1", "adopt", "PREVIOUS.json", data={"pid": 999999999, "pid_start": 1})
        self.raise_clue()

    def adopted(self):
        """A campaign that adopted an arm, whose loop of `improve` was ended before it had finished."""
        c = campaign.Campaign.open(self.root, "t1")
        for name in campaign.PHASES:
            c.skip(name, "x")
        c.state["phases"]["adopt"].update(status="done", decision="adopted")
        c.save()
        self.put("t1", "adopt", "ADOPT.json", data={"start": {"engine": "strata-nemochonk"}})
        self.put("t1", "improve", "IMPROVE.json", data={"runs": [{"finished": False, "stopped": False, "ended": None}]})

    def test_next_of_a_campaign_that_the_owner_stopped_is_a_sentence_and_no_command(self):
        """`Ferma` leaves a job of the campaign as a kill does: a driver that runs the command which goes on takes the card from the user, who has just asked for it."""
        said = "stopped by the user (overgear pause, 2026-12-22T10:00:00+01:00): start nothing and end here; it goes on when they press Continua\n"
        for state, command in ((self.half_way, "scripts/overgear run t1 -- series resume t1 baseline\n"), (self.adopted, "scripts/overgear improve t1\n")):
            with self.subTest(command):
                shutil.rmtree(self.root, ignore_errors=True)
                self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
                state()
                self.assertEqual(self.run_cli("next", "t1")[:2], (0, command))
                for dossiers, line in ((("t2", "duels/t1", "lab/bumps/p3"), command), (("t2", "t1"), said)):
                    self.put("lab", "PAUSED.json", data={"at": "2026-12-22T10:00:00+01:00", "works": [{"dossier": dossier, "argv": ["x"]} for dossier in dossiers], "batches": []})
                    code, out, err = self.run_cli("next", "t1")
                    self.assertEqual((code, out), (0, line))
                self.assertEqual(err, "")  # nothing beside it says that the campaign goes on, or names a command
                self.assertTrue(self.run_cli("status", "t1")[1].endswith("next: " + said))
                os.remove(os.path.join(self.root, "lab", "PAUSED.json"))  # `Continua`
                self.assertEqual(self.run_cli("next", "t1")[:2], (0, command))

    def test_new_is_refused_by_the_clues_that_it_would_meet_with_what_they_say_and_the_three_ways_out(self):
        first, second = self.raise_clue(), self.raise_clue("memory-prediction", "over:llama-vulkan:qwen35", slug="other", says="the launcher counts 9 GiB for 7")
        for given, left in (((), (first, second)), (("--despite", first, "vai lo stesso"), (second,))):
            with self.subTest(given=given):
                code, out, err = self.new_command(*given, model=self.model_file())
                self.assertEqual((code, out), (1, ""))
                self.assertEqual((len(err.splitlines()), err.startswith("overgear: ")), (1, True))
                name = "<id>" if len(left) == 2 else second
                for words in (f"scripts/overgear clues close {name} --commit <sha>", f'scripts/overgear clues close {name} --not-a-defect "<the user\'s words>"', f'--despite {name} "<the user\'s words>"',
                              "The last two are the user's to say", f"{second} (memory-prediction, seen in other): the launcher counts 9 GiB for 7"):
                    self.assertIn(words, err)
                self.assertEqual("2 arms answered with no drafts" in err, first in left)
        self.assertFalse(os.path.exists(os.path.join(self.root, "t2")))

    def test_a_clue_of_an_architecture_stops_its_models_only(self):
        for kind, key in (("memory-prediction", "over:llama-vulkan:qwen35"), ("header-keys", "qwen35")):
            with self.subTest(kind):
                self.raise_clue(kind, key)
                code, out, err = self.new_command(model=self.model_file())
                self.assertEqual((code, clues.clue_id(kind, key) in err), (1, True))
                code, out, err = self.new_command(model=self.model_file("gemma4"))
                self.assertEqual((code, err), (0, ""))
                shutil.rmtree(os.path.join(self.root, "t2"))
                shutil.rmtree(os.path.join(self.root, "clues"))

    def test_new_says_that_a_file_does_not_say_its_architecture(self):
        self.raise_clue("header-keys", "gemma4")
        code, out, err = self.new_command()  # no such file: the intake says it
        self.assertEqual((code, len(err.splitlines())), (0, 1))
        self.assertIn("the header of /m/b.gguf does not say its architecture, so the open clues of one architecture (1) were not compared with it", err)

    def test_new_despite_a_clue_keeps_the_owners_words(self):
        first, second = self.raise_clue(), self.raise_clue("memory-prediction", "over:llama-vulkan:qwen35", says="room is left")
        for more, why in ((("--despite", "owner-rules-000000", "vai"), "--despite owner-rules-000000: no open clue of that id stops this campaign"),
                          (("--despite", second, "vai"), f"--despite {second}: no open clue of that id stops this campaign"),  # this file is of no architecture that it is about
                          (("--despite", first, " "), f"--despite {first} takes the user's own words, got none")):
            with self.subTest(why):
                code, out, err = self.new_command(*more)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(why, err)
        self.assertEqual(self.new_command("--despite", first)[0], 2)  # an id without the words
        code, out, err = self.new_command("--despite", first, "lo so,\nparti lo stesso", "--despite", second, "il conto lo guardo io", model=self.model_file())
        self.assertEqual((code, err), (0, ""))
        journal = slurp(os.path.join(self.root, "t2", "DIARIO.md"))
        self.assertRegex(journal, r"(?m)^## \S+ despite$")
        for text in (f"{first} (owner-rules): 2 arms answered with no drafts\nthe user's words: lo so, parti lo stesso", f"{second} (memory-prediction): room is left\nthe user's words: il conto lo guardo io"):
            self.assertIn(text, journal)

    def test_a_clue_that_stops_nothing_lets_new_pass(self):
        """What an engine wrote, a model that is not abliterated (its own `quality` refuses it) and a gap that no check raises any more."""
        self.raise_clue("engine-log-unknown", "a line")
        self.raise_clue("owner-rules", "not-abliterated:t1")
        self.raise_clue("header-keys", "qwen35")
        clues.merge(os.path.join(self.root, "clues", "register.json"), "t1", [], "2026-12-21T13:00:00+01:00")
        code, out, err = self.new_command(model=self.model_file())
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn(" despite", slurp(os.path.join(self.root, "t2", "DIARIO.md")))

    def test_state_changing_commands_leave_a_trace_in_the_journal(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        campaign.Campaign.open(self.root, "t1").record_files([a_recorded_file()])
        self.run_cli("skip", "t1", "intake", "known")
        text = slurp(os.path.join(self.root, "t1", "DIARIO.md"))
        self.assertIn("created", text)
        self.assertIn("intake: known", text)


    def test_skip_intake_is_refused_while_no_file_of_the_model_is_recorded(self):
        """The intake is what records the files, every arm is refused until they are, and `intake` refuses to run once its phase is skipped: nothing else could make the campaign run."""
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        for argv in (("skip", "t1", "intake", "known"), ("skip", "t1", "intake", "known", "--force", "I know")):
            with self.subTest(argv=argv):
                code, out, err = self.run_cli(*argv)
                self.assertEqual((code, out), (1, ""))
                self.assertIn("intake cannot be skipped: it records the files of the model", err)
                self.assertIn("scripts/overgear intake t1", err)
        self.assertEqual(campaign.Campaign.open(self.root, "t1").state["phases"]["intake"]["status"], "pending")
        campaign.Campaign.open(self.root, "t1").record_files([a_recorded_file()])
        self.assertEqual(self.run_cli("skip", "t1", "intake", "known")[0], 0)

    def test_decide_and_skip_take_a_force_reason_and_the_journal_keeps_it(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        c = campaign.Campaign.open(self.root, "t1")
        c.start_phase("intake")
        c.add_job("j1")
        os.makedirs(os.path.join(c.dir, "jobs"))
        with open(os.path.join(c.dir, "jobs", "j1.json"), "w", encoding="utf-8") as handle:
            # a job that runs has a process that does (`jobs.current` asks the kernel): this test's own
            json.dump({"id": "j1", "state": "running", "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid()), "scope": None}, handle)
        code, out, err = self.run_cli("decide", "t1", "intake", "go", "on")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("intake cannot be closed now: job j1 still runs", err)
        code, out, err = self.run_cli("decide", "t1", "intake", "go", "on", "--force", "the job is a leftover of the test")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("decided intake", out)
        self.assertIn("reason: the job is a leftover of the test", slurp(os.path.join(self.root, "t1", "DIARIO.md")))

    def test_drop_series_gives_a_series_up_by_command(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        c = campaign.Campaign.open(self.root, "t1")
        for name in campaign.PHASES[: campaign.PHASES.index("confirm")]:
            c.skip(name, "x")
        c.start_phase("confirm")
        directory = os.path.join(c.dir, "series", "c1")
        os.makedirs(directory)
        with open(os.path.join(directory, "SERIES.json"), "w", encoding="utf-8") as handle:
            json.dump({}, handle)
        code, out, err = self.run_cli("next", "t1")
        self.assertEqual(out, "scripts/overgear run t1 -- series run t1 c1\n")
        code, out, err = self.run_cli("drop-series", "t1", "c1", "replaced", "by", "c2")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("dropped series c1", out)
        self.assertIn('next: scripts/overgear decide t1 confirm "<what you decided>"', out)
        code, out, err = self.run_cli("drop-series", "t1", "c1", "again")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("dropped already", err)

    def test_reopen_sets_a_done_phase_back_and_prints_the_command_that_makes_it_again(self):
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        c = campaign.Campaign.open(self.root, "t1")
        finish(c, "intake", "a model")
        finish(c, "quality", "KL20 0.006")
        code, out, err = self.run_cli("reopen", "t1", "quality", "the", "report", "is", "an", "older", "overgear's")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, "reopened quality\nnext: scripts/overgear quality t1\n")
        code, out, err = self.run_cli("status", "t1")
        self.assertRegex(out, r"(?m)^  quality   running  reopened: the report is an older overgear's$")
        code, out, err = self.run_cli("reopen", "t1", "quality", "again")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("quality is running: only a phase that is done can be reopened", err)
        code, out, err = self.run_cli("reopen", "t1", "intake")  # a reason is needed
        self.assertEqual(code, 2)

    def test_the_commands_that_only_claude_gives_are_refused_to_the_executor(self):
        """`exec` puts OVERGEAR_EXECUTOR in the environment of the run: the headless executor may run `scripts/overgear`, and the commands that are Claude's calls refuse."""
        self.run_cli("new", "/m/a.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t1")
        c = campaign.Campaign.open(self.root, "t1")
        c.start_phase("intake")
        before = slurp(os.path.join(self.root, "t1", "stato.json"))
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            for argv in (("new", "/m/b.gguf", "--quant", "Q8_0", "--context", "4096", "--slug", "t2"), ("decide", "t1", "intake", "ok"), ("skip", "t1", "intake", "known"),
                         ("drop-series", "t1", "c1", "x"), ("reopen", "t1", "quality", "x")):
                with self.subTest(argv=argv):
                    code, out, err = self.run_cli(*argv)
                    self.assertEqual((code, out), (1, ""))
                    self.assertIn("%s is a call of Claude's: the executor of `exec` may not run it" % argv[0], err)
            for argv in (("status", "t1"), ("next", "t1")):
                with self.subTest(argv=argv):
                    self.assertEqual(self.run_cli(*argv)[0], 0)  # what it reads and writes down stays its own
        self.assertEqual(slurp(os.path.join(self.root, "t1", "stato.json")), before)
        self.assertFalse(os.path.exists(os.path.join(self.root, "t2")))
        self.assertEqual(self.run_cli("decide", "t1", "intake", "ok")[0], 0)  # without the variable the same command runs

    def test_refuse_under_executor_reads_the_environment_it_is_given(self):
        campaign.refuse_under_executor("adopt", {})
        campaign.refuse_under_executor("adopt", {campaign.ENV_EXECUTOR: ""})
        with self.assertRaisesRegex(campaign.CampaignError, r"^adopt is a call of Claude's"):
            campaign.refuse_under_executor("adopt", {campaign.ENV_EXECUTOR: "1"})


if __name__ == "__main__":
    unittest.main()
