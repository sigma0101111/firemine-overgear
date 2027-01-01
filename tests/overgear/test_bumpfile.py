"""overgear.bumpfile: the target of a bump, its report, and the models on its engine."""

from __future__ import annotations

import os
import re
import unittest
from unittest import mock

from firemine.registry import Registry
from overgear import bump, bumpfile, bumpfinal, bumpreplay, phases, scout

from .bumpbase import ARCH_FILE, BumpBase, LINES, OTHER, ReplayBase, VULKAN, arch_table, git, read, with_line
from .test_phases import PhasesBase


class ResolveTest(BumpBase):
    def test_resolve_takes_the_newest_tag_after_the_pin(self):
        """By the date of the tagged commit, not the tag's own date and not its number; a tag that does not follow the pin or does not match the pattern is no
        candidate, however new it is."""
        first = self.commit("first", {VULKAN: with_line(LINES, 3, "three")}, tag="b110", tag_days=300)  # the highest number and the latest tag date
        newest = self.commit("second", {VULKAN: with_line(LINES, 4, "four")}, tag="b102")
        self.commit("third", {VULKAN: with_line(LINES, 5, "five")}, tag="nightly")  # newer than all, not a tag of the pattern
        self.assertEqual(self.sha_of("b110"), first)
        found = bumpfile.resolve("llama", self.mirror())
        self.assertEqual(found, {"ref": "b102", "sha": newest, "date": git(self.up, "log", "-1", "--format=%cI", newest).strip()})

    def test_resolve_names_a_tag_a_branch_or_a_commit(self):
        first = self.commit("first", {VULKAN: with_line(LINES, 3, "three")}, tag="b101", tag_days=100)  # an annotated tag
        second = self.commit("second", {VULKAN: with_line(LINES, 4, "four")}, tag="b102")
        mirror = self.mirror()
        for target, ref, sha in (("b101", "b101", first), ("b102", "b102", second), ("master", "master", second), (first, first, first), (first[:9], first, first)):
            with self.subTest(target):
                found = bumpfile.resolve("llama", mirror, to=target)
                self.assertEqual((found["ref"], found["sha"]), (ref, sha))
                self.assertEqual(found["date"], git(self.up, "log", "-1", "--format=%cI", sha).strip())

    def test_resolve_refuses_a_target_that_does_not_descend(self):
        self.commit("first", {VULKAN: with_line(LINES, 3, "three")}, tag="b101")
        mirror = self.mirror()
        for target in ("b99", "b150", self.sha_of("b99"), self.side):
            with self.subTest(target), self.assertRaisesRegex(bumpfile.BumpError, "does not descend from the pin"):
                bumpfile.resolve("llama", mirror, to=target)

    def test_resolve_refuses_the_pin_and_what_does_not_exist(self):
        self.commit("first", {VULKAN: with_line(LINES, 3, "three")}, tag="b101")
        mirror = self.mirror()
        for target in ("b100", self.pin, self.pin[:10]):
            with self.subTest(target), self.assertRaisesRegex(bumpfile.BumpError, "is the pin"):
                bumpfile.resolve("llama", mirror, to=target)
        for target in ("b999", "no-such-branch", "0123456789abcdef", "--upload-pack=x", "b101~1", "master^", "", "b1 01"):
            with self.subTest(target), self.assertRaisesRegex(bumpfile.BumpError, "is not a tag, a branch or a commit of"):
                bumpfile.resolve("llama", mirror, to=target)

    def test_resolve_refuses_when_no_tag_follows_the_pin(self):
        self.commit("first", {VULKAN: with_line(LINES, 3, "three")}, tag="nightly")  # newer than the pin, and no tag of the pattern
        with self.assertRaisesRegex(bumpfile.BumpError, "no tag of llama that matches"):
            bumpfile.resolve("llama", self.mirror())

    def test_resolve_for_arch_takes_the_oldest_tag_that_names_it(self):
        """b101 and b102 know two architectures, b103 adds one (and so do the tags after it): the oldest tag that names it, whatever the newer ones are."""
        names = ("llama", "qwen35")
        for number in (101, 102):
            self.commit(f"b{number}", {OTHER: with_line(LINES, number - 100, f"change {number}"), ARCH_FILE: arch_table(*names)}, tag=f"b{number}")
        wanted = self.commit("b103 teaches the architecture", {ARCH_FILE: arch_table(*names, "newarch")}, tag="b103")
        for number in (104, 105, 106):
            self.commit(f"b{number}", {OTHER: with_line(LINES, number - 100, f"change {number}"), ARCH_FILE: arch_table(*names, "newarch")}, tag=f"b{number}")
        found = bumpfile.resolve("llama", self.mirror(), for_arch="newarch")
        self.assertEqual((found["ref"], found["sha"]), ("b103", wanted))
        self.assertEqual(bumpfile.resolve("llama", self.mirror(), for_arch="qwen35")["ref"], "b101")  # the oldest tag after the pin, which names it already
        with self.assertRaisesRegex(bumpfile.BumpError, "no tag after the pin names the architecture"):
            bumpfile.resolve("llama", self.mirror(), for_arch="nosuch")
        with self.assertRaisesRegex(bumpfile.BumpError, "no tag after the pin names the architecture"):
            bumpfile.resolve("llama", self.mirror(), for_arch="(unknown)")  # `LLM_ARCH_UNKNOWN` is no architecture

    def test_resolve_for_arch_needs_the_table_file_and_only_llama_and_no_target(self):
        mirror = self.mirror()
        with self.assertRaisesRegex(bumpfile.BumpError, "for the llama\\.cpp families \\(llama, llama-next\\) only"):
            bumpfile.resolve("strata", mirror, for_arch="newarch")
        with self.assertRaisesRegex(bumpfile.BumpError, "either a target or an architecture"):
            bumpfile.resolve("llama", mirror, to="b100", for_arch="newarch")
        self.commit("first", {ARCH_FILE: "no table here\n"}, tag="b101")  # a table in a form that lists no architecture: no tag names one
        with self.assertRaisesRegex(bumpfile.BumpError, "no tag after the pin names the architecture"):
            bumpfile.resolve("llama", self.mirror(), for_arch="newarch")

    def test_the_first_tag_that_passes_is_found_with_few_reads(self):
        for count in range(1, 9):
            for first in range(count + 1):  # `first` == count: none passes
                reads = []

                def test(item):
                    reads.append(item)
                    return item >= first

                found = bumpfile.first_true(list(range(count)), test)
                self.assertEqual(found, first if first < count else None, (count, first))
                self.assertEqual(len(reads), len(set(reads)))
                self.assertLessEqual(len(reads), count.bit_length() + 1)


class ReportTest(ReplayBase):
    def test_bump_md_has_a_row_per_patch(self):
        self.three_patches()
        self.moves_on("b101", {OTHER: with_line(LINES, 5, "line 5 by firemine")}, "upstream has the first patch's change")
        self.upstream_changes_the_context_of_the_second("b102")
        bump_id = self.new(to="b102")
        report_path = os.path.join(bumpfile.bump_dir(bump_id), "BUMP.md")
        with open(report_path, encoding="utf-8") as handle:
            report = handle.read()
        data = bumpfile.load(bump_id)
        self.assertIn(f"# Bump {bump_id}: llama", report)
        for text in (data["pin_from"][:12], data["pin_to"][:12], "b102", "State: conflict"):
            self.assertIn(text, report)
        rows = [line for line in report.splitlines() if line.startswith("| 000")]
        self.assertEqual(len(rows), 3)
        for row, entry in zip(rows, data["patches"]):
            cells = [cell.strip() for cell in row.strip("|").split("|")]
            self.assertEqual(cells[:2], [entry["name"], entry["status"]])
            self.assertEqual(len(cells), 4)  # the patch, its status, its job and why
        self.assertEqual([row.split("|")[2].strip() for row in rows], ["upstream", "conflict", "pending"])
        self.assertIn("applies in reverse", rows[0])
        self.assertIn(VULKAN, rows[1])
        # Rewritten after every step: a settled conflict and the next replay change the rows.
        data["patches"][1].update(status="upstream", job="c7", why="a port that came to nothing")
        bumpfile.save(data)
        bumpreplay.replay(bump_id, note=self.notes.append)
        with open(report_path, encoding="utf-8") as handle:
            report = handle.read()
        self.assertEqual(len([line for line in report.splitlines() if line.startswith("| 000")]), 3)
        self.assertRegex(report, rf"\| {re.escape(self.b)} \| upstream \| c7 \| a port that came to nothing \|")
        self.assertRegex(report, rf"\| {re.escape(self.c)} \| clean \|")
        self.assertIn("State: replayed", report)


class LauncherStartTest(PhasesBase):
    """The launcher's own matrix and `start_plan` on the fake machine of test_arms (the engine is built as `llama-vulkan` only), for a model that is registered and has no adopted start."""

    def planned(self):
        real = phases._planning_machine
        return mock.patch.object(phases, "_planning_machine", lambda config, root: real(config, self.root))  # the machine the fake sysfs says, not the one the tests run on

    def test_a_registered_model_with_no_adopted_start_gets_the_engine_and_the_context_the_launcher_starts_it_with(self):
        entry = Registry(self.cfg["data_dir"]).get(self.model_id)
        self.assertEqual(entry["options"], {})  # registered, and nothing adopted for it: what the launcher starts with the matrix's choice
        with self.planned():
            start = scout.installed_start(self.cfg, self.model_id)
            plan = bumpfinal.model_plan(self.cfg, self.model_id, "llama", ["w2"])
        engine, context = start["engine"], start["context"]
        self.assertEqual((engine, plan["engine"], plan["flavour"], plan["model"]), ("llama-vulkan", "llama-vulkan", "vulkan", self.model_id))
        self.assertTrue(isinstance(context, int) and context > 0 and plan["context"] == context, (context, plan))
        self.assertEqual(plan["options"], start["options"])
        self.assertEqual(Registry(self.cfg["data_dir"]).get(self.model_id)["options"], {})  # reading the start writes none

    def test_a_context_that_overgear_adopted_is_read_from_the_adopted_start_and_the_launcher_is_not_asked(self):
        Registry(self.cfg["data_dir"]).set_start(self.model_id, {"engine": "llama-vulkan", "options": {"max_context": 4096}})
        with self.planned(), mock.patch.object(scout.firemine_cli, "local_app", side_effect=AssertionError("the launcher is not asked")):
            self.assertEqual(bumpfinal.model_plan(self.cfg, self.model_id, "llama", ["w2"]),
                             {"model": self.model_id, "engine": "llama-vulkan", "flavour": "vulkan", "context": 4096, "options": {"max_context": 4096}, "config_patch": None})

    def test_a_start_the_launcher_would_refuse_is_refused_with_its_words(self):
        self.short_of_memory()  # a card of 100 MiB and 1 GiB of RAM: the matrix finds no room for the weights
        with self.planned(), self.assertRaisesRegex(scout.ScoutError, rf"^model {self.model_id} has no adopted start, and the launcher would not start it as it is: "):
            bumpfinal.model_plan(self.cfg, self.model_id, "llama", ["w2"])

    def test_the_plan_of_a_model_is_made_of_the_one_start_that_scout_reads(self):
        """`bump._launcher_start`, `model_plan`'s own reading of the registry and `scout.installed_start` were three copies of one logic (and the second said BumpError where the others said
        ScoutError): the plan takes the engine, the whole options and the patch from the one function and adds only what a bump needs of it."""
        self.assertFalse(hasattr(bump, "_launcher_start"))
        patch = {"llama": {"llama-hip": {"extra_args": ["--no-mmap"]}}}
        found = {"engine": "llama-hip", "options": {"max_context": 2048, "spec": 3}, "config_patch": patch, "context": 2048, "where": "its adopted start"}
        with mock.patch.object(scout, "installed_start", return_value=found) as read:
            plan = bumpfinal.model_plan(self.cfg, self.model_id, "llama", ["w2"])
        read.assert_called_once_with(self.cfg, self.model_id)
        self.assertEqual(plan, {"model": self.model_id, "engine": "llama-hip", "flavour": "hip", "context": 2048, "options": {"max_context": 2048, "spec": 3}, "config_patch": patch})
        refused = {"llama": {"llama-hip": {"extra_args": ["-m", "/another.gguf"]}}}  # what an arm may not have is said before anything is made, as with the options
        with mock.patch.object(scout, "installed_start", return_value={**found, "config_patch": refused}), \
                self.assertRaisesRegex(scout.ScoutError, "^the speed series of the jobs would be refused: .*-m"):
            bumpfinal.model_plan(self.cfg, self.model_id, "llama", ["w2"])
        for context in (None, True, 0, "4096"):
            with self.subTest(context=context), mock.patch.object(scout, "installed_start", return_value={**found, "context": context}), \
                    self.assertRaisesRegex(bumpfile.BumpError, rf"^model {self.model_id} has no context in its adopted start, a whole number of tokens, not {re.escape(repr(context))}"):
                bumpfinal.model_plan(self.cfg, self.model_id, "llama", ["w2"])


if __name__ == "__main__":
    unittest.main()
