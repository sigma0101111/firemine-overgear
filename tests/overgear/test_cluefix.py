"""overgear.cluefix: the code job that corrects a clue, its proof, the commit and the way back."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import os
import re
import subprocess
import time
import unittest
from datetime import datetime
from unittest import mock

from firemine import classify, config as firemine_config, registry as firemine_registry
from overgear import batch, campaign as campaign_module, checks, cli, cluefix, clues, code, codejudge, gate, paths, selfcheck, trees, variants
from overgear.campaign import Campaign
from overgear.clues import CluesError, NotJudged
from tests.launcher import fixtures

from .test_clues import CONTEXT, EARLY, FilesBase, HEADER, LATE, MUSE, NO_DRAFTS, clue, ran, read_json, slurp, write_json
from .test_counters import ended


class ReplayTest(FilesBase):
    """`clues replay`: the check that raised a clue, asked again on the campaigns that saw it."""

    def files(self) -> dict:
        """Every file of the campaign root, with what is in it and when it was written."""
        files = [os.path.join(folder, name) for folder, _, names in os.walk(paths.campaign_root()) for name in names]
        return {path: (slurp(path), os.stat(path).st_mtime_ns) for path in files}

    def replay(self, name: str, ends: int) -> str:
        """What the replay of the clue `name` prints, which ends with the exit code `ends` and has written nothing."""
        before = self.files()
        ended, out, err = self.run_command("clues", "replay", name)
        self.assertEqual((ended, err), (ends, ""), out)
        self.assertEqual(self.files(), before)
        return out

    def raised(self) -> str:
        """Put the one clue that the checks of the campaign raise into the register; its id."""
        [found] = clues.run_checks(self.campaign, firemine_config.load())[0]
        self.merge(found)
        return clues.clue_id(found["kind"], found["key"])

    def test_replay_says_raised_not_raised_and_not_judged(self):
        descriptor = classify.classify(fixtures.small_gguf(self.models, "m.gguf", **{"llama.context_length": 4096, "llama.a_new_key": 3}))
        firemine_registry.Registry(firemine_config.load()["data_dir"]).add(descriptor)
        self.write_intake("llama", id=descriptor["id"])
        name = self.raised()
        says = "the header of llama has 1 key that the launcher neither reads nor lists in overgear/clues/known-keys.json: a_new_key"
        self.assertEqual(self.replay(name, 4), f"raised again: {name} in model-q8-0: {says}\n")
        with mock.patch.object(clues, "launcher_reads", return_value={"a_new_key", "block_count", "context_length"}):  # a classifier that reads it
            self.assertEqual(self.replay(name, 0), f"not raised: {name} in model-q8-0\n")
            empty = {**descriptor, "params": {**descriptor["params"], "present": ["block_count", "context_length"]}}
            with mock.patch.object(clues, "_descriptor", return_value=empty):  # one that no longer sees that the header has it
                self.assertEqual(self.replay(name, 5), f"not judged: {name} in model-q8-0: the launcher finds no llama.a_new_key in the header\n")
        with mock.patch.object(clues, "_check_header", side_effect=ValueError("a tree that breaks the check")):
            self.assertEqual(self.replay(name, 5), f"not judged: {name} in model-q8-0: the check failed: ValueError: a tree that breaks the check\n")

    def test_a_campaign_that_nothing_can_ask_is_passed_over(self):
        descriptor = classify.classify(fixtures.small_gguf(self.models, "m.gguf", **{"llama.context_length": 4096, "llama.a_new_key": 3}))
        registry = firemine_registry.Registry(firemine_config.load()["data_dir"])
        registry.add(descriptor)
        self.write_intake("llama", id=descriptor["id"])
        name = self.raised()
        self.merge(clue("header-keys", "llama", file="intake.json", keys=("a_new_key",)), slug="deleted")
        gone = "passed over: deleted: its dossier is gone\n"
        self.assertEqual(self.replay(name, 4).splitlines(True)[0], gone)
        self.edit("intake.json", change=lambda data: data["model"].update(id="another-model"))
        self.assertEqual(self.replay(name, 5), "passed over: model-q8-0: the model is not registered with the launcher\n" + gone
                         + f"not judged: {name}: no campaign that saw it can be asked (model-q8-0, deleted)\n")

    def test_a_model_that_the_launcher_reads_no_more_is_not_passed_over(self):
        """A clue of an architecture that the campaigns of two files saw: a change with which the launcher reads the key, and refuses one of the two files, corrects nothing."""
        registry = firemine_registry.Registry(firemine_config.load()["data_dir"])
        paths_ = {}
        for slug in ("model-q8-0", "second"):
            os.makedirs(os.path.join(self.models, slug))
            paths_[slug] = fixtures.small_gguf(os.path.join(self.models, slug), slug + ".gguf", **{"llama.context_length": 4096, "llama.a_new_key": 3})
            descriptor = classify.classify(paths_[slug])
            registry.add(descriptor)
            campaign = self.campaign if slug == "model-q8-0" else Campaign.create(paths.campaign_root(), "/models/Second.Q8_0.gguf", "Q8_0", self.CONTEXT, slug=slug)
            write_json(os.path.join(campaign.dir, "intake.json"), {"slug": slug, "context": self.CONTEXT, "model": {"id": descriptor["id"], "arch": "llama", "trained_context": self.CONTEXT}})
            [found] = clues.run_checks(campaign, firemine_config.load())[0]
            self.merge(found, slug=slug)
        name = clues.clue_id(found["kind"], found["key"])
        describe = firemine_registry.Registry.describe

        def changed(registry_, path, options=None):
            if path == paths_["second"]:
                raise classify.Rejection("bad_header", "the key a_new_key must be 4")
            return describe(registry_, path, options)

        reads = mock.patch.object(clues, "launcher_reads", return_value={"a_new_key", "block_count", "context_length"})
        with reads, mock.patch.object(classify, "DESCRIPTOR_VERSION", classify.DESCRIPTOR_VERSION + 1), mock.patch.object(firemine_registry.Registry, "describe", changed):
            self.assertEqual(self.replay(name, 5), f"not judged: {name} in second: the launcher does not read the model: the key a_new_key must be 4\n")
        with reads:
            self.assertEqual(self.replay(name, 0), f"not raised: {name} in model-q8-0, second\n")
            os.remove(paths_["second"])  # no code reads a file that is gone, and its entry may stay for ever
            self.assertEqual(self.replay(name, 0), f"passed over: second: the model's file is gone\nnot raised: {name} in model-q8-0\n")

    def test_the_room_of_a_part_is_replayed_from_the_files_alone(self):
        """No model of the campaign is registered, and nothing asks the launcher: what is asked is today's table of findings."""
        self.cut(MUSE)
        self.write_intake()
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"][0]["parts"].append(PART))
        [found] = clues.unexplained_room(self.campaign)
        self.merge(found)
        name = clues.clue_id(found["kind"], found["key"])
        self.assertIn(f"raised again: {name} in model-q8-0: the part `head` of a decode step", self.replay(name, 4))
        with mock.patch.object(clues, "_named_parts", return_value={**clues._named_parts("llama-vulkan"), "head": ["a-new-rule"]}):
            self.assertEqual(self.replay(name, 0), f"not raised: {name} in model-q8-0\n")
        with mock.patch.object(clues, "_named_parts", side_effect=NotJudged("the table cannot be used")):
            self.assertEqual(self.replay(name, 5), f"not judged: {name} in model-q8-0: the table cannot be used\n")
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"][0]["parts"].remove(PART))
        self.assertEqual(self.replay(name, 5), f"not judged: {name} in model-q8-0: improve/IMPROVE.json has no round 1, part head any more\n")
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"][0]["parts"].append({**PART, "part": "tail"}))
        self.assertRegex(self.replay(name, 5), rf"^raised besides: .*\nnot judged: {name} in .*\n$")  # what was not looked at decides, whatever else is raised

    def test_a_rule_that_is_lost_raises_the_part_that_it_looked_at(self):
        """The change gives the part of the clue a rule and takes the one of another part away: that part is a clue then that no campaign ever raised."""
        self.cut(MUSE)
        self.write_intake()
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"][0]["parts"].extend((PART, {**PART, "part": "tail"})))
        table, tail, head = clues._named_parts("llama-vulkan"), {"tail": ["the-tail"]}, {"head": ["the-head"]}
        with mock.patch.object(clues, "_named_parts", return_value={**table, **tail}):
            [found] = clues.unexplained_room(self.campaign)
        self.merge(found)
        name, other = clues.clue_id(found["kind"], found["key"]), clues.clue_id("unexplained-room", "llama-vulkan:muse-glimmer:tail")
        with mock.patch.object(clues, "_named_parts", return_value={**table, **tail, **head}):
            self.assertEqual(self.replay(name, 0), f"not raised: {name} in model-q8-0\n")
        with mock.patch.object(clues, "_named_parts", return_value={**table, **head}):
            self.assertRegex(self.replay(name, 6), rf"^raised besides: {other} in model-q8-0 \(the register does not have it\): the part `tail` of a decode step .*\n$")
            self.merge(*clues.unexplained_room(self.campaign))
            clues.close(self.register, other, self.commit("tests/x.py", "pass\n"), None, self.repo, clues._now())
            self.assertEqual(self.replay(name, 0), f"not raised: {name} in model-q8-0\n")  # what ran before a part's own fix can be raised for ever, and is nothing new

    def test_a_clue_that_no_check_of_today_can_take_back_has_no_replay(self):
        self.merge(NO_DRAFTS)
        name = clues.clue_id(NO_DRAFTS["kind"], NO_DRAFTS["key"])
        self.assertEqual(self.replay(name, 5), f"not judged: {name} has no replay: what ran does not change with the code, and a new test proves its fix\n")
        ended, out, err = self.run_command("clues", "replay", "header-keys-000000")
        self.assertEqual((ended, out), (1, ""))
        self.assertRegex(err, "^overgear: no clue 'header-keys-000000' in .*: `scripts/overgear clues list` names them\n$")


REPO = trees.REPO_ROOT  # the repository of these tests, while `trees.REPO_ROOT` is the one that a test made
# The checks of a job, as the plan has them: what each asks of the change, and what the unchanged base has to answer.
OURS = {"env": {"PYTHONPATH": "{repo}"}}
PROOF = {**OURS, "name": "new-test", "timeout_s": 3600, "took_effect": True, "base_exit": 4,
         "argv": ["python3", "-m", "overgear.selfcheck", "new-test", "--tree", "{tree}", "--base", "{base_tree}", "--diff", "{diff}", "--out", "{out}"]}
WHOLE = {**OURS, "name": "suites", "timeout_s": 3600,
         "argv": ["python3", "-m", "overgear.selfcheck", "suites", "--tree", "{tree}", "--base", "{base_tree}", "--diff", "{diff}", "--out", "{out}"]}
BRAIN = {**OURS, "name": "brain-start", "timeout_s": 300, "argv": ["python3", "-m", "overgear.selfcheck", "brain-start", "--tree", "{tree}", "--base", "{base_tree}", "--out", "{out}"]}
MEMORY = clue(file="series/baseline/arms/a/arm.json")
PART = {"part": "head", "view": "graph", "ms": 2.0, "floor_ms": 0.7, "room_ms": 1.3, "room_share": 0.04, "bound": False, "error": None}


def room(share: float = 0.04, part: str = "head") -> dict:
    """The clue of a part of a profile that takes `share` of a step more than its floor."""
    return {**clue("unexplained-room", f"llama-vulkan:muse-glimmer:{part}"), "evidence": [{"file": "improve/IMPROVE.json", "where": f"round 1, part {part}", "numbers": {"room_share": share}}]}


class FixBase(FilesBase):
    """The repository of a test in the place of this one: the trees of the code jobs are made from it, and what passed lands in it. What is started in a process of its own imports overgear from the real one."""

    def setUp(self):
        super().setUp()
        self.commit("firemine/matrix.py", "TERM = 1\nOTHER = 1\n")
        self.commit("overgear/findings.py", "RULES = 1\n")
        self.commit("tests/launcher/test_matrix.py", "import unittest\n")
        self.commit("docs/multi-engine.md", "one term\n")
        self.head = self.commit(clues.LESSONS_FILE, '{"schema": 1, "lessons": []}\n')
        for patch in (mock.patch.dict(os.environ, {"PYTHONPATH": REPO}), mock.patch.object(trees, "REPO_ROOT", self.repo)):
            patch.start()
            self.addCleanup(patch.stop)

    def name(self, found: dict) -> str:
        return clues.clue_id(found["kind"], found["key"])

    def git(self, *args: str) -> str:
        return trees._git(self.repo, *args).strip()

    def write(self, tree: str, name: str, text: str) -> None:
        path = os.path.join(tree, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def fix(self, found: dict, *more: str) -> dict:
        """`clues fix` of a clue, which makes its job; what the register has of the job."""
        ended, out, err = self.run_command("clues", "fix", self.name(found), *more)
        self.assertEqual((ended, err), (0, ""), out)
        return self.entry(found)["fix"]

    CHANGE = {"firemine/matrix.py": "TERM = 2\nOTHER = 1\n", "tests/launcher/test_new.py": "import unittest\n", "docs/multi-engine.md": "two terms\n"}

    def passed(self, code_id: str, change: dict | None = None, driver: str | None = "local") -> str:
        """Have the job `code_id` pass, as the runner leaves a job that did: its tree has the files of `change` (None: one that is deleted), the attempt has its diff and what was judged of it. Returns the diff."""
        job = code.load(code_id)
        for name, text in (self.CHANGE if change is None else change).items():
            if text is None:
                os.remove(os.path.join(job["tree"]["dest"], name))
            else:
                self.write(job["tree"]["dest"], name, text)
        diff = trees.diff(job["tree"]["dest"], job["tree"]["base_commit"])
        result = {**code._new_result(job, driver), "outcome": "passed", "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(), "checks": [{"name": check["name"], "passed": True} for check in job["checks"]]}
        self.write(code._attempt_dir(code_id, 1), "diff.patch", diff)
        write_json(os.path.join(code._attempt_dir(code_id, 1), "result.json"), result)
        job["attempts"].append({"n": 1, "driver": driver, "outcome": "passed", "why": None})
        code.set_state(job, "passed")
        return diff


class FixTest(FixBase):
    def test_fix_makes_a_job_with_the_checks_of_its_kind_and_a_batch(self):
        found = [MEMORY, room(), NO_DRAFTS]
        self.merge(*found)
        ended, out, err = self.run_command("clues", "fix", *map(self.name, found), "--driver", "local", "--budget-minutes", "90")
        self.assertEqual((ended, err), (0, ""))
        self.assertIn("\nto run it: scripts/overgear batch run b1\n", out)
        data = batch.Batch.open("b1").read()
        self.assertEqual((data["codes"], data["speed"], data["budget_minutes"], data["claude_cap"]), (["c1", "c2", "c3"], [], 90, 0))
        [asked] = {check["env"].get(cluefix.ASKED_ENV) for code_id in data["codes"] for check in code.load(code_id)["checks"] if check["name"] != "suites"}
        self.assertIsNotNone(datetime.fromisoformat(asked).tzinfo)  # when it was asked, for all of them at once: what a base gave the checks of another command is no answer to these (`OnTheBaseTest`)

        def now(check: dict) -> dict:
            return {**check, "env": {**check["env"], cluefix.ASKED_ENV: asked}}

        for number, (each, replayed) in enumerate(zip(found, (True, True, False)), 1):
            with self.subTest(each["kind"]):
                name, entry = self.name(each), self.entry(each)
                self.assertEqual((sorted(entry["fix"]), entry["fix"]["code"], entry["fix"]["batch"]), (["at", "batch", "code"], f"c{number}", "b1"))
                self.assertIsNotNone(datetime.fromisoformat(entry["fix"]["at"]).tzinfo)
                job = code.load(f"c{number}")
                self.assertEqual((job["kind"], job["family"], job["clue"], job["drivers"], job["tree"]["pin"], job["state"]), ("overgear-fix", "firemine", name, ["local"], self.head, "new"))
                again = {**OURS, "name": "replay", "timeout_s": 600, "took_effect": True, "base_exit": 4,
                         "argv": ["python3", "-m", "overgear.selfcheck", "replay", "--tree", "{tree}", "--clue", name, "--register", self.register, "--out", "{out}"]}
                self.assertEqual(job["checks"], [checks.validate(check) for check in ([now(again)] if replayed else []) + [now(PROOF), WHOLE, now(BRAIN)]])  # the cheapest first: the runner stops at the first that is no check
                for check in job["checks"]:
                    options = selfcheck._COMMANDS[check["argv"][3]][1]
                    self.assertEqual(sorted(check["argv"][4::2]), sorted("--" + option for option in options))
                self.assertIn(each["says"], job["goal"])
                self.assertEqual(f"raises it no more on the same campaigns, nor another of its kind that it did not raise before: `scripts/overgear clues replay {name}`" in job["goal"], replayed)
                self.assertTrue(job["files_hint"])
                task = slurp(os.path.join(code.job_dir(job["id"]), "TASK.md"))
                self.assertIn(os.path.join(code.job_dir(job["id"]), "evidence", "clue.json"), task)

    def test_with_no_driver_named_the_configurations_order_and_cap_apply(self):
        self.merge(MEMORY)
        fix = self.fix(MEMORY)
        self.assertIsNone(code.load(fix["code"])["drivers"])
        self.assertEqual(batch.Batch.open(fix["batch"]).read()["budget_minutes"], batch.DEFAULT_BUDGET_MINUTES)

    def test_every_kind_that_a_job_fixes_names_files_and_headings_that_are_there(self):
        """The hints, the documents and what the user reads of each: a session that is sent to a file that is not there loses its turns."""
        keys = {"memory-prediction": "over:llama-vulkan:qwen35", "header-keys": "gemma4", "no-drafts": "no-drafts:llama-vulkan", "engine-log": "compute-buffer-size:llama-vulkan",
                "unexplained-room": "strata-nemochonk:nemochonk:head", "job-error": 'KeyError overgear/improve.py planned["arms"][0]'}
        self.assertEqual({rule for rule, how in cluefix.FIX.items() if isinstance(how, dict)}, set(keys))
        self.assertLessEqual(set(cluefix.FIX), set(clues.DO))
        for rule, key in keys.items():
            with self.subTest(rule):
                job = cluefix.brief_of({"kind": "owner-rules" if rule == "no-drafts" else rule, "key": key, "says": "x", "id": "x-1", "evidence": []})
                for hint in job["files"]:
                    self.assertTrue(os.path.isfile(os.path.join(REPO, hint)), hint)
                    self.assertFalse(codejudge._frozen(hint), hint)
                for path, headings in job["documents"].items():
                    lines = slurp(os.path.join(REPO, path)).splitlines()
                    for heading in headings:
                        self.assertTrue(any(re.fullmatch("#+ " + re.escape(heading), line) for line in lines), heading)
                        self.assertIn(heading, job["goal"])
                self.assertTrue(job["italian"])

    def test_the_evidence_is_the_entry_and_the_first_five_files_that_it_names(self):
        for number in range(7):
            self.add_arm(f"a{number}", log=f"line {number}\n")
        os.remove(os.path.join(self.dir, "series", "s1", "arms", "a1", "engine.log"))
        large = [f"{number} {'x' * 100}" for number in range(12000)]
        self.write(self.dir, "series/s1/arms/a2/engine.log", "\n".join(large) + "\n")
        item = {"where": "line 3", "numbers": {"lines": 1}}
        found = {**clue("engine-log", "compute-buffer-size:llama-vulkan"), "evidence": [{"file": f"series/s1/arms/a{number}/engine.log", **item} for number in (0, 0, 1, 2, 3, 4, 5, 6)]}
        self.merge(found)
        directory = os.path.join(code.job_dir(self.fix(found)["code"]), "evidence")
        kept = {name: slurp(os.path.join(directory, name)) for name in os.listdir(directory)}
        entry = json.loads(kept.pop("clue.json"))
        self.assertEqual((entry["id"], entry["says"], len(entry["evidence"])), (self.name(found), found["says"], 8))
        self.assertEqual(sorted(kept), [f"model-q8-0--series--s1--arms--a{number}--engine.log" for number in (0, 2, 3, 4, 5)])
        self.assertEqual(kept["model-q8-0--series--s1--arms--a0--engine.log"], "line 0\n")
        cut = kept["model-q8-0--series--s1--arms--a2--engine.log"].splitlines()
        self.assertEqual((cut[:200], cut[201:], cut[200]), (large[:200], large[-200:], "[... 11600 lines are left out here ...]"))

    def test_room_that_a_rule_let_pass_is_proved_by_a_test(self):
        """From a tenth of the step on the clue is raised whatever rule looks at the part: the stored profile was read without it, so no change has the check take it back."""
        self.assertEqual([cluefix.fix_of(room(share)) for share in (0.04, 0.0999, 0.1, 0.44)], ["replay", "replay", "test", "test"])
        self.merge(room(0.44))
        job = code.load(self.fix(room())["code"])
        self.assertEqual([check["name"] for check in job["checks"]], ["new-test", "suites", "brain-start"])

    def test_fix_refuses_a_clue_that_no_code_fixes(self):
        sentences = ((CONTEXT, "no code fixes it: start a campaign of the model at the larger context"),
                     (clue("owner-rules", "not-abliterated:model-q8-0"), "no code fixes it: it waits for the user's words, or for another file of the model"),
                     (clue("engine-log-unknown", "a line"), "name the line by hand in overgear/clues/log-patterns.json, with its why"),
                     (clue("engine-counter", "graph-reuse:llama-vulkan"),
                      "it is the engine's to change: look for a commit or a pull request with scripts/overgear scout and prscout, or write a patch job"),
                     (clue("off-card", "room:llama-vulkan"), "it waits for a person: a patch of the engine where the card had room, the launcher's count of the memory where it had none"),
                     (clue("answer-mark", "llama-fm-vulkan:fm-composed"), "it waits for a person: the keys of the file that name its end, or a patch of the engine's reader of chat templates"),
                     (clue("card-held", "cosmic-comp"), "it waits for a person: the program that holds the card has to be closed, or moved to the other GPU"),
                     (clue("same-start", "llama-vulkan:model-q8-0"), "it waits for a person: what differs is the machine, and what was compared across the two series is measured again"),
                     (clue("machine-figure", "vram_read_gbps"), "it waits for a person: the card has to be measured again, or overgear/native/vram.cpp corrected, and only a run on the card proves either"),
                     (clue("job-error", 'KeyError overgear/code.py planned["arms"][0]'), "no code job may change overgear/code.py: it waits for a person"))
        self.merge(MEMORY, *(found for found, _ in sentences))
        for found, sentence in sentences:
            with self.subTest(found["kind"]):
                self.assertEqual(cluefix.fix_of(self.entry(found)), sentence)
                self.assertEqual(self.run_command("clues", "fix", self.name(MEMORY), self.name(found)), (1, "", f"overgear: {self.name(found)}: {sentence}\n"))
        self.assertEqual(cluefix.fix_of({"kind": "a-kind-of-tomorrow", "key": "x"}), "it waits for a person")
        self.assertNotIn("fix", self.entry(MEMORY))  # one refusal and nothing is made, for the others neither
        self.assertFalse(os.path.exists(paths.lab_root()))

    def test_an_error_in_a_closed_file_waits_for_a_person(self):
        """An error of the program is corrected by a job, whose proof is a test, where a job may change the file; and a check that fails with nothing changed names no file."""
        for key, how in (("KeyError overgear/improve.py x", cluefix.TEST), ("KeyError firemine/overgear_link.py x", cluefix.TEST), ("KeyError overgear/batch.py x", "no code job may change overgear/batch.py: it waits for a person"),
                         ("KeyError scripts/firemine-rescue x", "no code job may change scripts/firemine-rescue: it waits for a person"), ("check suites of llama", "the check suites fails on the unchanged engine: it waits for a person")):
            with self.subTest(key):
                self.assertEqual(cluefix.fix_of({"kind": "job-error", "key": key, "evidence": []}), how)

    def test_fix_refuses_a_closed_clue_and_one_whose_job_is_open(self):
        self.merge(MEMORY, HEADER)
        self.close(HEADER, reason="it is mine")
        name = self.name(MEMORY)
        self.assertEqual(self.run_command("clues", "fix", self.name(HEADER)), (1, "", f"overgear: clue {self.name(HEADER)} is not-a-defect already (it is mine)\n"))
        self.assertEqual(self.fix(MEMORY)["code"], "c1")
        read = f'scripts/overgear clues land c1 --reviewed "<who read it>: <what they saw>", or, when its reader refuses the change, scripts/overgear clues fix {name} --again "<what they refused in it>"'
        for state, words in (("new", "scripts/overgear batch run b1"), ("ready", "scripts/overgear batch run b1"), ("passed", read)):
            with self.subTest(state):
                code.set_state(code.load("c1"), state)
                self.assertEqual(self.run_command("clues", "fix", name), (1, "", f"overgear: {name} has a job already, c1, which is {state}: {words}\n"))
        self.assertEqual(sorted(os.listdir(code.code_root())), ["c1"])
        for number, state in enumerate(("failed", "refused", "escaped"), 2):  # it is over and did not pass: another job may do better
            with self.subTest(state):
                code.set_state(code.load(f"c{number - 1}"), state, "why")
                self.assertEqual(self.fix(MEMORY)["code"], f"c{number}")
        code._discard(code.job_dir("c4"))  # deleted by hand, and its number is another job's by now
        self.merge(MEMORY, room())
        self.assertEqual((self.fix(room())["code"], self.fix(MEMORY)["code"]), ("c4", "c5"))

    def test_fix_refuses_a_clue_that_no_check_raises_any_more(self):
        self.merge(MEMORY)
        self.merge(now=LATE)
        name = self.name(MEMORY)
        self.assertEqual(self.run_command("clues", "fix", name),
                         (1, "", f"overgear: {name}: no check raises it any more: close it with the commit that fixed it (scripts/overgear clues close {name} --commit <sha>)\n"))

    def test_fix_carries_a_passed_change_to_a_new_head(self):
        self.merge(MEMORY)
        self.fix(MEMORY)
        diff = self.passed("c1")
        head = self.commit("firemine/other.py", "NEW = 1\n")  # another file, as the landing of another clue is
        fix = self.fix(MEMORY, "--carry", "c1")
        self.assertEqual((fix["code"], fix["batch"]), ("c2", "b2"))
        job = code.load("c2")
        self.assertEqual((job["kind"], job["family"], job["clue"], job["drivers"], job["driverless"], job["tree"]["pin"], job["state"]),
                         ("port", "firemine", self.name(MEMORY), [], True, head, "new"))
        self.assertEqual(trees.diff(job["tree"]["dest"], head), diff)
        self.assertEqual(*([{**check, "env": None} for check in each["checks"]] for each in (job, code.load("c1"))))
        self.assertEqual(batch.Batch.open("b2").read()["claude_cap"], 0)
        self.passed("c2", {}, driver=None)
        self.commit("firemine/other.py", "NEW = 2\n")
        self.assertEqual(self.fix(MEMORY, "--carry", "c2")["code"], "c3")  # what was carried once is carried again

    def test_a_change_that_leaves_a_hunk_out_is_a_carry_that_failed(self):
        """The night counts it and makes a new job: the job stays, and says what did not apply."""
        self.merge(MEMORY)
        self.fix(MEMORY)
        self.passed("c1")
        head = self.commit("firemine/matrix.py", "TERM = 9\nOTHER = 1\n")  # the line that the change corrects
        name = self.name(MEMORY)
        ended, out, err = self.run_command("clues", "fix", name, "--carry", "c1")
        self.assertEqual((ended, err), (0, ""))
        self.assertRegex(out, rf"(?m)^job c2 failed: the change of c1 does not apply to {head[:12]} \(.*/c2/CONFLICTS\.md\): scripts/overgear clues fix {name} makes a new job on today's code$")
        self.assertNotIn("batch run", out)
        job = code.load("c2")
        self.assertEqual((job["state"], job["drivers"], self.entry(MEMORY)["fix"]["code"], batch.Batch.open("b2").read()["codes"]), ("failed", [], "c2", ["c2"]))
        self.assertIn("TERM = 2", slurp(os.path.join(code.job_dir("c2"), "CONFLICTS.md")))
        self.assertEqual(self.fix(MEMORY)["code"], "c3")

    def test_what_cannot_be_carried(self):
        self.merge(MEMORY, room())
        self.fix(MEMORY)
        name = self.name(MEMORY)
        self.assertEqual(self.run_command("clues", "fix", name, "--carry", "c1"), (1, "", "overgear: job c1 is new: only a change that passed goes on\n"))
        self.passed("c1")
        for argv, why in (([name, self.name(room()), "--carry", "c1"], "--carry takes one clue, the one of its job"), ([self.name(room()), "--carry", "c1"], f"job c1 is of the clue {name}, not of {self.name(room())}"),
                          ([name, "--carry", "c1", "--driver", "local"], "--carry builds and checks a change that is there: it takes no --driver")):
            with self.subTest(why):
                self.assertEqual(self.run_command("clues", "fix", *argv), (1, "", f"overgear: {why}\n"))
        self.write(code._attempt_dir("c1", 1), "diff.patch", "another\n")
        self.assertRegex(self.run_command("clues", "fix", name, "--carry", "c1")[2], "^overgear: .*/c1/attempts/1/diff.patch is not the change that was judged")

    WHY = "it moves the limit of every start, and only the one of the evidence is wrong"

    def test_a_change_that_its_reader_refused_gives_another_job(self):
        """The new job stands where the old one stood, knows what was wrong and has the change before it; the old one can be landed no more."""
        self.merge(MEMORY)
        self.fix(MEMORY)
        diff = self.passed("c1")
        ended, out, err = self.run_command("clues", "fix", self.name(MEMORY), "--again", self.WHY.replace(", ", ",\n "), "--driver", "claude")
        self.assertEqual((ended, err, self.entry(MEMORY)["fix"]["code"], self.entry(MEMORY)["fix"]["batch"]), (0, "", "c2", "b2"), out)
        self.assertIn(f"job c1 is failed: who read its change refused it: {self.WHY}\n", out)
        job, old = code.load("c2"), code.load("c1")
        self.assertEqual((job["kind"], job["drivers"], job["state"], job["tree"]["pin"], [check["name"] for check in job["checks"]]),
                         ("overgear-fix", ["claude"], "new", self.head, ["replay", "new-test", "suites", "brain-start"]))
        self.assertEqual((old["state"], old["why"]), ("failed", f"who read its change refused it: {self.WHY}"))
        task, kept = slurp(os.path.join(code.job_dir("c2"), "TASK.md")), os.path.join(code.job_dir("c2"), "evidence", "refused.diff")
        self.assertIn(self.WHY, task)
        self.assertIn(kept, task)
        self.assertEqual(slurp(kept), diff)
        self.assertEqual(self.run_command("clues", "land", "c1", "--reviewed", "Rossi: another look"), (1, "", "overgear: job c1 is failed: only a change that passed goes on\n"))

    def test_what_was_shown_to_be_wrong_is_asked_of_the_next_change(self):
        self.merge(MEMORY)
        self.fix(MEMORY)
        self.passed("c1")
        folder = os.path.join(code.job_dir("c1"), "review")
        found = {"verdict": "reject", "findings": [{"test": "test_found_1"}, {"what": "nobody showed it"}, {"test": "test_found_3"}], "diff_sha256": code._read_result("c1", 1)["diff_sha256"]}
        self.write(folder, "found_tests.py", "import unittest\n")
        write_json(os.path.join(folder, "REVIEW.json"), found)
        self.assertEqual(self.fix(MEMORY, "--again", self.WHY)["code"], "c2")
        job, kept = code.load("c2"), os.path.join(code.job_dir("c2"), "evidence", "found_tests.py")
        [check] = [each for each in job["checks"] if each["name"] == "found-tests"]
        self.assertEqual(([each["name"] for each in job["checks"]], check["argv"][3:]),
                         (["replay", "found-tests", "new-test", "suites", "brain-start"],
                          ["found-tests", "--tree", "{tree}", "--base", "{base_tree}", "--tests", os.path.join(folder, "found_tests.py"), "--names", "test_found_1,test_found_3", "--out", "{out}"]))
        self.assertEqual(sorted(check["argv"][4::2]), sorted("--" + option for option in selfcheck._COMMANDS["found-tests"][1]))
        self.assertFalse(check.get("took_effect"))
        self.assertEqual(slurp(kept), "import unittest\n")
        task = slurp(os.path.join(code.job_dir("c2"), "TASK.md"))
        self.assertIn("`test_found_1`, `test_found_3` of `found_tests.py` in the evidence fail on that change", task)
        self.assertIn(kept, task)
        self.assertEqual(cluefix.refusals(self.name(MEMORY)), 1)

    def test_what_was_shown_of_another_change_or_was_lost_is_not_asked(self):
        self.merge(MEMORY)
        self.fix(MEMORY)
        self.passed("c1")
        folder, findings, digest = os.path.join(code.job_dir("c1"), "review"), [{"test": "test_found_1"}], code._read_result("c1", 1)["diff_sha256"]
        for what, record, there in (("another change", {"findings": findings, "diff_sha256": "0" * 64}, True), ("no module", {"findings": findings, "diff_sha256": digest}, False),
                                    ("nothing shown", {"findings": [{"what": "x"}], "diff_sha256": digest}, True)):
            with self.subTest(what):
                write_json(os.path.join(folder, "REVIEW.json"), {"verdict": "reject", **record})
                self.write(folder, "found_tests.py", "import unittest\n")
                if not there:
                    os.remove(os.path.join(folder, "found_tests.py"))
                self.assertEqual(cluefix._found_in(code.load("c1"))[1], [])
        self.assertNotIn("found-tests", [each["name"] for each in code.load(self.fix(MEMORY, "--again", self.WHY)["code"])["checks"]])

    def test_a_refused_change_that_is_not_all_utf_8_is_shown_all_the_same(self):
        self.merge(MEMORY)
        self.fix(MEMORY)
        raw = self.passed("c1").encode().replace(b"two terms", b"two terms, perch\xe9")
        with open(os.path.join(code._attempt_dir("c1", 1), "diff.patch"), "wb") as handle:
            handle.write(raw)
        result = os.path.join(code._attempt_dir("c1", 1), "result.json")
        write_json(result, {**read_json(result), "diff_sha256": hashlib.sha256(raw).hexdigest()})
        self.assertEqual(self.fix(MEMORY, "--again", self.WHY)["code"], "c2")
        self.assertIn("+two terms, perch\ufffd\n", slurp(os.path.join(code.job_dir("c2"), "evidence", "refused.diff")))

    def test_what_is_not_made_again(self):
        self.merge(MEMORY, room())
        name, other = self.name(MEMORY), self.name(room())
        nothing = f"{name} has no change that passed, so none was refused: scripts/overgear clues fix {name}"
        self.assertEqual(self.run_command("clues", "fix", name, "--again", self.WHY), (1, "", f"overgear: {nothing}\n"))
        self.fix(MEMORY)
        self.assertEqual(self.run_command("clues", "fix", name, "--again", self.WHY), (1, "", f"overgear: {name} has a job already, c1, which is new: scripts/overgear batch run b1\n"))
        self.passed("c1")
        for argv, why in (([name, other, "--again", self.WHY], "--again takes one clue, the one whose change was refused"), ([name, "--again", " "], "--again says what was refused in the change, in the reader's words"),
                          ([name, "--again", self.WHY, "--carry", "c1"], "--carry takes the change as it is, and --again asks for another one")):
            with self.subTest(why):
                self.assertEqual(self.run_command("clues", "fix", *argv), (1, "", f"overgear: {why}\n"))
        for owner, step in ((clues, "_write"), (batch, "new")):
            with self.subTest(step), mock.patch.object(owner, step, side_effect=CluesError("no room")):
                self.assertEqual(self.run_command("clues", "fix", name, "--again", self.WHY), (1, "", "overgear: no room\n"))
        self.assertEqual((os.listdir(code.code_root()), os.listdir(batch.batch_root()), code.load("c1")["state"], self.entry(MEMORY)["fix"]["code"]), (["c1"], ["b1"], "passed", "c1"))
        code.set_state(code.load("c1"), "failed", "a check failed")
        self.assertEqual(self.run_command("clues", "fix", name, "--again", self.WHY), (1, "", f"overgear: {nothing}\n"))

    def test_what_a_check_says_of_a_change_is_told_as_its_verdict(self):
        """Each of them has an answer for every change, in its words and its exit code. A session that reads that nothing was measured (`code._measured_note`) may give the job up, one mistake away from right."""
        self.merge(MEMORY)
        self.passed(self.fix(MEMORY)["code"])
        code.set_state(code.load("c1"), "built")
        says = {"replay": (6, "raised besides: another in model-q8-0 (the register does not have it): 1.50 GiB under"), "new-test": (1, "passes without the change: tests.launcher.test_new")}
        results = []
        for name in ("replay", "new-test", "suites", "brain-start"):
            ended, words = says.get(name, (0, "nothing"))
            self.write(self.dir, f"{name}.log", words + "\n")
            results.append({"name": name, "passed": not ended, "exit": ended, "seconds": 1.0, "log": os.path.join(self.dir, f"{name}.log"), "why": f"exited {ended}, expected 0" if ended else None})
        code.record_checks("c1", results)
        self.assertEqual(code.load("c1")["state"], "ready")
        task = slurp(os.path.join(code.job_dir("c1"), "TASK.md"))
        for ended, words in says.values():
            self.assertIn(f"exited {ended}, expected 0\n{words}\n", task)
        self.assertNotIn("holds no measurement", task)

    def test_a_job_is_made_at_another_commit(self):
        self.merge(MEMORY)
        self.commit("firemine/other.py", "NEW = 1\n")
        self.assertEqual(code.load(self.fix(MEMORY, "--at", self.head[:10])["code"])["tree"]["pin"], self.head)
        self.assertRegex(self.run_command("clues", "fix", self.name(room()), "--at", "nowhere")[2], "^overgear: no commit 'nowhere' in ")

    def test_what_cannot_be_finished_leaves_no_job(self):
        self.merge(MEMORY, room())
        for where, error in (("code.new", code.CodeError("no room")), ("batch.new", batch.BatchError("no room")), ("_write", CluesError("no room"))):
            owner, name = (clues, where) if "." not in where else ({"code": code, "batch": batch}[where.split(".")[0]], where.split(".")[1])
            real, calls = getattr(owner, name), []

            def fails(*args, **kwargs):
                calls.append(args)
                if where == "code.new" and len(calls) == 1:  # the second of the two jobs is the one that is not made
                    return real(*args, **kwargs)
                raise error

            with self.subTest(where), mock.patch.object(owner, name, fails):
                self.assertEqual(self.run_command("clues", "fix", self.name(MEMORY), self.name(room())), (1, "", "overgear: no room\n"))
                self.assertEqual((os.listdir(code.code_root()), os.listdir(batch.batch_root()) if os.path.isdir(batch.batch_root()) else []), ([], []))
                self.assertEqual(len(self.git("worktree", "list").splitlines()), 1)
                self.assertFalse([entry for entry in self.entries() if "fix" in entry])
        self.assertEqual(self.run_command("clues", "fix", self.name(MEMORY), "--budget-minutes", "0")[0], 1)
        self.assertEqual(os.listdir(code.code_root()), [])


class OnTheBaseTest(FixBase):
    """The checks of a job on the unchanged base, as the batch runner tries them before a driver works on it (`batch._Run.precheck`), and what it keeps of them for the next job on that base. Nothing is built: the base
    is a name, `replay` is the function of the command, and every other check answers what it answers on a base."""

    def setUp(self):
        super().setUp()
        self.cut(MUSE)
        self.write_intake()
        self.edit("improve", "IMPROVE.json", change=lambda data: (data["rounds"][0]["parts"].append(PART), data["rounds"].append({"n": 2, "parts": [PART]})))
        [self.found] = clues.unexplained_room(self.campaign)
        self.merge(self.found)

    def tried(self, fix: dict, **ends: int) -> tuple:
        """What the runner makes of the job of `fix` (what the register has of it) before a driver works on it: its state, why, and the checks that were run for it. `ends` has the exit code of a check, by its name
        without the dash, that does not end as it should."""
        ran = []

        def run(check, base, config, out_dir, **more):
            ran.append(check["name"])
            lines, ended = [], ends.get(check["name"].replace("-", ""), 4 if check["name"] == "new-test" else 0)
            if check["name"] == "replay":
                given = dict(zip(check["argv"][4::2], check["argv"][5::2]))
                ended = cluefix.replay(given["--register"], given["--clue"], config, lines.append)
            log = os.path.join(out_dir, check["name"] + ".log")
            self.write(out_dir, log, "\n".join(lines or ["no test in the change"]) + "\n")
            return {"name": check["name"], "passed": ended == 0, "exit": ended, "seconds": 1.0, "log": log, "why": None if ended == 0 else f"exited {ended}, expected 0"}

        def base(runner, job, build):
            name = code.base_variant_id(job["tree"], job["flavour"])
            os.makedirs(variants.variant_dir(name), exist_ok=True)
            return {"id": name, "sha256": "0" * 64, "built": EARLY}

        runner = batch._Run(batch.Batch.open(fix["batch"]), firemine_config.load(), "/", lambda line: None, None)
        runner.deadline = float("inf")
        with mock.patch.object(batch._Run, "base_variant", base), mock.patch.object(checks, "run", run):
            runner.precheck(code.load(fix["code"]), False)
        job = code.load(fix["code"])
        return job["state"], job["why"], ran

    def test_a_job_that_was_refused_does_not_answer_for_the_next_one(self):
        """What the replay says on a base is of the evidence, of the launcher's files and of the dossiers too, and `HEAD` may not move for days: what it said when a round of the evidence was gone is not what it says
        once the clue was checked again."""
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"].pop())
        first = self.fix(self.found)
        state, why, ran = self.tried(first)
        self.assertEqual((state, ran), ("refused", ["replay"]))
        self.assertRegex(why, r"^no check that can fail: check replay exited 5 on the base, expected 4 \(")
        self.assertEqual(self.run_command("clues", "check", "model-q8-0")[0], 0)
        second = self.fix(self.found)
        self.assertEqual(code.load(first["code"])["tree"]["pin"], code.load(second["code"])["tree"]["pin"])
        self.assertEqual(self.tried(second), ("ready", None, ["replay", "new-test", "suites", "brain-start"]))

    def test_the_suites_alone_are_kept_for_the_next_job_of_a_commit(self):
        """They take the longest by far, and what they give is of the commit alone."""
        for ran in (["replay", "new-test", "suites", "brain-start"], ["replay", "new-test", "brain-start"]):
            fix = self.fix(self.found)
            self.assertEqual(self.tried(fix), ("ready", None, ran))
            code.set_state(code.load(fix["code"]), "failed", "a check failed")
        gone = []
        self.edit("improve", "IMPROVE.json", change=lambda data: gone.append(data["rounds"].pop(0)))  # the clue is as it was, and its evidence cannot be looked at any more: no session is to work on it for the answer of before
        state, why, ran = self.tried(self.fix(self.found))
        self.assertEqual((state, ran), ("refused", ["replay"]), why)
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"].insert(0, gone[0]))
        self.assertEqual(self.tried(self.fix(self.found)), ("ready", None, ["replay", "new-test", "brain-start"]))  # the job before was refused, and not by the suites

    def test_a_register_that_is_behind_the_code_is_brought_up_to_date_before_a_session_works(self):
        """The campaign was checked by an older code, or not at all since: what is raised of it today and is not in the register would fail every change of the job."""
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"][0]["parts"].append({**PART, "part": "tail"}))
        state, why, ran = self.tried(self.fix(self.found))
        self.assertEqual((state, ran), ("refused", ["replay"]))
        self.assertRegex(why, r"^no check that can fail: check replay exited 6 on the base, expected 4 \(.*/replay\.log\), ")
        self.assertRegex(slurp(why.split("(", 1)[1].split(")", 1)[0]), rf"^raised again: {self.name(self.found)} in .*\nraised besides: {self.name(room(part='tail'))} in model-q8-0 \(the register does not have it\): .*\n$")
        self.assertEqual(self.run_command("clues", "check", "model-q8-0")[0], 0)
        self.assertEqual(self.tried(self.fix(self.found)), ("ready", None, ["replay", "new-test", "suites", "brain-start"]))

    def test_a_clue_that_something_else_fixed_gets_no_session(self):
        """The part has a rule by now, and the campaign was not checked since."""
        with mock.patch.object(clues, "_named_parts", return_value={**clues._named_parts("llama-vulkan"), "head": ["a-new-rule"]}):
            state, why, ran = self.tried(self.fix(self.found))
        self.assertEqual((state, ran), ("refused", ["replay"]))
        self.assertRegex(why, r"^no check that can fail: check replay passes on the unchanged base \(")

    def test_suites_that_could_not_run_are_asked_again(self):
        """Exit code 2 is of the machine (no memory for a process, a configuration that was being written) and no word on the commit: it refuses no other job there, of this clue or of another, not even once they ran."""
        other = room(part="tail")
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"][0]["parts"].append({**PART, "part": "tail"}))
        self.merge(other)

        def refused() -> None:
            state, why, ran = self.tried(self.fix(self.found), suites=2)
            self.assertEqual((state, ran), ("refused", ["replay", "new-test", "suites"]))
            self.assertRegex(why, "^no check can pass: check suites fails on the unchanged base ")

        whole, kept = ["replay", "new-test", "suites", "brain-start"], ["replay", "new-test", "brain-start"]
        refused()
        os.mkdir(code.job_dir("c7"))  # one that was cut before it had its record
        for found, ran in ((other, whole), (self.found, kept), (other, kept), (self.found, kept)):  # and once they ran there, that is what is kept
            fix = self.fix(found)
            self.assertEqual(self.tried(fix), ("ready", None, ran))
            code.set_state(code.load(fix["code"]), "failed", "who read its change refused it: the check suites sees nothing of it")
        self.commit("firemine/other.py", "NEW = 1\n")
        refused()
        refused()  # they are asked again, and cannot run this time either
        self.assertEqual(self.tried(self.fix(self.found)), ("ready", None, whole))

    def test_the_jobs_of_one_command_ask_once(self):
        """Two clues in one batch, on one base: the start of the brain is the same for both."""
        other = room(part="tail")
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"][0]["parts"].append({**PART, "part": "tail"}))
        self.merge(other)
        ended, out, err = self.run_command("clues", "fix", self.name(self.found), self.name(other))
        self.assertEqual((ended, err), (0, ""), out)
        self.assertEqual([self.tried(self.entry(found)["fix"])[::2] for found in (self.found, other)], [("ready", ["replay", "new-test", "suites", "brain-start"]), ("ready", ["replay"])])


class LandBase(FixBase):
    """A job that passed and its landing, and what may be in the way of one."""

    SAID = "Rossi: one term of the count is corrected, and the test has the figures of the arm"
    REPORT = "# Indizi di model-q8-0\n\nAperti:\n\n- Uno.\n\n## Details\n\nThe rest.\n"

    def ready(self, found: dict = MEMORY, change: dict | None = None) -> str:
        """The clue `found` with a job that passed, whose id it returns."""
        self.merge(found)
        code_id = self.fix(found)["code"]
        self.passed(code_id, change)
        return code_id

    def land(self, code_id: str = "c1", said: str = SAID) -> tuple:
        """`clues land`, whose closing must be asked of a new process: this one has the code of before the change."""
        with mock.patch.object(clues, "run_checks", side_effect=AssertionError("the code that this process loaded before the change")):
            return self.run_command("clues", "land", code_id, "--reviewed", said)

    @contextlib.contextmanager
    def running_series(self):
        os.makedirs(os.path.join(self.dir, "series", "s9"))
        with open(os.path.join(self.dir, "series", "s9", "RUN.lock"), "w", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    @contextlib.contextmanager
    def running_job(self):
        path = os.path.join(self.dir, "jobs", "j9.json")
        write_json(path, {"id": "j9", "argv": ["improve-run", "model-q8-0"], "state": "running", "started": EARLY, "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid())})
        yield
        os.remove(path)

    @contextlib.contextmanager
    def changed(self, *names: str):
        """Another text in a file, and its own back after."""
        path = os.path.join(*names)
        text = slurp(path)
        self.write("/", path, text + "another line\n")
        yield
        self.write("/", path, text)

    @contextlib.contextmanager
    def moved_head(self):
        self.commit("firemine/other.py", "NEW = 1\n")
        yield
        self.git("reset", "-q", "--hard", "HEAD~1")

    @contextlib.contextmanager
    def state(self, state: str):
        code.set_state(code.load("c1"), state, "a check failed")
        yield
        code.set_state(code.load("c1"), "passed")

    @contextlib.contextmanager
    def owing(self, check: str):
        """The job of the clue as one that passed before its check `check` was run."""
        for owed in ([check], []):
            job = code.load("c1")
            job["owed"] = owed
            code.save(job)
            if owed:
                yield


class LandTest(LandBase):
    """`clues land`: what passed becomes a commit of the repository, and closes its clue."""

    def test_land_commits_the_diff_closes_the_clue_and_commits_the_lesson(self):
        self.merge(MEMORY, slug="deleted")  # a campaign that saw it and whose dossier is gone
        self.write(self.dir, "clues/CLUES.md", self.REPORT)
        self.ready()
        self.write(self.repo, "firemine/other.py", "the user's own work\n")
        name, before = self.name(MEMORY), int(time.time())
        ended, out, err = self.land()
        self.assertEqual((ended, err), (0, ""), out)
        lesson, fix, head = self.git("log", "-3", "--format=%H").splitlines()
        self.assertEqual(head, self.head)
        self.assertEqual(self.git("log", "-2", "--format=%an %ae %cn %ce: %s").splitlines(),
                         [f"overgear overgear@localhost overgear overgear@localhost: docs(overgear): the lesson of clue {name}",
                          f"overgear overgear@localhost overgear overgear@localhost: fix(launcher): close clue {name}"])
        self.assertEqual(self.git("log", "-1", "--format=%b", fix).splitlines(),
                         ["Kind: memory-prediction", "Job: c1, driver local", "Checks passed: replay, new-test, suites, brain-start", f"Reviewed by {self.SAID}"])
        self.assertEqual([sorted(self.git("show", "--name-only", "--format=", sha).splitlines()) for sha in (fix, lesson)], [sorted(self.CHANGE), [clues.LESSONS_FILE]])
        self.assertTrue(all(before <= int(at) <= time.time() for at in self.git("log", "-2", "--format=%at %ct").split()))  # his history says when it was made
        self.assertEqual({path: slurp(os.path.join(self.repo, path)) for path in self.CHANGE}, self.CHANGE)
        self.assertEqual(self.git("status", "--porcelain"), "?? firemine/other.py")
        entry = self.entry(MEMORY)
        self.assertEqual((entry["status"], entry["closed"]["commit"], entry["fix"]["code"]), ("closed", fix, "c1"))
        self.assertEqual([each["id"] for each in self.lessons()], [name])
        self.assertFalse(os.path.exists(code.load("c1")["tree"]["dest"]))
        self.assertEqual(len(self.git("worktree", "list").splitlines()), 1)
        diary, report = slurp(os.path.join(self.dir, "DIARIO.md")), slurp(os.path.join(self.dir, "clues", "CLUES.md"))
        back = f"git -C {self.repo} -c user.name=overgear -c user.email=overgear@localhost revert --no-edit {fix}"
        self.assertRegex(diary, rf"(?s)## \S+ clues\nclue {name} is closed by {fix}, the change of the code job c1; reviewed by Rossi: one term .*; the way back is {re.escape(back)}\n\Z")
        line = [line for line in report.splitlines() if fix in line][0]
        self.assertRegex(line, rf"^Corretto il \d\d/\d\d/\d{{4}} alle \d\d:\d\d: il conto della memoria della scheda che il launcher fa prima di avviare un modello \(`{name}`\)\. "
                               rf"Vale dal prossimo riavvio del PC\. Per tornare indietro: `{re.escape(back)}`\.$")
        self.assertEqual(report, self.REPORT.replace("- Uno.\n", f"- Uno.\n\n{line}\n"))
        self.assertEqual(out.splitlines()[-5:], [line, f"landed {fix}: fix(launcher): close clue {name}", f"lesson {lesson}: docs(overgear): the lesson of clue {name}", f"the way back: {back}",
                                                 "the launcher runs the old code until it is restarted"])
        # The user types what the line says: in any folder, and git has no identity on his machine, without which it makes no commit and stops half way.
        typed = subprocess.run(back, shell=True, cwd="/", env={"PATH": os.environ["PATH"], "HOME": self.dir, "GIT_CONFIG_NOSYSTEM": "1"}, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8")
        self.assertEqual((typed.returncode, self.git("status", "--porcelain")), (0, "?? firemine/other.py"), typed.stderr)
        self.assertEqual(slurp(os.path.join(self.repo, "firemine", "matrix.py")), "TERM = 1\nOTHER = 1\n")

    def test_a_landing_passes_over_a_slug_with_no_dossier(self):
        """What a job of the lab or a duel raised was seen by a name that is no campaign."""
        for slug in ("lab", "duels"):
            self.merge(MEMORY, slug=slug)
        os.makedirs(paths.lab_root(), exist_ok=True)
        self.ready()
        ended, out, err = self.land()
        self.assertEqual((ended, err, self.entry(MEMORY)["status"]), (0, "", "closed"), out)
        self.assertFalse(os.path.exists(os.path.join(paths.lab_root(), "DIARIO.md")))
        self.assertIn(self.name(MEMORY), slurp(os.path.join(self.dir, "DIARIO.md")))

    def test_a_change_of_overgear_and_one_that_was_carried(self):
        change = {"overgear/findings.py": "RULES = 2\n", "firemine/matrix.py": "TERM = 2\nOTHER = 1\n", "tests/overgear/test_new.py": "import unittest\n"}
        self.ready(room(), change)
        self.commit("firemine/other.py", "NEW = 1\n")
        self.passed(self.fix(room(), "--carry", "c1")["code"], {}, driver=None)
        ended, out, err = self.land("c2")
        self.assertEqual((ended, err), (0, ""), out)
        name = self.name(room())
        self.assertEqual(self.git("log", "-1", "--skip=1", "--format=%s%n%b").splitlines()[:3], [f"fix(overgear): close clue {name}", "Kind: unexplained-room", "Job: c2, no driver: the change of c1"])
        self.assertIn("Vale dal prossimo riavvio del PC", out)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "clues", "CLUES.md")))  # a report that is not there is not begun

    def test_a_change_that_moves_and_deletes_files(self):
        text = "".join(f"LINE_{number} = {number}\n" for number in range(20))
        self.commit("firemine/old.py", text)
        self.commit("firemine/gone.py", "GONE = 1\n")
        self.ready(change={"firemine/old.py": None, "firemine/moved.py": text, "firemine/gone.py": None, "tests/launcher/test_new.py": "import unittest\n"})
        ended, out, err = self.land()
        self.assertEqual((ended, err), (0, ""), out)
        self.assertEqual(sorted(self.git("show", "--name-status", "--no-renames", "--format=", "HEAD~1").splitlines()),
                         ["A\tfiremine/moved.py", "A\ttests/launcher/test_new.py", "D\tfiremine/gone.py", "D\tfiremine/old.py"])
        self.assertEqual((self.git("status", "--porcelain"), slurp(os.path.join(self.repo, "firemine", "moved.py"))), ("", text))

    def test_a_change_that_the_launcher_does_not_run_asks_for_no_restart(self):
        self.ready(room(), {"overgear/findings.py": "RULES = 2\n", "tests/overgear/test_new.py": "import unittest\n"})
        ended, out, err = self.land()
        self.assertEqual((ended, err), (0, ""))
        self.assertIn("la ricerca di quello che rallenta un modello", out)
        self.assertNotIn("riavvio", out)
        self.assertTrue(out.splitlines()[-1].startswith("the way back: git -C "))

    def test_a_campaign_that_cannot_be_told_does_not_take_the_landing_back(self):
        self.merge(room(), slug="broken")
        self.write(paths.campaign_root(), "broken/stato.json", "{")
        self.ready(room())
        with mock.patch.object(trees, "remove_tree", side_effect=trees.TreeError("git does not remove it:\nit is locked")):
            ended, out, err = self.land()
        self.assertEqual((ended, err, self.entry(room())["status"]), (0, "", "closed"), out)
        self.assertRegex(out, r"(?m)^broken was not told of it: \S.*$")
        self.assertIn("\nthe tree of c1 is still there: git does not remove it: it is locked\n", out)
        self.assertIn(f"clue {self.name(room())} is closed by ", slurp(os.path.join(self.dir, "DIARIO.md")))  # and the other one was
        self.assertEqual(out.splitlines()[-1], "the launcher runs the old code until it is restarted")

    def test_land_is_refused(self):
        self.ready()
        name, nothing = self.name(MEMORY), contextlib.nullcontext()
        engine = {**code.load("c1"), "id": "c9", "family": "llama", "clue": None}  # the patch of an engine: a batch and a bump land those
        write_json(os.path.join(code.job_dir("c9"), "JOB.json"), engine)
        diff = os.path.join(code._attempt_dir("c1", 1), "diff.patch")
        who = 'the review says who read the change and what they saw, "<who>: <what they saw>"'
        runs = "the source is not changed while"
        refusals = (("no words", nothing, {"said": " "}, who), ("no name", nothing, {"said": "it looks right"}, who), ("nothing seen", nothing, {"said": "Rossi: "}, who),
                    ("no such job", nothing, {"code_id": "c7"}, "no code job c7"), ("a job of an engine", nothing, {"code_id": "c9"}, "job c9 is not made from a clue"),
                    ("a job that did not pass", self.state("failed"), {}, "job c1 is failed: only a change that passed goes on"),
                    ("a job that owes a check", self.owing("suites"), {}, r"job c1 is passed \(check suites not run\): only a change that passed goes on"),
                    ("a diff that is not the judged one", self.changed(diff), {}, ".*/c1/attempts/1/diff.patch is not the change that was judged"),
                    ("HEAD moved", self.moved_head(), {}, f"HEAD moved since c1 was checked; scripts/overgear clues fix {name} --carry c1$"),
                    ("a dirty file", self.changed(self.repo, "firemine/matrix.py"), {}, "firemine/matrix.py has uncommitted changes"),
                    ("dirty lessons", self.changed(self.repo, clues.LESSONS_FILE), {}, f"{clues.LESSONS_FILE} has uncommitted changes"),
                    ("a batch that runs", batch.hold_lab("b4", AssertionError), {}, f"{runs} batch b4 runs"),
                    ("a series that runs", self.running_series(), {}, f"{runs} series s9 of campaign model-q8-0 is being run"),
                    ("a job of a campaign that runs", self.running_job(), {}, f"{runs} job j9 of campaign model-q8-0 .* runs"),
                    ("the executor", mock.patch.dict(os.environ, {campaign_module.ENV_EXECUTOR: "1"}), {}, "clues land is a call of Claude's"))
        for what, at_the_time, given, why in refusals:
            with self.subTest(what), at_the_time:
                before = (self.git("rev-parse", "HEAD"), self.git("status", "--porcelain"), slurp(self.register))
                ended, out, err = self.land(**given)
                self.assertEqual((ended, out, len(err.splitlines())), (1, "", 1))
                self.assertRegex(err, "^overgear: " + why)
                self.assertEqual((self.git("rev-parse", "HEAD"), self.git("status", "--porcelain"), slurp(self.register)), before)
        ended, out, err = self.land()
        self.assertEqual((ended, err), (0, ""))  # nothing of it was in the way for good
        self.assertRegex(self.land()[2], f"^overgear: clue {name} is closed already")

    def test_a_commit_that_fails_puts_the_files_back(self):
        self.ready()
        files = {name: slurp(os.path.join(self.repo, name)) for name in ("firemine/matrix.py", "docs/multi-engine.md")}
        for name, step in (("index.lock", "add"), ("HEAD.lock", "commit")):  # another git is at work: before anything is staged, and after
            with self.subTest(step):
                lock = os.path.join(self.repo, ".git", name)
                open(lock, "w", encoding="utf-8").close()
                ended, out, err = self.land()
                os.remove(lock)
                self.assertEqual((ended, out, len(err.splitlines())), (1, "", 1))
                self.assertRegex(err, f"^overgear: the change of c1 is not committed, and the files are as they were: git {step} failed in .*{name}")
                self.assertEqual((self.git("rev-parse", "HEAD"), self.git("status", "--porcelain")), (self.head, ""))
                self.assertEqual({name: slurp(os.path.join(self.repo, name)) for name in files}, files)
                self.assertEqual(self.entry(MEMORY)["status"], "open")
        self.assertEqual(self.land()[0], 0)  # and it goes when the other one has ended

    def test_a_clue_that_cannot_be_closed_leaves_the_commit_and_says_the_command(self):
        self.commit(clues.LESSONS_FILE, "{")
        self.ready()
        head, name = self.git("rev-parse", "HEAD"), self.name(MEMORY)
        ended, out, err = self.land()
        fix = self.git("rev-parse", "HEAD")
        self.assertEqual((ended, self.git("rev-parse", "HEAD~1")), (1, head))
        self.assertEqual(len(err.splitlines()), 1)
        self.assertRegex(err, rf"^overgear: the change of c1 is committed as {fix}, and its clue is open: cannot read .*lessons\.json.*; scripts/overgear clues close {name} --commit {fix}$")
        self.assertEqual((self.entry(MEMORY)["status"], self.git("status", "--porcelain")), ("open", ""))
        self.commit(clues.LESSONS_FILE, '{"schema": 1, "lessons": []}\n')
        self.assertEqual(self.run_command("clues", "close", name, "--commit", fix, "--repo", self.repo)[0], 0)

    def stopped(self, code_id: str = "c1") -> str:
        """What `clues land` prints when it is stopped on the way (Ctrl-C): the interrupt goes through."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(KeyboardInterrupt):
            cli.main(["clues", "land", code_id, "--reviewed", self.SAID])
        return out.getvalue()

    def test_a_landing_that_is_stopped_says_what_is_done_and_goes_on_when_it_is_run_again(self):
        """The closing asks every campaign that saw the clue, for minutes: that is where a landing is stopped, or killed with no word at all."""
        self.ready()
        name, git = self.name(MEMORY), clues.adopt._git

        def made_and_stopped(repo, *args, **more):
            if args[0] == "rev-parse":  # the commit is there, and nothing has said its hash
                raise KeyboardInterrupt
            return git(repo, *args, **more)

        for where, at in (("the commit", mock.patch.object(clues.adopt, "_git", made_and_stopped)), ("the closing", mock.patch.object(cluefix, "_close_anew", side_effect=KeyboardInterrupt))):
            with self.subTest(where):
                self.git("reset", "-q", "--hard", self.head)
                with at:
                    said = self.stopped()
                fixed = self.git("rev-parse", "HEAD")
                self.assertEqual((self.git("rev-parse", "HEAD~1"), self.git("status", "--porcelain"), self.entry(MEMORY)["status"]), (self.head, "", "open"))
                self.assertEqual(said, f"the change of c1 is committed as {fixed}, and its clue is open: it was stopped; scripts/overgear clues close {name} --commit {fixed}\n")
        self.assertEqual(cluefix.next_step(self.entry(MEMORY)), 'scripts/overgear clues land c1 --reviewed "<who read it>: <what they saw>"')
        self.commit("firemine/other.py", "NEW = 1\n")  # the next work does not wait for it, not even in the same file
        self.write(self.repo, "firemine/matrix.py", "TERM = 2\nOTHER = 7\n")
        ended, out, err = self.land()
        self.assertEqual((ended, err), (0, ""), out)
        self.assertEqual((self.git("status", "--porcelain"), slurp(os.path.join(self.repo, "firemine", "matrix.py"))), ("M firemine/matrix.py", "TERM = 2\nOTHER = 7\n"))
        self.assertEqual(self.git("log", "--format=%s", f"{self.head}..HEAD").splitlines(), [f"docs(overgear): the lesson of clue {name}", "change firemine/other.py", f"fix(launcher): close clue {name}"])
        self.assertEqual((self.entry(MEMORY)["status"], self.entry(MEMORY)["closed"]["commit"], [each["id"] for each in self.lessons()]), ("closed", fixed, [name]))
        self.assertIn(f"\nlanded {fixed}: fix(launcher): close clue {name}\n", out)
        self.assertRegex(self.land()[2], f"^overgear: clue {name} is closed already")

    def test_a_commit_of_another_job_and_one_that_was_taken_back_are_no_landing(self):
        """Two jobs of one batch stand on one commit, a clue that was closed by its carried change can be open again, and what was reverted is in no file any more: each is carried."""
        self.merge(MEMORY, room())
        self.assertEqual(self.run_command("clues", "fix", self.name(MEMORY), self.name(room()))[0], 0)
        self.passed("c1")
        self.passed("c2", {"overgear/findings.py": "RULES = 2\n", "tests/overgear/test_new.py": "import unittest\n"})
        self.assertEqual(self.land("c2")[0], 0)
        moved = f"overgear: HEAD moved since c1 was checked; scripts/overgear clues fix {self.name(MEMORY)} --carry c1\n"
        self.assertEqual(self.land(), (1, "", moved))
        self.git("reset", "-q", "--hard", self.head)
        with mock.patch.object(cluefix, "_close_anew", side_effect=KeyboardInterrupt):
            self.stopped()
        self.git("revert", "--no-edit", "HEAD")
        self.assertEqual(self.land(), (1, "", moved))
        self.git("commit", "-q", "--allow-empty", "-m", f"fix(launcher): close clue {self.name(MEMORY)}\n\nKind: memory-prediction\nJob: c3, no driver: the change of c1")
        self.assertEqual(self.land(), (1, "", moved))

    def test_a_closing_that_does_not_end_is_stopped(self):
        self.ready()
        with mock.patch.object(clues, "CHECK_S", 0.001):
            ended, out, err = self.land()
        self.assertEqual((ended, self.git("log", "-1", "--format=%s")), (1, f"fix(launcher): close clue {self.name(MEMORY)}"))
        self.assertRegex(err, "its clue is open: the closing did not end in ")

    def test_a_lesson_that_is_not_committed_says_so(self):
        commit = clues.adopt._commit
        for found, code_id, error in ((MEMORY, "c1", clues.adopt.AdoptError("git commit failed in here: no room")), (room(), "c2", KeyboardInterrupt())):
            with self.subTest(type(error).__name__):

                def second_fails(repo, files, subject):
                    if files == [clues.LESSONS_FILE]:
                        raise error
                    return commit(repo, files, subject)

                self.ready(found)
                with mock.patch.object(clues.adopt, "_commit", second_fails):
                    ended, out, err = self.land(code_id) if code_id == "c1" else (1, "", "overgear: " + self.stopped(code_id))
                self.assertEqual((ended, self.entry(found)["status"], self.git("status", "--porcelain")), (1, "closed", "M " + clues.LESSONS_FILE))
                why = cluefix._one_line(error) or "it was stopped"
                self.assertEqual(err, f"overgear: clue {self.name(found)} is closed by {self.git('rev-parse', 'HEAD')}, and its lesson is not committed: {why}; commit {clues.LESSONS_FILE}\n")
                self.git("reset", "-q", "--hard", self.head)


class ByReviewTest(LandBase):
    """`clues land --by-review`: the approval of a fresh session (`overgear.review`) stands in the place of a person's words."""

    WORDS = "corregge un termine del conto della memoria"

    def reviewed(self, code_id: str = "c1", **more) -> None:
        write_json(os.path.join(code.job_dir(code_id), "review", "REVIEW.json"),
                   {"verdict": "approve", "findings": [], "what": self.WORDS, "model": "brain-q4", "diff_sha256": code._read_result(code_id, 1)["diff_sha256"], "at": EARLY, **more})

    def test_a_landing_by_review_takes_the_approval_of_this_diff_alone(self):
        self.ready()
        before = (self.head, "", slurp(self.register))
        for what, given in (("none", None), ("reject", {"verdict": "reject"}), ("another word", {"verdict": "Approve"}), ("another digest", {"diff_sha256": "0" * 64})):
            with self.subTest(what):
                if given:
                    self.reviewed(**given)
                self.assertEqual(self.run_command("clues", "land", "c1", "--by-review"), (1, "", "overgear: no review approved this change: scripts/overgear review c1\n"))
                self.assertEqual((self.git("rev-parse", "HEAD"), self.git("status", "--porcelain"), slurp(self.register)), before)
        self.reviewed()
        self.assertEqual(self.run_command("clues", "land", "c1", "--by-review", "--reviewed", self.SAID)[0], 2)  # one reader
        ended, out, err = self.run_command("clues", "land", "c1", "--by-review")
        self.assertEqual((ended, err), (0, ""), out)
        self.assertEqual(self.git("log", "-1", "--skip=1", "--format=%b").splitlines()[-1], f"Reviewed by brain-q4, una sessione nuova: {self.WORDS}")
        self.assertEqual(self.entry(MEMORY)["status"], "closed")


class UndoTest(LandBase):
    """`clues undo`: a landing is taken back, and its clue is open again."""

    OF_OVERGEAR = {"overgear/findings.py": "RULES = 2\n", "tests/overgear/test_new.py": "import unittest\n"}
    BUSY = "overgear sta lavorando: premi Ferma, o riprova quando ha finito."
    PERSON = "Dopo questa riparazione gli stessi file sono cambiati ancora: per toglierla serve una persona."

    def landed(self, found: dict = MEMORY, change: dict | None = None) -> str:
        """The commit by which `clues land` closed `found`."""
        ended, out, err = self.land(self.ready(found, change))
        self.assertEqual((ended, err), (0, ""), out)
        return self.entry(found)["closed"]["commit"]

    def undo(self, found: dict = MEMORY) -> tuple:
        return self.run_command("clues", "undo", self.name(found))

    def seen(self) -> tuple:
        return self.git("rev-parse", "HEAD"), self.git("status", "--porcelain"), self.git("diff", "HEAD"), slurp(self.register)

    def test_a_landing_is_taken_back_and_its_clue_opens_again(self):
        for found, change, last in ((MEMORY, None, "Ho tolto la riparazione: vale dal prossimo riavvio del PC."), (room(), self.OF_OVERGEAR, "Ho tolto la riparazione.")):
            with self.subTest(last):
                tree = self.git("rev-parse", "HEAD:firemine", "HEAD:overgear/findings.py", "HEAD:docs", "HEAD:tests")
                fixed = self.landed(found, change)
                self.write(self.repo, "README.md", "the user's own work\n")  # a file that is none of the repair's is no reason
                head, lessons, began = self.git("rev-parse", "HEAD"), self.lessons(), int(time.time())
                ended, out, err = self.undo(found)
                self.assertEqual((ended, err, out.splitlines()[-1]), (0, "", last))
                self.assertEqual((self.git("rev-parse", "HEAD~1"), self.git("status", "--porcelain")), (head, "M README.md"))
                self.assertEqual(self.git("rev-parse", "HEAD:firemine", "HEAD:overgear/findings.py", "HEAD:docs", "HEAD:tests"), tree)
                self.assertEqual(self.git("log", "-1", "--format=%an %ae %cn %ce"), "overgear overgear@localhost overgear overgear@localhost")
                self.assertGreaterEqual(int(self.git("log", "-1", "--format=%at")), began)
                entry = self.entry(found)
                self.assertEqual((entry["status"], entry["closed"]["commit"], entry["reopened"]["why"], entry["not_raised"]), ("open", fixed, "its repair was taken back", {}))
                self.assertNotIn("fix", entry)
                self.assertEqual(self.lessons(), lessons)
                self.assertIn(f"(Riaperto: la riparazione {fixed[:12]} è stata tolta.)", clues._italian_line(entry, "model-q8-0"))
                before = self.seen()
                self.assertEqual(self.undo(found), (0, "Era già stata tolta.\n", ""))  # pressed twice
                self.assertEqual(self.seen(), before)
                self.git("checkout", "--", "README.md")

    @contextlib.contextmanager
    def later_commit(self):
        self.commit("firemine/matrix.py", "TERM = 3\nOTHER = 1\n")
        yield
        self.git("reset", "-q", "--hard", "HEAD~1")

    @contextlib.contextmanager
    def under_way(self):
        """A revert of the user's that stopped at a conflict: ours must neither join nor end it."""
        self.commit("README.md", "two\n")
        middle = self.git("rev-parse", "HEAD")
        self.commit("README.md", "three\n")
        self.assertNotEqual(trees._run(self.repo, "revert", "--no-edit", middle).returncode, 0)
        yield
        self.assertEqual(self.git("rev-parse", "REVERT_HEAD"), middle)
        self.git("revert", "--abort")
        self.git("reset", "-q", "--hard", "HEAD~2")

    def test_a_taking_back_that_does_not_apply_changes_nothing(self):
        self.landed()
        runs = "the source is not changed while"
        for what, at_the_time, why, italian in (("a later commit on the same lines", self.later_commit(), "[0-9a-f]{40} cannot be taken back, and nothing is changed: ", self.PERSON),
                                                ("a file that is not clean", self.changed(self.repo, "firemine/matrix.py"), "firemine/matrix.py has uncommitted changes", self.PERSON),
                                                ("git has something under way", self.under_way(), "git has something under way in ", self.PERSON),
                                                ("a batch that runs", batch.hold_lab("b4", AssertionError), f"{runs} batch b4 runs", self.BUSY),
                                                ("a series that runs", self.running_series(), f"{runs} series s9 of campaign model-q8-0 is being run", self.BUSY),
                                                ("a job of a campaign that runs", self.running_job(), f"{runs} job j9 of campaign model-q8-0 .* runs", self.BUSY),
                                                ("the executor", mock.patch.dict(os.environ, {campaign_module.ENV_EXECUTOR: "1"}), "clues undo is a call of Claude's", None)):
            with self.subTest(what), at_the_time:
                before = self.seen()
                ended, out, err = self.undo()
                self.assertEqual((ended, out, len(err.splitlines())), (1, "", 1))
                self.assertRegex(err, "^overgear: " + why)
                if italian:
                    with self.assertRaises(CluesError) as caught:
                        cluefix.undo(self.register, self.name(MEMORY), self.repo, LATE, lambda line: None)
                    self.assertEqual(caught.exception.italian, italian)
                self.assertEqual(self.seen(), before)
        self.assertEqual(self.undo()[0], 0)  # nothing of it was in the way for good

    def test_a_fix_that_a_person_committed_is_not_taken_back(self):
        self.merge(MEMORY, HEADER)
        self.close(MEMORY, commit=self.commit("tests/launcher/test_matrix.py", "import unittest\n\n"))
        self.close(HEADER, reason="it is right as it is")
        self.merge(room())  # never closed
        before = self.seen()
        for found in (MEMORY, HEADER, room()):
            with self.subTest(found["kind"]):
                ended, out, err = self.undo(found)
                self.assertEqual((ended, out), (1, ""))
                self.assertRegex(err, f"^overgear: clue {self.name(found)} was not closed by `clues land` in ")
        self.assertRegex(self.run_command("clues", "undo", "header-keys-000000")[2], "^overgear: no clue 'header-keys-000000'")
        self.assertEqual(self.seen(), before)

    def test_a_repair_that_was_taken_back_is_known_by_the_history(self):
        fixed = self.landed(room(), self.OF_OVERGEAR)
        self.assertFalse(cluefix.taken_back(self.entry(room()), self.repo))
        self.assertEqual(self.undo(room())[0], 0)
        self.assertTrue(cluefix.taken_back(self.entry(room()), self.repo))
        again = self.commit("tests/overgear/test_again.py", "import unittest\n")
        self.close(room(), commit=again)
        self.git("commit", "-q", "-a", "-m", "the lesson")
        self.assertFalse(cluefix.taken_back(self.entry(room()), self.repo))  # another commit has closed it
        self.assertNotEqual(again, fixed)
        by_hand = self.landed(MEMORY)
        self.git("revert", "--no-edit", by_hand)
        self.assertTrue(cluefix.taken_back(self.entry(MEMORY), self.repo))
        head = self.git("rev-parse", "HEAD")
        ended, out, err = self.undo(MEMORY)  # its clue is closed still
        self.assertEqual((ended, err, out.splitlines()[-1], self.git("rev-parse", "HEAD")), (0, "", "Era già stata tolta.", head))
        self.assertEqual((self.entry(MEMORY)["status"], self.entry(MEMORY)["reopened"]["why"]), ("open", "its repair was taken back"))
        self.merge(NO_DRAFTS)
        self.assertFalse(cluefix.taken_back(self.entry(NO_DRAFTS), self.repo))

    def test_a_taking_back_that_was_stopped_before_the_register_goes_on(self):
        self.landed()
        with mock.patch.object(clues, "_write", side_effect=CluesError("cannot write the register: no space left")):
            ended, out, err = self.undo()
        name = self.name(MEMORY)
        self.assertEqual((ended, err), (1, f"overgear: the repair of {name} is taken back, and its clue is not open again: cannot write the register: no space left; scripts/overgear clues undo {name}\n"))
        self.assertEqual(self.undo()[1].splitlines()[-1], "Era già stata tolta.")
        self.assertEqual(self.entry(MEMORY)["status"], "open")


if __name__ == "__main__":
    unittest.main()
