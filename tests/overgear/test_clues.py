"""Tests of the clues of a campaign and their register.

Nothing leaves the machine and no engine runs: the dossiers are made by hand in a temporary cache directory, or copied from the cuts of three real campaigns in `fixtures/clues/`; the launcher's
configuration, its registry and its model files are temporary too, and the repository that a clue is closed in is a temporary one.
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import traceback
import unittest
from datetime import datetime
from unittest import mock

from firemine import classify, config as firemine_config, registry as firemine_registry, system
from overgear import arms, batch, bumpfile, campaign as campaign_module, checks, cli, clues, code, counters, gate, paths, trees
from overgear.campaign import Campaign
from overgear.clues import CluesError, NotJudged
from tests.launcher import fixtures

from .test_counters import CUTOFF, PLAIN, arm_of, ended

EARLY, CLOSED_AT, LATE = "2026-12-21T10:00:00+01:00", "2026-12-21T12:00:00+01:00", "2026-12-21T14:00:00+01:00"


def read_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def slurp(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


GIB, MIB = 1 << 30, 1 << 20


def clue(kind: str = "memory-prediction", key: str = "over:llama-vulkan:qwen35", at: str = EARLY, says: str = "a gap", file: str = "series/baseline/arms/a/arm.json", keys=("a_key",), gap: int = 2 * GIB,
         fits: int = 524288) -> dict:
    """A clue as a check makes it, with the numbers that its kind has: the `keys` of a header, the `gap` of a `memory-prediction`, the context that `fits`."""
    numbers = {"header-keys": [{"key": name} for name in keys], "memory-prediction": [{"predicted_bytes": 8 * GIB + gap, "measured_bytes": 8 * GIB}], "context-left": [{"fits": fits}]}.get(kind, [{"bytes": 1}])
    return {"kind": kind, "key": key, "says": says, "italian": f"un indizio: {says}", "at": at, "evidence": [{"file": file, "where": "here", "numbers": found} for found in numbers]}


HEADER, NO_DRAFTS, CONTEXT = clue("header-keys", "gemma4"), clue("owner-rules", "no-drafts:llama-vulkan"), clue("context-left", "model-q8-0")


def left_out(kind: str = "memory-prediction", asked: str = clues.CANNOT, arms=(), why: str = "why not") -> dict:
    """What a check says that it could not judge."""
    return {"kind": kind, "why": why, "asked": asked, "arms": list(arms), "of": len(arms) or None}


class CluesBase(unittest.TestCase):
    """A temporary cache directory (the campaign root), a launcher's configuration with a registry of its own, a git repository with one commit, and the campaign `model-q8-0`."""

    CONTEXT = 262144

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.models, engines = os.path.join(self.tmp, "models"), os.path.join(self.tmp, "build", "bin")
        os.makedirs(self.models)
        os.makedirs(engines)
        self.server = fixtures.engine_wrapper(engines, "llama-server", "llama")  # never started: the matrix asks whether it is there
        self.config_file = os.path.join(self.tmp, "config.json")
        write_json(self.config_file, self.settings())
        patch = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.tmp, "xdg"), "FIREMINE_CONFIG": self.config_file})
        patch.start()
        self.addCleanup(patch.stop)
        self.repo = os.path.join(self.tmp, "repo")
        os.makedirs(self.repo)
        trees._git(self.repo, "init", "-q")
        self.first = self.commit("README.md", "one\n")
        self.register = clues.register_path()
        self.campaign = Campaign.create(paths.campaign_root(), "/models/Model.Q8_0.gguf", "Q8_0", self.CONTEXT, slug="model-q8-0")
        self.dir = self.campaign.dir

    def settings(self) -> dict:
        """What the launcher's configuration file says: its data, its state and its models are the test's own, never the user's, and the one engine that is built is llama-vulkan."""
        missing = os.path.join(self.tmp, "not-built")
        built = {"server_bin": self.server, "kv_type": "q4_0", "extra_args": [], "env": {}}
        return {"data_dir": os.path.join(self.tmp, "data"), "state_dir": os.path.join(self.tmp, "state"), "models_dir": self.models,
                "llama": {"llama-vulkan": built, **{name: {"server_bin": missing} for name in trees.LLAMA_ENGINES if name != "llama-vulkan"}},
                **{name: {"exe": missing} for name in ("strata", "strata_inkling", "strata_q4", "strata_nemochonk")}, "sdcpp": {"server_bin": missing}, "comfyui": {"python": missing}}

    def commit(self, name: str, text: str) -> str:
        """Commit the file `name` of the repository and return the commit's sha."""
        path = os.path.join(self.repo, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        trees._git(self.repo, "add", ".")
        trees._git(self.repo, "commit", "-q", "-m", "change " + name)
        return trees._git(self.repo, "rev-parse", "HEAD").strip()

    def merge(self, *found: dict, slug: str = "model-q8-0", now: str = EARLY, not_judged=()) -> dict:
        return clues.merge(self.register, slug, list(found), now, not_judged)

    def counts(self, result: dict) -> tuple:
        """How many clues are new, open again, seen before and not raised any more."""
        return tuple(len(result[word]) for word in ("new", "reopened", "seen", "gone"))

    def close(self, found: dict, commit: str | None = None, reason: str | None = None) -> dict:
        return clues.close(self.register, clues.clue_id(found["kind"], found["key"]), commit, reason, self.repo, CLOSED_AT)

    def entries(self) -> list:
        return clues.load_register(self.register)["clues"]

    def entry(self, found: dict) -> dict:
        """The register's entry of a clue."""
        return next(entry for entry in self.entries() if entry["id"] == clues.clue_id(found["kind"], found["key"]))

    def lessons(self) -> list:
        return read_json(os.path.join(self.repo, clues.LESSONS_FILE))["lessons"]

    def run_command(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()


class RegisterTest(CluesBase):
    def write_register(self, text: str) -> None:
        os.makedirs(os.path.dirname(self.register), exist_ok=True)
        with open(self.register, "w", encoding="utf-8") as handle:
            handle.write(text)

    def test_a_missing_register_is_empty_and_a_broken_one_says_what_works(self):
        self.assertEqual(clues.load_register(self.register), {"schema": 1, "clues": []})
        self.assertEqual(clues.open_clues(self.register), [])
        for broken in ("{", "[]", '{"schema": 2, "clues": []}', '{"schema": 1, "clues": {}}', '{"schema": 1, "clues": [3]}', '{"schema": 1, "clues": [{"id": "x-1", "kind": "engine-log"}]}'):
            with self.subTest(broken):
                self.write_register(broken)
                with self.assertRaisesRegex(CluesError, r"register\.json.*move it away: `scripts/overgear clues check <slug>` makes it again.*`job-error`.*in the file that you moved"):  # no copy of it is anywhere
                    clues.load_register(self.register)

    def test_an_entry_of_a_kind_that_this_overgear_does_not_know_is_one_line(self):
        self.merge(clue())
        register = read_json(self.register)
        register["clues"][0].update(kind="of-tomorrow", id="of-tomorrow-1")
        write_json(self.register, register)
        for argv in (("clues", "list"), ("clues", "check", "model-q8-0"), ("new", "/m/b.gguf", "--quant", "Q8_0", "--context", "4096")):
            with self.subTest(argv=argv):
                code, out, err = self.run_command(*argv)
                self.assertEqual((code, out, len(err.splitlines())), (1, "", 1))
                self.assertRegex(err, r"^overgear: .*the clue of-tomorrow-1 is of the kind 'of-tomorrow', which the overgear of .* does not know: run this from the checkout that wrote it")
        code, out, err = self.run_command("next", "model-q8-0")
        self.assertEqual((code, out, len(err.splitlines())), (0, "scripts/overgear intake model-q8-0\n", 1))  # the command does not depend on the register

    def test_the_id_is_the_kind_and_six_digits_of_the_key(self):
        self.assertRegex(clues.clue_id("header-keys", "qwen35"), r"^header-keys-[0-9a-f]{6}$")
        self.assertNotEqual(clues.clue_id("header-keys", "qwen35"), clues.clue_id("header-keys", "gemma4"))

    def test_merge_adds_a_clue_once(self):
        self.assertEqual(self.counts(self.merge(clue())), (1, 0, 0, 0))
        self.assertEqual(self.counts(self.merge(clue(says="a gap, measured again"), now=LATE)), (0, 0, 1, 0))
        [entry] = self.entries()
        self.assertEqual(set(entry), clues.ENTRY_KEYS)
        self.assertEqual((entry["status"], entry["closed"], entry["reopened"], entry["says"], entry["italian"]), ("open", None, None, "a gap, measured again", "un indizio: a gap, measured again"))
        self.assertEqual(entry["first_seen"], {"campaign": "model-q8-0", "at": EARLY})
        self.assertEqual((entry["seen"], entry["not_raised"]), ({"model-q8-0": LATE}, {}))
        self.assertEqual([item["file"] for item in entry["evidence"]], ["model-q8-0/series/baseline/arms/a/arm.json"])  # replaced, not repeated

    def test_two_campaigns_of_one_gap_are_one_entry(self):
        self.merge(clue())
        self.assertEqual(self.counts(self.merge(clue(), slug="other", now=LATE)), (0, 0, 1, 0))
        [entry] = self.entries()
        self.assertEqual(entry["seen"], {"model-q8-0": EARLY, "other": LATE})
        self.assertEqual([item["file"].split("/")[0] for item in entry["evidence"]], ["model-q8-0", "other"])
        self.assertEqual(entry["first_seen"]["campaign"], "model-q8-0")

    def test_a_clue_stops_only_the_campaigns_that_would_meet_it(self):
        expected = {("owner-rules", "no-drafts:llama-vulkan"): clues.EVERY, ("memory-prediction", "under:llama-hip:qwen35"): "qwen35", ("header-keys", "deepseek41"): "deepseek41",
                    ("owner-rules", "not-abliterated:model-q8-0"): None, ("context-left", "model-q8-0"): None, ("engine-log", "pinned-memory:llama-vulkan"): None, ("engine-log-unknown", "a line"): None,
                    ("engine-counter", "graph-reuse:llama-vulkan"): None, ("off-card", "room:llama-vulkan"): None, ("card-held", "cosmic-comp"): None, ("same-start", "llama-vulkan:model-q8-0"): None, ("answer-mark", "llama-fm-vulkan:fm-composed"): None, ("unexplained-room", "llama-vulkan:qwen35:head"): None, ("machine-figure", "vram_read_gbps"): None, ("job-error", "KeyError overgear/x.py found[0]"): None}
        self.assertEqual({kind for kind, _ in expected}, set(clues.KINDS))
        self.merge(*(clue(kind, key) for kind, key in expected))
        self.assertEqual({(entry["kind"], entry["key"]): clues.stops(entry) for entry in self.entries()}, expected)
        self.assertEqual([entry["key"] for entry in clues.open_clues(self.register, blocking_only=True)], [key for (_, key), what in expected.items() if what])
        self.close(NO_DRAFTS, reason="a trial")
        self.assertIsNone(clues.stops(self.entry(NO_DRAFTS)))

    def test_open_clues_are_filtered_by_campaign_and_by_what_blocks(self):
        self.merge(clue(), clue("engine-log", "pinned-memory:llama-vulkan"))
        self.merge(HEADER, slug="other")
        self.assertEqual([entry["kind"] for entry in clues.open_clues(self.register)], ["memory-prediction", "engine-log", "header-keys"])
        self.assertEqual([entry["kind"] for entry in clues.open_clues(self.register, "model-q8-0")], ["memory-prediction", "engine-log"])
        self.assertEqual([entry["kind"] for entry in clues.open_clues(self.register, blocking_only=True)], ["memory-prediction", "header-keys"])

    def test_there_is_something_to_do_for_every_clue(self):
        self.merge(clue("owner-rules", "no-drafts:llama-hip"), clue("owner-rules", "not-abliterated:model-q8-0"), *(clue(kind, "a:b:c") for kind in clues.KINDS if kind != "owner-rules"))
        self.assertEqual({clues.what_to_do(entry) for entry in self.entries()}, set(clues.DO.values()))

    def test_a_fixed_gap_raised_again_by_todays_code_reopens(self):
        found = clue(at=EARLY)
        self.merge(found)
        sha = self.commit("tests/x.py", "pass\n")
        self.close(found, commit=sha)
        self.assertEqual(clues.open_clues(self.register), [])
        result = self.merge(found, now=LATE)  # the arm is older than the closing: today's code says it all the same
        self.assertEqual([entry["id"] for entry in result["reopened"]], [clues.clue_id(found["kind"], found["key"])])
        [entry] = self.entries()
        self.assertEqual((entry["status"], entry["closed"]["commit"]), ("open", sha))  # which fix did not hold
        self.assertEqual(entry["reopened"], {"campaign": "model-q8-0", "at": LATE, "why": f"today's code still raises it after {sha[:12]}"})
        self.assertIn(f"[opened again: today's code still raises it after {sha[:12]}; it was closed by {sha[:12]}]", clues.line_of(entry))
        self.close(found, commit=sha)
        self.assertEqual(len(self.lessons()), 2)

    def test_a_clue_that_opens_again_has_no_fix(self):
        fix = {"code": "c31", "batch": "b4", "at": EARLY}

        def job_made() -> None:
            register = read_json(self.register)
            register["clues"][0]["fix"] = fix
            write_json(self.register, register)

        self.merge(clue())
        self.assertNotIn("fix", self.entry(clue()))
        job_made()
        self.merge(clue(), now=LATE)
        self.assertEqual(self.entry(clue())["fix"], fix)  # seen again: its job goes on
        self.merge(now=LATE)
        self.assertEqual(self.counts(self.merge(clue(), now=LATE)), (0, 1, 0, 0))  # the mark of a check that did not raise it: nothing was landed, and the job is as good as it was
        self.assertEqual(self.entry(clue())["fix"], fix)
        for gap, how in ((4 * GIB, {"commit": self.commit("tests/x.py", "pass\n")}), (8 * GIB, {"reason": "it is mine"})):
            with self.subTest(how):
                job_made()
                closed = self.close(clue(), **how)
                self.assertEqual(closed["fix"], fix)  # the lesson says which job it had
                self.assertEqual(self.counts(self.merge(clue(gap=gap), now=LATE)), (0, 1, 0, 0))
                entry = self.entry(clue())
                self.assertEqual(("fix" in entry, entry["closed"]), (False, closed["closed"]))  # `closed` says which fix, or which word, did not hold

    def test_what_ran_before_the_close_stays_closed_and_what_ran_after_reopens(self):
        found = clue("owner-rules", "no-drafts:llama-vulkan", at=EARLY)
        self.merge(found)
        self.close(found, commit=self.commit("tests/x.py", "pass\n"))
        for at in (EARLY, CLOSED_AT):
            self.assertEqual(self.counts(self.merge({**found, "at": at, "says": "other words"}, now=LATE)), (0, 0, 1, 0), at)
        [entry] = self.entries()
        self.assertEqual((entry["status"], entry["says"], entry["seen"]["model-q8-0"]), ("closed", "a gap", LATE))
        result = self.merge({**found, "at": "2026-12-21T11:30:00+00:00"}, now=LATE)  # half past twelve here: later, whatever the offset it is written with
        self.assertEqual((len(result["reopened"]), self.entries()[0]["status"]), (1, "open"))
        self.assertIn("it ran again with the code of after", self.entries()[0]["reopened"]["why"])

    def test_a_counter_of_the_engine_is_judged_by_when_its_arm_ran(self):
        """An arm of before the fix says the same at every check. Closed here as such a clue is when it does no harm, by the line of its table."""
        found = clue("engine-counter", "graph-reuse:llama-vulkan", at=EARLY)
        self.merge(found)
        sha = self.close(found, commit=self.commit("overgear/clues/counters.json", "{}\n"))["closed"]["commit"]
        self.assertEqual((self.counts(self.merge(found, now=LATE)), self.entry(found)["status"]), ((0, 0, 1, 0), "closed"))
        self.assertEqual((self.counts(self.merge({**found, "at": LATE}, now=LATE)), self.entry(found)["status"]), ((0, 1, 0, 0), "open"))
        self.assertEqual(self.entry(found)["reopened"]["why"], f"it ran again with the code of after {sha[:12]}")

    def test_no_defect_holds_for_what_was_judged_and_no_more(self):
        limit = clues.JUDGED_MORE_BYTES
        cases = ((clue(gap=2 * GIB), ((clue(gap=2 * GIB + limit, at=LATE), "model-q8-0", None),  # the same campaign, the gap not much larger
                                      (clue(gap=2 * GIB + limit + 1), "model-q8-0", "the gap is 2.25 GiB now, and one of 2.00 GiB was judged"),
                                      (clue(gap=GIB), "other", "other is not one of the campaigns that were judged (model-q8-0)"))),
                 (clue("header-keys", "gemma4", keys=("a", "b")), ((clue("header-keys", "gemma4", keys=("b",)), "other", None),  # the same keys are the same in every file
                                                                   (clue("header-keys", "gemma4", keys=("a", "b", "sliding_window")), "model-q8-0", "the header has keys that were not judged (sliding_window)"))),
                 (NO_DRAFTS, ((clue("owner-rules", "no-drafts:llama-vulkan", at=LATE), "model-q8-0", None), (clue("owner-rules", "no-drafts:llama-vulkan"), "other", "other is not one of the campaigns"))),
                 (CONTEXT, ((CONTEXT, "model-q8-0", None), (clue("context-left", "model-q8-0", fits=1048576), "model-q8-0", "a context of 1048576 tokens fits now, and one of 524288 was judged"))),
                 (clue("engine-log-unknown", "a line"), ((clue("engine-log-unknown", "a line", at=LATE), "model-q8-0", None), (clue("engine-log-unknown", "a line"), "other", "other is not one of the campaigns"))))
        for judged, raised in cases:
            for again, slug, why in raised:
                with self.subTest(kind=judged["kind"], slug=slug, why=why):
                    shutil.rmtree(os.path.dirname(self.register), ignore_errors=True)
                    self.merge(judged)
                    entry = self.close(judged, reason="the  card holds\nanother program's memory")
                    self.assertEqual((entry["status"], entry["closed"]), ("not-a-defect", {"commit": None, "at": CLOSED_AT, "reason": "the card holds another program's memory"}))
                    self.assertEqual(self.lessons()[-1], entry)
                    result = self.merge(again, slug=slug, now=LATE)
                    [entry] = self.entries()
                    self.assertEqual((self.counts(result), entry["status"]), ((0, 0, 1, 0), "not-a-defect") if why is None else ((0, 1, 0, 0), "open"))
                    if why:
                        self.assertIn(why, entry["reopened"]["why"])
                        self.assertIn("it was closed as no defect: the card holds another program's memory", clues.line_of(entry))

    def test_a_reason_is_words(self):
        self.merge(clue())
        with self.assertRaisesRegex(CluesError, "the reason is empty: the user's words"):
            self.close(clue(), reason="  \n")
        self.assertEqual(self.entries()[0]["status"], "open")
        self.assertFalse(os.path.exists(os.path.join(self.repo, clues.LESSONS_FILE)))

    def test_close_needs_a_commit_that_exists_and_changes_a_test(self):
        self.merge(clue())
        docs = self.commit("docs/x.md", "words\n")
        for commit, why in (("0123abc", "no commit '0123abc'"), (docs, "changes no file under tests/")):
            with self.subTest(why), self.assertRaisesRegex(CluesError, why):
                self.close(clue(), commit=commit)
        self.assertEqual(self.entries()[0]["status"], "open")
        sha = self.commit("tests/x.py", "pass\n")
        entry = self.close(clue(), commit=sha[:10])
        self.assertEqual((entry["status"], entry["closed"]), ("closed", {"commit": sha, "at": CLOSED_AT, "reason": None}))
        self.assertEqual(self.lessons(), [entry])
        self.assertEqual(self.entries(), [entry])
        with self.assertRaisesRegex(CluesError, "is closed already"):
            self.close(clue(), commit=sha)
        with self.assertRaisesRegex(CluesError, "no clue 'x-1'"):
            clues.close(self.register, "x-1", sha, None, self.repo, CLOSED_AT)

    def test_a_key_or_a_line_that_does_no_harm_is_settled_by_its_line_in_the_table(self):
        unknown, counter = clue("engine-log-unknown", "a line"), clue("engine-counter", "graph-reuse:llama-vulkan")
        self.merge(clue(), HEADER, unknown, counter)
        keys, lines, bounds, lessons = (self.commit(f"overgear/clues/{name}", '{"schema": 1, "lessons": []}\n') for name in ("known-keys.json", "log-patterns.json", "counters.json", "lessons.json"))
        for found, commit, table in ((clue(), keys, None), (HEADER, lines, "known-keys.json"), (HEADER, lessons, "known-keys.json"), (unknown, keys, "log-patterns.json"), (counter, lines, "counters.json")):
            with self.subTest(kind=found["kind"], commit=commit), self.assertRaisesRegex(CluesError, f"and not overgear/clues/{table}" if table else "under tests/: a clue"):
                self.close(found, commit=commit)
        self.assertEqual([self.close(found, commit=commit)["status"] for found, commit in ((HEADER, keys), (unknown, lines), (counter, bounds))], ["closed", "closed", "closed"])

    def test_a_merge_counts_as_what_it_brought_and_a_branch_does_not_count(self):
        self.merge(clue())
        branch = trees._git(self.repo, "rev-parse", "--abbrev-ref", "HEAD").strip()
        trees._git(self.repo, "checkout", "-q", "-b", "fix")
        fix = self.commit("tests/y.py", "pass\n")
        trees._git(self.repo, "checkout", "-q", branch)
        with self.assertRaisesRegex(CluesError, "not in the history"):
            self.close(clue(), commit=fix)
        trees._git(self.repo, "merge", "-q", "--no-ff", "-m", "merge", "fix")
        merged = trees._git(self.repo, "rev-parse", "HEAD").strip()
        self.assertEqual(self.close(clue(), commit=merged)["closed"]["commit"], merged)

    def test_a_register_that_cannot_be_written_closes_nothing(self):
        self.merge(clue())
        sha = self.commit("tests/x.py", "pass\n")
        real = clues.fsio.write_json

        def broken(path, data):
            if path == self.register:
                raise OSError(28, "No space left on device")
            real(path, data)

        with mock.patch.object(clues.fsio, "write_json", broken), self.assertRaisesRegex(CluesError, "No space left"):
            self.close(clue(), commit=sha)
        self.assertEqual(self.lessons(), [])
        self.assertEqual(self.entries()[0]["status"], "open")


class NotRaisedTest(CluesBase):
    """The register follows the check: a clue of a kind that asks today's code is not raised any more once the code is right."""

    def setUp(self):
        super().setUp()
        self.other = Campaign.create(paths.campaign_root(), "/models/Other.Q8_0.gguf", "Q8_0", self.CONTEXT, slug="other")

    def test_a_clue_that_the_check_no_longer_raises_stops_nothing_and_waits_for_its_commit(self):
        self.merge(clue(), HEADER, NO_DRAFTS)
        result = self.merge(NO_DRAFTS, now=LATE)
        self.assertEqual((self.counts(result), [entry["kind"] for entry in result["gone"]]), ((0, 0, 1, 2), ["memory-prediction", "header-keys"]))
        entry = self.entry(clue())
        self.assertEqual((entry["status"], entry["not_raised"], entry["seen"]), ("open", {"model-q8-0": LATE}, {"model-q8-0": EARLY}))
        self.assertEqual([entry["kind"] for entry in clues.open_clues(self.register, blocking_only=True)], ["owner-rules"])
        self.assertIn(f"close it with the commit that fixed it (scripts/overgear clues close {entry['id']} --commit <sha>)", clues.line_of(entry))
        self.assertEqual(self.counts(self.merge(NO_DRAFTS)), (0, 0, 1, 0))  # said once

    def test_a_clue_that_is_raised_again_after_the_mark_is_open_again_whichever_campaign_raises_it(self):
        """A fix that is checked from its worktree marks the live register, and the main checkout, without the fix, raises the clue again."""
        why = "the check of %s raised it again after it was not raised any more"
        for slug in ("model-q8-0", "other"):  # the campaign that had stopped raising it, and one that had never seen it
            with self.subTest(slug):
                shutil.rmtree(os.path.dirname(self.register), ignore_errors=True)
                self.merge(clue())
                self.merge(now=LATE)
                self.assertIsNone(clues.stops(self.entry(clue())))
                self.assertEqual(self.counts(self.merge(clue(), slug=slug, now=LATE)), (0, 1, 0, 0))
                entry = self.entry(clue())
                self.assertEqual((entry["status"], entry["closed"], entry["reopened"], clues.stops(entry)), ("open", None, {"campaign": slug, "at": LATE, "why": why % slug}, "qwen35"))
                self.assertIn(f"a gap [opened again: {why % slug}]", clues.line_of(entry))
                self.assertEqual(self.counts(self.merge(clue(), slug=slug, now=LATE)), (0, 0, 1, 0))  # said once

    def test_what_ran_is_never_unsaid(self):
        self.merge(NO_DRAFTS)
        self.assertEqual(self.counts(self.merge()), (0, 0, 0, 0))
        self.assertEqual((self.entry(NO_DRAFTS)["not_raised"], clues.stops(self.entry(NO_DRAFTS))), ({}, clues.EVERY))

    def test_every_campaign_that_saw_it_must_stop_raising_it_and_one_that_is_gone_cannot(self):
        self.merge(clue())
        self.merge(clue(), slug="other")
        self.merge(now=LATE)
        self.assertEqual(clues.stops(self.entry(clue())), "qwen35")  # the other one was asked with the old code
        self.merge(slug="other", now=LATE)
        self.assertIsNone(clues.stops(self.entry(clue())))
        self.merge(clue(), slug="other", now=LATE)
        self.assertEqual(clues.stops(self.entry(clue())), "qwen35")
        shutil.rmtree(self.other.dir)
        self.assertIsNone(clues.stops(self.entry(clue())))

    def test_what_could_not_be_judged_takes_no_clue_away(self):
        self.merge(clue())
        for asked in (clues.CANNOT, clues.NOT_HERE, clues.FAILED):
            for arms_ in ((), ("baseline/a", "baseline/b")):
                with self.subTest(asked=asked, arms=arms_):
                    self.assertEqual(self.counts(self.merge(not_judged=[left_out(asked=asked, arms=arms_)])), (0, 0, 0, 0))
        self.assertEqual(clues.stops(self.entry(clue())), "qwen35")
        # another kind, other arms, and a launcher that answered that the start would be another one now
        items = [left_out("header-keys"), left_out(arms=("baseline/b",)), left_out(asked=clues.ANSWERED, arms=("baseline/a",))]
        self.assertEqual(self.counts(self.merge(not_judged=items)), (0, 0, 0, 1))

    def checks(self, answers: dict):
        """The checks of each campaign answer (clues, what could not be judged)."""
        return mock.patch.object(clues, "run_checks", side_effect=lambda campaign, config: answers[campaign.state["slug"]])

    def test_close_asks_the_check_again_and_refuses_while_a_campaign_still_raises_it(self):
        self.merge(clue())
        self.merge(clue(), slug="other")
        sha = self.commit("tests/x.py", "pass\n")
        answers = {"model-q8-0": ([], []), "other": ([HEADER, clue(says="a gap of 3 GiB")], [])}
        with self.checks(answers):
            with self.assertRaisesRegex(CluesError, "today's code still raises memory-prediction-[0-9a-f]{6} in other, so the commit is not its fix: a gap of 3 GiB"):
                self.close(clue(), commit=sha)
            self.assertEqual((self.entry(clue())["status"], os.path.exists(os.path.join(self.repo, clues.LESSONS_FILE))), ("open", False))
            answers["other"] = ([HEADER], [])
            self.assertEqual(self.close(clue(), commit=sha)["status"], "closed")

    def test_close_asks_only_the_kinds_that_todays_code_judges_and_never_for_the_owners_word(self):
        self.merge(NO_DRAFTS, HEADER)
        with self.checks({}) as checks:
            self.close(NO_DRAFTS, commit=self.commit("tests/x.py", "pass\n"))
            self.close(HEADER, reason="read one by one, none is of the memory")
        self.assertEqual(checks.call_count, 0)

    def test_close_is_refused_where_the_check_cannot_be_asked_and_says_what_is_gone(self):
        self.merge(clue())
        self.merge(clue(), slug="other")
        sha = self.commit("tests/x.py", "pass\n")
        for asked, why in ((clues.NOT_HERE, "llama-vulkan is not built here"), (clues.FAILED, "the check failed: StoreError: x")):
            with self.subTest(why), self.checks({"model-q8-0": ([], [left_out(asked=asked, why=why, arms=("baseline/a",))])}):
                with self.assertRaisesRegex(CluesError, f"cannot be asked again in model-q8-0: {why}; close it from a checkout that can"):
                    self.close(clue(), commit=sha)
        shutil.rmtree(self.other.dir)
        said: list = []
        with self.checks({"model-q8-0": ([], [left_out(why="the model is not registered with the launcher"), left_out("header-keys", asked=clues.NOT_HERE)])}):
            clues.close(self.register, self.entry(clue())["id"], sha, None, self.repo, CLOSED_AT, said.append)
        self.assertEqual(said, ["not asked again: model-q8-0: the model is not registered with the launcher", "not asked again: other: its dossier is gone"])


class CommandTest(CluesBase):
    def setUp(self):
        super().setUp()
        self.unknown = clue("engine-log-unknown", "x | y", says="a line `x | y`")
        self.found, self.not_judged = [clue(), self.unknown], []
        patch = mock.patch.object(clues, "run_checks", side_effect=lambda campaign, config: (self.found, self.not_judged))
        patch.start()
        self.addCleanup(patch.stop)
        self.id = clues.clue_id(self.found[0]["kind"], self.found[0]["key"])

    def diary(self) -> str:
        return slurp(os.path.join(self.dir, "DIARIO.md"))

    def summary(self) -> str:
        """The part of CLUES.md that is for the user."""
        return slurp(os.path.join(self.dir, "clues", "CLUES.md")).split("\n## ")[0]

    def test_the_command_is_registered(self):
        self.assertIn("clues", cli.MODULES)
        cli.build_parser()
        self.assertIn("clues", cli.COMMANDS)
        self.assertIn("clues", campaign_module.RESERVED_SLUGS)

    def test_check_writes_the_reports_and_the_register_and_is_0(self):
        self.not_judged = [left_out(arms=("baseline/a", "s1/b"), why="its record has no figures"), left_out("header-keys", why="the model is not registered with the launcher")]
        self.not_judged[0]["of"] = 5
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        self.assertEqual((code, err), (0, ""))
        directory = os.path.join(self.dir, "clues")
        self.assertEqual(out.splitlines(), [
            f"clue {self.id} new, stops a new campaign of a qwen35 model (memory-prediction): a gap",
            "clues of model-q8-0: 2 new, 0 reopened, 0 seen before, 0 not raised any more; 2 open, 1 stops a new campaign (scripts/overgear clues list --open --campaign model-q8-0)",
            "not judged: memory-prediction of 2 of 5 arms: its record has no figures", "not judged: header-keys: the model is not registered with the launcher",
            f"file: {directory}/CLUES.json", f"file: {directory}/CLUES.md"])
        document = read_json(os.path.join(directory, "CLUES.json"))
        self.assertEqual(set(document), {"slug", "checked", "register", "new", "reopened", "seen", "gone", "not_judged", "clues"})
        self.assertEqual((document["register"], document["new"][0], document["clues"][0]["status"], document["not_judged"]), (self.register, self.id, "open", self.not_judged))
        self.assertEqual(document["clues"][0]["evidence"][0]["file"], "series/baseline/arms/a/arm.json")  # relative to the dossier
        self.assertEqual(len(self.entries()), 2)
        text = slurp(os.path.join(directory, "CLUES.md"))
        for words in ("| `series/baseline/arms/a/arm.json` | here |", "To do: " + clues.DO["engine-log-unknown"], clues.WHEN, "## Not judged\n\n- memory-prediction of 2 of 5 arms: its record has no figures (baseline/a, s1/b)"):
            self.assertIn(words, text)

    def test_the_summary_is_for_the_owner(self):
        self.run_command("clues", "check", "model-q8-0")
        text = self.summary()
        self.assertRegex(text, r"(?m)^2 indizi nuovi, 0 riaperti, 0 già noti, 0 non più rilevati \(controllo del \d\d/\d\d/\d{4} alle \d\d:\d\d\)\.$")
        lines = [line for line in text.splitlines() if line.startswith("- ")]
        self.assertEqual(lines, [f"- Nuovo. **Ferma le nuove campagne dei modelli qwen35.** un indizio: a gap (`{self.id}`)", f"- Nuovo. un indizio: a line `x | y` (`{clues.clue_id('engine-log-unknown', 'x | y')}`)"])
        self.assertIn("la tua parola che non è un difetto", text)
        # what stops a campaign comes first, whatever order the checks have, and what is closed is only counted
        self.close(self.unknown, reason="known")
        self.found = [CONTEXT, NO_DRAFTS, self.unknown]
        self.run_command("clues", "check", "model-q8-0")
        text = self.summary()
        self.assertIn("2 indizi nuovi, 0 riaperti, 1 già noto, 1 non più rilevato (controllo del ", text)
        opened, gone = text.split("Non risultano più")
        self.assertLess(opened.index("**Ferma ogni nuova campagna.**"), opened.index(clues.clue_id(CONTEXT["kind"], CONTEXT["key"])))
        self.assertIn(self.id, gone)
        self.assertNotIn("Ferma", gone)
        self.assertIn("Un altro indizio di questa campagna è già chiuso.", text)
        self.assertNotIn("a line `x | y`", text)

    def test_the_owner_is_told_why_a_clue_is_there_again(self):
        self.found = [clue()]
        self.merge(clue())
        self.close(clue(), reason="la scheda era di un altro programma")
        self.found = [clue(gap=4 * GIB)]
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        self.assertRegex(out, rf"^clue {self.id} reopened, stops .*: a gap \[opened again: the gap is 4.00 GiB now, and one of 2.00 GiB was judged; it was closed as no defect: la scheda era di un altro programma\]")
        self.assertIn("0 indizi nuovi, 1 riaperto,", self.summary())
        self.assertIn("(Riaperto: è più di quello che avevi detto non essere un difetto, «la scheda era di un altro programma».)", self.summary())

    def test_the_journal_has_only_what_changed(self):
        before = self.diary()
        self.run_command("clues", "check", "model-q8-0")
        self.assertRegex(self.diary()[len(before):], r"^## \S+ clues\n2 new, 0 reopened, 0 seen before, 0 not raised any more\nclue memory-prediction-.*\nclue engine-log-unknown-.*\n$")
        before = self.diary()
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        self.assertEqual((code, self.diary()), (0, before))
        self.assertTrue(out.startswith("clues of model-q8-0: 0 new, 0 reopened, 2 seen before, 0 not raised any more; 2 open, 1 stops"), out)  # no line for a clue that is known
        self.found = [self.unknown]
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        self.assertTrue(out.startswith(f"clue {self.id} not raised any more (memory-prediction): a gap. To do: no check raises it any more: close it with the commit that fixed it"), out)
        self.assertIn("; 2 open, none stops a new campaign", out)
        self.assertRegex(self.diary()[len(before):], rf"^## \S+ clues\n0 new, 0 reopened, 1 seen before, 1 not raised any more\nclue {self.id} not raised any more ")

    def test_a_clue_that_is_raised_again_has_its_line_and_the_journal_does_not_end_on_the_mark(self):
        for found in ([clue(), self.unknown], [self.unknown]):
            self.found = found
            self.run_command("clues", "check", "model-q8-0")
        self.assertIn(f"\nclue {self.id} not raised any more ", self.diary())
        self.found, before = [clue(), self.unknown], self.diary()
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        line = f"clue {self.id} reopened, stops a new campaign of a qwen35 model (memory-prediction): a gap [opened again: the check of model-q8-0 raised it again after it was not raised any more]\n"
        self.assertTrue(out.startswith(line + "clues of model-q8-0: 0 new, 1 reopened, 1 seen before, 0 not raised any more; 2 open, 1 stops a new campaign"), out)
        self.assertRegex(self.diary()[len(before):], r"^## \S+ clues\n0 new, 1 reopened, 1 seen before, 0 not raised any more\n" + re.escape(line) + "$")
        self.assertIn("a gap (Riaperto: non risultava più, poi è risultato di nuovo.) (`", self.summary())

    def test_a_campaign_without_clues_has_its_reports_too(self):
        self.found, before = [], self.diary()
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        self.assertEqual((code, err, out.splitlines()[0]), (0, "", "clues of model-q8-0: 0 new, 0 reopened, 0 seen before, 0 not raised any more; 0 open, none stops a new campaign"))
        text = slurp(os.path.join(self.dir, "clues", "CLUES.md"))
        self.assertIn("0 indizi nuovi, 0 riaperti, 0 già noti, 0 non più rilevati", text)
        self.assertNotIn("## Details", text)
        self.assertEqual(self.diary(), before)

    def test_a_check_that_failed_is_an_error_and_the_clues_of_the_others_are_kept(self):
        self.not_judged = [left_out("header-keys", asked=clues.FAILED, why="the check failed: StoreError: bad schema")]
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        self.assertEqual((code, err, len(self.entries())), (1, "overgear: header-keys: the check failed: StoreError: bad schema\n", 2))
        self.assertIn(f"file: {self.dir}/clues/CLUES.md", out)

    def test_check_with_another_register_leaves_the_campaign_alone(self):
        before, other = self.diary(), os.path.join(self.tmp, "acceptance", "register.json")
        code, out, err = self.run_command("clues", "check", "model-q8-0", "--register", other)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(sorted(os.listdir(os.path.dirname(other))), ["CLUES.json", "CLUES.md", "register.json"])
        self.assertEqual(self.diary(), before)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "clues")))
        self.assertFalse(os.path.exists(self.register))

    def test_list_filters_and_close_closes(self):
        self.run_command("clues", "check", "model-q8-0")
        sha = self.commit("tests/x.py", "pass\n")
        self.found = [self.unknown]
        code, out, err = self.run_command("clues", "close", self.id, "--commit", sha, "--repo", self.repo)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines(), [f"closed {self.id}: {sha}", f"lesson: {self.repo}/{clues.LESSONS_FILE}", "committed: %s (local, not pushed)" % trees._git(self.repo, "rev-parse", "HEAD").strip()])
        self.assertEqual(self.lessons()[0]["id"], self.id)
        code, out, err = self.run_command("clues", "list")
        self.assertEqual((code, out.splitlines()[2:]), (0, [f"2 clues in {self.register}", clues.WHEN]))
        self.assertIn(f"{self.id} closed (memory-prediction): a gap [{sha}] (seen in model-q8-0)\n", out)
        self.assertIn(f" open (engine-log-unknown): a line `x | y`. To do: {clues.DO['engine-log-unknown']} (seen in model-q8-0)\n", out)
        code, out, err = self.run_command("clues", "list", "--open")
        self.assertNotIn(self.id, out)
        self.assertEqual(self.run_command("clues", "list", "--campaign", "other")[1], f"0 clues in {self.register}\n")  # nothing to do

    def test_closing_commits_the_lesson_alone(self):
        self.run_command("clues", "check", "model-q8-0")
        self.commit("notes.txt", "one\n")
        for name, text in (("notes.txt", "the user's work\n"), ("staged.txt", "staged\n")):
            with open(os.path.join(self.repo, name), "w", encoding="utf-8") as handle:
                handle.write(text)
        trees._git(self.repo, "add", "staged.txt")
        before = trees._git(self.repo, "rev-parse", "HEAD").strip()
        code, _, err = self.run_command("clues", "close", self.id, "--not-a-defect", "known", "--repo", self.repo)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(trees._git(self.repo, "log", "--format=%s", before + "..HEAD").splitlines(), [f"docs(overgear): the lesson of clue {self.id}"])
        self.assertEqual(trees._git(self.repo, "show", "--format=", "--name-only", "HEAD").splitlines(), [clues.LESSONS_FILE])
        self.assertEqual(trees._git(self.repo, "status", "--porcelain").splitlines(), [" M notes.txt", "A  staged.txt"])

    def test_closing_is_refused_over_an_uncommitted_lessons_file(self):
        self.run_command("clues", "check", "model-q8-0")
        self.run_command("clues", "close", clues.clue_id(self.unknown["kind"], self.unknown["key"]), "--not-a-defect", "known", "--repo", self.repo)
        path = os.path.join(self.repo, clues.LESSONS_FILE)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n")
        text, entries, head = slurp(path), self.entries(), trees._git(self.repo, "rev-parse", "HEAD")
        code, _, err = self.run_command("clues", "close", self.id, "--not-a-defect", "known", "--repo", self.repo)
        self.assertEqual((code, err.count("\n")), (1, 1))
        self.assertIn(clues.LESSONS_FILE, err)
        self.assertEqual((slurp(path), self.entries(), trees._git(self.repo, "rev-parse", "HEAD")), (text, entries, head))

    def test_a_commit_that_fails_puts_lessons_and_register_back(self):
        self.run_command("clues", "check", "model-q8-0")
        path, other = os.path.join(self.repo, clues.LESSONS_FILE), clues.clue_id(self.unknown["kind"], self.unknown["key"])
        lock = os.path.join(self.repo, ".git", "index.lock")  # another git command holds the index
        for closed in (None, other):  # with no lessons file yet, then with one that is committed
            with self.subTest(closed=closed):
                if closed:
                    self.assertEqual(self.run_command("clues", "close", closed, "--not-a-defect", "known", "--repo", self.repo)[0], 0)
                text, entries = slurp(path) if closed else None, self.entries()
                with open(lock, "w", encoding="utf-8"):
                    pass
                code, _, err = self.run_command("clues", "close", self.id, "--not-a-defect", "known", "--repo", self.repo)
                os.unlink(lock)
                self.assertEqual((code, err.count("\n"), err[:10]), (1, 1, "overgear: "), err)
                self.assertEqual((slurp(path) if os.path.exists(path) else None, self.entries()), (text, entries))
                self.assertEqual(trees._git(self.repo, "status", "--porcelain"), "")
        self.assertEqual(self.run_command("clues", "close", self.id, "--not-a-defect", "known", "--repo", self.repo)[0], 0)  # and it closes when git is free

    def test_list_asks_to_close_what_is_not_raised_any_more(self):
        self.run_command("clues", "check", "model-q8-0")
        self.found = [self.unknown]
        self.run_command("clues", "check", "model-q8-0")
        line = self.run_command("clues", "list", "--open")[1].splitlines()[0]
        self.assertTrue(line.startswith(f"{self.id} open (memory-prediction): a gap. To do: no check raises it any more: close it with the commit that fixed it (scripts/overgear clues close {self.id} --commit <sha>)"), line)

    def test_close_takes_one_of_the_two_and_refuses_in_one_line(self):
        self.run_command("clues", "check", "model-q8-0")
        self.assertEqual(self.run_command("clues", "close", self.id)[0], 2)
        self.assertEqual(self.run_command("clues", "close", self.id, "--commit", "abc", "--not-a-defect", "x")[0], 2)
        code, out, err = self.run_command("clues", "close", self.id, "--not-a-defect", " ", "--repo", self.repo)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: the reason is empty")
        code, out, err = self.run_command("clues", "close", self.id, "--commit", self.commit("tests/x.py", "pass\n"), "--repo", self.repo)
        self.assertEqual((code, out, len(err.splitlines())), (1, "", 1))  # the check still raises it
        self.assertRegex(err, rf"^overgear: today's code still raises {self.id} in model-q8-0")
        code, out, err = self.run_command("clues", "close", self.id, "--not-a-defect", "known and measured", "--repo", self.repo)
        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"closed {self.id}: not a defect, known and measured (it holds for a gap of 2.25 GiB at most in the campaigns that had seen it (model-q8-0), and opens again beyond it)", out)

    def test_close_is_refused_to_the_executor(self):
        self.run_command("clues", "check", "model-q8-0")
        with mock.patch.dict(os.environ, {campaign_module.ENV_EXECUTOR: "1"}):
            code, out, err = self.run_command("clues", "close", self.id, "--not-a-defect", "x", "--repo", self.repo)
            self.assertEqual((code, out), (1, ""))
            self.assertIn("clues close is a call of Claude's", err)
            self.assertEqual(self.run_command("clues", "list")[0], 0)
        self.assertEqual(self.entries()[0]["status"], "open")

    def test_an_error_is_one_line(self):
        code, out, err = self.run_command("clues", "check", "nope")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no campaign 'nope'")
        with open(self.config_file, "w", encoding="utf-8") as handle:
            handle.write("{")
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        self.assertEqual((code, out, len(err.splitlines())), (1, "", 1))


FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "clues")
MUSE, MUSE_1M, NANO = "muse-glimmer-1-5-30b-heretic-q4-k-m", "muse-glimmer-1-5-q4-k-m-1m", "nemochonk-nano-95b-a7b-heretic-mxfp4-moe"
# The `<arch>.*` keys of the header of Muse-Glimmer-1.5-30B-Heretic (`params.present` of its descriptor).
MUSE_KEYS = ["attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.layer_norm_rms_epsilon", "attention.sliding_window", "attention.sliding_window_pattern",
             "attention.value_length", "block_count", "context_length", "embedding_length", "feed_forward_length", "final_logit_softcapping", "logit_scale", "rope.freq_base"]
CORS = "0.00.059.555 W srv  server_setup: security: no API key is set and CORS allows all origins (see https://github.com/ggml-org/llama.cpp/pull/25655)"
PINNED = "0.02.346.462 W ggml_vulkan: Failed to allocate pinned memory"


class FilesBase(CluesBase):
    def cut(self, slug: str) -> None:
        """Put the cut of the real campaign `slug` (its baseline, its drafters and quality reports) into the dossier."""
        shutil.copytree(os.path.join(FIXTURES, slug), self.dir, dirs_exist_ok=True)

    def edit(self, *names: str, change) -> None:
        """Change a JSON file of the dossier in place: `change(data)`."""
        path = os.path.join(self.dir, *names)
        data = read_json(path)
        change(data)
        write_json(path, data)

    def write_intake(self, arch: str = "muse-glimmer", **more) -> None:
        write_json(os.path.join(self.dir, "intake.json"), {"slug": "model-q8-0", "context": self.CONTEXT, "model": {"id": "model-q8-0-abc", "arch": arch, "trained_context": self.CONTEXT, **more}})

    def add_arm(self, name: str, log: str | None = None, **record) -> None:
        """An arm of the series `s1`, with its engine's log."""
        directory = os.path.join(self.dir, "series", "s1", "arms", name)
        write_json(os.path.join(directory, "arm.json"), {"name": name, "engine": "llama-vulkan", "env_set": {}, "started": EARLY, "failed": None, "requests": [], **record})
        if log is not None:
            with open(os.path.join(directory, "engine.log"), "w", encoding="utf-8") as handle:
                handle.write(log)

    def keys(self, found: list) -> list:
        return [(item["kind"], item["key"]) for item in found]

    def add_job(self, name: str, started: str, finished: str | None = None, lab: str | None = None, argv=("series", "run", "model-q8-0", "baseline")) -> str:
        """The file of a job that began at `started`, and still runs unless it `finished`: one of the campaign, of the command `argv`, or, with `lab`, of that dossier of the lab, which the campaign does not list."""
        path = os.path.join(paths.lab_root(), lab, "jobs", name + ".json") if lab else os.path.join(self.dir, "jobs", name + ".json")
        write_json(path, {"id": name, "argv": ["batch", "run"] if lab else list(argv), "state": "done" if finished else "running", "started": started,
                          **({"finished": finished, "exit_code": 0} if finished else {})})
        if not lab:
            self.campaign.add_job(name)
        return path

    def add_batch(self, name: str, *made: tuple) -> None:
        """The record of the lab's batch `name`, which makes the series `made`: `(campaign, sid)` each."""
        write_json(os.path.join(batch.batch_root(), name, batch.BATCH_FILE), {"id": name, "speed": [{"campaign": campaign, "sid": sid} for campaign, sid in made]})

    def add_bump(self, name: str, final: str | None, *failed: str) -> None:
        """The record of the pin bump `name`: the batch that is its `final`, and those of the finals that a repair put aside."""
        write_json(os.path.join(bumpfile.bumps_root(), name, bumpfile.BUMP_FILE), {"id": name, "final": final and {"batch": final}, "finals_failed": [{"batch": each} for each in failed]})


class ArmRecordsTest(FilesBase):
    def test_the_arms_of_series_probes_and_explorations_without_the_killed_ones(self):
        self.add_arm("a")
        write_json(os.path.join(self.dir, "series", "s1", "arms", "a", "killed-1", "arm.json"), {"engine": "llama-vulkan"})
        write_json(os.path.join(self.dir, "series", "probes", "arms", "p", "arm.json"), {"engine": "llama-vulkan"})
        write_json(os.path.join(self.dir, "explore", "e1", "arm.json"), {"engine": "llama-hip"})
        write_json(os.path.join(self.dir, "explore", "e2", "EXPLORE.json"), {"failed": "no arm"})
        os.makedirs(os.path.join(self.dir, "series", "s1", "arms", "b"))
        with open(os.path.join(self.dir, "series", "s1", "arms", "b", "arm.json"), "w", encoding="utf-8") as handle:
            handle.write("{")
        self.assertEqual([name for name, _ in clues.arm_records(self.campaign)], ["probes/p", "s1/a", "explore/e1"])

    def test_a_campaign_without_the_files_raises_nothing(self):
        self.assertEqual(clues.arm_records(self.campaign), [])
        self.assertEqual(clues.owner_rules(self.campaign), [])
        self.assertEqual(clues.engine_log(self.campaign, clues.log_patterns()), [])
        self.assertEqual(clues.unexplained_room(self.campaign), [])
        found, not_judged = clues.run_checks(self.campaign, firemine_config.load())
        self.assertEqual((found, [(item["kind"], item["asked"], item["arms"]) for item in not_judged]),
                         ([], [("memory-prediction", clues.CANNOT, []), ("context-left", clues.CANNOT, []), ("header-keys", clues.CANNOT, [])]))
        self.cut(MUSE)  # a campaign whose drafters and quality phases were skipped: the arms are there, the two reports are not
        for name in ("drafters", "quality"):
            shutil.rmtree(os.path.join(self.dir, name))
        self.assertEqual(clues.owner_rules(self.campaign), [])


class OwnerRulesTest(FilesBase):
    def test_a_baseline_that_ran_without_the_drafter_it_had_is_a_clue(self):
        self.cut(MUSE)
        for arms_of_the_report in ("as they were", "emptied"):
            with self.subTest(arms_of_the_report):
                found = clues.owner_rules(self.campaign)
                self.assertEqual(sorted(self.keys(found)), [("owner-rules", "no-drafts:llama-hip"), ("owner-rules", "no-drafts:llama-vulkan")])
                vulkan = next(item for item in found if item["key"].endswith("vulkan"))
                self.assertEqual(vulkan["at"], "2026-12-21T15:22:45+01:00")
                self.assertEqual([(item["file"], item["where"]) for item in vulkan["evidence"]],
                                 [("drafters/DRAFTERS.json", "dflash2.drafter"), ("series/baseline/arms/llama-vulkan/arm.json", "drafter_active")])
                self.assertEqual(vulkan["evidence"][1]["numbers"], {"drafter_active": None, "timed_requests": 1})
            self.edit("drafters", "DRAFTERS.json", change=lambda data: data.update(arms=[]))

    def test_a_baseline_that_drafted_by_default_is_none(self):
        for slug in (MUSE_1M, NANO):  # planned with the context only: the launcher's own drafter ran
            with self.subTest(slug):
                self.cut(slug)
                self.assertEqual(clues.owner_rules(self.campaign), [])
                shutil.rmtree(os.path.join(self.dir, "series"))

    def test_an_arm_that_asked_for_no_drafts_is_none(self):
        self.cut(MUSE)
        self.edit("series", "baseline", "SERIES.json", change=lambda data: [arm["options"].update(spec=0) for arm in data["arms"]])
        self.assertEqual(clues.owner_rules(self.campaign), [])

    def test_an_arm_that_turned_them_off_in_the_configuration_of_its_engine_is_none(self):
        self.cut(NANO)
        self.edit("series", "baseline", "arms", "strata-nemochonk", "arm.json", change=lambda data: data.update(drafter_active=False))
        for section, expected in (({"extra_args": ["--promote", "8"]}, 1), ({"spec": 3}, 1), ({"spec": 0}, 0), ({"drafter": "off"}, 0)):
            with self.subTest(section=section):
                self.edit("series", "baseline", "SERIES.json", change=lambda data: [arm.update(config_patch={"strata_nemochonk": section}) for arm in data["arms"]])
                self.assertEqual(len(clues.owner_rules(self.campaign)), expected)
        self.edit("series", "baseline", "SERIES.json", change=lambda data: [arm["options"].update(spec=3) or arm.update(config_patch={"strata_nemochonk": {"spec": 0}}) for arm in data["arms"]])
        self.assertEqual(len(clues.owner_rules(self.campaign)), 1)  # a start option goes over the configuration

    BEFORE, AFTER = "2026-12-21T11:00:00+01:00", "2026-12-21T13:00:00+01:00"  # the clue is closed at CLOSED_AT, between them

    def ran_again(self) -> None:
        """The baseline's arm of llama-vulkan ran with no drafts at LATE, after the clue of that was closed."""
        self.cut(MUSE)
        shutil.rmtree(os.path.join(self.dir, "series", "baseline", "arms", "llama-hip"))
        self.edit("series", "baseline", "arms", "llama-vulkan", "arm.json", change=lambda data: data.update(started=LATE))
        self.merge(*clues.owner_rules(self.campaign))
        self.close(clue("owner-rules", "no-drafts:llama-vulkan"), commit=self.commit("tests/x.py", "pass\n"))

    def code_at(self) -> str:
        """When the code that ran the arm was loaded, as the clue has it."""
        [found] = clues.owner_rules(self.campaign)
        return found["at"]

    def checked(self) -> tuple:
        """What a check at LATE does with the clue."""
        return self.counts(self.merge(*clues.owner_rules(self.campaign), now=LATE))

    def test_an_arm_is_of_the_code_that_its_job_began_with(self):
        """A job that began before a fix runs the code of before it to its end: what it runs after the fix was closed says nothing against it."""
        self.ran_again()
        self.add_job("j1", EARLY, "2026-12-21T10:30:00+01:00")  # it had ended when the arm ran
        self.add_job("j2", EARLY, argv=("series", "run", "model-q8-0", "s2"))  # it waits for the card, or it is between two arms of its own
        self.add_job("j3", self.BEFORE)
        self.add_job("j4", self.AFTER)  # refused at its first line: j3 has the series
        self.assertEqual((self.code_at(), self.checked()), (self.BEFORE, (0, 0, 1, 0)))
        self.edit("jobs", "j3.json", change=lambda data: data.update(finished="2026-12-21T12:30:00+01:00", exit_code=1))  # then j4 ran it, which began after the fix
        self.assertEqual((self.code_at(), self.checked()), (self.AFTER, (0, 1, 0, 0)))

    def test_the_job_that_ran_an_arm_is_the_one_whose_command_names_it(self):
        ran = ("s1/A1", "probes/p1", "explore/e1", "improve-r1-pair/base1", "improve-r1-best-exact/base", "explore/improve-r1-e1", "s2/s1", "probes/s1", "explore/s1")
        jobs = ((("series", "run", "model-q8-0", "s1"), {"s1/A1"}), (("series", "resume", "model-q8-0", "s1"), {"s1/A1"}), (("probe-run", "model-q8-0", "/arm.json", "p1"), {"probes/p1"}),
                (("explore-run", "model-q8-0", "/arm.json", "--against", "s1/A1", "--workloads", "u2", "--name", "e1"), {"explore/e1"}),
                (("improve-run", "model-q8-0", "--budget-minutes", "240"), {"improve-r1-pair/base1", "improve-r1-best-exact/base", "explore/improve-r1-e1"}),
                (("numerics-run", "model-q8-0"), set()))
        self.assertEqual({argv[0] for argv, its in jobs if its}, set(clues.GPU_COMMANDS))  # another command that leaves arms says which
        for argv, its in jobs:
            with self.subTest(argv):
                self.add_job("j1", EARLY, argv=argv)
                self.assertEqual({name for name in ran if clues._code_at(self.campaign, [(name, {"started": LATE})]) == EARLY}, its)

    def test_an_arm_that_a_batch_ran_is_of_the_code_that_the_job_of_the_batch_began_with(self):
        """A batch measures in the campaigns from a job of its own, in the lab, and the final batch of a pin bump from the bump's: no campaign lists them."""
        self.ran_again()
        self.assertTrue({"campaign", "sid"} <= set(batch.SPEED_KEYS) and "batch" in bumpfile.FINAL_KEYS and {"final", "finals_failed"} <= set(bumpfile.KEYS))  # as their own modules write them
        self.add_batch("b1", ("other", "s1"), ("model-q8-0", "baseline"))
        for lab, finals in (("batches/b1", ()), ("bumps/p1", ("b1",)), ("bumps/p1", (None, "b0", "b1"))):
            with self.subTest(lab=lab, finals=finals):
                if finals:
                    self.add_bump("p1", *finals)
                job = self.add_job("j1", EARLY, lab=lab)
                self.assertEqual((self.code_at(), self.checked()), (EARLY, (0, 0, 1, 0)))
                os.remove(job)

    def test_a_job_that_was_only_under_way_beside_an_arm_did_not_run_it(self):
        """A batch that waits for its window, or for a driver's session, is under way for hours without the card, and so is a pin bump that replays its patches."""
        self.ran_again()
        self.add_job("j1", EARLY, lab="batches/b1")
        for made in ((), (("model-q8-0", "s2"), ("other", "baseline"))):
            self.add_batch("b1", *made)
            self.assertEqual(self.code_at(), LATE)  # no job ran it
        self.add_job("j1", self.AFTER)
        self.assertEqual((self.code_at(), self.checked()), (self.AFTER, (0, 1, 0, 0)))
        self.add_batch("b1", ("model-q8-0", "baseline"))
        self.assertEqual(self.code_at(), self.AFTER)  # the series that the batch made, which the campaign's own job took up
        os.remove(os.path.join(self.dir, "jobs", "j1.json"))
        self.add_job("j1", self.BEFORE, lab="batches/b1")
        self.add_job("j1", EARLY, lab="bumps/p1")
        for final in (None, "b2"):
            self.add_bump("p1", final)
            self.assertEqual(self.code_at(), self.BEFORE)

    def test_a_job_that_was_killed_ended_with_the_last_line_of_its_log(self):
        """It never wrote its end, and what runs after it is not its; the next reader of its file writes that moment there. One that still runs has only got to its last line."""
        self.ran_again()
        self.add_batch("b1", ("model-q8-0", "baseline"))
        job = self.add_job("j1", EARLY, lab="batches/b1")
        log = job.removesuffix("json") + "log"
        with open(log, "w", encoding="utf-8") as handle:
            handle.write("a line\n")
        os.utime(log, (datetime.fromisoformat(CLOSED_AT).timestamp(),) * 2)
        self.edit(job, change=lambda data: data.update(pid=os.getpid(), pid_start=clues.jobs.gate.start_ticks(os.getpid())))
        self.assertEqual((self.code_at(), self.checked()), (EARLY, (0, 0, 1, 0)))
        self.edit(job, change=lambda data: data.update(pid_start=1))  # another process had this one's number before
        self.assertEqual(self.code_at(), LATE)
        with mock.patch.object(clues.jobs, "LOST_GRACE_S", 0):
            self.assertEqual(datetime.fromisoformat(clues.jobs.current(job)["finished"]), datetime.fromisoformat(CLOSED_AT))
        self.assertEqual((self.code_at(), self.checked()), (LATE, (0, 1, 0, 0)))

    def test_the_owner_reads_which_engine_and_how_many(self):
        self.cut(MUSE)
        self.write_intake(name="Muse Glimmer")
        said = {item["key"]: item["italian"] for item in clues.owner_rules(self.campaign)}
        self.assertTrue(said["no-drafts:llama-vulkan"].startswith("1 prova di Muse Glimmer con llama-vulkan è andata senza le bozze"), said)
        self.assertNotEqual(said["no-drafts:llama-vulkan"], said["no-drafts:llama-hip"])

    def test_an_old_arm_without_the_key_is_not_judged(self):
        self.cut(MUSE)
        for arm in ("llama-vulkan", "llama-hip"):
            self.edit("series", "baseline", "arms", arm, "arm.json", change=lambda data: data.pop("drafter_active"))
        self.assertEqual(clues.owner_rules(self.campaign), [])

    def test_an_arm_that_failed_or_timed_nothing_or_whose_plan_is_gone_is_not_judged(self):
        for change in (lambda data: data.update(failed="engine exited with code 1 before it was ready"), lambda data: data.update(requests=[])):
            self.cut(MUSE)
            for arm in ("llama-vulkan", "llama-hip"):
                self.edit("series", "baseline", "arms", arm, "arm.json", change=change)
            self.assertEqual(clues.owner_rules(self.campaign), [])
        self.cut(MUSE)
        os.remove(os.path.join(self.dir, "series", "baseline", "SERIES.json"))
        self.assertEqual(clues.owner_rules(self.campaign), [])

    def test_a_strata_arm_whose_log_does_not_say_is_not_judged_and_one_that_says_no_is(self):
        self.cut(NANO)
        for says, expected in ((None, []), (False, [("owner-rules", "no-drafts:strata-nemochonk")])):
            with self.subTest(says=says):
                self.edit("series", "baseline", "arms", "strata-nemochonk", "arm.json", change=lambda data: data.update(drafter_active=says))
                self.assertEqual(self.keys(clues.owner_rules(self.campaign)), expected)

    def test_an_exploration_is_judged_by_its_own_plan(self):
        self.cut(MUSE)
        shutil.rmtree(os.path.join(self.dir, "series"))
        record = {"engine": "llama-vulkan", "failed": None, "drafter_active": False, "started": LATE, "requests": [{"timed": True}]}
        write_json(os.path.join(self.dir, "explore", "e1", "arm.json"), record)
        write_json(os.path.join(self.dir, "explore", "e1", "EXPLORE.json"), {"arm": {"name": "e1", "options": {"spec": 3}}})
        [found] = clues.owner_rules(self.campaign)
        self.assertEqual((found["key"], found["at"], found["evidence"][1]["file"]), ("no-drafts:llama-vulkan", LATE, "explore/e1/arm.json"))

    def test_not_abliterated_without_the_owners_words(self):
        self.cut(NANO)
        self.assertEqual(clues.owner_rules(self.campaign), [])
        self.edit("quality", "QUALITY.json", change=lambda data: data.update(abliterated=False))
        [found] = clues.owner_rules(self.campaign)
        self.assertEqual((found["kind"], found["key"], found["evidence"][0]["file"]), ("owner-rules", "not-abliterated:model-q8-0", "quality/QUALITY.json"))
        self.edit("quality", "QUALITY.json", change=lambda data: data.update(not_abliterated_ok="installa l'originale"))
        self.assertEqual(clues.owner_rules(self.campaign), [])
        self.edit("quality", "QUALITY.json", change=lambda data: data.update(not_abliterated_ok=None))
        self.campaign.state["phases"]["quality"].update(status="skipped", skip_reason="the user named this file")
        self.assertEqual(clues.owner_rules(self.campaign), [])

    def test_the_owners_words_end_the_question_about_a_model_that_is_not_abliterated(self):
        self.cut(NANO)
        self.edit("quality", "QUALITY.json", change=lambda data: data.update(abliterated=False))
        self.run_command("clues", "check", "model-q8-0")
        summary = os.path.join(self.dir, "clues", "CLUES.md")
        self.assertIn("da nessuna parte c'è scritto che a te va bene. Decidi tu", slurp(summary))
        [found] = clues.owner_rules(self.campaign)
        self.assertIn('close it with their own words (`clues close <id> --not-a-defect "<their words>"`', clues.what_to_do(self.entry(found)))
        with self.assertRaisesRegex(CluesError, "so the commit is not its fix"):  # no commit answers for him
            self.close(found, commit=self.commit("tests/x.py", "pass\n"))
        self.edit("quality", "QUALITY.json", change=lambda data: data.update(not_abliterated_ok="tienilo così"))
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        entry = self.entry(found)
        self.assertEqual((code, list(entry["not_raised"])), (0, ["model-q8-0"]))
        self.assertIn(f"To do: no check raises it any more: close it with the user's words that settled it (scripts/overgear clues close {entry['id']} --not-a-defect \"<their words>\")", out)
        text = slurp(summary)
        self.assertIn(f"Non risultano più, vanno solo chiusi:\n\n- La domanda sulla versione non abliterated ha già la sua risposta. (`{entry['id']}`)", text)
        for asked in ("Decidi tu", "da nessuna parte", "--commit <sha>)"):
            self.assertNotIn(asked, text)
        self.assertEqual(self.close(found, reason="tienilo così")["status"], "not-a-defect")
        self.assertEqual(self.counts(self.merge(found, now=LATE)), (0, 0, 1, 0))


class HeaderKeysTest(FilesBase):
    def test_the_launcher_reads_what_classify_asks_for(self):
        read = clues.launcher_reads("muse-glimmer")
        self.assertLessEqual({"block_count", "attention.head_count_kv", "context_length", "attention.sliding_window_pattern"}, read)
        self.assertFalse([key for key in read if key.startswith("muse-glimmer")])

    def test_unread_header_keys_are_one_clue_of_the_architecture(self):
        read, known = clues.launcher_reads("muse-glimmer"), clues.known_keys("muse-glimmer")
        self.assertEqual(clues.header_keys("muse-glimmer", MUSE_KEYS, read, known, "Muse"), [])
        before = {key for key in read if not key.startswith("attention.sliding_window")}  # the launcher before 2026-12-21
        [found] = clues.header_keys("muse-glimmer", MUSE_KEYS, before, known, "Muse")
        self.assertEqual((found["kind"], found["key"]), ("header-keys", "muse-glimmer"))
        self.assertEqual([item["where"] for item in found["evidence"]],
                         ["the model's header, muse-glimmer.attention.sliding_window", "the model's header, muse-glimmer.attention.sliding_window_pattern"])
        self.assertIn("Il file di Muse (famiglia muse-glimmer) scrive di sé 2 cose che il launcher non legge: `attention.sliding_window`", found["italian"])

    def test_the_header_is_the_registered_models_and_an_unregistered_one_raises_nothing(self):
        path = fixtures.small_gguf(self.models, "m.gguf", **{"llama.context_length": 4096, "llama.a_new_key": 3})
        descriptor = classify.classify(path)
        self.write_intake("llama", id=descriptor["id"])
        config = firemine_config.load()
        found, not_judged = clues.run_checks(self.campaign, config)
        self.assertEqual((found, not_judged[-1]["kind"], not_judged[-1]["why"]), ([], "header-keys", "the model is not registered with the launcher"))
        firemine_registry.Registry(config["data_dir"]).add(descriptor)
        [found], not_judged = clues.run_checks(self.campaign, config)
        self.assertEqual((found["kind"], found["key"], found["evidence"][0]["where"]), ("header-keys", "llama", "the model's header, llama.a_new_key"))
        self.assertNotIn("header-keys", [item["kind"] for item in not_judged])

    def test_a_check_that_fails_loses_none_of_the_others_clues(self):
        """A registry of another schema: the checks that ask the launcher fail, and what the campaign's files say is a clue all the same."""
        self.cut(MUSE)
        self.write_intake(id="model-q8-0-abc")
        config = firemine_config.load()
        write_json(os.path.join(config["data_dir"], "registry.json"), {"schema": 99, "models": []})
        found, not_judged = clues.run_checks(self.campaign, config)
        self.assertEqual(sorted(self.keys(found)), [("owner-rules", "no-drafts:llama-hip"), ("owner-rules", "no-drafts:llama-vulkan")])
        [item] = [item for item in not_judged if item["kind"] == "header-keys"]
        self.assertEqual((item["asked"], item["arms"]), (clues.FAILED, []))
        self.assertRegex(item["why"], r"^the check failed: \w+: ")

    def test_every_known_key_says_why_and_some_are_of_one_architecture(self):
        table = read_json(os.path.join(clues.TABLES_DIR, clues.KNOWN_KEYS_FILE))
        self.assertEqual(set(table), {"schema", "keys", "by_architecture"})
        for keys in (table["keys"], *table["by_architecture"].values()):
            for key, why in keys.items():
                self.assertTrue(key and isinstance(why, str) and why.strip(), key)
        # the residual streams multiply a state of the recurrent memory, which was measured on two architectures: for another one the key says something
        known = [arch for arch in ("deepseek41", "nemochonk", "qwen35") if "hyper_connection.count" in clues.known_keys(arch)]
        self.assertEqual(known, ["deepseek41", "nemochonk"])

    def test_a_written_model_raises_no_clue_for_an_option_of_the_general_graph(self):
        """Every option of `fm-composed` is a key of the header, and each is read by the launcher or known to need no reading: without that every written model would raise the clue of its architecture, and
        while it is open no campaign of another one starts. A new option of the patch has to be looked at here before it goes in. A key of a part of its own is a clue: it may ask for memory."""
        options = read_json(os.path.join(trees.FAMILIES["llama-fm"].patch_dir, "options.json"))["options"]
        keys = {word.removeprefix("fm-composed.") for option in options for word in option["key"].replace(",", " ").split() if word.startswith("fm-composed.")}
        self.assertGreater(len(keys), 70)
        for arch in ("fm-composed", "fm-ergo"):
            with self.subTest(arch=arch):
                read, known = clues.launcher_reads(arch), clues.known_keys(arch)
                self.assertEqual(clues.header_keys(arch, keys, read, known, "Flint"), [])
                [found] = clues.header_keys(arch, keys | {"own.kernel"}, read, known, "Flint")
                self.assertEqual([item["where"] for item in found["evidence"]], [f"the model's header, {arch}.own.kernel"])
        self.assertEqual(set(clues.known_keys("fm-composed")) - set(clues.known_keys("llama")) - keys, set())  # none is listed that no option has


class EngineLogTest(FilesBase):
    def found(self) -> list:
        return clues.engine_log(self.campaign, clues.log_patterns())

    def test_log_lines(self):
        self.add_arm("a", "\n".join(["0.00.058.888 I srv  llama_server: initializing ...", CORS, "ggml_vulkan: Failed to allocate pinned memory", PINNED, PINNED]) + "\n")
        [found] = self.found()
        self.assertEqual((found["kind"], found["key"], found["at"]), ("engine-log", "pinned-memory:llama-vulkan", EARLY))
        self.assertEqual(found["evidence"], [{"file": "series/s1/arms/a/engine.log", "where": "line 4", "numbers": {"engine": "llama-vulkan", "lines": 2}}])
        self.assertIn("Failed to allocate pinned memory", found["says"])
        self.assertIn("1 prova di model-q8-0 con llama-vulkan: la scheda era piena", found["italian"])

    def test_a_buffer_that_found_no_place_on_the_card_is_a_clue(self):
        self.add_arm("a", CORS + "\n1.26.323.133 W ggml_vulkan: no place on the device for a buffer of 1021.6 MiB, with 900.2 MiB free: it is in system memory\n")
        self.assertEqual(self.keys(self.found()), [("engine-log", "no-room-on-card:llama-vulkan")])

    def test_a_compute_buffer_is_a_clue_only_when_it_ended_larger_than_what_was_reserved(self):
        line = "3.07.053.472 W ~llama_context:    Vulkan0 compute buffer size of %s MiB, does not match expectation of 4169.2559 MiB"
        self.add_arm("a", line % "2157.2559" + "\n" + line % "4169.2559" + "\n")
        self.assertEqual(self.found(), [])
        self.add_arm("b", line % "2157.2559" + "\n" + line % "10169.5" + "\n")
        [found] = self.found()
        self.assertEqual((found["key"], found["evidence"]), ("compute-buffer-size:llama-vulkan", [{"file": "series/s1/arms/b/engine.log", "where": "line 2", "numbers": {"engine": "llama-vulkan", "lines": 1}}]))
        self.assertIn("10169.5 MiB", found["says"])

    def test_the_log_of_a_start_that_spilled(self):
        path = os.path.join(self.tmp, "engine.log")
        self.assertFalse(clues.spilled(path))  # there is no such file
        for lines, spilled in (([CORS], False), ([CORS, PINNED], True), ([CORS, "ggml_vulkan: Failed to allocate pinned memory"], True), ([CORS, "x" * clues.MAX_LOG_BYTES, PINNED], False)):
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("\n".join(lines) + "\n")
            self.assertIs(clues.spilled(path), spilled, lines[-1][:80])

    def test_unknown_lines_that_say_the_same_are_one_whatever_engine_wrote_them(self):
        self.add_arm("a", "0.02.346.462 W model: slot 3 of 0x7f3a9c00 is 12.5 MiB short\n1.12.346.462 W model: slot 14 of 0x7fb1 is 1024.25 MiB short\n")
        self.add_arm("b", "0.02.000.001 E model: slot 5 of 0x1 is 1.0 MiB short\n", started=LATE, engine="llama-hip")
        self.add_arm("c", "0.00.288.010 W load: blk.32.attn_q.weight of 'a b' can't be used, it isn't there\n0.00.288.027 W load: blk.7.nextn.eh_proj.weight of '<eos>' can't be used, it isn't there\n")
        found = self.found()
        self.assertEqual(self.keys(found), [("engine-log-unknown", "model: slot # of # is #.# MiB short"), ("engine-log-unknown", "load: # of # can't be used, it isn't there")])
        self.assertEqual((found[0]["at"], [item["numbers"] for item in found[0]["evidence"]]), (LATE, [{"engine": "llama-vulkan", "lines": 2}, {"engine": "llama-hip", "lines": 1}]))
        self.assertIn("llama-hip and llama-vulkan log a line", found[0]["says"])
        self.assertNotEqual(found[0]["italian"], found[1]["italian"])

    def test_the_lines_that_the_older_logs_of_this_machine_have_are_no_clue(self):
        self.add_arm("a", "\n".join([
            "0.00.288.010 W model has unused tensor blk.32.attn_norm.weight (size = 10240 bytes) -- ignoring",
            "0.00.571.834 W load: control-looking token:    212 '</s>' was not control-type; this is probably a bug in the model. its type will be overridden",
            "0.00.574.653 W load: '</s>' is a normal token here, removing it from EOG list",
            "0.00.041.177 W DEPRECATED: argument '-ctk' specified multiple times, use comma-separated values instead (only last value will be used)",
            "0.00.482.117 W llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance"]) + "\n")
        self.assertEqual(self.found(), [])

    def test_the_logs_that_are_not_read(self):
        self.add_arm("strata", PINNED + "\n", engine="strata-q4")
        self.add_arm("logger", PINNED + "\n", env_set={"GGML_VK_PERF_LOGGER": "1"})
        self.add_arm("large", PINNED + "\n" + "x" * clues.MAX_LOG_BYTES)
        self.add_arm("gone")
        self.add_arm("old", PINNED + "\n", env_set=None)
        self.assertEqual(self.found(), [])

    def test_every_pattern_is_checked_and_no_real_line_of_the_starts_of_2026_12_21_is_a_clue(self):
        self.assertEqual({pattern["kind"] for pattern in clues.log_patterns()}, {"benign", "bad"})
        self.add_arm("a", "\n".join([
            CORS, "0.00.428.346 W load: setting token '<|message|>' (200023) attribute to USER_DEFINED (16), old attributes: 8",
            "0.02.416.803 W srv          init: chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)",
            "0.00.463.883 W operator(): failed to measure the memory of the extra model, fitting without it: failed to create llama_context from model",
            "0.00.463.880 E llama_init_from_model: failed to initialize the context: dflash requires ctx_other to be set (this warning is normal during memory fitting)",
            "0.06.169.618 W slot   operator(): id  0 | task 7 | need to evaluate at least 1 token for each active slot (n_past = 176, task.n_tokens() = 176)",
            "0.06.169.619 W slot   operator(): id  0 | task 7 | n_past was set to 175", "0.06.169.620 W srv          stop: cancel task, id_task = 28",
            "0.06.169.621 W srv         alloc:  - making room for prompt cache entry, removing oldest entry (size = 165.2 MiB)"]) + "\n")
        self.assertEqual(self.found(), [])
        table = os.path.join(self.tmp, "tables")
        for text, why in (([{"id": "x", "re": "(", "kind": "benign", "why": "y"}], "the expression of x is wrong"), ([{"id": "x", "re": "y", "kind": "odd", "why": "y"}], "is not {id, re, kind"),
                          ([{"id": "x", "re": "y", "kind": "bad", "why": "y"}], "with italian for a bad one")):
            write_json(os.path.join(table, "log-patterns.json"), {"schema": 1, "patterns": text})
            with self.subTest(why), mock.patch.object(clues, "TABLES_DIR", table), self.assertRaisesRegex(CluesError, why):
                clues.log_patterns()


class EngineCounterTest(FilesBase):
    """The figures are those of two real arms (`test_counters`): `CUTOFF` builds a graph again at most of its steps, `PLAIN` at one of 28."""

    def add(self, name: str, requests: list, **record) -> None:
        """An arm of the series `s1` with the lines of `requests` (`ended`) in its engine's log."""
        log, made = arm_of(requests, **record)
        self.add_arm(name, log, **made)

    def found(self) -> list:
        return clues.engine_counter(self.campaign, counters.load_table())

    def test_a_batch_of_another_size_that_rebuilds_the_graph_is_a_clue(self):
        self.write_intake(name="Muse Glimmer")
        self.add("cutoff1", [ended(*request) for request in CUTOFF])
        self.add("cutoff2", [ended(*request) for request in CUTOFF[:4]], started=LATE)
        self.add("plain", [ended(*request) for request in PLAIN])
        [found] = self.found()
        self.assertEqual((found["kind"], found["key"], found["at"]), ("engine-counter", "graph-reuse:llama-vulkan", LATE))
        self.assertEqual(found["evidence"], [
            {"file": "series/s1/arms/cutoff1/engine.log", "where": "the timed requests of u2", "numbers": {"value": 0.347, "min": 0.8, "steps": 496, "step_ms": 34.6}},
            {"file": "series/s1/arms/cutoff2/engine.log", "where": "the timed requests of u2", "numbers": {"value": 0.365, "min": 0.8, "steps": 381, "step_ms": 34.5}}])
        self.assertIn("the counter `graph-reuse` of llama-vulkan is 0.347 a step on u2 and should be at least 0.8 (the worst of 2 arms outside the bound: 496 steps of 34.6 ms): ", found["says"])
        self.assertTrue(found["italian"].startswith("2 prove di Muse Glimmer con llama-vulkan: "), found["italian"])
        self.assertIn("(`graph-reuse`: 0,347 a passo, e dovrebbe essere almeno 0,8). Non devi fare niente", found["italian"])
        checked, _ = clues.run_checks(self.campaign, firemine_config.load())
        self.assertIn(found, checked)

    def test_a_start_with_a_draft_cutoff_is_no_clue(self):
        self.write_intake(name="Muse Glimmer")
        self.add("cutoff", [ended(*request) for request in CUTOFF], argv=["llama-server", "--spec-draft-p-min", "0.5"])
        self.assertEqual(self.found(), [])

    def test_a_reallocated_graph_is_a_clue(self):
        requests, more = ([ended(*request, reallocs=(5 * index, index // each)) for index, request in enumerate(PLAIN)] for each in (3, 1))  # one of another size, during the last request; one in each
        self.add("vulkan", requests)
        self.add("hip1", requests, engine="llama-next-hip")
        self.add("hip2", more, engine="llama-next-hip")
        found = self.found()
        self.assertEqual(self.keys(found), [("engine-counter", "graph-realloc:llama-next-hip"), ("engine-counter", "graph-realloc:llama-vulkan")])
        self.assertEqual(found[0]["evidence"], [{"file": f"series/s1/arms/{arm}/engine.log", "where": "the timed requests of u2", "numbers": {"value": value, "max": 0, "steps": 331, "step_ms": 34.1}}
                                                for arm, value in (("hip2", 1.0), ("hip1", 0.333))])  # above a `max` the worst is the largest
        self.assertIn("the counter `graph-realloc` of llama-next-hip is 1.0 a request on u2 and should be at most 0 (the worst of 2 arms outside the bound: 331 steps of 34.1 ms): ", found[0]["says"])
        self.assertIn("(`graph-realloc`: 1,0 a richiesta, e dovrebbe essere al massimo 0)", found[0]["italian"])
        self.assertIn("is 0.333 a request on u2 and should be at most 0 (the worst of 1 arm outside the bound: ", found[1]["says"])

    def test_a_long_stay_in_the_kernel_is_a_clue_whose_evidence_is_the_record_of_the_arm(self):
        """The figure is of the engine's process, not of a line of its log."""
        log, record = arm_of([ended(*request) for request in PLAIN])
        for request in record["requests"]:
            request["kernel_ms"] = {"busiest": 7000, "all": 7100}
        self.add_arm("slow", log, **record)
        [found] = self.found()
        self.assertEqual((found["key"], found["evidence"][0]["file"]), ("kernel-time:llama-vulkan", "series/s1/arms/slow/arm.json"))
        self.assertEqual(found["evidence"][0]["numbers"]["value"], 63.444)

    def test_the_evidence_is_the_worst_workload_of_the_five_worst_arms(self):
        for index in range(6):  # 58 to 63 graphs in the 146 steps of `u2`, 42 to 37 in the 122 of `u5`
            figures = [CUTOFF[0], (95 + index, *CUTOFF[1][1:]), (137, *CUTOFF[3][1:])]
            log, record = arm_of([ended(*request) for request in figures], started=LATE if index == 0 else EARLY)
            record["requests"][2]["workload"] = "u5"
            self.add_arm(f"a{index}", log, **record)
        [found] = self.found()
        self.assertEqual([(item["file"].split("/")[3], item["where"], item["numbers"]["value"]) for item in found["evidence"]],
                         [(f"a{index}", "the timed requests of u5", value) for index, value in ((5, 0.303), (4, 0.311), (3, 0.32), (2, 0.328), (1, 0.336))])
        self.assertIn("is 0.303 a step on u5 and should be at least 0.8 (the worst of 6 arms outside the bound: 122 steps of 34.6 ms)", found["says"])
        self.assertEqual(found["at"], LATE)  # of every arm, the sixth too


class OffCardTest(FilesBase):
    def add(self, name: str, short: int, free: int | None = 2560, engine: str = "llama-vulkan", evicted: int = 0, **record) -> None:
        """An arm of the series `s1` that asked 21,848 MiB of the card and had `short` of them in the PC's memory, `evicted` of these taken off it by the driver, with `free` of the card free (MiB)."""
        self.add_arm(name, engine=engine, engine_memory={"requested": 21848 << 20, "vram": 21848 - short << 20, "gtt": 0, "evicted": evicted << 20, "short": short << 20, "free": None if free is None else free << 20, "request": 1,
                                                         "samples": 41, "samples_off": 40}, **record)

    def test_memory_that_the_card_had_room_for_is_a_clue_of_the_engine(self):
        self.write_intake(name="DeepSeek V4.1 Flash")
        self.add("a", 128)
        self.add("b", 912, started=LATE)
        self.add("little", 64)
        self.add_arm("older")  # an arm of an older overgear
        self.add_arm("unsaid", engine_memory=None)  # an engine whose driver does not say
        [found] = clues.off_card(self.campaign)
        self.assertEqual((found["kind"], found["key"], found["at"]), ("off-card", "room:llama-vulkan", LATE))
        self.assertEqual(found["says"], "0.89 GiB of the 21.34 GiB that llama-vulkan asked of the card were in the PC's memory, with 2.50 GiB of the card free (the worst of 2 arms, 40 of its 41 samples): the card had room "
                                        "for it: it was allocated before the driver had given back what was freed, and stays there")
        self.assertEqual(found["italian"], "2 prove di DeepSeek V4.1 Flash con llama-vulkan: 0,89 GiB della memoria del modello erano nella RAM invece che sulla scheda, eppure sulla scheda c'era posto, e così il modello va più "
                                           "piano. Non devi fare niente: chi guida la campagna corregge l'avvio e rifà queste prove.")
        self.assertEqual([(item["file"], item["where"], item["numbers"]["short_bytes"] >> 20) for item in found["evidence"]],
                         [("series/s1/arms/b/arm.json", "engine_memory", 912), ("series/s1/arms/a/arm.json", "engine_memory", 128)])
        self.assertEqual(found["evidence"][0]["numbers"], {"short_bytes": 912 << 20, "requested_bytes": 21848 << 20, "vram_bytes": 20936 << 20, "free_bytes": 2560 << 20, "samples_off": 40, "samples": 41})
        checked, _ = clues.run_checks(self.campaign, firemine_config.load())
        self.assertIn(found, checked)

    def test_memory_that_the_driver_took_off_a_card_with_room_for_a_moment_is_no_clue(self):
        """The series that ran it gives its word (`arms.made_elsewhere`), so nobody has a start to correct. On a full card the same is what a start that needs too much looks like."""
        self.write_intake()
        self.add("pause", 751, free=2048, engine="strata-nemochonk", evicted=751)
        self.assertEqual(clues.off_card(self.campaign), [])
        self.add("full", 751, free=100, engine="strata-nemochonk", evicted=751)
        self.assertEqual([found["key"] for found in clues.off_card(self.campaign)], ["full:strata-nemochonk:muse-glimmer"])

    def test_a_card_that_was_full_is_another_clue_of_the_architecture(self):
        self.write_intake()
        self.add("room", 912)
        self.add("full", 912, free=100)
        self.add("unknown", 512, free=None)
        self.add("hip", 912, engine="llama-hip")
        found = {clue_["key"]: clue_ for clue_ in clues.off_card(self.campaign)}
        self.assertEqual(sorted(found), ["full:llama-vulkan:muse-glimmer", "room:llama-hip", "room:llama-vulkan"])
        self.assertEqual(len(found["full:llama-vulkan:muse-glimmer"]["evidence"]), 2)
        self.assertIn("with 0.10 GiB of the card free (the worst of 2 arms, 40 of its 41 samples): the card had no room for it", found["full:llama-vulkan:muse-glimmer"]["says"])
        self.assertIn("perché sulla scheda non c'era più posto", found["full:llama-vulkan:muse-glimmer"]["italian"])


class StartsBase(FilesBase):
    """Campaigns of one model file, and arms of theirs with a plan and a command line."""

    def other(self, slug: str, model: str = "/models/Model.Q8_0.gguf") -> Campaign:
        return Campaign.create(paths.campaign_root(), model, "Q8_0", self.CONTEXT, slug=slug)

    def add_start(self, name: str, *argv: str, to: Campaign | None = None, options: dict | None = None, planned: dict | None = None, **record) -> None:
        """The arm `<series>/<arm>` of the campaign `to` (the test's own by default), planned with `options` and started with the command line `argv` (none: it was refused before)."""
        directory, (sid, arm) = (to or self.campaign).dir, name.split("/")
        plan = os.path.join(directory, "series", sid, "SERIES.json")
        arms_ = read_json(plan)["arms"] if os.path.exists(plan) else []
        write_json(plan, {"arms": [*arms_, {"name": arm, "engine": "llama-vulkan", "options": options or {}, **(planned or {})}]})
        write_json(os.path.join(directory, "series", sid, "arms", arm, "arm.json"),
                   {"name": arm, "engine": "llama-vulkan", "model_id": "model-q8-0-abc", "env_set": {}, "started": EARLY, "failed": None, "requests": [], "argv": ["/b/llama-server", *argv] if argv else None, **record})


class CardHeldTest(StartsBase):
    """What others held of the card is a clue where it made a start worse: 2 of the 130 groups of arms with the same plan until 2026-12-30. What was held more than before the first arm, alone, raised 35 that meant nothing."""

    def test_a_start_that_was_worse_with_less_of_the_card_free(self):
        self.write_intake(name="Muse Glimmer 1.5")
        self.add_start("s1/a", "-ngl", "99", "--n-cpu-moe", "36", vram_before=26 << 20)
        self.add_start("s1/b", "-ngl", "99", "--n-cpu-moe", "37", vram_before=282 << 20)  # 256 MiB more: not yet
        self.add_start("s1/older", "-ngl", "99", "--n-cpu-moe", "37")  # an arm of an older overgear
        self.add_start("s1/same", "-ngl", "99", "--n-cpu-moe", "36", vram_before=1058 << 20)  # nothing changed for it
        self.assertEqual(clues.card_held(self.campaign), [])
        self.add_start("s1/late", "-ngl", "99", "--n-cpu-moe", "37", vram_before=1058 << 20, started=LATE)
        [found] = clues.card_held(self.campaign)
        self.assertEqual((found["kind"], found["key"], found["at"]), ("card-held", "unknown", LATE))
        self.assertEqual(found["says"], "1.03 GiB of the card were in use before s1/late started, and 0.03 GiB before s1/a, which asked for the same start: 37 layers with their experts in RAM and not 36 (1 arm so). The arm does not "
                                        "say by whom. The two speeds are of two starts")
        self.assertEqual(found["italian"], "Prima di 1 prova di Muse Glimmer 1.5 altri programmi occupavano 1,03 GiB della scheda video, e il modello è partito peggio di quando ne occupavano 0,03 GiB. Va più piano solo per questo. "
                                           "Chi guida la campagna guarda chi occupa la scheda; se è il desktop, va spostato sull'altra.")
        self.assertEqual([(item["file"], item["where"], item["numbers"]) for item in found["evidence"]],
                         [("series/s1/arms/late/arm.json", "vram_before", {"vram_before_bytes": 1058 << 20, "start": "37 layers with their experts in RAM and not 36"}),
                          ("series/s1/arms/a/arm.json", "vram_before", {"vram_before_bytes": 26 << 20})])
        checked, _ = clues.run_checks(self.campaign, firemine_config.load())
        self.assertIn(found, checked)

    def test_the_program_that_held_the_most_is_named(self):
        self.write_intake()
        self.add_start("s1/a", "-ngl", "99", vram_before=26 << 20)
        self.add_start("s1/b", "-ngl", "30", vram_before=1058 << 20, card_holders=[{"name": "cosmic-comp", "vram_mib": 512}, {"name": "code", "vram_mib": 90}])
        [found] = clues.card_held(self.campaign)
        self.assertEqual(found["key"], "cosmic-comp")
        self.assertIn(": 30 layers on the card and not 99 (1 arm so). The most is held by cosmic-comp 512 MiB, code 90 MiB. ", found["says"])
        self.assertIn(": il più grande è cosmic-comp. ", found["italian"])

    def test_every_way_in_which_a_start_is_worse(self):
        cases = ((("--moe-cache-mib", "9000"), ("--moe-cache-mib", "8000"), "8000 MiB of expert cache and not 9000"),
                 (("-ub", "256"), ("-ub", "128"), "128 tokens in a micro-batch and not 256"),
                 ((), ("-ub", "128"), "128 tokens in a micro-batch and not 512"),  # llama.cpp's own is 512
                 (("-c", "4096"), ("-ngl", "30"), "30 layers on the card and not all"),
                 (("-ub", "256"), ("--n-cpu-moe", "5", "-ub", "128"), "5 layers with their experts in RAM and not 0, 128 tokens in a micro-batch and not 256"),
                 (("--n-cpu-moe", "5"), ("-ub", "128"), None),  # better in one thing and worse in the other: another choice, by what is not seen here
                 (("-ub", "128"), ("-ub", "256"), None))
        for freer, fuller, how in cases:
            with self.subTest(freer=freer, fuller=fuller):
                there, here = ({"argv": ["/b/llama-server", *argv]} for argv in (freer, fuller))
                self.assertEqual(clues._worse_start(here, there), how)

    def test_a_start_that_was_refused_and_one_that_its_series_did_not_run(self):
        self.write_intake()
        self.add_start("s1/a", "-ngl", "99", vram_before=26 << 20)
        self.add_start("s1/not-run", vram_before=1058 << 20, failed=arms.REFUSED_PREFIX + arms.NOT_RUN + ": s1/x failed")
        self.add_start("s1/crashed", "-ngl", "99", vram_before=1058 << 20, failed="the engine ended")  # it had started: with the same placement
        self.assertEqual(clues.card_held(self.campaign), [])
        self.add_start("s1/refused", vram_before=1058 << 20, failed=arms.REFUSED_PREFIX + "it does not fit", started=LATE)
        [found] = clues.card_held(self.campaign)
        self.assertIn("before s1/refused started, and 0.03 GiB before s1/a, which asked for the same start: it was refused (1 arm so)", found["says"])

    def test_only_an_arm_that_asked_for_the_same_is_compared(self):
        self.write_intake()
        self.add_start("s1/a", "-ngl", "99", vram_before=26 << 20)
        self.add_start("s1/option", "-ngl", "30", options={"gpu_layers": 30}, vram_before=1058 << 20)
        self.add_start("s1/patch", "-ngl", "30", planned={"config_patch": {"llama": {}}}, vram_before=1058 << 20)
        self.add_start("s1/words", "-ngl", "30", planned={"extra_argv": ["-ngl", "30"]}, vram_before=1058 << 20)
        self.add_start("s1/env", "-ngl", "30", planned={"env": {"X": "1"}}, vram_before=1058 << 20)
        self.add_start("s1/engine", "-ngl", "30", engine="llama-hip", vram_before=1058 << 20)
        self.add_start("s1/model", "-ngl", "30", model_id="another", vram_before=1058 << 20)
        self.add_arm("no-plan", argv=["/b/llama-server", "-ngl", "30"], model_id="model-q8-0-abc", vram_before=1058 << 20)
        self.assertEqual(clues.card_held(self.campaign), [])
        self.add_start("s1/empty", "-ngl", "30", planned={"config_patch": {}, "extra_argv": [], "env": None}, vram_before=1058 << 20)  # no patch is no patch, however it is written
        self.assertEqual(self.keys(clues.card_held(self.campaign)), [("card-held", "unknown")])

    def test_a_start_with_another_drafter_is_another_start(self):
        """DeepSeek-V4.1-Flash, 2027-01-01: the launcher drafts by itself since a day, and the drafter's room puts the experts of one layer more in the RAM. Six arms were a clue beside one of two weeks before, which had no drafter."""
        self.write_intake()
        self.add_start("s1/a", "--n-cpu-moe", "36", vram_before=26 << 20)
        drafts = ("--spec-type", "draft-dspark", "-md", "/models/drafter.gguf")
        self.add_start("s1/drafts", "--n-cpu-moe", "37", *drafts, vram_before=1058 << 20)
        self.assertEqual(clues.card_held(self.campaign), [])
        self.add_start("s1/refused", vram_before=1058 << 20, failed=arms.REFUSED_PREFIX + "it does not fit")  # no command line says what it would have drafted with
        self.assertIn("before s1/a, which asked for the same start: it was refused (1 arm so)", clues.card_held(self.campaign)[0]["says"])
        self.add_start("s1/fuller", "--n-cpu-moe", "38", *drafts, vram_before=2058 << 20, started=LATE)
        self.assertIn("before s1/drafts, which asked for the same start: 38 layers with their experts in RAM and not 37 (2 arms so)", clues.card_held(self.campaign)[0]["says"])

    def test_an_arm_of_another_campaign_of_the_same_file(self):
        self.write_intake()
        self.add_start("s1/late", "-ngl", "30", vram_before=779 << 20)
        self.add_start("s9/a", "-ngl", "99", to=self.other("another", "/models/Another.gguf"), vram_before=26 << 20)
        self.assertEqual(clues.card_held(self.campaign), [])
        free = self.other("exams-e1")
        self.add_start("s1/new1", "-ngl", "99", to=free, vram_before=26 << 20)
        [found] = clues.card_held(self.campaign)
        self.assertIn("0.03 GiB before exams-e1/s1/new1, which asked for the same start: 30 layers on the card and not 99", found["says"])
        self.assertEqual(found["evidence"][-1]["file"], "../exams-e1/series/s1/arms/new1/arm.json")
        self.assertEqual(clues.card_held(free), [])  # the clue is of the campaign whose arm was worse


class SameStartTest(StartsBase):
    """The same engine with the same start took 15.5 ms a step where it had taken 12.3, for four nights of December 2026: the clock of the card was 400 MHz lower, and nothing said so."""

    def add_timed(self, name: str, *argv: str, ms: dict | float = 10.0, **record) -> None:
        """An arm whose decode steps took `ms`, on `u5` or on each workload named."""
        by_workload = ms if isinstance(ms, dict) else {"u5": ms}
        requests = [{"workload": workload, "timed": True, "engine": {"eval_tokens": 100, "eval_tok_s": 1000 / each}} for workload, each in by_workload.items()]
        self.add_start(name, *(argv or ("-ngl", "99", "--port", name[-1] + "000")), **{"requests": requests, "binary_sha256": "aa", **record})

    def test_a_series_that_was_slower_than_another_with_the_same_start(self):
        self.write_intake(name="Muse Glimmer 1.5")
        for name, ms in (("a", 12.0), ("b", 12.4)):
            self.add_timed(f"s1/{name}", ms=ms, gpu={"sclk_mhz_median": 2827.0, "power_w_median": 212.0}, machine_state={"boot_id": "x", "kernel": "7.2"}, vram_before=26 << 20)
            self.add_timed(f"s2/{name}", ms={"u5": 1.0793 * ms, "cc": 9.0})
        self.assertEqual(clues.same_start(self.campaign), [])  # under 8 %
        for name, ms in (("a", 15.5), ("b", 15.0)):
            self.add_timed(f"s3/{name}", ms=ms, started=LATE, gpu={"sclk_mhz_median": 2424.0, "power_w_median": 210.0}, machine_state={"boot_id": "y", "kernel": "7.3"}, vram_before=26 << 20, engine_memory={"short": 0})
        [found] = clues.same_start(self.campaign)
        self.assertEqual((found["kind"], found["key"], found["at"]), ("same-start", "llama-vulkan:model-q8-0-abc", LATE))
        self.assertEqual(found["says"], "llama-vulkan made a step of u5 in 15.00 ms in s3/b and in 12.00 ms in s1/a, 25 % longer with the same binary and the same start (1 series so: s3). What else differs: card clock MHz 2424.0 and "
                                        "2827.0, kernel 7.3 and 7.2")
        self.assertEqual(found["italian"], "Lo stesso motore, avviato allo stesso modo con Muse Glimmer 1.5, un'altra volta è andato più piano: 25 % di tempo in più per ogni passo. Non è cambiato il motore, è cambiato il computer. Non "
                                           "devi fare niente: chi guida la campagna cerca che cosa, e non confronta quelle due misure tra loro.")
        self.assertEqual([(item["file"], item["where"], item["numbers"]) for item in found["evidence"]],
                         [(f"series/{name.replace('/', '/arms/')}/arm.json", "u5", {"step_ms": ms}) for name, ms in (("s3/a", 15.5), ("s3/b", 15.0), ("s1/a", 12.0))])
        checked, _ = clues.run_checks(self.campaign, firemine_config.load())
        self.assertIn(found, checked)

    def test_one_arm_of_a_start_says_nothing(self):
        """The first arm of a series may be the one that read the file into the RAM."""
        self.write_intake()
        self.add_timed("s1/a")
        self.add_timed("s1/b")
        self.add_timed("s2/a", ms=20.0)
        self.add_timed("s2/b", "-ngl", "98", ms=20.0)
        self.assertEqual(clues.same_start(self.campaign), [])
        self.add_timed("s2/c", ms=10.2)  # the fastest arm counts
        self.assertEqual(clues.same_start(self.campaign), [])

    def test_an_arm_off_a_card_with_room_is_not_compared(self):
        """Muse's short3 of 2026-12-29: 1021 MiB of each arm were in the PC's memory with 2037 MiB of the card free, and its steps took 43.6 ms where they took 39.1. The clue `off-card` tells it."""
        self.write_intake()
        away = {"requested": 24125730816, "vram": 23054499840, "gtt": 1658187776, "evicted": 0, "short": 1071230976, "free": 2135973888, "request": 17, "samples": 155, "samples_off": 82}
        for name in "ab":
            self.add_timed(f"s1/{name}", ms=39.11)
            self.add_timed(f"s2/{name}", ms=43.55, engine_memory=away)
        self.assertEqual(clues.same_start(self.campaign), [])
        for name in "ab":
            self.add_timed(f"s3/{name}", ms=43.55, engine_memory={**away, "free": 0})  # a full card: what its start needs
        self.assertEqual(self.keys(clues.same_start(self.campaign)), [("same-start", "llama-vulkan:model-q8-0-abc")])

    def test_the_first_arm_of_a_series_may_lack_a_workload(self):
        self.write_intake()
        for sid, ms in (("s1", 10.0), ("s2", 20.0)):
            self.add_timed(f"{sid}/a", ms={"cc": 9.0})
            self.add_timed(f"{sid}/b", ms={"cc": 9.0, "u5": ms})
            self.add_timed(f"{sid}/c", ms={"cc": 9.0, "u5": ms})
        [found] = clues.same_start(self.campaign)
        self.assertEqual([item["file"] for item in found["evidence"]], [f"series/{name}/arm.json" for name in ("s2/arms/b", "s2/arms/c", "s1/arms/b")])

    def test_only_the_very_same_start_is_compared(self):
        self.write_intake()
        self.add_timed("s1/a")
        self.add_timed("s1/b")
        different = {"argv": {"argv": ("-ngl", "98")}, "env": {"env_set": {"X": "1"}}, "binary": {"binary_sha256": "bb"}, "engine": {"engine": "llama-hip"}, "model": {"model_id": "another"}, "sampled": {"sampled": True},
                     "failed": {"failed": "the engine ended"}, "no binary": {"binary_sha256": None}}
        for number, (what, record) in enumerate(different.items(), start=2):
            argv = record.pop("argv", ())
            for name in "ab":
                self.add_timed(f"s{number}/{name}", *argv, ms=20.0, **record)
            with self.subTest(what):
                self.assertEqual(clues.same_start(self.campaign), [])

    def test_an_engine_that_reads_its_experts_from_the_disk_is_not_judged(self):
        self.write_intake()
        for experts, ram, raised in (("0", 1, 1), ("36", 200, 1), ("36", 99, 0)):
            with self.subTest(experts=experts, ram=ram):
                shutil.rmtree(os.path.join(self.dir, "series"), ignore_errors=True)
                self.campaign.state["invariants"]["files"] = [{"size": 60}, {"size": 40}]
                for sid, ms in (("s1", 10.0), ("s2", 20.0)):
                    for name in "ab":
                        self.add_timed(f"{sid}/{name}", "--n-cpu-moe", experts, ms=ms, memory_start={"mem_total": ram})
                self.assertEqual(len(clues.same_start(self.campaign)), raised)

    def test_a_faster_series_of_another_campaign_is_named_with_it(self):
        self.write_intake()
        fast = self.other("before")
        for name in "ab":
            self.add_timed(f"s1/{name}", to=fast)
            self.add_timed(f"s1/{name}", ms=11.0)
        [found] = clues.same_start(self.campaign)
        self.assertIn("in 11.00 ms in s1/a and in 10.00 ms in before/s1/a, 10 % longer", found["says"])
        self.assertIn("What else differs: nothing else that the records say", found["says"])
        self.assertEqual(found["evidence"][-1]["file"], "../before/series/s1/arms/a/arm.json")
        self.merge(found)
        self.assertTrue(os.path.exists(os.path.join(paths.campaign_root(), self.entries()[0]["evidence"][-1]["file"])))  # the register's own names begin at the campaigns
        self.assertEqual(clues.same_start(fast), [])  # the clue is of the campaign that was slower

    def test_figures_that_are_apart(self):
        for here, there, apart in ((2413.0, 2426.0, False), (2424, 2827, True), (0, 0, False), (0, 5, True), (None, 5, False), ("a", "a", False), ("a", "b", True), (True, False, True), (3, "3", True)):
            with self.subTest(here=here, there=there):
                self.assertEqual(clues._apart(here, there), apart)


class AnswerMarkTest(FilesBase):
    """The first engine that overgear wrote for a real model answered well and left the name of its last token at the end of every answer (2026-12-29)."""
    END = "<|END_OF_TURN_TOKEN|>"

    def add(self, name: str, *marks, **record) -> None:
        self.add_arm(name, engine="llama-fm-vulkan", requests=[{"workload": "u2", "prompt_sha": prompt, "mark": mark} for prompt, mark in zip("abcdefgh", marks)], **record)

    def test_marks_at_the_end_of_the_answers_are_a_clue(self):
        self.write_intake(arch="fm-composed", name="Muse Glimmer 1.5")
        self.add("a", self.END, self.END)
        self.add("b", self.END, None, self.END, self.END, started=LATE)
        self.add("one", self.END, None, None)  # one answer may be the model's own slip
        self.add("clean", None, None, None)
        self.add_arm("older", engine="llama-fm-vulkan", requests=[{"workload": "u2", "prompt_sha": "a"}])  # an arm of an older overgear
        [found] = clues.answer_mark(self.campaign)
        self.assertEqual((found["kind"], found["key"], found["at"]), ("answer-mark", "llama-fm-vulkan:fm-composed", LATE))
        self.assertEqual(found["says"], "3 of the 4 different prompts of the newest of 2 arms with llama-fm-vulkan were answered with a mark of the chat template at the end, which the reader sees: " + self.END)
        self.assertEqual(found["italian"], "2 prove di Muse Glimmer 1.5 con llama-fm-vulkan: in fondo alle risposte resta scritto " + self.END + ", un segno che il motore dovrebbe togliere. Le risposte e la velocità sono "
                                           "giuste. Non devi fare niente: chi guida la campagna corregge il file o il motore.")
        self.assertEqual([(item["file"], item["where"], item["numbers"]) for item in found["evidence"]],
                         [("series/s1/arms/b/arm.json", "requests[].mark", {"marked": 3, "prompts": 4}), ("series/s1/arms/a/arm.json", "requests[].mark", {"marked": 2, "prompts": 2})])
        checked, _ = clues.run_checks(self.campaign, firemine_config.load())
        self.assertIn(found, checked)

    def test_the_same_prompt_asked_again_is_one_answer(self):
        self.write_intake()
        self.add_arm("a", requests=[{"workload": "w2", "prompt_sha": "a", "mark": self.END}] * 5)
        self.assertEqual(clues.answer_mark(self.campaign), [])


class MachineFigureTest(FilesBase):
    """The card's memory was measured at 760 to 811 GB/s for ten days while single products of the engines read at 860 to 900 in every profile (2026-12-17 to 2026-12-29)."""
    HEAD = "MUL_MAT_VEC q8_0 m=248320 n=1 k=2560: 1 x 758.6 us = 758.6 us (1675.65 GFLOPS/s)\n"  # the mean of the 17,043 runs in a profile of 2026-12-21: 890 GB/s
    LOGGER = {"GGML_VK_PERF_LOGGER": "1"}
    BEFORE = "2026-12-20T23:40:44+01:00"  # when the machine file of 811 GB/s was measured

    def setUp(self):
        super().setUp()
        self.write_intake(arch="qwen35", name="Huihui Qwen3.5 4B")
        self.figure(811.0)

    def figure(self, gbps: float | None, **more) -> None:
        """What the machine file has for the card's memory."""
        facts = {"at": self.BEFORE, "vram_read_gbps": gbps, "gpu_note": None, "replaced": None, **more}
        patch = mock.patch.object(clues.machine, "facts", return_value=facts)
        self.asked = patch.start()
        self.addCleanup(patch.stop)

    def test_a_product_that_reads_faster_than_the_machines_figure_is_a_clue(self):
        self.add_arm("base-perf", self.HEAD * 50, env_set=self.LOGGER)
        self.add_arm("slower-perf", self.HEAD.replace("758.6", "790") * 60, env_set=self.LOGGER)  # 855 GB/s, over it too
        [found] = clues.machine_figure(self.campaign)
        self.assertEqual((found["kind"], found["key"], found["at"]), ("machine-figure", "vram_read_gbps", self.BEFORE))
        self.assertEqual(found["says"], "a product of llama-vulkan (`MUL_MAT_VEC q8_0 m=248320 n=1 k=2560`, the mean of 50 runs) read the card's memory at 890 GB/s, and the machine file says that it gives 811: every floor "
                                        "that is made from that figure is 10 % too high, and a part that has room may read as bound by the memory (2 arms have such a product)")
        self.assertEqual(found["italian"], "Con Huihui Qwen3.5 4B il motore llama-vulkan ha letto la memoria della scheda video a 890 GB al secondo, e la misura che overgear usa come massimo della scheda dice 811. Il massimo "
                                           "vero è più alto, e una parte del calcolo che si può ancora accelerare può sembrare già al limite. Non devi fare niente: si misura di nuovo la scheda, e se non basta si corregge il "
                                           "programma che la misura.")
        self.assertEqual(found["evidence"], [{"file": f"series/s1/arms/{name}/engine.log", "where": "MUL_MAT_VEC q8_0 m=248320 n=1 k=2560", "numbers": {"product_gbps": gbps, "machine_gbps": 811.0, "bytes": 675430400, "runs": runs}}
                                             for name, gbps, runs in (("base-perf", 890.4, 50), ("slower-perf", 855.0, 60))])
        checked, _ = clues.run_checks(self.campaign, firemine_config.load())
        self.assertIn(found, checked)

    def test_a_figure_that_no_product_beats_is_none(self):
        self.add_arm("base-perf", self.HEAD * 50, env_set=self.LOGGER)
        for gbps, raised in ((890.0, 0), (916.4, 0), (865.0, 0), (864.0, 1)):  # 3 % is the edge
            with self.subTest(gbps):
                self.figure(gbps)
                self.assertEqual(len(clues.machine_figure(self.campaign)), raised)

    def test_the_card_measured_again_takes_the_clue_away(self):
        self.add_arm("base-perf", self.HEAD * 50, env_set=self.LOGGER)
        first = clues.check(self.campaign, firemine_config.load(), note=lambda line: None)
        self.assertIn("machine-figure", [entry["kind"] for entry in first["new"]])
        self.figure(None, at=None, replaced={"file": "x", "at": "x", "why": "vram.cpp has changed since the file was measured"})
        nobody = clues.check(self.campaign, firemine_config.load(), note=lambda line: None)
        self.assertEqual(nobody["gone"], [])  # nobody has measured yet: that is no word that the figure is right
        self.figure(916.4)
        second = clues.check(self.campaign, firemine_config.load(), note=lambda line: None)
        self.assertEqual([entry["kind"] for entry in second["gone"]], ["machine-figure"])

    def measured(self, gbps: float, at: str) -> dict:
        """What the register makes of the check of the campaign with the card measured at `at`."""
        self.figure(gbps, at=at)
        return self.merge(*clues.machine_figure(self.campaign), now=at)

    def test_a_clue_that_a_new_measurement_ended_opens_again_for_a_figure_that_is_too_low(self):
        """No commit is there to close it with: `machine --again` changes a file of the lab. What is said in its place is no word for every figure to come."""
        self.add_arm("base-perf", self.HEAD * 50, env_set=self.LOGGER)
        for low, at, why in ((760.0, LATE, "measured after the closing"), (811.0, self.BEFORE, "the file of the first boot configuration is read again")):
            with self.subTest(why):
                shutil.rmtree(os.path.dirname(self.register), ignore_errors=True)
                self.assertEqual(self.counts(self.measured(811.0, self.BEFORE)), (1, 0, 0, 0))
                self.assertEqual(self.counts(self.measured(905.0, EARLY)), (0, 0, 0, 1))
                [entry] = self.entries()
                self.assertEqual(clues.what_to_do(entry), "no check raises it any more: close it with the figure of now when the card was only measured again (scripts/overgear clues close " + entry["id"]
                                 + " --not-a-defect \"measured again: <GB/s>\"), or with the commit that corrected the program (--commit <sha>)")
                self.close(entry, reason="measured again: 905 GB/s")
                self.assertEqual(self.counts(self.measured(905.0, EARLY)), (0, 0, 0, 0))
                self.assertEqual(self.counts(self.measured(low, at)), (0, 1, 0, 0))
                [entry] = self.entries()
                self.assertEqual((entry["status"], entry["reopened"]["why"]), ("open", f"the machine file says {low:.0f} GB/s now (measured {at}), and the word was not given for that figure"))

    def test_the_word_that_it_is_no_defect_holds_for_the_measurement_that_was_judged(self):
        self.add_arm("base-perf", self.HEAD * 50, env_set=self.LOGGER)
        self.measured(811.0, EARLY)
        entry = self.close(self.entries()[0], reason="lascia stare")
        self.assertEqual(clues.holds_for(entry), "this measurement of the card in the campaigns that had seen it (model-q8-0)")
        self.assertEqual(self.counts(self.measured(811.0, EARLY)), (0, 0, 1, 0))
        self.assertEqual(self.counts(self.measured(812.0, LATE)), (0, 1, 0, 0))

    def test_the_logs_that_do_not_say_it(self):
        self.add_arm("few-perf", self.HEAD * 49, env_set=self.LOGGER)
        self.add_arm("conc", self.HEAD * 60, env_set={**self.LOGGER, "GGML_VK_PERF_LOGGER_CONCURRENT": "1"})  # the time of a barrier's interval, not of a product
        self.add_arm("plain", self.HEAD * 60)
        self.add_arm("no-log", env_set=self.LOGGER)
        self.add_arm("refused", self.HEAD * 60, env_set=None)
        self.assertEqual(clues.machine_figure(self.campaign), [])
        self.asked.assert_not_called()  # nothing to compare with

    def test_a_card_that_was_not_measured_is_not_judged(self):
        self.add_arm("base-perf", self.HEAD * 50, env_set=self.LOGGER)
        for more, why in (({"at": None}, "it was not measured on this boot configuration"), ({"at": None, "replaced": {"why": "vram.cpp has changed"}}, "vram.cpp has changed"), ({"gpu_note": "no hipcc at /opt"}, "no hipcc at /opt")):
            with self.subTest(why):
                self.figure(None, **more)
                found, not_judged = clues.run_checks(self.campaign, firemine_config.load())
                self.assertNotIn("machine-figure", [item["kind"] for item in found])
                [item] = [item for item in not_judged if item["kind"] == "machine-figure"]
                self.assertEqual((item["asked"], item["why"]), (clues.NOT_HERE, f"the machine file has no figure for the card's memory ({why}): `scripts/overgear machine` measures it"))


class UnexplainedRoomTest(FilesBase):
    def setUp(self):
        super().setUp()
        self.cut(MUSE)
        self.write_intake()

    def add_part(self, **more) -> None:
        part = {"part": "head", "view": "graph", "ms": 2.0, "floor_ms": 0.7, "room_ms": 1.3, "room_share": 0.04, "bound": False, "error": None, **more}
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"][0]["parts"].append(part))

    def test_room_that_no_finding_names(self):
        self.assertEqual(clues.unexplained_room(self.campaign), [])  # the real round: `matrix products` is bound, the others are named or have no floor
        self.add_part()
        [found] = clues.unexplained_room(self.campaign)
        self.assertEqual((found["kind"], found["key"]), ("unexplained-room", "llama-vulkan:muse-glimmer:head"))
        self.assertEqual(found["evidence"], [{"file": "improve/IMPROVE.json", "where": "round 1, part head", "numbers": {"room_share": 0.04, "room_ms": 1.3, "ms": 2.0, "floor_ms": 0.7}}])
        self.assertIn("by 4.0 % of the step at the most, and no rule of the engine's table of findings looks at it", found["says"])
        self.assertIn("vale fino al 4,0 % del tempo di ogni passo, e nessuna regola la guarda", found["italian"])

    def test_a_part_that_a_rule_looked_at_and_let_pass_is_a_clue_from_a_larger_room_on_and_names_the_rule(self):
        self.add_part(part="off the card", room_share=0.099)
        self.assertEqual(clues.unexplained_room(self.campaign), [])
        self.add_part(part="off the card", room_share=0.1)
        [found] = clues.unexplained_room(self.campaign)
        self.assertEqual((found["key"], len(found["evidence"])), ("llama-vulkan:muse-glimmer:off the card", 1))
        self.assertIn("the rules off-the-card and cpu-kernel and empty-vram looked at it and let it pass", found["says"])

    def test_the_groups_of_a_prompts_kernels_are_looked_at_by_the_rule_that_goes_over_them(self):
        named = clues._named_parts("strata-nemochonk")
        self.assertEqual((named["trunk"], named["read experts"], named["read attention"]), (["cpu-isa", "cpu-experts"], ["read-card-arithmetic", "read-rows"], ["read-card-arithmetic"]))
        self.assertEqual((named["card experts"], named["card dense products"], named["card other kernels"]), (["card-kernels"], ["card-kernels"], ["card-other-kernels"]))
        self.assertNotIn("head", named)
        with self.assertRaises(NotJudged):
            clues._named_parts("llama-of-tomorrow")

    def finish(self, share: float = 0.47, jobs_: tuple = (), **run) -> None:
        """The loop finished: its last round found `read-trial`, whose part has this room, and `jobs_` is what the loop made of the part in the round before."""
        top = [{"name": "MUL_MAT q4_K m=19968 n=512 k=6656", "share": 0.392}, {"name": "MUL_MAT q4_K m=6656 n=512 k=19968", "share": 0.118}]

        def change(data):
            first = data["rounds"][0]
            first["plan"] = [{"part": "read prompt", "job": job} for job in jobs_]
            data["rounds"] = [first, {**first, "n": 2, "plan": [], "findings": [{"id": "read-trial", "part": "read prompt"}], "parts": [
                {"part": "read prompt", "view": "read", "ms": 756.0, "floor_ms": 397.0, "room_ms": 359.0, "room_share": share, "bound": False, "error": None, "top": top}]}]
            data["runs"] = [{"finished": True, "stopped": False, **run}]

        self.edit("improve", "IMPROVE.json", change=change)

    def test_a_finding_whose_cures_gave_nothing_explains_nothing(self):
        self.finish()
        [found] = clues.unexplained_room(self.campaign)
        self.assertEqual((found["key"], [each["where"] for each in found["evidence"]]), ("llama-vulkan:muse-glimmer:read prompt", ["round 2, part read prompt"]))
        self.assertTrue(found["says"].endswith("by 47.0 % of the chunk at the most, and the cures that read-trial names were tried and gave nothing; the costliest of it: "
                                               "MUL_MAT q4_K m=19968 n=512 k=6656 (39 %), MUL_MAT q4_K m=6656 n=512 k=19968 (12 %)"), found["says"])
        self.assertIn("le correzioni che la regola read-trial propone sono state provate e non hanno dato niente", found["italian"])
        self.finish(share=0.09)
        self.assertEqual(clues.unexplained_room(self.campaign), [])
        self.finish(finished=False)  # its budget ended: it goes on
        self.assertEqual(clues.unexplained_room(self.campaign), [])

    def test_a_cure_that_could_not_run_is_not_said_to_have_given_nothing(self):
        """The clue unexplained-room-501aad: the only cure of `read-trial` was refused in both rounds, and the clue said that it was tried."""
        why = "max_context 1048576 does not fit: the context does not fit the card at -ub 1024: 825344 tokens at most"
        refused = {"id": "arm ubatch=1024/2048", "part": "read prompt", "job": None, "state": "refused", "why": why, "tries": []}
        for more, says, italian in (([], "and none of the cures that read-trial names could run: arm ubatch=1024/2048 (%s)" % why, "nessuna delle correzioni che la regola read-trial propone poteva partire"),
                                    ([{"id": "upstream", "part": "read prompt", "job": None, "state": "tried", "why": None, "tries": [{"says": "unclear"}]}],
                                     "and the cures that read-trial names were tried and gave nothing, but for those that could not run: arm ubatch=1024/2048 (%s)" % why, "tranne quelle che non potevano partire")):
            with self.subTest(len(more)):
                self.finish()
                self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"][0].update(plan=[refused, *more]))
                [found] = clues.unexplained_room(self.campaign)
                self.assertIn(says, found["says"])
                self.assertIn(italian, found["italian"])

    def test_a_part_whose_time_is_in_other_parts_too_is_left_to_them(self):
        self.add_part(room_share=0.4, cut_by=["card experts", "card other kernels"])
        self.assertEqual(clues.unexplained_room(self.campaign), [])
        self.add_part(room_share=0.4, cut_by=[])
        self.assertEqual(len(clues.unexplained_room(self.campaign)), 1)

    def test_a_job_that_may_still_give_explains_it(self):
        job, lot = {"state": "new"}, {"state": "waiting", "speed": []}
        result = os.path.join(paths.campaign_root(), "model-q8-0", "series", "speed-c1", "RESULT.json")
        write_json(result, {"compare": [{"u2": {"word": "no difference measured"}, "ccn.read": {"word": "faster (9 %)"}}]})
        series_, nothing = ({"campaign": "model-q8-0", "sid": sid, "state": "done"} for sid in ("speed-c1", "speed-c2"))
        write_json(result.replace("-c1", "-c2"), {"compare": [{"u2": {"word": "slower"}}]})
        made = {}  # {the code job: its speed entries}
        with mock.patch.object(clues.improve.code, "load", side_effect=lambda name: job), mock.patch.object(clues.batch, "entries_of", side_effect=lambda name: made.get(name, [])), \
                mock.patch.object(clues.batch.Batch, "open", return_value=mock.Mock(read=lambda: lot)):
            for name, state, entries, still in (("c1", "new", [], True), ("c1", "built", [], True), ("c1", "passed", [], True), ("c1", "passed", [{**series_, "state": "created"}], True), ("c1", "passed", [series_], True),
                                                ("c1", "passed", [nothing], False), ("c1", "passed", [{**series_, "state": "skipped"}], False), ("c1", "failed", [], False), ("c1", "refused", [], False),
                                                ("b1", "waiting", [], True), ("b1", "stopped", [nothing], True), ("b1", "done", [nothing, series_], True), ("b1", "done", [nothing], False), ("b1", "done", [], False)):
                with self.subTest(name, state=state, entries=entries):
                    job["state"] = lot["state"] = state
                    lot["speed"], made["c1"] = entries, entries
                    self.finish(jobs_=(name,))
                    self.assertEqual(clues.unexplained_room(self.campaign) == [], still)
        self.finish(jobs_=("c999", "b999"))  # they are gone
        self.assertEqual(len(clues.unexplained_room(self.campaign)), 1)

    def test_room_that_is_small_bound_wrong_or_named_raises_nothing(self):
        for change in ({"room_share": 0.029}, {"bound": True}, {"error": "the figures cannot be right"}, {"room_share": None}):
            with self.subTest(change):
                self.cut(MUSE)
                self.add_part(**change)
                self.assertEqual(clues.unexplained_room(self.campaign), [])
        self.cut(MUSE)
        self.add_part()
        self.edit("improve", "IMPROVE.json", change=lambda data: data["rounds"][0]["findings"].append({"id": "x", "part": "head"}))
        self.assertEqual(clues.unexplained_room(self.campaign), [])

    def test_it_is_of_the_time_the_profiles_arms_ran_and_not_of_the_file_that_the_loop_goes_on_writing(self):
        self.add_part()
        write_json(os.path.join(self.dir, "series", "improve-r1-profile", "arms", "base-perf", "arm.json"), {"engine": "llama-vulkan", "started": EARLY})
        self.assertEqual(clues.unexplained_room(self.campaign)[0]["at"], EARLY)

    def test_the_report_of_findings_is_read_too(self):
        os.remove(os.path.join(self.dir, "improve", "IMPROVE.json"))
        write_json(os.path.join(self.dir, "findings", "FINDINGS.json"), {"engine": "strata-nemochonk", "findings": [], "parts": [
            {"part": "head", "ms": 1.2, "floor_ms": 0.4, "room_ms": 0.8, "room_share": 0.0447, "bound": False, "error": None},
            {"part": "read attention", "view": "read", "ms": 20.0, "floor_ms": 5.0, "room_ms": 15.0, "room_share": 0.02, "bound": False, "error": None},
            {"part": "read experts", "view": "read", "ms": 30.0, "floor_ms": 5.0, "room_ms": 25.0, "room_share": 0.107, "bound": False, "error": None}]})
        head, experts = clues.unexplained_room(self.campaign)
        self.assertEqual(self.keys([head, experts]), [("unexplained-room", "strata-nemochonk:muse-glimmer:head"), ("unexplained-room", "strata-nemochonk:muse-glimmer:read experts")])
        self.assertIn("the part `read experts` of the reading of a prompt of strata-nemochonk", experts["says"])
        self.assertIn("le regole che la guardano (read-card-arithmetic, read-rows) non hanno trovato niente da dire", experts["italian"])


CARD = 24560 << 20  # the bytes of the campaigns' card
SIZES = {"vram_bytes": CARD, "ram_total_bytes": 60 << 30}


def ran(name: str = "s1/a", held: int = 20 * GIB, before: int = 38785024, **more) -> tuple:
    """An entry of `arm_records`: an arm of llama-vulkan whose engine held `held` bytes of the card."""
    return name, {"name": name.split("/")[1], "engine": "llama-vulkan", "options": {"max_context": 262144}, "started": EARLY, "failed": None, "vram_before": before,
                  "vram_ready": before + held - 100 * MIB, "vram_peak": before + held, **more}


class MemoryPredictionTest(unittest.TestCase):
    def asked(self, records: list, predicted, **more) -> tuple:
        return clues.memory_prediction(records, predicted if callable(predicted) else lambda record: predicted, CARD, "muse-glimmer", "Muse", **more)

    def found(self, records: list, predicted, **more) -> list:
        return self.asked(records, predicted, **more)[0]

    def test_an_over_prediction_is_a_clue(self):
        # a start of 2026-12-21 with the DFlash2 drafter, before the launcher read the sliding window
        [found] = self.found([ran("drafter/mvdf31", held=20537380864 - 38785024)], 23675000000)
        self.assertEqual((found["kind"], found["key"], found["at"]), ("memory-prediction", "over:llama-vulkan:muse-glimmer", EARLY))
        self.assertEqual(found["evidence"], [{"file": "series/drafter/arms/mvdf31/arm.json", "where": "vram_ready and vram_peak less vram_before",
                                              "numbers": {"predicted_bytes": 23675000000, "measured_bytes": 20498595840, "max_context": 262144, "ubatch": None}}])
        self.assertIn("22.05 GiB", found["says"])
        self.assertTrue(found["italian"].startswith("Muse con llama-vulkan: il launcher conta 22,05 GiB di memoria della scheda e il motore ne ha occupati 19,09 GiB. Il launcher tiene liberi 2,96 GiB"), found["italian"])

    def test_an_under_prediction_is_a_clue(self):
        [found] = self.found([ran(held=int(7.86 * GIB), options={"max_context": 262144, "ubatch": 2048})], int(7.16 * GIB))
        self.assertEqual((found["key"], found["evidence"][0]["numbers"]["ubatch"]), ("under:llama-vulkan:muse-glimmer", 2048))
        self.assertIn("cioè 0,70 GiB di più. Un avvio può non starci", found["italian"])  # the other side reads otherwise

    def test_what_another_program_took_of_the_card_is_not_the_engines(self):
        """`pair53` of Muse, 2026-12-30: pair1 and pair2 asked the card for the same bytes, and in one of them the card held 0.78 GiB more at its peak: something else had opened on it."""
        asked, predicted = 24211124224, 24884801259
        self.assertEqual(self.found([ran("pair53/pair1", held=24374149120, engine_memory={"requested": asked}), ran("pair53/pair2", held=25207734272, engine_memory={"requested": asked})], predicted), [])
        self.assertEqual(len(self.found([ran("pair53/pair2", held=25207734272)], predicted)), 1)  # an arm of a driver that does not say it is judged by the card
        [found] = self.found([ran(held=25207734272, engine_memory={"requested": asked})], asked - GIB)
        self.assertEqual((found["key"], found["evidence"][0]["where"], found["evidence"][0]["numbers"]["measured_bytes"]), ("under:llama-vulkan:muse-glimmer", "engine_memory.requested", asked))
        [over] = self.found([ran(held=10 * GIB, engine_memory={"requested": 9 * GIB})], 12 * GIB)  # room is left by what the card says: the engine's own figure lacks the driver's part
        self.assertEqual((over["key"], over["evidence"][0]["numbers"]["measured_bytes"]), ("over:llama-vulkan:muse-glimmer", 10 * GIB))

    def test_the_two_edges(self):
        held = 10 * GIB
        for predicted, expected in ((held + GIB, 0), (held + GIB + 1, 1), (held - 256 * MIB, 0), (held - 256 * MIB - 1, 1)):
            with self.subTest(predicted=predicted):
                self.assertEqual(len(self.found([ran(held=held)], predicted)), expected)

    def test_arms_of_one_engine_and_architecture_are_one_clue(self):
        found = self.found([ran("s1/a", held=10 * GIB), ran("s1/b", held=9 * GIB, started=LATE), ran("explore/e1", held=11 * GIB), ran("s1/hip", held=10 * GIB, engine="llama-hip"), ran("s1/c", held=14 * GIB)], 13 * GIB)
        self.assertEqual([(item["key"], len(item["evidence"])) for item in found],
                         [("over:llama-vulkan:muse-glimmer", 3), ("over:llama-hip:muse-glimmer", 1), ("under:llama-vulkan:muse-glimmer", 1)])
        self.assertEqual(found[0]["at"], LATE)
        self.assertIn("4.00 GiB over (the most of 3 arms", found[0]["says"])
        self.assertEqual(found[0]["evidence"][2]["file"], "explore/e1/arm.json")

    def test_a_full_card_agrees_with_more(self):
        before = 38785024
        full = CARD - before - 200 * MIB
        self.assertEqual(self.found([ran(held=full)], 30 * GIB), [])
        self.assertEqual(len(self.found([ran(held=full)], full - GIB)), 1)  # and not with less

    def test_an_arm_that_spilled_has_left_no_room(self):
        """A buffer that does not fit goes whole to system memory, so what is left of the card can be more than the last megabytes (docs/multi-engine.md: 278 MiB free at ready)."""
        asked: list = []

        def spilled(name):
            asked.append(name)
            return name == "s1/a"

        spill = ran("s1/a", held=int(23.713 * GIB) - 38785024)
        [found] = self.found([spill, ran("s1/b", held=20 * GIB), ran("s1/c", held=27 * GIB)], int(27.95 * GIB), spilled=spilled)
        self.assertEqual([item["file"] for item in found["evidence"]], ["series/s1/arms/b/arm.json"])
        self.assertEqual(asked, ["s1/a", "s1/b"])  # a log is read only for an arm that would say that room is left
        self.assertEqual([item["key"] for item in self.found([spill], 20 * GIB, spilled=spilled)], ["under:llama-vulkan:muse-glimmer"])  # it needed more than that all the same

    def test_an_arm_that_never_started_is_skipped(self):
        def never(record):
            raise AssertionError("the launcher is not asked about an arm that measured nothing")

        self.assertEqual(self.asked([ran(vram_ready=None, vram_peak=None, failed="refused before the engine started: x"), ran(vram_before=None, vram_ready=None, vram_peak=None),
                                     ran(held=300 * MIB, failed="the model did not load on the campaign's card"), ran(engine="strata-q4")], never), ([], []))

    def test_the_arms_that_could_not_be_judged_are_counted_by_their_reason(self):
        old = ran("s1/old")
        del old[1]["vram_peak"]  # an arm of before the key existed

        def predict(record):
            if record["name"] in ("a", "b"):
                raise NotJudged("llama-vulkan is not built here", clues.NOT_HERE)
            return 13 * GIB

        found, not_judged = self.asked([ran("s1/a"), old, ran("s1/b"), ran("s1/c", held=10 * GIB)], predict)
        self.assertEqual([item["file"] for item in found[0]["evidence"]], ["series/s1/arms/c/arm.json"])
        self.assertEqual(not_judged, [{"kind": "memory-prediction", "why": "llama-vulkan is not built here", "asked": clues.NOT_HERE, "arms": ["s1/a", "s1/b"], "of": 4},
                                      {"kind": "memory-prediction", "why": clues.NO_FIGURES, "asked": clues.CANNOT, "arms": ["s1/old"], "of": 4}])

    def test_an_arm_that_failed_after_its_engine_was_ready_says_only_that_it_needed_more(self):
        failed = ran(held=10 * GIB, failed="engine exited with code 1 during request 1 of 3 (w4)")
        self.assertEqual(self.found([failed], 13 * GIB), [])
        self.assertEqual([item["key"] for item in self.found([failed], 9 * GIB)], ["under:llama-vulkan:muse-glimmer"])

    def test_a_peak_under_what_was_held_at_ready_is_not_the_most(self):
        self.assertEqual(self.found([ran(held=0, vram_ready=38785024 + 10 * GIB, vram_peak=38785024 + 8 * GIB)], 10 * GIB), [])


class ContextLeftTest(FilesBase):
    TRAINED = 1048576

    def setUp(self):
        super().setUp()
        self.write_intake(trained_context=self.TRAINED)

    @staticmethod
    def row(context: int, vram: int | None = None, **config) -> dict:
        """A row at `context`: 17 GiB that do not grow and 4766 bytes a token (Muse-Glimmer-1.5-30B-Heretic with its drafter, as the arms measured it), unless `vram` says."""
        held = {"fixed_bytes": 17 * GIB, "context_bytes_per_token": 4766.0, "context": context, "vram_bytes": 17 * GIB + context * 4766 if vram is None else vram}
        return {"config": {"max_context": context, "gpu_layers": None, "cpu_moe_layers": None, **config}, "engine_vram": held}

    def test_a_context_that_another_campaign_of_the_file_has_is_no_news(self):
        other = os.path.join(os.path.dirname(self.campaign.dir), "model-q8-0-1m")
        for same, context, said in ((True, 1048576, False), (True, 524288, True), (False, 1048576, True)):
            with self.subTest(same=same, context=context):
                invariants = {**self.campaign.state["invariants"], "context": context}
                if not same:
                    invariants.update(model="/other.gguf", files=[{"path": "/other.gguf", "sha256": "0" * 64}])
                write_json(os.path.join(other, "stato.json"), {**self.campaign.state, "slug": "model-q8-0-1m", "invariants": invariants})
                self.assertEqual(bool(clues.context_left(self.campaign, self.row, 23 * GIB)), said)
        with open(os.path.join(other, "stato.json"), "w", encoding="utf-8") as handle:
            handle.write("{")
        self.assertEqual(len(clues.context_left(self.campaign, self.row, 23 * GIB)), 1)

    def test_a_larger_context_that_fits(self):
        [found] = clues.context_left(self.campaign, self.row, 23 * GIB)
        self.assertEqual((found["kind"], found["key"]), ("context-left", "model-q8-0"))
        self.assertEqual(found["evidence"][0]["numbers"], {"context": 262144, "trained_context": 1048576, "fits": 1048576, "vram_bytes": 17 * GIB + 1048576 * 4766, "room_bytes": 23 * GIB})
        self.assertIn("sulla scheda ci sta un contesto di 1.048.576 token, e questa campagna ne usa 262.144. Decidi tu: se lo vuoi più lungo dillo", found["italian"])
        [found] = clues.context_left(self.campaign, self.row, 20 * GIB)  # the trained context does not fit, its half does
        self.assertEqual(found["evidence"][0]["numbers"]["fits"], 524288)

    def test_a_row_limited_to_a_context_above_the_campaigns_is_a_clue_with_that_context(self):
        [found] = clues.context_left(self.campaign, lambda context: self.row(min(context, 393216)), 23 * GIB)
        self.assertEqual(found["evidence"][0]["numbers"]["fits"], 393216)
        self.assertEqual(clues.context_left(self.campaign, lambda context: self.row(min(context, 262144)), 23 * GIB), [])

    def test_a_larger_context_that_moves_experts_to_the_host_is_none(self):
        for key in ("cpu_moe_layers", "gpu_layers", "moe_cache_mib"):
            with self.subTest(key):
                self.assertEqual(clues.context_left(self.campaign, lambda context: self.row(context, **({key: 12} if context > self.CONTEXT else {})), 23 * GIB), [])
        cached = lambda context: self.row(context) if context == self.CONTEXT else {**self.row(context), "engine_vram": None}  # noqa: E731
        self.assertEqual(clues.context_left(self.campaign, cached, 23 * GIB), [])  # a plan with an expert cache predicts nothing

    def test_an_unlimited_row_over_the_card_is_none(self):
        self.assertEqual(clues.context_left(self.campaign, lambda context: self.row(context, vram=24 * GIB if context > self.CONTEXT else 18 * GIB), 23 * GIB), [])

    def test_the_trained_context_is_none(self):
        def never(context):
            raise AssertionError("nothing to ask")

        for trained in (self.CONTEXT, self.CONTEXT // 2, None):
            self.write_intake(trained_context=trained)
            self.assertEqual(clues.context_left(self.campaign, never, 23 * GIB), [])

    def test_a_row_that_cannot_be_made_or_predicts_nothing_is_none(self):
        def row(context):
            if context == self.TRAINED:
                raise NotJudged("max_context is over what the engine takes")
            return self.row(context)

        self.assertEqual(clues.context_left(self.campaign, row, 23 * GIB)[0]["evidence"][0]["numbers"]["fits"], 524288)  # the half is asked all the same
        self.assertEqual(clues.context_left(self.campaign, lambda context: {"config": {}, "engine_vram": None}, 23 * GIB), [])


class RowOfTest(FilesBase):
    """The launcher asked through its own App, over a registry with a model whose layers mostly attend to a sliding window and the DFlash2 drafter that fits it."""

    ASKED = 524288

    def setUp(self):
        super().setUp()
        tokenizer = {"tokenizer.ggml.pre": "llama4"}
        path = fixtures.swa_gguf(self.models, **tokenizer)
        self.drafter = fixtures.dflash2_gguf(self.models, **{"dflash.embedding_length": fixtures.SWA_META["muse-glimmer.embedding_length"], **tokenizer})
        self.config = firemine_config.load()
        self.model_id = self.register_model(path)

    def register_model(self, path: str) -> str:
        descriptor = classify.classify(path)
        firemine_registry.Registry(self.config["data_dir"]).add(descriptor)
        return descriptor["id"]

    def record(self, drafts: bool = True, kv: str | None = "q4_0", placed=("-ngl", "all"), **more) -> dict:
        """The arm.json of a start at the context `ASKED`, as the launcher of the configuration (q4_0) makes it unless `kv` says another type (None: no flag, which is f16) and `placed` other flags."""
        argv = ["llama-server", *placed, "-c", str(self.ASKED)] + (["-fa", "on", "-ctk", kv, "-ctv", kv] if kv else []) + (["--spec-type", "draft-dflash2", "-md", self.drafter] if drafts else [])
        return {"name": "a", "engine": "llama-vulkan", "model_id": self.model_id, "config_patch": None, "variant": None, "argv": argv, "started": EARLY, "failed": None,
                "options": {"max_context": self.ASKED, **({"drafter": "dflash2", "spec": 3} if drafts else {})}, "vram_before": 38785024, "vram_ready": None, "vram_peak": None,
                "memory_start": {"mem_available": 56 * GIB, "swap_used": 0}, **more}

    def row(self, record: dict | None = None, max_context: int | None = None, sizes: dict = SIZES) -> dict:
        return clues.row_of(self.config, self.record() if record is None else record, max_context, sizes)

    def why(self, record: dict, ask=None) -> tuple:
        """Why the launcher does not say what an arm holds, and whether it was asked."""
        with self.assertRaises(NotJudged) as raised:
            (ask or clues.predicted_vram)(self.config, record, SIZES)
        return str(raised.exception), raised.exception.asked

    def test_row_of_asks_the_arms_context_and_not_the_launchers_own(self):
        row = self.row()
        self.assertEqual((row["config"]["max_context"], row["engine_vram"]["context"], row["config"]["drafter"]), (self.ASKED, self.ASKED, "dflash2"))
        self.assertEqual(self.row(max_context=1048576)["engine_vram"]["context"], 1048576)

    def test_row_of_an_arm_without_drafts_of_a_model_that_has_a_drafter_is_without_it(self):
        with_drafts, without = self.row(), self.row(self.record(drafts=False))
        self.assertIsNone(without["config"]["drafter"])
        self.assertGreaterEqual(with_drafts["engine_vram"]["vram_bytes"] - without["engine_vram"]["vram_bytes"], 400 * MIB)  # the drafter's file and its buffers

    def test_what_a_request_adds_is_in_the_prediction_that_a_peak_is_compared_with(self):
        """The arms of mvmost-on-steps held 0.28 GiB over the terms of a ready engine: 151 MiB of a request's own and the copy of the K/V, which the launcher counts out of its reserve and the check did not."""
        held = self.row()["engine_vram"]
        self.assertGreaterEqual(held["peak_bytes"], 151 * MIB)
        self.assertEqual(clues.predicted_vram(self.config, self.record(), SIZES), held["vram_bytes"] + held["peak_bytes"])

    def test_row_of_is_asked_with_the_kv_type_that_the_arm_ran_with(self):
        """The launcher's configuration is today's: it may have another type since a campaign confirmed one."""
        cells = {kv: self.row(self.record(kv=kv))["engine_vram"]["context_bytes_per_token"] for kv in ("q4_0", "q8_0", None)}
        self.assertLess(cells["q4_0"] * 1.5, cells["q8_0"])
        self.assertLess(cells["q8_0"] * 1.5, cells[None])  # no flag is f16
        before = clues.predicted_vram(self.config, self.record(), SIZES)
        for kv in ("q8_0", "f16"):
            with self.subTest(configured=kv):
                changed = {**self.config, "llama": {**self.config["llama"], "llama-vulkan": {**self.config["llama"]["llama-vulkan"], "kv_type": kv}}}
                self.assertEqual(clues.predicted_vram(changed, self.record(), SIZES), before)
        patched = self.record(kv="q8_0", config_patch={"llama": {"llama-vulkan": {"kv_type": "q8_0", "extra_args": ["--poll", "0"]}}})
        self.assertEqual(self.row(patched)["engine_vram"]["context_bytes_per_token"], cells["q8_0"])
        twice = self.record()
        twice["argv"] += ["-ctk", "f16", "-ctv", "f16"]  # llama.cpp takes the last of a repeated flag
        self.assertEqual(self.row(twice)["engine_vram"]["context_bytes_per_token"], cells[None])
        twice["argv"][-1] = "q8_0"
        self.assertEqual(self.why(twice)[0], "its K and its V are of two types")

    def test_the_launchers_app_is_made_once_for_each_configuration(self):
        apps: dict = {}
        first, second = (clues.predicted_vram(self.config, self.record(kv=kv), SIZES, apps) for kv in ("q4_0", None))
        self.assertGreater(second, first)
        self.assertEqual((len(apps), clues.predicted_vram(self.config, self.record(), SIZES, apps)), (2, first))

    ELSEWHERE = ("the launcher would place its weights another way now", clues.ANSWERED)

    def test_an_arm_whose_weights_the_launcher_would_place_another_way_is_not_judged(self):
        self.assertEqual(self.why(self.record(placed=("-ngl", "16"), options={"max_context": self.ASKED, "drafter": "dflash2", "spec": 3, "gpu_layers": 16})), self.ELSEWHERE)

    def test_an_arm_is_judged_by_the_layers_of_experts_that_it_kept_on_the_host(self):
        """A start with fewer of them than today's plan needs is refused now, and the launcher says the VRAM of that very start: a change that only makes the plan ask for more layers takes no clue away."""
        model = self.register_model(fixtures.qwen4_gguf(self.models))

        def arm(layers: int, context: int = self.ASKED, **more) -> dict:
            placed = ("-ngl", "all", *(("--n-cpu-moe", str(layers)) if layers else ()))
            options = {"max_context": context, **({"cpu_moe_layers": layers} if layers else {})}  # the record of an arm that kept none there has no such option
            return self.record(drafts=False, placed=placed, model_id=model, options=options, env_set={}, **more)

        def held(count: int) -> dict:
            return {"vram_ready": 38785024 + count, "vram_peak": 38785024 + count}

        with mock.patch.dict(SIZES, vram_bytes=12 * GIB):
            needed, fewer = (self.row(arm(0, context))["config"]["cpu_moe_layers"] - less for context, less in ((self.ASKED, 0), (self.CONTEXT, 1)))
            self.assertGreater(min(needed - 1, fewer), 0)
            more, own, less, none = (clues.predicted_vram(self.config, arm(layers), SIZES) for layers in (needed + 2, needed, needed - 1, 0))
            self.assertTrue(more < own < less < none, (more, own, less, none))
            # the campaign's first arm is refused now too: what fits beside a start that the launcher does not make is no context for this campaign
            self.campaign_of({"llama-vulkan": arm(fewer, self.CONTEXT), "over": arm(needed - 1, **held(less - GIB - MIB)), "under": arm(needed - 1, **held(less + 257 * MIB))})
            self.edit("intake.json", change=lambda data: data["model"].update(id=model, arch="qwen4exp"))
            found, not_judged = clues.run_checks(self.campaign, self.config)
            self.assertEqual([(item["key"], [seen["file"] for seen in item["evidence"]]) for item in found],
                             [(f"{side}:llama-vulkan:qwen4exp", [f"series/baseline/arms/{side}/arm.json"]) for side in ("over", "under")])
            self.assertEqual([(item["kind"], item["why"], item["asked"]) for item in not_judged], [("context-left", *self.ELSEWHERE)])
            dearer = {**self.config, "cost": {"llama_workspace_mib": 4096}}  # a half-done fix: the launcher counts more, and its plan needs more layers on the host than any arm kept there
            self.assertGreater(clues.row_of(dearer, arm(0), sizes=SIZES)["config"]["cpu_moe_layers"], needed)
            found, not_judged = clues.run_checks(self.campaign, dearer)
            self.assertIn("series/baseline/arms/over/arm.json", [seen["file"] for item in found if item["key"] == "over:llama-vulkan:qwen4exp" for seen in item["evidence"]])
            self.assertNotIn("memory-prediction", [item["kind"] for item in not_judged])

    def test_an_arm_that_had_no_expert_cache_is_asked_without_one(self):
        """Today's plan of an engine that has the cache takes one when the model does not fit the card whole, and that is another start: a change that only makes the plan dearer must not take the clue away."""
        settings = self.settings()
        settings["llama"]["llama-next-vulkan"] = {**settings["llama"]["llama-vulkan"], "defer_to": []}  # built, and it leaves no architecture to the pinned llama.cpp
        write_json(self.config_file, settings)
        self.config = firemine_config.load()
        self.model_id = self.register_model(fixtures.qwen4_gguf(self.models))
        arm = self.record(drafts=False, engine="llama-next-vulkan", options={"max_context": self.CONTEXT}, env_set={})
        with mock.patch.dict(SIZES, vram_bytes=20 * GIB):
            held = 38785024 + clues.predicted_vram(self.config, arm, SIZES) - GIB - MIB
            self.campaign_of({"llama-next-vulkan": {**arm, "vram_ready": held, "vram_peak": held}})
            self.edit("intake.json", change=lambda data: data["model"].update(arch="qwen4exp"))
            [found] = clues.run_checks(self.campaign, self.config)[0]
            self.assertEqual(found["key"], "over:llama-next-vulkan:qwen4exp")
            self.merge(found)
            write_json(self.config_file, {**settings, "cost": {"llama_workspace_mib": 3072}})  # a half-done fix: the launcher counts more, and does not put this model on the card whole any more
            self.config = firemine_config.load()
            with self.assertRaisesRegex(CluesError, "today's code still raises memory-prediction-[0-9a-f]{6} in model-q8-0, so the commit is not its fix"):
                self.close(found, commit=self.commit("tests/x.py", "pass\n"))
            row = self.row(arm, sizes=SIZES)
            self.assertEqual([(gate["params"]["asked"], gate["ok"]) for gate in row["gates"] if gate["code"] == "host_layers"], [(0, False)])  # the half-done fix does refuse the start
            self.assertIsNone(row["config"].get("moe_cache_mib"))
            with_cache = {**arm, "argv": [*arm["argv"], "--n-cpu-moe", "40", "--moe-cache-mib", "8192"], "options": {**arm["options"], "cpu_moe_layers": 40, "moe_cache_mib": 8192, "load_mode": "none"}}
            self.assertEqual(self.why(with_cache), ("the launcher says no VRAM for such a start", clues.ANSWERED))  # its size is the room that was left

    def test_row_of_does_not_look_at_the_card_as_it_is_now(self):
        before = self.row()
        full = fixtures.fake_hardware(vram_mib=24560, ram_available_mib=1024, vram_used_mib=24000)  # an engine that `refusals-run` left there
        with mock.patch("firemine.hardware.probe", return_value=full) as probe:
            self.assertEqual(self.row(), before)
        probe.assert_not_called()

    def test_row_of_leaves_the_launchers_reservation_alone(self):
        """An App made in the launcher's own state directory takes up the reservation of a job that holds the card, and deletes one whose holder is gone."""
        reservation = os.path.join(self.config["state_dir"], "run", "gpu-reservation.json")
        write_json(reservation, {"id": "r1", "by": "overgear", "reason": "series s1", "ttl_s": 60, "since": 0, "pid": 1 << 30, "pid_start": 1})
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.row()
        self.assertEqual((os.path.isfile(reservation), out.getvalue(), err.getvalue()), (True, "", ""))

    def test_what_cannot_be_asked_says_why(self):
        for change, why, asked in (({"model_id": "gone-000000"}, "the model is not registered with the launcher", clues.CANNOT), ({"variant": "c987654"}, "variant c987654", clues.CANNOT),
                                   ({"options": {"max_context": self.ASKED, "no_such_option": 1}}, "options: ", clues.CANNOT), ({"memory_start": None}, clues.NO_FIGURES, clues.CANNOT),
                                   ({"vram_before": None}, clues.NO_FIGURES, clues.CANNOT), ({"options": None}, clues.NO_FIGURES, clues.CANNOT),
                                   ({"engine": "strata-q4"}, "nothing predicts the VRAM of strata-q4", clues.CANNOT), ({"engine": "llama-hip"}, "llama-hip is not built here", clues.NOT_HERE)):
            with self.subTest(change):
                for ask in (clues.predicted_vram, lambda config, record, sizes: clues.row_of(config, record, sizes=sizes)):
                    said = self.why(self.record(**change), ask)
                    self.assertIn(why, said[0])
                    self.assertEqual(said[1], asked)
        for key in ("variant", "config_patch", "memory_start"):  # an arm of before the key existed
            old = self.record()
            del old[key]
            self.assertEqual(self.why(old), (clues.NO_FIGURES, clues.CANNOT), key)
        with self.assertRaises(NotJudged):
            clues.row_of(self.config, self.record())  # an intake without the sizes

    def test_an_engine_that_an_update_broke_cannot_be_asked_here_as_one_that_is_not_built(self):
        """`cannot` is for what nothing will ever ask again, and a commit closes the clue then: this engine is asked once it is mended."""
        lost = {"llama-vulkan": {"part": "libraries", "names": ["libvulkan.so.1"], "changed": ["Mesa da 26.2.4 a 26.3.0"]}}
        with mock.patch.object(system.Health, "problems", lambda health: lost):
            self.assertEqual(self.why(self.record()), ("Il motore llama-vulkan non parte dopo l'aggiornamento: manca la libreria libvulkan.so.1.", clues.NOT_HERE))
        self.assertTrue(clues.predicted_vram(self.config, self.record(), SIZES))

    def test_what_is_wrong_with_the_launchers_configuration_is_an_error_of_the_check_and_not_the_arms_fault(self):
        """The K/V type of the arm is laid over the configuration as a patch, and a patch that makes no App is said to be wrong whatever is."""
        patched = self.record(config_patch={"llama": {"llama-vulkan": {"env": {"A_VARIABLE": 1}}}})
        self.assertEqual(self.why(patched), ("config_patch: llama.llama-vulkan.env: 'A_VARIABLE' must map to a string or null", clues.CANNOT))  # the arm's own
        self.campaign_of({"llama-vulkan": self.record(options={"max_context": self.CONTEXT, "drafter": "dflash2", "spec": 3}, env_set={}, vram_ready=38785024 + 8 * GIB, vram_peak=38785024 + 8 * GIB)})
        settings = self.settings()
        write_json(self.config_file, {**settings, "strata": {**settings["strata"], "kv_type": "q9"}})  # of an engine that the arm does not run
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        why = "the check failed: ValueError: strata kv_type must be one of "
        self.assertEqual(code, 1)
        self.assertRegex(err, f"^overgear: memory-prediction: {why}.*; context-left: {why}.*\n$")
        found = clue(key="under:llama-vulkan:muse-glimmer", file="series/baseline/arms/llama-vulkan/arm.json")
        self.merge(found)
        with self.assertRaisesRegex(CluesError, f"cannot be asked again in model-q8-0: {why}"):
            self.close(found, commit=self.commit("tests/x.py", "pass\n"))

    def campaign_of(self, arms_: dict, log: dict | None = None) -> None:
        """The dossier of a campaign of the model whose baseline ran `arms_` (name -> arm.json), with the engine's log of some (name -> text)."""
        self.write_intake(id=self.model_id, trained_context=1048576)
        self.edit("intake.json", change=lambda data: data.update(sizes=SIZES, choice="llama-vulkan"))
        planned = [{"name": name, "model_id": record["model_id"], "engine": record["engine"], "options": {"max_context": self.CONTEXT}, "workloads": ["u2"]} for name, record in arms_.items()]
        write_json(os.path.join(self.dir, "series", "baseline", "SERIES.json"), {"sid": "baseline", "kind": "sweep", "arms": planned, "order": list(arms_), "compare": []})
        for name, record in arms_.items():
            write_json(os.path.join(self.dir, "series", "baseline", "arms", name, "arm.json"), {**record, "name": name})
            if log and name in log:
                with open(os.path.join(self.dir, "series", "baseline", "arms", name, "engine.log"), "w", encoding="utf-8") as handle:
                    handle.write(log[name])

    def test_the_checks_of_a_campaign_ask_the_launcher(self):
        held = clues.predicted_vram(self.config, self.record(), SIZES) - GIB - 10 * MIB
        over = {"vram_ready": 38785024 + held, "vram_peak": 38785024 + held}
        self.campaign_of({"llama-vulkan": self.record(options={"max_context": self.CONTEXT, "drafter": "dflash2", "spec": 3}, env_set={}), "over": self.record(env_set={}, **over),
                          "spilled": self.record(env_set={"GGML_VK_PERF_LOGGER": "1"}, **over)}, {"spilled": PINNED + "\n" + "x" * clues.MAX_LOG_BYTES})
        found, not_judged = clues.run_checks(self.campaign, self.config)
        self.assertEqual(self.keys(found), [("memory-prediction", "over:llama-vulkan:muse-glimmer"), ("context-left", "model-q8-0")])
        self.assertEqual([item["file"] for item in found[0]["evidence"]], ["series/baseline/arms/over/arm.json"])
        self.assertEqual(found[1]["evidence"][0]["numbers"]["fits"], 1048576)  # a file of a few megabytes: the card has the room
        self.assertEqual(not_judged, [])

    def test_a_context_is_asked_of_the_first_arm_that_the_launcher_can_be_asked_about(self):
        """The campaign's first arm is of an overgear that did not write the RAM that it found: a later one of the same start has it."""
        mine = {"options": {"max_context": self.CONTEXT, "drafter": "dflash2", "spec": 3}, "env_set": {}}
        for key in ("memory_start", "vram_before"):
            with self.subTest(key):
                old = self.record(**mine)
                del old[key]
                self.campaign_of({"llama-vulkan": old})
                found, not_judged = clues.run_checks(self.campaign, self.config)
                self.assertEqual((found, [(item["kind"], item["why"]) for item in not_judged]), ([], [("context-left", clues.NO_FIGURES)]))
                again = os.path.join(self.dir, "series", "s2", "arms", "again", "arm.json")
                write_json(again, self.record(**mine, name="again"))
                self.assertEqual(self.keys(clues.run_checks(self.campaign, self.config)[0]), [("context-left", "model-q8-0")])
                os.remove(again)

    def test_the_arm_to_begin_with_is_found_when_the_configuration_holds_a_part_of_its_patch(self):
        """`improve.base_arm` leaves off what the launcher's configuration holds by now, whole or in part: the records of the arm are compared with it without that too."""
        patch = {"llama": {"llama-vulkan": {"extra_args": ["--poll", "0"], "env": {"X": "1"}}}}
        self.campaign_of({"llama-vulkan": self.record(options={"max_context": self.CONTEXT, "drafter": "dflash2", "spec": 3}, env_set={}, config_patch=patch)})
        self.edit("series", "baseline", "SERIES.json", change=lambda data: [arm.update(config_patch=patch) for arm in data["arms"]])
        for held in ({}, {"extra_args": ["--poll", "0"]}, {"extra_args": ["--poll", "0"], "env": {"X": "1"}}):
            with self.subTest(held=held):
                found, not_judged = clues.run_checks(self.campaign, firemine_config.patch_config(self.config, {"llama": {"llama-vulkan": held}}))
                self.assertEqual((self.keys(found), not_judged), ([("context-left", "model-q8-0")], []))

    def test_where_no_engine_is_built_every_arm_says_so(self):
        """`clues check` from a checkout with no engine: nothing is raised, and the output does not read as if all were well."""
        held = {"options": {"max_context": self.CONTEXT, "drafter": "dflash2", "spec": 3}, "vram_ready": 38785024 + 2 * GIB, "vram_peak": 38785024 + 2 * GIB, "env_set": {}}
        self.campaign_of({name: self.record(**held) for name in ("llama-vulkan", "again")})
        os.remove(self.server)
        code, out, err = self.run_command("clues", "check", "model-q8-0")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("not judged: memory-prediction of 2 of 2 arms: llama-vulkan is not built here\nnot judged: context-left: llama-vulkan is not built here\n", out)

    def test_a_campaign_with_no_arm_to_begin_with_has_no_context_check(self):
        self.write_intake(id=self.model_id, trained_context=1048576)
        self.edit("intake.json", change=lambda data: data.update(sizes=SIZES, choice="llama-vulkan"))
        found, not_judged = clues.run_checks(self.campaign, self.config)
        self.assertEqual((found, [item["kind"] for item in not_judged]), ([], ["context-left"]))

    def test_an_arm_that_has_no_prediction_any_more_is_not_judged(self):
        """The check raises nothing for a start that the matrix refuses: a change that breaks the plan must not read as one that corrects it."""
        held = clues.predicted_vram(self.config, self.record(), SIZES) - GIB - 10 * MIB
        self.campaign_of({"over": self.record(env_set={}, vram_ready=38785024 + held, vram_peak=38785024 + held)})
        [found] = [found for found in clues.run_checks(self.campaign, self.config)[0] if found["kind"] == "memory-prediction"]
        self.merge(found)
        name = clues.clue_id(found["kind"], found["key"])

        def replay() -> tuple:
            return self.run_command("clues", "replay", name)

        self.assertEqual(replay(), (4, f"raised again: {name} in model-q8-0: {found['says']}\n", ""))
        with mock.patch.object(clues, "predicted_vram", return_value=held):  # a count that is right
            self.assertEqual(replay(), (0, f"not raised: {name} in model-q8-0\n", ""))
        with mock.patch.object(clues, "predicted_vram", return_value=held - GIB):  # one that was corrected too far: the same arm is a clue of the other side now, and a worse one
            ended, out, err = replay()
            self.assertEqual((ended, err), (4, ""))
            self.assertRegex(out, rf"^raised again: {name} in model-q8-0: the launcher counts .*: 1\.00 GiB under .*, so a start may spill\n$")
        for refused in (NotJudged("the start does not fit the card", clues.ANSWERED), NotJudged("llama-vulkan is not built here", clues.NOT_HERE)):
            with self.subTest(str(refused)), mock.patch.object(clues, "row_of", side_effect=refused):
                self.assertEqual(clues.run_checks(self.campaign, self.config)[0], [])  # to the check alone it reads as corrected
                self.assertEqual(replay(), (5, f"not judged: {name} in model-q8-0: series/baseline/arms/over/arm.json: {refused}\n", ""))
        os.remove(os.path.join(self.dir, "series", "baseline", "arms", "over", "arm.json"))
        self.assertEqual(replay(), (5, f"not judged: {name} in model-q8-0: series/baseline/arms/over/arm.json is gone\n", ""))

    def test_a_count_that_is_made_wrong_for_another_arm_is_raised_besides(self):
        """A term that is taken away from every start corrects the arms of the evidence, and counts one that was right too small: a start that spills, where the clue only left room unused."""
        right = clues.predicted_vram(self.config, self.record(), SIZES)
        over, exact, low = right - GIB - 512 * MIB, right, right + 300 * MIB
        self.campaign_of({name: self.record(env_set={}, vram_ready=38785024 + held, vram_peak=38785024 + held) for name, held in (("over", over), ("exact", exact))})

        def memory() -> list:
            return [found for found in clues.run_checks(self.campaign, self.config)[0] if found["kind"] == "memory-prediction"]

        def replay(less: int = 0, only: int | None = None) -> tuple:
            """The exit code and the lines of the replay with a count that is `less` than today's, for every start or for the one that held `only`."""
            count = clues.predicted_vram
            with mock.patch.object(clues, "predicted_vram", lambda config, record, *more: count(config, record, *more) - (less if only in (None, record["vram_ready"] - 38785024) else 0)):
                ended, out, err = self.run_command("clues", "replay", name)
            self.assertEqual(err, "")
            return ended, out.splitlines()

        [found] = memory()
        self.merge(found)
        name, other = clues.clue_id("memory-prediction", "over:llama-vulkan:muse-glimmer"), clues.clue_id("memory-prediction", "under:llama-vulkan:muse-glimmer")
        self.assertEqual((clues.clue_id(found["kind"], found["key"]), [item["file"] for item in found["evidence"]]), (name, ["series/baseline/arms/over/arm.json"]))
        self.assertEqual(replay(GIB + 512 * MIB, only=over), (0, [f"not raised: {name} in model-q8-0"]))
        ended, [line] = replay(GIB + 512 * MIB)
        self.assertEqual(ended, 6)
        self.assertRegex(line, rf"^raised besides: {other} in model-q8-0 \(the register does not have it\): the launcher counts .*: 1\.50 GiB under \(the most of 1 arm of muse-glimmer\), so a start may spill$")
        # what the register has of the campaign is nobody's doing: it does not stand in the way of another clue, unless it becomes worse
        self.campaign_of({name_: self.record(env_set={}, vram_ready=38785024 + held, vram_peak=38785024 + held) for name_, held in (("over", over), ("exact", exact), ("low", low))})
        self.merge(*memory())
        self.assertEqual({self.entry(each)["id"] for each in memory()}, {name, other})
        self.assertEqual([line.split(" in ")[0] for line in replay()[1]], [f"raised again: {name}"])
        self.assertEqual(replay(GIB + 512 * MIB, only=over), (0, [f"not raised: {name} in model-q8-0"]))
        for less, only, why in ((512 * MIB, low, "the gap is 0.79 GiB now, and one of 0.29 GiB was known"), (300 * MIB, exact, "new in it: series/baseline/arms/exact/arm.json")):
            with self.subTest(why):
                ended, lines = replay(less, only)
                self.assertEqual((ended, [line.split(": the launcher")[0] for line in lines]), (6, [f"raised again: {name} in model-q8-0", f"raised besides: {other} in model-q8-0 ({why})"]))
        self.assertEqual(replay(200 * MIB, only=low)[1][1:], [])  # no more than the user's word on a gap covers
        clues.close(self.register, other, None, "it always fits", self.repo, CLOSED_AT)
        self.assertEqual(replay()[1][1:], [])  # and his word settles it for what it covers
        self.assertRegex(replay(512 * MIB, low)[1][1], rf"^raised besides: {other} in model-q8-0 \(the gap is 0\.79 GiB now, and one of 0\.29 GiB was judged\): ")

    def test_a_model_that_the_launcher_cannot_read_is_asked_and_not_judged(self):
        """Every start of the campaign has no prediction then: the change that made it so is not the one that corrects the count."""
        held = clues.predicted_vram(self.config, self.record(), SIZES) - GIB - 10 * MIB
        self.campaign_of({"over": self.record(env_set={}, vram_ready=38785024 + held, vram_peak=38785024 + held)})
        [found] = [found for found in clues.run_checks(self.campaign, self.config)[0] if found["kind"] == "memory-prediction"]
        self.merge(found)
        name = clues.clue_id(found["kind"], found["key"])
        with mock.patch.object(classify, "DESCRIPTOR_VERSION", classify.DESCRIPTOR_VERSION + 1), \
                mock.patch.object(firemine_registry.Registry, "describe", side_effect=classify.Rejection("bad_header", "the window must be 4096")):
            self.assertEqual(self.run_command("clues", "replay", name), (5, f"not judged: {name} in model-q8-0: the launcher does not read the model: the window must be 4096\n", ""))


class AfterJobTest(FilesBase):
    """The check at the end of a job is `clues check` in a process of its own: here the process is run for real once, and looked at in the other tests."""

    def setUp(self):
        super().setUp()
        self.notes: list = []

    def job(self, *argv: str, directory: str | None = None) -> str:
        path = os.path.join(directory or self.dir, "jobs", "j1.json")
        write_json(path, {"id": "j1", "argv": list(argv), "state": "running"})
        return path

    def process(self, out: str = "", err: str = "", code: int = 0, **more):
        """`subprocess.run` as `after_job` calls it."""
        return mock.patch.object(clues.subprocess, "run", return_value=subprocess.CompletedProcess([], code, out, err), **more)

    def test_the_check_runs_with_the_code_of_now_and_never_touches_the_job(self):
        self.cut(MUSE)
        path = self.job("series", "run", "model-q8-0", "baseline")
        before = slurp(path)
        with mock.patch.dict(os.environ, {campaign_module.ENV_JOB: path}), mock.patch.object(clues, "run_checks", side_effect=AssertionError("the code that the job loaded when it began")):
            clues.after_job(path, 3, self.notes.append)  # a series that was not evaluated has its arms all the same
        self.assertEqual(slurp(path), before)
        self.assertEqual(sorted(entry["key"] for entry in self.entries()), ["no-drafts:llama-hip", "no-drafts:llama-vulkan"])
        self.assertTrue(os.path.isfile(os.path.join(self.dir, "clues", "CLUES.md")))
        self.assertRegex("\n".join(self.notes), r"^clue owner-rules-\S+ new, stops a new campaign of any model .*\nclue owner-rules-.*\nclues of model-q8-0: 2 new, ")

    def test_after_job_looks_after_every_job_whose_files_a_check_reads_and_after_no_other(self):
        for command in clues.GPU_COMMANDS:
            with self.subTest(command=command), self.process("a line\nanother\n") as run:
                self.notes.clear()
                with mock.patch.dict(os.environ, {campaign_module.ENV_JOB: "/a/job.json"}):
                    clues.after_job(self.job(command, "model-q8-0"), 0, self.notes.append)
                [call] = run.call_args_list
                self.assertEqual((call.args[0][1:], call.kwargs["timeout"], self.notes), (["-m", "overgear", "clues", "check", "model-q8-0"], 180, ["a line", "another"]))
                self.assertNotIn(campaign_module.ENV_JOB, call.kwargs["env"])  # or it would write the end of the job
                self.assertEqual(call.kwargs["env"]["PYTHONPATH"].split(os.pathsep)[0], trees.REPO_ROOT)
        with self.process() as run:
            for argv in (["intake", "model-q8-0"], ["numerics-run", "model-q8-0"], ["experts", "trace-run", "model-q8-0"], ["same-run", "model-q8-0"], ["selftest-sleep", "1"], []):
                clues.after_job(self.job(*argv), 0, self.notes.append)
        self.assertEqual(run.call_count, 0)

    def test_the_commands_of_the_gpu_jobs_exist(self):
        cli.build_parser()
        self.assertEqual([command for command in clues.GPU_COMMANDS if command not in cli.COMMANDS], [])

    def test_a_check_that_fails_is_one_line_after_what_it_printed(self):
        path = self.job("series", "run", "model-q8-0", "baseline")
        with self.process("clues of model-q8-0: 1 new\n", "Traceback (most recent call last):\n  File x\nKeyError: 'y'\n\n", 1), self.assertRaisesRegex(CluesError, "^KeyError: 'y'$"):
            clues.after_job(path, 0, self.notes.append)
        self.assertEqual(self.notes, ["clues of model-q8-0: 1 new"])
        with self.process(err="overgear: header-keys: the check failed: x\n", code=1), self.assertRaisesRegex(CluesError, "^header-keys: the check failed: x$"):
            clues.after_job(path, 0, self.notes.append)
        with mock.patch.object(clues.subprocess, "run", side_effect=subprocess.TimeoutExpired(["x"], 180)), self.assertRaisesRegex(CluesError, "it did not end in 180 s"):
            clues.after_job(path, 0, self.notes.append)

    def test_after_job_does_nothing_outside_a_campaign_or_after_a_stop(self):
        with self.process() as run:
            for code in (130, 143):
                clues.after_job(self.job("series", "run", "model-q8-0", "baseline"), code, self.notes.append)
            duel = os.path.join(paths.campaign_root(), "duels", "d1")
            clues.after_job(self.job("series", "run", "d1", directory=duel), 0, self.notes.append)
            clues.after_job(os.path.join(self.tmp, "nowhere", "jobs", "j1.json"), 0, self.notes.append)  # a job file that is gone, outside a dossier
        self.assertEqual((run.call_count, self.notes), (0, []))


class JobErrorTest(FilesBase):
    """The error that ends a job is a clue. The program that fails is a file of the temporary repository, which stands here for the one that overgear runs from."""

    FILE, LINE = "overgear/improve.py", 'planned["arms"][0]'
    SOURCE = f"def run(planned):\n    read(planned)\n\n\ndef read(planned):\n    {LINE}\n"
    MOVED = "import json\nimport os\n\n\n" + SOURCE  # its line 6, where `LINE` was, is another
    KEY = f"KeyError {FILE} {LINE}"

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(trees, "REPO_ROOT", self.repo)
        patch.start()
        self.addCleanup(patch.stop)
        self.notes: list = []

    def write(self, source: str, file: str = FILE):
        """Write the program `source`, and return its `run` as a process that loads it now has it."""
        path, loaded = os.path.join(self.repo, file), {}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(source)
        exec(compile(source, path, "exec"), loaded)
        return loaded["run"]

    def load(self, source: str = SOURCE, at: str = trees.COMMIT_DATE, file: str = FILE):
        """`write` of a program that is committed, at the time `at`."""
        with mock.patch.object(trees, "COMMIT_DATE", at):
            self.commit(file, source)
        return self.write(source, file)

    def raised(self, run, *args) -> Exception:
        try:
            run(*args)
        except Exception as error:
            return error
        self.fail("nothing was raised")

    def end(self, job: str, error: Exception) -> dict | None:
        """The clue of the job whose file is `job`, which `error` ended."""
        return clues.job_error(job, error, self.notes.append)

    def test_an_error_of_a_job_is_a_clue_with_its_file_and_line_of_source(self):
        error = self.raised(self.load(), {})
        entry = self.end(self.add_job("j25", EARLY, argv=("improve-run", "model-q8-0")), error)
        self.assertEqual(self.entries(), [entry])
        self.assertEqual((entry["kind"], entry["key"], entry["status"], list(entry["seen"]), clues.stops(entry)), ("job-error", self.KEY, "open", ["model-q8-0"], None))
        self.assertEqual(entry["says"], "the job j25 (improve-run model-q8-0) ended with an error of the program, KeyError: 'arms', in overgear/improve.py at planned[\"arms\"][0]")
        self.assertEqual(entry["italian"], "Un lavoro di overgear è finito per un errore del programma (KeyError in overgear/improve.py). Non devi fare niente: lo corregge overgear di notte, se può.")
        printed = "".join(traceback.format_exception(error)).replace(self.repo + "/", "").splitlines()
        self.assertGreater(len(printed), 10)
        [evidence] = entry["evidence"]
        self.assertEqual((evidence["file"], evidence["numbers"]), ("model-q8-0/jobs/j25.json", {"traceback": printed[-10:]}))
        self.assertIn(f'  File "{self.FILE}", line 6, in read', evidence["numbers"]["traceback"])  # as the tree of whoever corrects it has the file
        self.assertEqual(self.notes, [f"clue {entry['id']} new (job-error): {entry['says']}"])
        self.assertEqual(clues.what_to_do(entry), "correct the code that the error names, with a test that raises it")

    def test_an_error_that_the_library_raises_is_of_the_line_of_ours_that_called_it(self):
        run = self.load("import json\n\n\ndef run(text):\n    return json.loads(text)\n", file="firemine/registry.py")
        self.assertEqual(self.end(self.add_job("j1", EARLY), self.raised(run, "{"))["key"], "JSONDecodeError firemine/registry.py return json.loads(text)")

    def test_the_same_error_after_a_commit_that_moved_the_lines_is_the_same_clue(self):
        old = self.load()
        self.end(self.add_job("j1", EARLY), self.raised(old, {}))
        moved = self.load(self.MOVED, at=CLOSED_AT)
        for name, started, run in (("j2", LATE, moved), ("j3", EARLY, old)):  # j3 began before the commit, and ends after it with the lines that it had loaded
            entry = self.end(self.add_job(name, started), self.raised(run, {}))
            self.assertEqual(self.entries(), [entry])
            self.assertEqual((entry["key"], [item["file"] for item in entry["evidence"]]), (self.KEY, [f"model-q8-0/jobs/{name}.json"]))
            self.assertRegex(self.notes[-1], f"^clue {entry['id']} seen ")
        self.assertEqual(entry["evidence"][0]["numbers"]["traceback"][-3:], [f'  File "{self.FILE}", line 6, in read', f"    {self.LINE}", "KeyError: 'arms'"])

    def test_a_recursion_has_the_line_that_ran_under_every_frame_that_is_printed(self):
        line = "return run(planned)"
        source = f"def run(planned):\n    {line}\n"
        old = self.load(source)
        self.load("import json\nimport os\n\n\n" + source, at=CLOSED_AT)
        entry = self.end(self.add_job("j1", EARLY), self.raised(old, {}))
        self.assertEqual(entry["key"], f"RecursionError {self.FILE} {line}")
        printed = entry["evidence"][0]["numbers"]["traceback"]
        self.assertEqual([printed[n + 1] for n, text in enumerate(printed) if f'File "{self.FILE}"' in text], [f"    {line}"] * 3, printed)  # Python prints three of the equal frames, and how many more there were

    def test_the_line_is_the_files_own_when_no_commit_has_what_the_job_loaded(self):
        self.load(self.MOVED)
        run = self.write(self.SOURCE)
        os.utime(os.path.join(self.repo, self.FILE), (0, datetime.fromisoformat(EARLY).timestamp() - 60))  # changed before the job began, and not committed
        self.assertEqual(self.end(self.add_job("j1", EARLY), self.raised(run, {}))["key"], self.KEY)
        self.assertEqual(self.end(self.add_job("j2", EARLY), self.raised(self.write(self.SOURCE, "overgear/new.py"), {}))["key"], f"KeyError overgear/new.py {self.LINE}")

    def test_a_job_of_the_lab_and_of_a_duel_have_their_clue(self):
        error = self.raised(self.load(), {})
        self.end(self.add_job("j1", EARLY, lab="batches/b10"), error)
        duel = os.path.join(paths.campaign_root(), "duels", "nano3", "jobs", "j2.json")
        write_json(duel, {"id": "j2", "argv": ["duel-run", "nano3"], "state": "running", "started": EARLY})
        self.end(duel, error)
        [entry] = self.entries()
        self.assertEqual((list(entry["seen"]), [item["file"] for item in entry["evidence"]]), (["lab", "duels"], ["lab/batches/b10/jobs/j1.json", "duels/nano3/jobs/j2.json"]))

    def test_a_job_file_outside_the_campaign_root_raises_none(self):
        elsewhere = os.path.join(self.tmp, "elsewhere", "jobs", "j1.json")
        write_json(elsewhere, {"id": "j1", "argv": ["improve-run"], "state": "running", "started": EARLY})
        self.assertIsNone(self.end(elsewhere, self.raised(self.load(), {})))
        self.assertEqual((os.path.exists(self.register), self.notes), (False, []))

    def test_the_machines_faults_and_a_refusal_raise_none(self):
        class Fails(dict):
            def __init__(self, error):
                self.error = error

            def __getitem__(self, name):
                raise self.error

        run, job = self.load(), self.add_job("j1", EARLY, argv=("wait", "model-q8-0", "j9"))
        for error in (MemoryError(), *(OSError(number, os.strerror(number)) for number in (errno.ENOMEM, errno.ENOSPC, errno.EIO, errno.EROFS))):
            with self.subTest(repr(error)):
                self.assertIsNone(self.end(job, self.raised(run, Fails(error))))
        self.assertIsNone(self.end(job, self.raised(lambda: {}["arms"])))  # of this test: no line of the program is in it
        said = io.StringIO()
        with mock.patch.dict(os.environ, {campaign_module.ENV_JOB: job}), contextlib.redirect_stderr(said):
            self.assertEqual(clues.jobs.tracked(cli.main, ["wait", "model-q8-0", "j9"]), 1)
        self.assertRegex(said.getvalue(), r"\Aovergear: no job 'j9' .*\n\Z")
        self.assertEqual((os.path.exists(self.register), self.notes), (False, []))
        self.assertEqual(self.end(job, self.raised(run, Fails(OSError(errno.ENOENT, "gone"))))["key"], f"FileNotFoundError {self.FILE} {self.LINE}")  # a file that is not there is the program's to look for

    def test_one_error_marks_no_other_clue_as_gone(self):
        others = [clue(), HEADER, CONTEXT, clue("owner-rules", "not-abliterated:model-q8-0"), clue("engine-log", "pinned-memory:llama-vulkan")]
        self.merge(*others)
        self.end(self.add_job("j1", EARLY), self.raised(self.load(), {}))
        self.assertEqual({entry["kind"]: entry["not_raised"] for entry in self.entries()}, {kind: {} for kind in ("memory-prediction", "header-keys", "context-left", "owner-rules", "engine-log", "job-error")})

    def test_an_error_of_a_job_that_began_before_the_fix_opens_nothing(self):
        """A job runs the code that it loaded for hours: the fix is committed and closes the clue while it runs, and the file has other lines when it fails."""
        old = self.load()
        first = self.end(self.add_job("j1", EARLY), self.raised(old, {}))
        os.makedirs(os.path.join(self.repo, "tests"))
        with open(os.path.join(self.repo, "tests", "test_improve.py"), "w", encoding="utf-8") as handle:
            handle.write("# the plan with no arms\n")
        fixed = self.load(self.MOVED.replace("    planned", "    if planned:\n        planned"), at=CLOSED_AT)
        self.close(first, commit=trees._git(self.repo, "rev-parse", "HEAD").strip())
        entry = self.end(self.add_job("j2", "2026-12-21T11:59:59+01:00"), self.raised(old, {}))
        self.assertEqual(([each["id"] for each in self.entries()], entry["status"], entry["reopened"]), ([first["id"]], "closed", None))
        entry = self.end(self.add_job("j3", LATE), self.raised(fixed, {"arm": 1}))  # the fix was not whole
        self.assertEqual(([each["id"] for each in self.entries()], entry["status"]), ([first["id"]], "open"))
        self.assertIn("it ran again with the code of after", entry["reopened"]["why"])


class DocumentsTest(unittest.TestCase):
    def test_the_procedure_says_what_to_do_as_the_code_does(self):
        path, title = clues.GUIDE
        text = slurp(os.path.join(trees.REPO_ROOT, path))
        self.assertTrue(text.startswith(f"# {title}\n"), path)
        told = {re.findall("`([^`]+)`", item.partition(": ")[0])[-1]: " ".join(item.partition(": ")[2].split()) for item in re.findall(r"(?ms)^   - (.*?)(?=^   - |^\n)", text)}
        for name, words in clues.DO.items():
            with self.subTest(name):
                self.assertEqual([said for key, said in told.items() if key.partition(":")[0] == name], [words])


class LessonsTest(unittest.TestCase):
    def test_the_lessons_of_the_repository_are_a_document(self):
        found = read_json(os.path.join(trees.REPO_ROOT, clues.LESSONS_FILE))
        self.assertEqual((found["schema"], sorted(found)), (1, ["lessons", "schema"]))
        for lesson in found["lessons"]:
            self.assertIn(lesson["status"], (clues.CLOSED, clues.NOT_A_DEFECT))


if __name__ == "__main__":
    unittest.main()
