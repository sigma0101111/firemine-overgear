"""Tests of `overgear night`: what waits and in which order, how each step ends, the page of the morning, and who starts, stops and takes back.

The lab is made of files in a temporary directory, with a small repository in the place of this one and a clock that the test moves. The hands (`FakeHands`) write what each command leaves, so that `nightwork.waiting` finds
the next thing as it would on the machine. What reads a whole loop or the launcher's registry has a stand-in, and its own tests elsewhere: `improve.next_adoption`, `speed_of`, `standing`, `batch.refusal`, `brain.passed`.
Nothing here starts an engine, reaches the network or asks systemd.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import types
import unittest
from datetime import datetime, timedelta
from unittest import mock

from firemine import limits, notice
from overgear import batch, brain, bump, bumpadopt, bumpfile, campaign, cli, cluefix, clues, code, cookbook, drivers, find, fsio, gate, improve, jobs, launcher, night, nightpage, nightwork, paths, pause, powerlog, scout, strangers, trees, upgrade, upgradearch

from . import bumpbase, test_improve, test_jobs, test_pause
from .test_pause import STOPPED

GIB = 1 << 30
START = datetime(2026, 12, 23, 2, 0)
MODELS = {"nano": ("Nano", 12 * GIB), "flash": ("Flash", 30 * GIB), "huge": ("Huge", 300 * GIB), "second": ("Second", 10 * GIB)}
ERROR_IT = "Un lavoro di overgear è finito per un errore del programma."


def git(repo: str, *words: str) -> str:
    return subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", *words], check=True, capture_output=True, text=True).stdout.strip()


def read(path: str) -> dict:
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


class FakeRegistry:
    def __init__(self, data_dir: str):
        pass

    def get(self, model_id):
        found = MODELS.get(model_id)
        return found and {"id": model_id, "name": found[0], "path": "/models/%s.gguf" % model_id, "descriptor": {"bytes": {"files": found[1]}}, "options": {}}


    def list(self):
        return [self.get(model_id) for model_id in MODELS]


class FakeHands(night.Hands):
    """Writes what each command leaves, and how long it took on the clock of the test. `ends` gives the exit code of a command or of its job by the beginning of its words, `leaves` what else a test wants done."""

    def __init__(self, case):
        super().__init__(lambda line: None)
        self.case, self.ran, self.ends, self.leaves, self.takes, self.timers, self.codes, self.freed, self.looked, self.learned = case, [], {}, {}, {}, [], {}, 0, [], 0

    def _of(self, table: dict, argv: list, default):
        words = " ".join(argv)
        return next((value for begins, value in table.items() if words.startswith(begins)), default)

    def script(self, argv, started=lambda pgid: None):
        return self.command(argv, started)

    def command(self, argv, started=lambda pgid: None):
        argv = [str(word) for word in argv]
        self.ran.append(shlex.join(argv))
        self.case.later(self._of(self.takes, argv, 1))
        code_ = self._of(self.ends, argv, 0)
        words = {"improve": self.improve, "batch": self.batch, "brain": self.brain, "adopt": self.adopt, "clues": self.clues, "review": self.review}
        text = words.get(argv[0], self.need)(argv, code_)
        self._of(self.leaves, argv, lambda: None)()
        return (0, text) if "log: " in text else (code_, text)  # the command that starts a job ends well, and the job has the code

    def job(self, dossier: str, argv: list, code_: int) -> str:
        path = self.case.job(dossier, argv, code_)
        self.codes[path] = code_
        return "job started\nlog: %s.log\nnext: scripts/overgear wait\n" % path.removesuffix(".json")

    def wait(self, dossier, job_id):
        return self.codes[os.path.join(dossier.dir, "jobs", job_id + ".json")]

    def free(self, config, reason):
        self.freed += 1
        return True

    def timer(self, opens):
        self.timers.append(opens.strftime("%d/%m %H:%M"))

    def learn(self):
        self.learned += 1
        return ["nano in 1 recipes, commit " + "a" * 40]

    def look_around(self, models):
        self.looked.append(models)
        return ["Nano: 1 engines that are not here"]

    # ---- what the commands leave

    def improve(self, argv, code_):
        if not code_:
            self.case.loop(argv[1], finished=argv[1] not in self.case.short)
        return self.job(argv[1], ["improve-run", argv[1]], code_)

    def brain(self, argv, code_):
        if code_ in (0, 5):
            self.case.checked[argv[2]] = self.case.time.timestamp()
        return self.job("lab/brains/r1", ["brain-run", "r1"], code_)

    def batch(self, argv, code_):
        if argv[1] == "new":
            return "batch %s made: x\n" % self.case.batch(argv[3].split(","))
        data = batch.Batch.open(argv[2]).read()
        if not code_:
            for name in data["codes"]:
                self.case.state(name, "passed")
        fsio.write_json(os.path.join(batch.batch_root(), argv[2], "BATCH.json"), {**data, "state": "stopped" if code_ else "done", "why": self.case.why if code_ else None, "speed": [{**entry, "state": entry["state"] if code_ else "done"} for entry in data["speed"]]})
        return self.job("lab/batches/" + argv[2], ["batch", "run", argv[2], "--here"], code_)

    def need(self, argv, code_):
        for needs in self.case.needs.values():
            if needs and shlex.split(needs[0])[-1] == argv[-1]:
                needs.pop(0)
        return self.job(argv[1], argv[3:], code_) if argv[0] == "run" else ""

    def adopt(self, argv, code_):
        if not code_:
            self.need([word for word in argv if word != "--not-loaded"], code_)
            self.case.adopted(argv[1], self.case.models[argv[1]], cells={"u2": (90.0, 100.0, "faster"), "u5": (100.0, 100.0, "no difference measured")})
        return ""

    def clues(self, argv, code_):
        if code_:
            return ""
        if argv[1] == "fix":
            carry = "--carry" in argv
            made = self.case.code(state="new", kind="port" if carry else "overgear-fix", clue=argv[2], drivers=[] if carry else None, tree={"pin": self.case.head()})
            self.case.fixed(argv[2], made, self.case.batch([made]))
        else:
            name = code.load(argv[2])["clue"]
            fsio.write_text(os.path.join(self.case.repo, "firemine", "matrix.py"), "corrected\n")
            git(self.case.repo, "commit", "-qam", "fix(launcher): close clue " + name)
            self.case.register(lambda entry: entry.update(status="closed", closed={"commit": self.case.head(), "reason": None}) if entry["id"] == name else None)
        return ""

    def review(self, argv, code_):
        if code_ in (0, 5):
            self.case.verdict(argv[1], "reject" if code_ else "approve")
        return ""


class NightBase(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.work, self.repo, self.time = held.name, os.path.join(held.name, "repo"), START
        self.root = os.path.join(held.name, "cache", "firemine", "overgear")
        self.status = {"engine": {"state": "stopped", "model_id": None}}
        self.needs, self.kept, self.speeds, self.refused, self.brains, self.checked, self.models, self.short = {}, {}, {}, {}, [], {}, {}, set()
        self.lacking, self.told, self.why = [], [], "the time budget of 200 minutes is used"
        self.config = {"data_dir": held.name, "overgear": {}}
        os.makedirs(os.path.join(self.repo, "firemine"))
        fsio.write_text(os.path.join(self.repo, "firemine", "matrix.py"), "wrong\n")
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "all of it")
        for owner, name, value in ((nightwork, "Registry", FakeRegistry), (night, "Registry", FakeRegistry), (drivers, "startable", lambda config, model: model in MODELS), (find, "machine_bytes", lambda config: (24 * GIB, 64 * GIB)),
                                   (brain, "passed", lambda config: self.brains), (brain, "judged_since", lambda model, moment: self.checked.get(model, 0) >= moment), (brain, "under_check", lambda model: None),
                                   (improve, "next_adoption", lambda made: next(iter(self.needs.get(made.state["slug"], [])), None)), (improve, "looks_again", lambda doc, engine: False), (improve, "reopened", lambda made, engine, config: []),
                                   (improve, "standing", lambda made, config: {"series": self.kept[made.state["slug"]]} if made.state["slug"] in self.kept else None), (improve, "speed_of", lambda name: self.speeds.get(name)),
                                   (batch, "refusal", lambda name, entry: self.refused.get(name)), (batch, "_wall", lambda: self.time), (trees, "REPO_ROOT", self.repo), (launcher, "_status", lambda *args: self.status),
                                   (launcher, "_engine_status", lambda *args: (self.status or {}).get("engine")), (launcher, "launcher_url", lambda config: "http://127.0.0.1:1"), (night.firemine_config, "load", lambda *args: self.config),
                                   (night.firemine_config, "brain", lambda config: "second"), (limits, "missing", lambda root="/": self.lacking), (limits, "sentence", lambda root="/": "Il limite manca." if self.lacking else None),
                                   (notice, "tell", lambda title, says, *rest: self.told.append(says) or True), (powerlog, "ACTIVE", False), (jobs, "LOST_GRACE_S", 0), (upgrade, "POLL_S", 0.01),
                                   (strangers, "for_a_person", lambda names: [])):
            patch = mock.patch.object(owner, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(held.name, "cache")})
        patch.start()
        self.addCleanup(patch.stop)
        for name in (campaign.ENV_JOB, campaign.ENV_EXECUTOR, powerlog.ENV_FLAG):
            os.environ.pop(name, None)
        self.hands = FakeHands(self)

    # ---- the clock

    def later(self, minutes: float) -> None:
        self.time += timedelta(minutes=minutes)

    def clock(self) -> float:
        return self.time.timestamp()

    # ---- the files

    def write(self, *place: str, holds) -> str:
        path = os.path.join(self.root, *place)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fsio.write_json(path, holds)
        return path

    def job(self, dossier: str, argv: list, code_: int | None = 0, **more) -> str:
        number = len(os.listdir(os.path.join(self.root, dossier, "jobs"))) + 1 if os.path.isdir(os.path.join(self.root, dossier, "jobs")) else 1
        return self.write(dossier, "jobs", "j%d.json" % number, holds={"id": "j%d" % number, "argv": argv, "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid()), "pgid": os.getpid(), "scope": None, "boot_id": powerlog.boot_id(),
                                                                       "state": "done", "exit_code": code_, "started": self.time.astimezone().isoformat(), "log": "x", "status": None, **more})

    def campaign(self, slug: str, model: str = "nano", loop: bool | None = True) -> None:
        """A campaign that adopted the model, its start tried already; `loop`: its loop has finished (True), has something to do (False)."""
        self.models[slug] = model
        phases = {name: {"status": "done", "started": None, "ended": None, "decision": "x"} for name in campaign.PHASES}
        self.write(slug, "stato.json", holds={"schema": campaign.SCHEMA if hasattr(campaign, "SCHEMA") else 1, "slug": slug, "phases": phases, "jobs": [], "invariants": {"model": {"path": "/x"}, "context": 4096}, "files": []})
        self.adopted(slug, model)
        self.checked.setdefault(model, self.clock() + 1)
        if loop:
            self.loop(slug)

    def adopted(self, slug: str, model: str, cells=None) -> None:
        path = self.write(slug, "adopt", "ADOPT.json", holds={"arm": {"model_id": model}, "start": {"engine": "llama-vulkan"}, "launch": {"sid": "s1"}, "at": self.time.isoformat()})
        os.utime(path, (self.clock() + 1, self.clock() + 1))
        self.write(slug, "series", "s1", "RESULT.json", holds={"compare": [{name: {"word": word, "old": {"A1": {"median": old}, "A2": {"median": old}}, "new": {"B1": {"median": new}, "B2": None}} for name, (old, new, word) in (cells or {}).items()}]})

    def loop(self, slug: str, finished: bool = True, spent: float = 60.0, ended: bool = True, plan=()) -> None:
        self.write(slug, "improve", "IMPROVE.json", holds={"schema": improve.SCHEMA, "workloads": ["u2"], "rounds": [{"plan": list(plan)}],
                                                          "runs": [{"finished": finished, "stopped": False, "ended": self.time.isoformat() if ended else None, "spent_s": spent, "budget_minutes": 60, "why": None}]})

    def code(self, state: str = "new", campaign_: str | None = None, **more) -> str:
        name = "c%d" % (len(os.listdir(code.code_root())) + 1 if os.path.isdir(code.code_root()) else 1)
        self.write("lab", os.path.basename(code.code_root()), name, "JOB.json", holds={"id": name, "kind": "patch", "family": "llama", "flavour": "vulkan", "label": None, "clue": None, "state": state, "why": "the program's own words", "drivers": None,
                                                                                       "attempts": [], "again_of": None, "checks": [], "tree": {"pin": "0" * 40, "dest": "x"}, **more})
        if campaign_:
            self.speeds[name] = self.speed(name, campaign_)
        return name

    def speed(self, name: str, slug: str) -> dict:
        return {"code": name, "campaign": slug, "sid": "speed-" + name, "spec": {"model_id": self.models.get(slug, "nano"), "engine": "llama-vulkan"}, "state": "waiting", "why": None, "numerics": False}

    def state(self, name: str, state: str) -> None:
        code_ = code.load(name)
        fsio.write_json(os.path.join(code.job_dir(name), "JOB.json"), {**code_, "state": state, "attempts": [{"n": 1, "driver": "local", "model": "second", "outcome": state, "why": None}]})
        directory = os.path.join(code.job_dir(name), "attempts", "1")
        os.makedirs(directory, exist_ok=True)
        change = b"diff --git a/firemine/matrix.py b/firemine/matrix.py\n--- a/firemine/matrix.py\n+++ b/firemine/matrix.py\n@@ -1 +1 @@\n-wrong\n+corrected\n"
        for place in {directory, code._attempt_dir(name, 1)}:
            os.makedirs(place, exist_ok=True)
            fsio.write_json(os.path.join(place, "result.json"), {"checks": [], "diff_sha256": hashlib.sha256(change).hexdigest(), "driver": "local"})
            with open(os.path.join(place, "diff.patch"), "wb") as stream:
                stream.write(change)

    def result(self, name: str, **more) -> None:
        path = os.path.join(code._attempt_dir(name, 1), "result.json")
        fsio.write_json(path, {**read(path), **more})

    def batch(self, codes: list, state: str = "new", **more) -> str:
        name = "b%d" % (len([each for each in os.listdir(batch.batch_root()) if each.startswith("b")]) + 1 if os.path.isdir(batch.batch_root()) else 1)
        self.write("lab", "batches", name, "BATCH.json", holds={"id": name, "codes": codes, "speed": [self.speeds[each] for each in codes if each in self.speeds], "state": state, "why": None, "budget_minutes": 60, **more})
        return name

    def register(self, change=None, add=()) -> list:
        path = clues.register_path()
        entries = read(path)["clues"] if os.path.exists(path) else []
        for entry in entries:
            if change:
                change(entry)
        entries += add
        self.write("clues", "register.json", holds={"schema": clues.SCHEMA, "clues": entries})
        return entries

    def clue(self, key: str = "KeyError firemine/matrix.py found[0]", kind: str = "job-error", seen: str = "2026-12-22T10:00:00+01:00", italian: str = ERROR_IT) -> str:
        name = clues.clue_id(kind, key)
        self.register(add=[{"id": name, "kind": kind, "key": key, "says": "x", "italian": italian, "status": "open", "first_seen": {"campaign": "lab", "at": seen}, "seen": {"lab": seen}, "not_raised": {}, "evidence": [], "closed": None, "reopened": None}])
        return name

    def fixed(self, name: str, made: str, batch_id: str) -> None:
        self.register(lambda entry: entry.update(fix={"code": made, "batch": batch_id, "at": "x"}) if entry["id"] == name else None)

    def verdict(self, name: str, verdict: str, what: str = "corregge il conto della memoria della scheda", findings: tuple = ()) -> None:
        path = os.path.join(code.job_dir(name), "review", "REVIEW.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fsio.write_json(path, {"verdict": verdict, "findings": list(findings), "what": what, "model": "second", "diff_sha256": code._read_result(name, 1).get("diff_sha256"), "at": "x"})

    def head(self) -> str:
        return git(self.repo, "rev-parse", "HEAD")

    def upgrade(self, state: str) -> str:
        return self.write("lab", "upgrades", "u1", "UPGRADE.json", holds={"id": "u1", "state": state, "asked": {"words": "Gemma", "campaign": None}, "steps": [], "child": None, "waits_for": None, "wait": None, "ask": None})

    # ---- a night

    def made(self, minutes: int = 240) -> nightwork.Night:
        return nightwork.make(minutes)

    def night(self, minutes: int = 240) -> dict:
        """One night, from its making to its end; its record."""
        self.hands.ran.clear()
        return self.goes_on(self.made(minutes))

    def goes_on(self, made: nightwork.Night) -> dict:
        return night.Runner(made, self.config, self.hands, clock=self.clock, note=lambda says: None).run()

    def page(self, doc: dict) -> str:
        with open(os.path.join(nightwork.nights_root(), doc["id"], "NIGHT.md"), encoding="utf-8") as stream:
            return stream.read()

    def journal(self, doc: dict) -> str:
        with open(os.path.join(nightwork.nights_root(), doc["id"], "DIARIO.md"), encoding="utf-8") as stream:
            return stream.read()

    def kinds(self) -> list:
        return [(item["kind"], item["what"]) for item in night.waiting(self.config)]

    def cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code_ = cli.main(list(argv))
        return code_, out.getvalue(), err.getvalue()

    def arm(self, slug: str) -> str:
        return self.write(slug, "improve", "ARM.json", holds={"name": "winner"})

    def to_adopt(self, slug: str, *needs: str) -> None:
        self.needs[slug] = [*needs, campaign.ADOPT_AGAIN.format(slug=slug, arm=self.arm(slug))]


class WaitingTest(NightBase):
    """What waits, from the files alone."""

    def test_a_scouts_job_is_overgears_own_when_a_loop_asked_for_the_scout(self):
        """The record is read with the scout's own reader, and one that is older than the key `label` is a person's."""
        for record, own in (({"label": "l1"}, True), ({"label": None}, False), ({}, False)):
            with self.subTest(record=record), mock.patch.object(scout, "read", autospec=True, return_value=record):
                self.assertIs(nightwork._own_change({"id": "c1", "label": "scout-s3-0123abc"}, {}), own)

    def test_nothing_waits_in_an_empty_lab_and_nothing_is_written(self):
        self.assertEqual(night.waiting(self.config), [])
        self.assertFalse(os.path.exists(self.root))

    def test_the_batch_of_a_bump_or_of_an_exam_is_left_alone(self):
        self.campaign("nano")
        for state in ("new", "stopped", "paused"):
            self.batch([self.code("ready", "nano")], state)
        self.assertEqual(self.kinds(), [])
        self.loop("nano", plan=[{"id": "x", "kind": "upstream", "state": "tried", "job": "b2"}, {"id": "y", "kind": "patch", "state": "waiting", "job": None}])
        self.assertEqual(self.kinds(), [("batch", "b2")])

    def test_the_batch_of_a_scout_that_a_loop_asked_for_is_gone_on_with(self):
        """Its series are of a campaign that the scout made, which adopts nothing."""
        self.campaign("nano")
        name = self.batch([self.code("new", "scout-s1-nano")])
        self.assertEqual(self.kinds(), [])
        self.loop("nano", plan=[{"id": "upstream MUL_MAT", "kind": "upstream", "state": "job", "job": name}])
        self.assertEqual(self.kinds(), [("batch", name)])

    def test_a_batch_of_a_night_is_gone_on_with_and_one_that_a_person_paused_is_not(self):
        self.campaign("nano")
        name = self.batch([self.code("ready", "nano")], "paused")
        made = self.made()
        step = {"kind": "jobs", "what": "c1", "key": "jobs:c1", "batch": name, "bump": None, "state": "done"}
        made.write({**made.read(), "state": "done", "steps": [step]})
        self.assertEqual(self.kinds(), [])
        made.write({**made.read(), "steps": [{**step, "state": "stopped"}]})
        self.assertEqual([(item["what"], item["lift"]) for item in night.waiting(self.config)], [(name, True)])

    def test_a_batch_that_went_off_with_the_pc_is_gone_on_with(self):
        self.campaign("nano")
        name = self.batch([self.code("ready", "nano")], "running")
        self.loop("nano", plan=[{"job": name}])
        self.assertEqual(self.kinds(), [("batch", name)])
        with batch.hold_lab(name, ValueError):
            self.assertEqual(self.kinds(), [])

    def test_the_loop_of_the_chats_model_comes_first(self):
        for number, (slug, model) in enumerate((("a-old", "flash"), ("b-new", "flash"), ("c-brain", "second"), ("d-chat", "nano"))):
            self.time = START + timedelta(hours=number if slug != "b-new" else 9)
            self.campaign(slug, model, loop=False)
        self.checked = dict.fromkeys(MODELS, START.timestamp() * 2)
        self.status = {"engine": {"state": "ready", "model_id": "nano"}}
        self.assertEqual(self.kinds(), [("loop", slug) for slug in ("d-chat", "c-brain", "b-new", "a-old")])

    def test_a_campaign_whose_model_is_gone_is_passed_over(self):
        self.campaign("gone", "nobody", loop=False)
        self.to_adopt("gone")
        self.code("new", "gone")
        self.assertEqual(self.kinds(), [])

    def test_a_model_that_is_read_from_the_disk_is_left_to_a_person(self):
        self.campaign("huge", "huge", loop=False)
        self.to_adopt("huge")
        self.checked.clear()
        self.code("new", "huge")
        self.batch([self.code("ready", "huge")])
        self.loop("huge", finished=False, plan=[{"job": "b1"}])
        self.assertEqual(self.kinds(), [])

    def test_what_a_person_left_alone_waits_no_more_until_it_is_given_back(self):
        """2026-12-31: the first night after the user closed a model began with four hours of its engine's code."""
        self.campaign("nano")
        one, two, held = (self.code("new", "nano") for _ in range(3))
        name = self.batch([held], "stopped")
        self.loop("nano", plan=[{"job": name}])
        clue = self.clue()
        everything = [("batch", name), ("jobs", "%s %s" % (one, two)), ("repair", clue)]
        self.assertEqual(self.kinds(), everything)
        for what, rest in ((name, everything[1:]), (one, [everything[0], ("jobs", two), everything[2]]), (clue, everything[:2]), ("nano", everything[2:])):
            with self.subTest(what=what):
                self.assertEqual(self.cli("night", "--leave", what, "closed")[0], 0)
                self.assertEqual(self.kinds(), rest)
                self.assertEqual(self.cli("night", "--take", what)[0], 0)
                self.assertEqual(self.kinds(), everything)

    def test_the_list_starts_nothing_and_says_what_is_left_alone_and_why(self):
        self.campaign("nano", loop=False)
        self.assertEqual(self.cli("night", "--list"), (0, "loop nano: Il tentativo di rendere più veloce %s\n" % MODELS["nano"][0], ""))
        self.assertFalse(os.path.exists(nightwork.nights_root()))
        code_, out, err = self.cli("night", "--leave", "nano", "his word")
        self.assertEqual((code_, err), (0, ""))
        self.assertRegex(out, r"^nothing waits\nleft alone since \d{4}-\d\d-\d\d: nano: his word \(scripts/overgear night --take nano\)\n$")
        self.assertEqual(nightwork.every(), [])

    def test_only_what_is_there_is_left_alone_and_with_a_reason(self):
        self.campaign("nano")
        for argv, says in ((("--leave", "b9", "x"), "no batch, code job, campaign or open clue"), (("--leave", "../nano", "x"), "no batch"), (("--leave", "nano", " "), "say why"), (("--take", "nano"), "not left alone; what is: nothing")):
            with self.subTest(argv=argv):
                code_, out, err = self.cli("night", *argv)
                self.assertEqual((code_, out), (1, ""))
                self.assertIn(says, err)
        fsio.write_text(self.write("lab", "nights", "LEFT.json", holds={}), "[")
        self.assertIn("cannot be read", self.cli("night", "--list")[2])

    def test_a_passed_job_with_no_series_gets_one(self):
        self.campaign("nano")
        one, two = self.code("passed", "nano"), self.code("passed", "nano")
        self.batch([two], "done")
        self.assertEqual(self.kinds(), [("jobs", one)])

    def test_the_errors_of_the_program_are_repaired_before_the_others_and_the_newest_first(self):
        self.clue("over:llama-vulkan:qwen35", "memory-prediction", "2026-12-23T01:00:00+01:00")
        self.register(lambda entry: entry.update(seen={"gone": "x"}))
        self.clue("KeyError firemine/a.py x", seen="2026-12-20T10:00:00+01:00")
        self.clue("KeyError firemine/b.py x", seen="2026-12-21T10:00:00+01:00")
        entries = {entry["id"]: entry["key"].split()[-2:][0] for entry in self.register()}
        self.assertEqual([entries[what] for _, what in self.kinds()], ["firemine/b.py", "firemine/a.py", "over:llama-vulkan:qwen35"])


class NightTest(NightBase):
    """A night on the hands of the test."""

    def test_the_order_of_a_night(self):
        self.brains = ["flash"]
        self.campaign("nano", "nano")
        self.to_adopt("nano", "scripts/build-ref-tool.sh llama", "scripts/overgear run nano -- numerics run nano whole")
        self.campaign("other", "second")
        self.batch([self.code("ready", "other")])
        self.loop("other", finished=False, plan=[{"job": "b1"}])
        self.checked.clear()
        new, failed, name = self.code("new", "other"), self.code("failed", "other"), self.clue()
        self.state(failed, "failed")
        again = mock.patch.object(code, "again", side_effect=lambda job, model: code.load(self.code("new", again_of=job)))
        with again, mock.patch.object(code, "base_variant_id", return_value="v1"), mock.patch.object(batch, "new", side_effect=lambda codes, speed, minutes, brain: self.batch(codes, brain=brain, speed=[{**entry, "state": "waiting", "numerics": False} for entry in speed], budget_minutes=minutes)):
            doc = self.night(400)
        self.assertEqual([re.sub(r"--arm \S+", "--arm A", line) for line in self.hands.ran], [
            "scripts/build-ref-tool.sh llama", "run nano -- numerics run nano whole", "adopt nano --again --arm A --not-loaded", "brain check second", "brain check nano", "batch run b1 --budget-minutes 395", "improve other --budget-minutes 334",
            "batch new --codes %s --budget-minutes 333" % new, "batch run b2 --budget-minutes 333", "batch run b3 --budget-minutes 331", "clues fix %s --budget-minutes 390" % name, "batch run b4 --budget-minutes 390", "review c5",
            "clues land c5 --by-review"])
        self.assertEqual([step["kind"] for step in doc["steps"]], ["adopt", "check", "check", "batch", "loop", "jobs", "again", "repair", "repair", "repair"])
        self.assertEqual((doc["state"], self.hands.freed, {step["state"] for step in doc["steps"]}, doc["steps"][-1]["undo"]), ("done", 1, {"done"}, ["clues", name]))
        self.assertEqual((batch.Batch.open("b3").read()["brain"], batch.Batch.open("b3").read()["speed"][0]["sid"]), ("flash", "speed-c4"))

    def test_an_official_engine_is_the_last_thing_and_ends_the_night(self):
        """A model on a written engine that a release knows: an upgrade is made for it, which goes on without the night: nothing comes after it."""
        written = {"id": "own", "name": "Flint", "path": "/models/own.gguf", "descriptor": {"arch": "fm-composed", "bytes": {"files": GIB}}, "options": {}}
        self.write("lab", "archs", "a1", "ARCH.json", holds={"id": "a1", "repo": "lab/Flint", "file": "/models/own.gguf", "quant": "Q4_K_M", "context": 131072})
        name, asked = self.clue(), []

        def install(asks):
            asked.append(asks)
            self.upgrade("running")
            return "u1"

        with mock.patch.object(FakeRegistry, "list", lambda registry: [written]), mock.patch.object(self.hands, "install", install, create=True):
            with mock.patch.object(upgradearch, "official", return_value=None):
                self.assertEqual(self.kinds(), [("repair", name)])
            with mock.patch.object(upgradearch, "official", side_effect=AssertionError("asked")):
                self.assertEqual([item["kind"] for item in nightwork.waiting(self.config, network=False)], ["repair"])
            with mock.patch.object(upgradearch, "official", side_effect=scout.MirrorError("no network")):
                self.assertEqual(self.kinds(), [("repair", name)])
            with mock.patch.object(upgradearch, "official", return_value="c" * 40):
                self.assertEqual(self.kinds(), [("repair", name), ("official", "a1")])
                self.register(add=(), change=lambda entry: entry.update(status="closed"))
                doc = self.night()
        self.assertEqual(asked, [{"words": "lab/Flint", "quant": "Q4_K_M", "context": 131072, "abliterated": True, "brain": False, "official": "a1"}])
        self.assertEqual((doc["state"], doc["why"], [(step["key"], step["state"]) for step in doc["steps"]]), ("done", None, [("official:a1:cccccccccccc", "done")]))
        self.assertIn("- Il passaggio di own al motore ufficiale: è cominciato.", self.page(doc))

    def test_no_step_begins_in_the_last_half_hour(self):
        self.campaign("nano", loop=False)
        self.checked.clear()
        self.hands.takes["brain"] = 11
        doc = self.night(40)
        self.assertEqual((self.hands.ran, doc["state"], doc["why"]), (["brain check nano"], "done", None))  # the check takes minutes, and always may

    def test_an_hour_is_left_for_a_clue_with_a_next_step(self):
        self.campaign("nano", loop=False)
        self.clue()
        self.night(89)
        self.assertEqual([line.split()[0] for line in self.hands.ran][:1], ["clues"])  # 29 minutes are left for the loop
        self.assertNotIn("improve", " ".join(self.hands.ran))

    def test_a_second_night_repeats_nothing(self):
        self.campaign("nano", loop=False)
        self.night()
        self.assertEqual(self.hands.ran, ["improve nano --budget-minutes 240"])
        self.hands.ran.clear()
        self.assertEqual(self.cli("night"), (0, "Niente da provare adesso.\n", ""))
        self.assertEqual((self.hands.ran, os.listdir(nightwork.nights_root()), self.told), ([], ["n1"], ["Ho provato 1 cosa: nessuna differenza misurata."]))

    def test_an_adopted_start_is_tried_once_and_again_after_a_second_adoption(self):
        self.campaign("nano")
        self.checked.clear()
        self.hands.ends["brain check"] = 5  # it is no brain, which is a result
        self.assertEqual([step["state"] for step in self.night()["steps"]], ["done"])
        self.assertEqual((self.hands.ran, self.kinds()), (["brain check nano"], []))
        self.to_adopt("nano")
        self.later(1)
        self.night()
        self.assertEqual([line.split()[0] for line in self.hands.ran], ["adopt", "brain"])  # in the same night

    def test_a_start_that_was_not_adopted_says_which_proof_it_did_not_have(self):
        for slug, enough, says in (("nano", False, "non passa i controlli"), ("other", True, "non è più veloce")):
            self.campaign(slug)
            self.arm(slug)
            self.needs[slug] = ["scripts/overgear numerics " + slug]
            with self.subTest(says), mock.patch.object(improve, "standing", autospec=True, return_value={"enough": enough}):
                step = self.night()["steps"][0]
                self.assertEqual((step["kind"], step["what"], step["state"], step["result"]), ("adopt", slug, "done", says))
            self.later(24 * 60)

    def test_a_check_that_nobody_could_make_keeps_neither_the_adoption_nor_the_loop_back(self):
        self.campaign("nano")
        self.checked.clear()
        self.hands.ends["brain check"] = 1
        for words in (["adopt", "brain"], ["brain", "improve"], ["brain", "improve"]):
            if "adopt" in words:
                self.to_adopt("nano")
            else:
                self.loop("nano", finished=False)
            self.later(1)
            doc = self.night()
            self.assertEqual(sorted(line.split()[0] for line in self.hands.ran), sorted(words))
            self.assertEqual({step["state"] for step in doc["steps"]}, {"done"})
        self.assertIn("Il controllo di Nano come motore di overgear: non ho finito: vado avanti la prossima volta.", self.page(doc))

    def test_one_job_that_cannot_be_measured_does_not_stop_the_others(self):
        self.campaign("nano")
        names = [self.code("new", "nano") for _ in range(3)]
        self.refused[names[1]] = "speed entry 'speed-c2': the folder of its series is there"
        doc = self.night()
        self.assertEqual({(step["what"], step["state"], step["batch"]) for step in doc["steps"]}, {("c1 c3", "done", "b1"), ("c2", "failed", None)})
        self.assertIn("the folder of its series is there", self.journal(doc))
        self.assertNotIn("speed", self.page(doc))

    def test_a_failed_job_goes_once_to_a_brain_that_has_not_tried_it(self):
        self.campaign("nano")
        name = self.code("failed", "nano")
        self.state(name, "failed")  # by `second`
        self.brains = ["second"]
        self.assertEqual(self.kinds(), [])
        self.brains = ["second", "flash"]
        self.assertEqual([(item["kind"], item["what"], item["brain"]) for item in night.waiting(self.config)], [("again", name, "flash")])
        self.code("failed", "nano", again_of=name)
        self.assertEqual(self.kinds(), [])

    def test_a_loop_that_a_pause_cut_gets_the_minutes_of_the_night(self):
        self.campaign("nano")
        directory = os.path.join(self.root, "nano", "improve")
        doc = improve.fresh("nano", test_improve.arm(), "the arm of the test", ["u2"])
        doc["runs"].append({"started": "x", "budget_minutes": 240, "spent_s": 6000.0, "ended": None, "finished": False, "stopped": False, "why": None})
        fsio.write_json(os.path.join(directory, "IMPROVE.json"), doc)
        self.night(140)
        [line] = self.hands.ran
        budget = int(line.split()[-1])
        self.assertEqual(budget, 240)  # the 100 that it had spent, and the 140 of the night
        fsio.write_json(os.path.join(directory, "IMPROVE.json"), doc)
        clock = test_improve.Clock()
        spent: list = []

        class Slow(test_improve.FakeHands):
            """Hands whose every profile takes twenty minutes."""
            def profile(hands, *args, **kwargs):
                clock.now += 1200
                spent.append(clock.now)
                return super().profile(*args, **kwargs)

        world = test_improve.World({}, lambda words: [])
        loop = improve.Loop(directory, improve.load(directory), Slow(world), note=lambda line: None, clock=clock)
        with contextlib.suppress(Exception):
            loop.run(budget)
        self.assertEqual(loop.now["budget_minutes"], 240)
        self.assertGreaterEqual(loop.now["spent_s"], 6000)  # it goes on from what it had spent: 140 minutes are left

    # ---- the repairs

    def fix(self, state: str, on: str | None = None, **more) -> tuple:
        """A clue with a code job that is over."""
        name = self.clue()
        made = self.code("new", kind="overgear-fix", clue=name, tree={"pin": on or self.head(), "dest": "x"}, **more)
        self.state(made, state)
        self.fixed(name, made, self.batch([made], "done"))
        return name, made

    def one_step(self) -> str:
        """The first command of a night that stops after its first step."""
        [item, *_] = [each for each in night.waiting(self.config) if each["kind"] == "repair"] or [None]
        return item and " ".join(filter(None, (item["stage"], item["job"], item.get("brain"))))

    def test_a_repair_goes_from_the_clue_to_the_landing(self):
        name = self.clue()
        doc = self.night()
        self.assertEqual(self.hands.ran, ["clues fix %s --budget-minutes 240" % name, "batch run b1 --budget-minutes 240", "review c1", "clues land c1 --by-review"])
        self.assertEqual([step["key"] for step in doc["steps"]], ["repair:%s:%s" % (name, stage) for stage in ("fix:first", "review:c1", "land:c1")])
        self.assertEqual(clues.load_register(clues.register_path())["clues"][0]["status"], "closed")

    def test_each_stage_of_a_repair(self):
        self.brains = ["flash"]
        name, made = self.fix("passed")
        self.assertEqual(self.one_step(), "review " + made)
        self.verdict(made, "approve")
        self.assertEqual(self.one_step(), "land " + made)
        self.state(made, "failed")
        self.assertEqual(self.one_step(), "again %s flash" % made)
        self.brains = ["second"]  # it made the attempt
        self.assertIsNone(self.one_step())
        for state in ("refused", "escaped"):
            self.state(made, state)
            self.assertIsNone(self.one_step())
        self.assertEqual(nightwork.for_a_person(self.config), [ERROR_IT])

    def test_a_repair_that_failed_is_made_again_and_the_clue_names_the_new_job(self):
        self.brains = ["flash"]
        name, made = self.fix("failed")
        with mock.patch.object(code, "again", side_effect=lambda job, model: code.load(self.code("new", kind="overgear-fix", clue=name, again_of=job, tree={"pin": self.head()}))), \
                mock.patch.object(batch, "new", side_effect=lambda codes, speed, minutes, brain: self.batch(codes, brain=brain)):
            self.night(100)
        self.assertEqual(self.hands.ran, ["batch run b2 --budget-minutes 100", "review c2", "clues land c2 --by-review"])
        self.assertEqual(clues.load_register(clues.register_path())["clues"][0]["fix"]["code"], "c2")

    def test_a_rejected_repair_is_not_landed_and_is_named(self):
        self.fix("passed")
        self.hands.ends["review"] = 5
        head, doc = self.head(), self.night()
        self.assertEqual((self.hands.ran, self.head(), doc["steps"][0]["state"]), (["review c1"], head, "done"))
        self.assertIn("## Cosa serve a una persona\n\n- %s\n" % ERROR_IT, self.page(doc))

    FOUND = {"file": "firemine/matrix.py", "line": 1, "what": "the other term is wrong too", "test": "test_found_1", "before": False}

    def test_what_blocks_a_repair_goes_back_to_who_makes_it_again(self):
        name, made = self.fix("passed", on="0" * 40)  # also when the repository has moved: the new job is of today
        self.verdict(made, "reject", findings=(self.FOUND,))
        self.assertEqual((self.one_step(), nightwork.for_a_person(self.config)), ("redo " + made, []))
        self.night(100)
        self.assertEqual(self.hands.ran, ["clues fix %s --again 'firemine/matrix.py:1: the other term is wrong too' --budget-minutes 100" % name, "batch run b2 --budget-minutes 100",
                                          "review c2", "clues land c2 --by-review"])

    def test_a_repair_that_is_refused_for_the_third_time_waits_for_a_person(self):
        name, made = self.fix("passed")
        self.verdict(made, "reject", findings=(self.FOUND,))
        self.code("failed", kind="overgear-fix", clue="another", why=cluefix.REFUSED_WHY + "x")
        self.code("failed", kind="overgear-fix", clue=name, why="its checks failed")
        for _ in range(cluefix.REDOS):
            self.assertEqual(self.one_step(), "redo " + made)
            self.code("failed", kind="overgear-fix", clue=name, why=cluefix.REFUSED_WHY + "x")
        self.assertEqual((self.one_step(), nightwork.for_a_person(self.config)), (None, [ERROR_IT]))

    def test_a_rejected_repair_is_not_read_again_on_the_next_commit(self):
        """Each commit of his would give it another reader, until one of them approves it."""
        _, made = self.fix("passed", on="0" * 40)
        self.verdict(made, "reject")
        self.assertEqual((self.one_step(), nightwork.for_a_person(self.config)), (None, [ERROR_IT]))

    def test_a_repair_of_an_older_commit_is_carried_before_it_is_read(self):
        name, made = self.fix("passed", on="0" * 40)
        self.night()
        self.assertEqual(self.hands.ran[:3], ["clues fix %s --carry %s --budget-minutes 240" % (name, made), "batch run b2 --budget-minutes 240", "review c2"])

    def test_a_carry_that_fails_gets_a_new_job_on_todays_code(self):
        name, made = self.fix("failed")
        for _ in range(1, clues_carried := 2):
            fsio.write_json(os.path.join(code.job_dir(made), "JOB.json"), {**code.load(made), "kind": "port", "drivers": []})
        self.brains = ["flash"]
        self.assertEqual(self.one_step(), "fix " + made)  # `code.again` refuses a job with no driver
        self.night(35)
        self.assertEqual(self.hands.ran[0], "clues fix %s --budget-minutes 35" % name)
        second = self.code("failed", kind="port", drivers=[], clue=name)
        self.fixed(name, second, "b1")
        self.register(lambda entry: entry.update(status="open"))
        git(self.repo, "commit", "-q", "--allow-empty", "-m", "later")
        self.register(lambda entry: entry.update(closed=None))
        self.assertEqual((self.one_step(), nightwork.for_a_person(self.config), clues_carried), (None, [ERROR_IT], nightwork.CARRIES))

    def test_a_repair_that_was_taken_back_waits_for_a_person(self):
        name = self.clue()
        for status in ("open", "closed"):
            self.register(lambda entry, status=status: entry.update(status=status, closed={"commit": "f" * 40, "reason": None}))
            with mock.patch.object(cluefix, "taken_back", return_value=True):
                self.assertEqual((self.kinds(), nightwork.for_a_person(self.config)), ([], [ERROR_IT + " La correzione è stata tolta."]))
        self.assertTrue(name)

    def test_a_landing_ends_the_night(self):
        name, made = self.fix("passed")
        self.verdict(made, "approve")
        self.clue("KeyError firemine/b.py x", seen="2026-12-01T10:00:00+01:00")
        doc = self.night()
        self.assertEqual((self.hands.ran, doc["state"], doc["steps"][0]["says"]),
                         (["clues land %s --by-review" % made], "done", "Corregge il conto della memoria della scheda. Vale dal prossimo riavvio del PC."))
        self.assertEqual(len(self.kinds()), 1)  # the other clue is for the next night

    def test_a_stop_while_something_is_put_in_its_place_keeps_what_came_of_it(self):
        """It is waited for, so the page has to say what is faster, and to have the button that takes the repair back."""
        self.campaign("nano")
        self.to_adopt("nano")
        self.fix("passed")
        self.verdict("c1", "approve")
        for number, (begins, key, wanted) in enumerate((("adopt nano", "faster", [{"model": "Nano", "workload": "u2", "tok_s": 100.0, "before": 90.0}]), ("clues land", "undo", ["clues", clues.clue_id("job-error", "KeyError firemine/matrix.py found[0]")])), 1):
            with self.subTest(begins):
                runner = night.Runner(self.made(), self.config, self.hands, clock=self.clock, note=lambda says: None)
                self.hands.leaves = {begins: lambda runner=runner: setattr(runner, "asked", True)}
                with self.assertRaises(SystemExit):
                    runner.run()
                step = nightwork.Night.open("n%d" % number).read()["steps"][-1]
                self.assertEqual((step["state"], step[key], step["ended"] is None), ("done", wanted, False))

    # ---- how a step ends

    def test_a_result_is_no_failure(self):
        self.campaign("nano")
        self.batch([self.code("ready", "nano")])
        self.loop("nano", plan=[{"job": "b1"}])
        self.hands.ends["batch run"] = 4
        self.assertEqual(self.night()["steps"][0]["state"], "done")  # its minutes ended
        self.why = "the check of the base did not end"
        self.hands.leaves["batch run"] = lambda: self.state("c1", "passed")
        self.assertEqual(self.night()["steps"][0]["state"], "done")  # a job went on
        self.hands.leaves.clear()
        self.assertEqual(self.night()["steps"][0]["state"], "failed")
        for code_, state in ((3, "done"), (5, "done"), (1, "failed")):
            self.hands.ends["batch run"] = code_
            self.batch([self.code("ready", "nano")])
            self.loop("nano", plan=[{"job": "b%d" % len(os.listdir(batch.batch_root()))}])
            with self.subTest(code_):
                self.assertEqual(self.night()["steps"][-1]["state"], state)

    def test_a_batch_that_stops_each_night_for_the_same_reason_is_named(self):
        self.campaign("nano")
        self.batch([self.code("ready", "nano")])
        self.loop("nano", plan=[{"job": "b1"}])
        self.hands.ends["batch run"], self.why = 4, "the card was not free"
        self.assertNotIn("due notti", self.page(self.night()))
        self.later(24 * 60)
        doc = self.night()
        self.assertIn("- Il lavoro sul codice del motore di Nano non è riuscito in due notti: si è interrotto per un errore. Ci riprovo dal 07/01.\n", self.page(doc))
        self.assertNotIn("the card was not free", self.page(doc))

    def test_what_failed_in_two_nights_waits_two_weeks(self):
        self.campaign("nano", loop=False)
        self.hands.ends["improve"] = 1
        for _ in range(2):
            self.assertEqual(self.night()["steps"][0]["state"], "failed")
            self.later(24 * 60)
        self.assertEqual((self.night()["steps"], self.hands.ran), ([], []))
        self.later(13 * 24 * 60)
        self.assertEqual(len(self.night()["steps"]), 1)

    def test_outside_his_hours_no_batch_begins(self):
        self.config["overgear"]["window"] = {"start": "03:00", "end": "05:00"}
        self.campaign("nano", loop=False)
        self.code("new", "nano")
        self.clue()
        self.night()
        self.assertEqual([line.split()[0] for line in self.hands.ran], ["improve"])
        self.time = START + timedelta(hours=25, minutes=30)
        self.night()
        self.assertEqual([" ".join(line.split()[::len(line.split()) - 1]) for line in self.hands.ran[:3]], ["batch 30", "batch 30", "clues 88"])  # to the end of his hours, and an hour of them is for the repair

    def test_a_missing_limit_ends_the_night_and_counts_for_nothing(self):
        self.campaign("nano", loop=False)
        for change, why in ((lambda: self.lacking.append({"name": "il limite"}), "Il limite manca."), (lambda: self.lacking.clear() or self.status.update(engine={"state": "stuck"}), night.CARD_STUCK),
                            (lambda: self.status["engine"].update(state="stopped") or self.upgrade("running"), "c'è un modello da installare")):
            change()
            with self.subTest(why):
                doc = self.night()
                self.assertEqual((doc["state"], doc["why"], doc["steps"], self.hands.ran, self.told), ("stopped", why, [], [], []))
        self.upgrade("waits")
        self.status = None
        self.assertEqual(self.night()["why"], "firemine non risponde")
        self.status = {"engine": {}}
        self.assertEqual(self.night()["state"], "done")

    def test_a_repair_that_waits_goes_first_and_the_night_is_not_lost(self):
        self.campaign("nano", loop=False)
        path = self.write("lab", "mend", "MEND.json", holds={"state": "waits", "on": "overgear", "boot_id": powerlog.boot_id(), "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid())})
        looks = []

        def slept(seconds):
            looks.append(list(self.hands.ran))
            self.later(5)
            if len(looks) == 3:
                fsio.write_json(path, {**read(path), "state": "done"})

        with mock.patch.object(night.time, "sleep", slept):
            self.night()
        self.assertEqual((looks, self.hands.ran), ([[], [], []], ["improve nano --budget-minutes 225"]))

    def test_a_repair_that_waits_for_him_does_not_hold_the_night(self):
        """The model that the user left on uses the engine, and only they stop it: the night has the card, and the repair its turn when the model is gone."""
        self.campaign("nano", loop=False)
        self.write("lab", "mend", "MEND.json", holds={"state": "waits", "on": "model", "boot_id": powerlog.boot_id(), "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid())})
        with mock.patch.object(night.time, "sleep", side_effect=AssertionError("the night waits")):
            self.night()
        self.assertEqual(self.hands.ran, ["improve nano --budget-minutes 240"])

    def test_an_error_of_the_night_itself_closes_it(self):
        with mock.patch.object(night, "waiting", side_effect=RuntimeError("x")), self.assertRaises(RuntimeError):
            self.night()
        [(_, doc)] = nightwork.every()
        self.assertEqual((doc["state"], doc["why"]), ("stopped", "un errore del programma"))

    # ---- the page

    def test_the_page_of_the_morning(self):
        self.campaign("nano")
        self.to_adopt("nano")
        name, made = self.fix("passed")
        self.verdict(made, "approve")
        self.clue("check suites of llama", italian="Il controllo suites di llama non passa: serve una persona.")
        self.hands.takes = {"adopt": 100, "clues land": 124}
        doc = self.night()
        self.assertEqual(self.page(doc), """# Cosa ha fatto overgear da solo, 23/12/2026 dalle 02:00 alle 05:45

## Cosa è più veloce

Nano: u2 100,0 tok/s, prima 90,0.

## Cosa ho provato

- Il passaggio di Nano alle impostazioni più veloci: più veloce.
- Il controllo di Nano come motore di overgear: sa lavorare da solo.
- La riparazione di un mio errore: fatta.

## Cosa ho riparato

- Corregge il conto della memoria della scheda. Vale dal prossimo riavvio del PC.

## Cosa serve a una persona

- Il controllo suites di llama non passa: serve una persona.
""")
        self.assertEqual(self.told, ["Ho provato 3 cose: 1 più veloce, 1 riparazione. 1 cosa serve a una persona."])
        self.assertEqual(name, doc["steps"][-1]["what"])

    def test_the_engines_of_others_are_looked_for_when_nothing_waits_any_more(self):
        self.brains = ["flash"]
        self.campaign("nano", "nano")
        self.checked.clear()
        doc = self.night()
        self.assertEqual((self.hands.ran, self.hands.looked), (["brain check nano"], [nightwork.chat_models(self.config)]))
        self.assertIn("Nano: 1 engines that are not here", self.journal(doc))
        self.hands.looked.clear()
        self.status = None  # firemine does not answer: the night stops at its first step, and looks for nothing
        self.checked.clear()
        self.assertEqual((self.night()["state"], self.hands.looked), ("stopped", []))

    def test_what_the_campaigns_taught_is_written_and_committed_when_nothing_waits_any_more(self):
        """After the last step, so that no adoption of the night meets a recipe that is changed and not committed; it is no step of the page."""
        self.brains = ["flash"]
        self.campaign("nano", "nano")
        self.checked.clear()
        doc = self.night()
        self.assertEqual((doc["state"], self.hands.learned, [step["kind"] for step in doc["steps"]]), ("done", 1, ["check"]))
        self.assertIn("nano in 1 recipes, commit aaaa", self.journal(doc))
        with mock.patch.object(self.hands, "learn", side_effect=cookbook.CookbookError("the recipe has uncommitted changes")):
            doc = self.night()
        self.assertEqual(doc["state"], "done")
        self.assertIn("the recipe has uncommitted changes", self.journal(doc))

    def test_a_look_that_fails_takes_nothing_from_the_night(self):
        with mock.patch.object(self.hands, "look_around", side_effect=ValueError("no network")):
            doc = self.night()
        self.assertEqual(doc["state"], "done")
        self.assertIn("no network", self.journal(doc))

    def test_the_page_names_the_engines_of_others(self):
        with mock.patch.object(strangers, "for_a_person", side_effect=lambda names: ["Un motore per %s." % len(names)]) as asked:
            self.assertEqual(nightwork.for_a_person(self.config), ["Un motore per %s." % len(nightwork.chat_models(self.config))])
        asked.assert_called_once_with(nightwork.chat_models(self.config))
        with mock.patch.object(strangers, "for_a_person", side_effect=strangers.StrangersError("the table is broken")):
            self.assertEqual(nightwork.for_a_person(self.config), [])

    def test_a_night_with_nothing_faster_says_so(self):
        self.campaign("nano", loop=False)
        self.clue("check suites of llama")
        self.assertIn("## Cosa è più veloce\n\nNessuna differenza misurata.\n", self.page(self.night()))
        self.campaign("other", "flash", loop=False)
        self.short.add("other")
        self.assertIn("- Il tentativo di rendere più veloce Flash: non ho finito: vado avanti la prossima volta.\n", self.page(self.night()))
        self.assertEqual(self.told, ["Ho provato 1 cosa: nessuna differenza misurata. 1 cosa serve a una persona.", "Ho provato 1 cosa: nessuna differenza misurata."])

    def test_the_page_of_the_morning_has_no_command_and_no_english(self):
        self.brains = ["flash"]
        self.campaign("nano", loop=False)
        self.checked.clear()
        self.campaign("other", "flash", loop=False)
        self.checked.clear()
        self.loop("nano")
        self.to_adopt("nano")
        self.batch([self.code("ready", "nano", label="improve-nano-r1-x")])
        self.loop("other", finished=False, plan=[{"job": "b1"}])
        self.code("new", "other")
        self.state(self.code("failed", "nano"), "failed")
        self.clue()
        self.why = "the card was not free"
        self.hands.ends = {"adopt": 1, "brain check": 143, "batch run": 4, "improve": 1, "clues fix": 1}
        with mock.patch.object(code, "again", side_effect=code.CodeError("job c3 is broken: scripts/overgear code show c3")):
            steps = self.night()["steps"]
            doc = self.night()
        self.assertEqual({step["state"] for step in doc["steps"]}, {"failed"})
        self.assertEqual({step["kind"] for step in steps + doc["steps"]}, set(nightwork.WORDS) - {"carry", "official"})  # `CarryTest` has the one, `test_an_official_engine_is_the_last_thing_and_ends_the_night` the other
        page = self.page(doc)
        self.assertNotRegex(page, r"scripts/|git|improve|\bc[0-9]|\bb[0-9]|--|the |card|exit|error\b|batch")
        self.assertEqual(page.count("non è riuscito in due notti"), len({line for line in page.splitlines() if "due notti" in line}))
        self.assertIn("scripts/overgear code show c3", self.journal(doc))

    def test_the_reason_of_a_job_is_one_of_four(self):
        self.campaign("nano")
        name = self.code("failed", "nano")
        self.assertEqual(nightwork.reason_of(code.load(name)), "si è interrotto per un errore")
        self.state(name, "failed")
        log = os.path.join(self.work, "check.log")
        fsio.write_text(log, "no shape where the new kernel takes 3 % less time than the old one\n")
        for result, reason in (({"build_log": "x"}, "non si riesce a costruire"), ({"checks": [{"passed": False, "log": None}]}, "non passa i controlli"), ({"checks": [{"passed": False, "log": log}]}, "non è più veloce")):
            self.result(name, **result)
            self.assertEqual(nightwork.reason_of(code.load(name)), reason)
        self.assertEqual(nightwork.for_a_person(self.config), ["Un lavoro sul motore di Nano non è riuscito: non è più veloce."])


# The job of a night: the real runner and its real hands, in the repository of the test, on the things that `items.json` there names.
RUNNER = """import json
from overgear import night, nightwork, trees, upgrade, upgradearch


def waiting(config):
    with open(%(repo)r + "/items.json") as stream:
        return json.load(stream)


trees.REPO_ROOT, upgrade.POLL_S, night.waiting, nightwork.for_a_person = %(repo)r, 0.05, waiting, lambda config: []
nightwork.adoption, night.Hands.free = lambda made: ["scripts/overgear", "adopt", "t1", "--again"], lambda hands, config, reason: True
night.in_the_way = lambda config: night.INSTALL if night._installing() else None
night.Runner(nightwork.Night.open("n1"), config.load(), night.Hands(print)).run()"""
# `scripts/overgear` of that repository. An adoption ends when the file `go` is there; a loop and a batch are jobs, as they are in truth: the loop unwinds at a SIGTERM, and the batch ends when it is asked.
PROGRAM = """#!%(python)s
import os, sys, time
sys.path.insert(0, %(source)r)
from unittest import mock
from overgear import find, jobs, paths
from overgear.campaign import Campaign


def says(text):
    with open(%(repo)r + "/says", "a") as stream:
        stream.write(text + "\\n")


argv = sys.argv[1:]
says(" ".join(argv))
if argv[0] == "adopt":
    while not os.path.exists(%(repo)r + "/go"):
        time.sleep(0.05)
    says("adopt ended")
else:
    root = paths.campaign_root()
    holder = Campaign.open(root, "t1") if argv[0] == "improve" else find.Find(os.path.join(root, "lab", "batches", argv[2]), argv[2])
    with mock.patch.object(sys, "executable", %(repo)r + "/" + argv[0]):
        job = jobs.submit(holder, ["improve-run", "t1"] if argv[0] == "improve" else ["batch", "run", argv[2]])
    jobs.announce(holder, job)
"""
SAYS = """def says(text):
    with open(%(repo)r + "/says", "a") as stream:
        stream.write(text + "\\n")
"""
LOOP = SAYS + """says("loop begun")
try:
    time.sleep(3600)
finally:
    says("loop cut")"""
BATCH = SAYS + """says("batch begun")
try:
    while not os.path.exists(batch.Batch.open("b1").dir + "/PAUSE"):
        time.sleep(0.05)
except SystemExit:
    says("batch signalled")
says("batch paused")
return batch.PAUSED_CODE"""
ITEMS = {"improve": {"kind": "loop", "what": "t1", "key": "loop:t1", "says": "Il tentativo di rendere più veloce Nano"}, "batch": {"kind": "batch", "what": "b1", "key": "batch:b1", "says": "Il lavoro sul codice del motore di Nano", "lift": False}}


class StopTest(test_pause.Presses, test_jobs.JobsBase):
    """Who ends a night that runs. The night, its children and an upgrade are real processes; what the children do is of the test."""

    def setUp(self):
        super().setUp()
        self.repo = os.path.join(self.work, "repo")
        os.makedirs(os.path.join(self.repo, "scripts"))
        git(self.repo, "init", "-q")
        git(self.repo, "commit", "-q", "--allow-empty", "-m", "all of it")
        at = {"repo": self.repo, "python": sys.executable, "source": os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}
        self.runner = RUNNER % at
        for name, text in (("scripts/overgear", PROGRAM % at), ("improve", test_pause.ACTOR % (sys.executable, textwrap.indent(LOOP % at, "    "))), ("batch", test_pause.ACTOR % (sys.executable, textwrap.indent(BATCH % at, "    ")))):
            fsio.write_text(os.path.join(self.repo, name), text)
            os.chmod(os.path.join(self.repo, name), 0o755)
        batches = os.path.join(batch.batch_root(), "b1")
        os.makedirs(batches)
        fsio.write_json(os.path.join(batches, "BATCH.json"), {"id": "b1", "codes": [], "speed": [], "state": "running", "why": None})
        self.night = nightwork.make(240)

    def says(self) -> list:
        with contextlib.suppress(FileNotFoundError), open(os.path.join(self.repo, "says"), encoding="utf-8") as stream:
            return stream.read().splitlines()
        return []

    def waits(self, *items: dict) -> None:
        fsio.write_json(os.path.join(self.repo, "items.json"), items)

    def works(self, item: dict, says: str) -> str:
        """The file of the job of the night, once its child for the item has said this."""
        self.waits(item)
        path = self.play("lab/nights/n1", "night-run", "n1", does=self.runner)
        begun = lambda: says in self.says() and (self.night.read()["child"] or {}).get("argv" if item["kind"] == "adopt" else "job")
        self.assertTrue(self.until(lambda: begun() or jobs.current(path)["state"] != "running") and begun(), self.printed(path))
        return path

    def printed(self, path: str) -> str:
        with open(path.removesuffix(".json") + ".log", encoding="utf-8") as stream:
            said = stream.read()
        with contextlib.suppress(FileNotFoundError), open(os.path.join(self.night.dir, "DIARIO.md"), encoding="utf-8") as stream:
            said += stream.read()
        return said

    def spent(self) -> str:
        """The record of a loop that has worked for 100 minutes; its file."""
        path = os.path.join(self.c.dir, "improve", "IMPROVE.json")
        os.makedirs(os.path.dirname(path))
        doc = improve.fresh("t1", test_improve.arm(), "the arm of the test", ["u2"])
        doc["runs"].append({"started": "x", "budget_minutes": 240, "spent_s": 6000.0, "ended": None, "finished": False, "stopped": False, "why": None})
        fsio.write_json(path, doc)
        return path

    def test_a_pause_stops_the_child_by_its_kind(self):
        for item, begun, says in ((ITEMS["improve"], "loop begun", ["loop begun", "loop cut"]), (ITEMS["batch"], "batch begun", ["batch begun", "batch paused"])):
            with self.subTest(item["kind"]):
                fsio.write_text(os.path.join(self.repo, "says"), "")
                path = self.works(item, begun)
                self.assertEqual(self.press("pause"), (0, STOPPED))
                self.assertEqual((self.says()[1:], self.ended(path)), (says, ("failed", 143)))
                self.assertEqual((self.record()["works"], self.record()["batches"], self.record()["upgrades"]), ([{"dossier": "lab/nights/n1", "argv": ["night-run", "n1"]}], [], []))
                doc = self.night.read()
                self.assertEqual((doc["state"], doc["child"], doc["steps"][-1]["state"]), ("paused", None, "stopped"))
                os.unlink(os.path.join(paths.lab_root(), "PAUSED.json"))

    def test_an_adoption_is_waited_for(self):
        path = self.works({"kind": "adopt", "what": "t1", "key": "adopt:t1:x", "says": "Il passaggio"}, "adopt t1 --again --not-loaded")
        said, press = [], threading.Thread(target=lambda: said.append(self.press("pause")))
        press.start()
        self.assertTrue(self.until(lambda: jobs.current(path)["state"] == "running" and os.path.exists(os.path.join(paths.lab_root(), "PAUSED.json"))))
        self.assertNotIn("adopt ended", self.says())
        fsio.write_text(os.path.join(self.repo, "go"), "")
        press.join(60)
        self.assertEqual((said, self.says()[-1], self.night.read()["state"]), ([(0, STOPPED)], "adopt ended", "paused"))

    def test_resume_goes_on_with_the_minutes_left(self):
        self.spent()
        self.works(ITEMS["improve"], "loop begun")
        self.assertEqual(self.says()[0], "improve t1 --budget-minutes %d" % (239 + 100))
        self.press("pause")
        self.night.write({**self.night.read(), "spent_s": 6000.0})
        real = jobs.submit

        def submit(made, argv):  # the job of the night is played, as the first one was
            self.assertEqual((made.state["slug"], argv), ("n1", ["night-run", "n1"]))
            return os.path.basename(self.play("lab/nights/n1", *argv, does=self.runner)).removesuffix(".json")

        def once(made, argv):
            with mock.patch.object(jobs, "submit", real):
                return submit(made, argv)

        with mock.patch.object(jobs, "submit", once):
            self.assertEqual(self.press("resume"), (0, "overgear riprende: 1 lavoro."))
        self.assertTrue(self.until(lambda: self.says().count("loop begun") == 2))
        self.assertEqual((self.says()[-2], self.record()), ("improve t1 --budget-minutes %d" % (139 + 100), None))
        self.assertEqual([step["state"] for step in self.night.read()["steps"]], ["stopped", "running"])

    def test_an_install_that_begins_ends_the_night_and_neither_loses_its_step(self):
        for number, state in enumerate(("running", "waits"), 1):
            with self.subTest(state):
                path = self.spent() if number == 1 else os.path.join(self.c.dir, "improve", "IMPROVE.json")
                fsio.write_text(os.path.join(self.repo, "says"), "")
                self.night.write({**self.night.read(), "state": "running", "steps": []})
                job = self.works(ITEMS["improve"], "loop begun")
                made = upgrade.make({"campaign": "t1"})
                made.write({**made.read(), "state": state, "waits_for": None if state == "running" else "Aspetto che esca un motore."})
                phases = 'with open(%r, "a") as stream:\n    stream.write("the first command of the install\\n")' % os.path.join(self.repo, "says")
                installs = self.play("lab/upgrades/" + made.state["slug"], "upgrade-run", made.state["slug"], does=test_pause.RUNNER % (self.repo, 0.05, textwrap.indent(phases, "    "), made.dir))
                self.assertTrue(self.until(lambda: "the first command of the install" in self.says()), self.printed(installs))
                self.assertEqual((self.says()[1:], self.ended(job)), (["loop begun", "loop cut", "the first command of the install"], ("failed", 143)))
                doc = self.night.read()
                self.assertEqual((doc["state"], doc["why"], doc["steps"][-1]["state"], read(path)["runs"][-1]["spent_s"]), ("stopped", night.INSTALL, "stopped", 6000.0))
                self.assertIsNone(self.record())
                self.until(lambda: jobs.current(installs)["state"] != "running")
                made.write({**made.read(), "state": "done"})

    def test_a_night_that_was_killed_leaves_no_child(self):
        path = self.works(ITEMS["improve"], "loop begun")
        os.killpg(read(path)["pgid"], signal.SIGKILL)
        self.assertTrue(self.until(lambda: jobs.current(path)["state"] == "failed"))
        self.assertNotIn("loop cut", self.says())
        night._close_cut(self.night, "stopped", "x")
        self.assertEqual((self.says()[-1], self.night.read()["state"], self.night.read()["steps"][-1]["state"]), ("loop cut", "stopped", "stopped"))


class DueTest(NightBase):
    """Who starts a night, and when."""

    def setUp(self):
        super().setUp()
        self.campaign("nano", loop=False)
        self.started: list = []
        self.lives = False
        self.pending, self.repeated = [], None
        for owner, name, value in ((jobs, "submit", self.submit), (night, "Hands", lambda note: self.hands), (powerlog, "examine", lambda: []), (powerlog, "standing", lambda *args: {"pending": self.pending}),
                                   (powerlog, "repeated", lambda *args: self.repeated)):
            patch = mock.patch.object(owner, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def submit(self, made, argv):
        self.started.append((made.state["slug"], argv, os.environ.get(powerlog.ENV_FLAG)))
        path = self.job("lab/nights/" + made.state["slug"], argv, state="running" if self.lives else "failed")
        return os.path.basename(path).removesuffix(".json")

    def due(self) -> tuple:
        self.started.clear()
        os.environ.pop(powerlog.ENV_FLAG, None)
        code_, out, err = self.cli("night", "--due")
        self.assertEqual((code_, err), (0, ""))
        return [name for name, _, _ in self.started], out

    def nights(self) -> list:
        return [(doc["id"], doc["state"]) for _, doc in nightwork.every()]

    def test_the_daily_line_makes_a_night_only_when_it_is_due(self):
        for change in (lambda: setattr(self, "time", START.replace(hour=15)), lambda: setattr(self, "time", START) or self.upgrade("running")):
            change()
            self.assertEqual((self.due(), self.nights()), (([], ""), []))
        self.upgrade("asks")
        with pause.only_one():
            self.assertEqual((self.due(), self.nights()), (([], ""), []))
        self.assertEqual((self.due()[0], self.started), (["n1"], [("n1", ["night-run", "n1"], None)]))
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts", "overgear-continue.service"), encoding="utf-8") as stream:
            lines = [line.split("/scripts/")[1].strip() for line in stream if line.startswith("ExecStart")]
        self.assertEqual((lines[0], lines[-1]), ("firemine-rescue", "overgear night --due"))

    def test_nothing_that_waits_makes_no_night(self):
        self.loop("nano")
        self.assertEqual((self.due(), self.nights()), (([], ""), []))

    def test_a_night_is_not_started_over_an_install(self):
        self.upgrade("running")
        self.assertEqual(self.cli("night")[0], 1)
        for state in ("asks", "waits"):
            self.upgrade(state)
            with self.subTest(state):
                self.assertEqual((self.cli("night")[0], len(self.started)), (0, 1))
                self.started.clear()

    def test_an_install_that_began_while_the_night_was_made_ends_it(self):
        self.cli("night")
        self.upgrade("running")
        doc = self.goes_on(nightwork.Night.open("n1"))
        self.assertEqual((self.hands.ran, doc["state"], doc["why"]), ([], "stopped", "c'è un modello da installare"))

    def test_every_refusal_of_the_button_ends_in_italian(self):
        def press() -> str:
            with mock.patch.dict(os.environ, {cli.PRESS_LOG: "/x.log"}):
                code_, out, err = self.cli("--after-power-off", "night")
            os.environ.pop(powerlog.ENV_FLAG, None)
            self.assertEqual((code_, self.started), (1, []))
            self.assertRegex(err, r"^overgear: [^\n]+; [^\n]+\n|^overgear: \S+ is running: a night starts when nothing else does\n")
            return err.splitlines()[-1]

        self.upgrade("running")
        self.assertEqual(press(), "Sto già installando un modello: prima finisco quello.")
        self.upgrade("done")
        paused = self.write("lab", "PAUSED.json", holds={"at": "2026-12-23T01:00:00+01:00", "works": [{"dossier": "x", "argv": ["y"]}], "batches": [], "upgrades": []})
        self.assertEqual(press(), "overgear è fermo: premi prima Continua.")
        os.unlink(paused)
        for kind, dossier in (("series", "nano"), ("night-run", "lab/nights/n7")):
            path = self.job(dossier, [kind], state="running", pid=os.getppid(), pid_start=gate.start_ticks(os.getppid()))
            self.assertEqual(press(), "overgear sta già lavorando: premi Ferma, oppure aspetta che finisca.")
            os.unlink(path)
        self.lacking.append({"name": "il limite"})
        self.assertEqual(press(), "Il limite manca.")
        self.lacking.clear()
        self.job("lab/brains/r1", ["brain-run", "r1"], state="running")  # the daily service may have started it a moment ago
        self.job("lab/mend", ["mend", "--here"], state="running")
        self.assertEqual((self.cli("night")[0], len(self.started)), (0, 1))

    def test_a_work_that_never_starts_again_keeps_no_night_out(self):
        self.write("lab", "PAUSED.json", holds={"at": "2026-12-23T01:00:00+01:00", "resumed": "2026-12-23T01:10:00+01:00", "works": [{"dossier": "x", "argv": ["y"]}], "batches": [], "upgrades": []})
        self.assertEqual(self.due()[0], ["n1"])

    def test_the_executor_starts_none(self):
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            for argv in (("night",), ("night", "--due"), ("night", "--undo", "n1", "1")):
                self.assertEqual(self.cli(*argv)[0], 1)
        self.assertEqual(self.started, [])

    def test_one_night_in_twenty_hours(self):
        self.assertEqual(self.due()[0], ["n1"])
        nightwork.Night.open("n1").write({**nightwork.Night.open("n1").read(), "state": "done"})
        self.time = START + timedelta(hours=2)
        self.assertEqual(self.due()[0], [])
        self.time = START + timedelta(hours=24)
        self.assertEqual(self.due()[0], ["n2"])

    def test_between_one_and_five_or_in_his_hours(self):
        hours = [hour for hour in range(24) if night.due(self.config, START.replace(hour=hour))]
        self.config["overgear"]["window"] = {"start": "22:00", "end": "01:00"}
        self.assertEqual((hours, [hour for hour in range(24) if night.due(self.config, START.replace(hour=hour))]), ([1, 2, 3, 4], [0, 22, 23]))

    def test_a_window_in_the_day_has_its_night(self):
        self.config["overgear"]["window"] = {"start": "09:00", "end": "13:00"}
        self.assertEqual((self.due()[0], self.hands.timers), ([], ["23/12 09:00"]))
        self.time = START.replace(hour=9)
        self.assertEqual((self.due()[0], self.hands.timers), (["n1"], ["23/12 09:00"]))
        self.hands.timers.clear()
        for window in ({"start": "01:00", "end": "06:00"}, None):
            self.config["overgear"] = {"window": window} if window else {}
            self.time += timedelta(hours=17)
            self.due()
        self.assertEqual(self.hands.timers, [])

    def test_the_timer_is_asked_of_systemd_as_one_word_each(self):
        with mock.patch.object(night.subprocess, "run") as ran:
            super(FakeHands, self.hands).timer(START)
        self.assertEqual(ran.call_args.args[0], ["systemd-run", "--user", "--unit", "overgear-night-due", "-p", "KillMode=process", "--on-calendar", "2026-12-23 02:00:00", os.path.join(self.repo, "scripts", "overgear"), "night", "--due"])

    def test_a_night_that_was_cut_goes_on_or_is_closed(self):
        self.assertEqual(self.due()[0], ["n1"])  # and its job is gone
        made = nightwork.Night.open("n1")
        made.write({**made.read(), "spent_s": 6000.0, "steps": [{"kind": "loop", "what": "nano", "key": "loop:nano", "says": "Il tentativo", "state": "running", "batch": None, "bump": None, "result": None, "reason": None, "faster": [], "undo": None, "undone": None, "ended": None}]})
        self.assertEqual((self.due()[0], self.nights()), (["n1"], [("n1", "running")]))
        doc = self.goes_on(made)
        self.assertEqual((self.hands.ran, [step["state"] for step in doc["steps"]]), (["improve nano --budget-minutes 140"], ["stopped", "done"]))
        made.write({**made.read(), "state": "running"})
        self.time = START.replace(hour=15)
        self.assertEqual((self.due()[0], self.nights()), ([], [("n1", "stopped")]))
        self.assertIn("Mi sono fermato prima della fine", self.page(made.read()))

    def test_a_night_after_a_power_off(self):
        held = os.path.join(nightwork.nights_root(), "HELD.json")
        self.pending = [{"id": "p1"}]
        self.repeated = ("p0", "p1")
        self.assertEqual((self.due()[0], read(held)["says"]), ([], "Il PC si è spento due volte in 24 ore: non lavoro più da solo finché non premi «Cerca più velocità adesso»."))
        self.repeated, self.lacking = None, None
        with mock.patch.object(upgrade, "missing_limits", return_value=None):
            self.assertEqual((self.due()[0], read(held)["says"]), ([], night.UNKNOWN))
        self.lacking = [{"name": "il limite"}]
        self.assertEqual(self.due()[0], [])
        self.lacking = []
        self.assertEqual((self.due()[0], self.started[0][2], os.path.exists(held)), (["n1"], "1", False))
        self.repeated = ("p0", "p1")
        self.started.clear()
        os.environ.pop(powerlog.ENV_FLAG)
        nightwork.Night.open("n1").write({**nightwork.Night.open("n1").read(), "state": "done"})
        self.assertEqual((self.cli("night")[0], self.started), (1, []))
        self.assertEqual((self.cli("--after-power-off", "night")[0], self.started[0][2]), (0, "1"))  # his press


class CarryHands(FakeHands):
    """The commands of `bump` do what they do, on the engine of the test; `fails` makes one of them end with an error, or cuts the night (`cut`) after it."""

    def __init__(self, case):
        super().__init__(case)
        self.fails, self.cut = None, None

    def command(self, argv, started=lambda pgid: None):
        argv = [str(word) for word in argv]
        self.ran.append(shlex.join(re.sub("^[0-9]+$", "N", word) for word in argv))
        if self.fails == argv[1]:
            return 1, "overgear: no"
        code_, text = getattr(self, "_" + argv[1])(argv)
        if self.cut == argv[1]:
            self.case.runner.asked = True
        return code_, text

    def _new(self, argv):
        self.case.assertEqual(argv[2:4], ["llama", "--carry"])
        self.case.notes.clear()
        bump.new(argv[2], note=self.case.notes.append, carry=argv[4])
        return 0, "\n".join(self.case.notes)

    def _run(self, argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code_ = bump._cmd_bump_run(types.SimpleNamespace(id=argv[2], models=[], driver="local", budget_minutes=int(argv[4])))
        path = os.path.join(bumpfile.bump_dir(argv[2]), "jobs", "j1.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fsio.write_json(path, {"id": "j1", "argv": ["bump-run", argv[2]], "pgid": os.getpid(), "state": "done"})
        self.codes[path] = code_
        return 0, "job j1 started\nlog: %s.log\n" % path.removesuffix(".json")

    def _adopt(self, argv):
        self.case.adopt(argv[2])
        return 0, ""

    def _commit(self, argv):
        bumpadopt.commit(argv[2], repo=self.case.repo)
        return 0, ""


class CarryTest(bumpbase.CarryBase):
    """The change of a loop's job that measured faster: from the job to the engine, and back."""

    ITEM = ("carry", "c1", None)

    def setUp(self):
        super().setUp()
        self.persons, self.hands, self.told = set(), CarryHands(self), []
        for owner, name, value in ((improve, "speed_of", lambda name: None if name in self.persons or (code.load(name)["label"] or "").startswith("bump-") else {"campaign": "loop-1", "spec": {"model_id": "v"}}), (nightwork.Lab, "measurable", lambda lab, model: True), (nightwork.Lab, "speeds", lambda lab: {}),
                                   (brain, "passed", lambda config: []), (trees, "REPO_ROOT", self.repo), (night, "in_the_way", lambda config: None), (notice, "tell", lambda title, says, *rest: self.told.append(says)), (powerlog, "ACTIVE", False),
                                   (strangers, "for_a_person", lambda names: [])):
            patch = mock.patch.object(owner, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def waits(self) -> list:
        return [(item["kind"], item["what"], item.get("bump")) for item in night.waiting(self.config)]

    def works(self, minutes: int = 240) -> dict:
        """A night; its record."""
        self.hands.ran.clear()
        made = nightwork.make(minutes)
        self.runner = night.Runner(made, self.config, self.hands, note=lambda says: None)
        with contextlib.suppress(SystemExit):
            self.runner.run()
        return made.read()

    def pages(self, doc: dict) -> str:
        with open(os.path.join(nightwork.nights_root(), doc["id"], "NIGHT.md"), encoding="utf-8") as stream:
            return stream.read()

    def moves(self) -> None:
        """The engine is at another pin."""
        patch = mock.patch.object(trees, "pin", lambda family: "f" * 40)
        patch.start()
        self.addCleanup(patch.stop)

    def undoes(self, doc: dict) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.dict(os.environ, {cli.PRESS_LOG: "/x"}):
            code_ = cli.main(["night", "--undo", doc["id"], "1"])
        return code_, (out.getvalue() + err.getvalue()).splitlines()[-1]

    def test_a_faster_change_is_carried_before_the_next_batch(self):
        self.job()
        with mock.patch.object(nightwork, "_begun", lambda *args: iter([nightwork._item("batch", "b9", "b9", "V", lift=False)])):
            self.assertEqual(self.waits(), [self.ITEM, ("batch", "b9", None)])
        doc = self.works()
        self.assertEqual(self.hands.ran, ["bump new llama --carry c1", "bump run p1 --budget-minutes N", "bump adopt p1", "bump commit p1"])
        [step] = doc["steps"]
        self.assertEqual((step["state"], step["bump"], step["batch"], step["undo"], bumpfile.load("p1")["adopt"]["commit"] is None), ("done", "p1", None, ["bump", "p1"], False))
        page = self.pages(doc)
        self.assertIn("## Cosa è più veloce\n\nv: u2 105,5 tok/s, prima 100,5.\n", page)
        self.assertIn("- Il passaggio di v al motore più veloce: più veloce.\n", page)
        self.assertNotIn("riparat", page)
        self.assertEqual((self.told, self.waits()), (["Ho provato 1 cosa: 1 più veloce."], []))
        self.moves()
        self.assertEqual(self.waits(), [])  # it is a patch of the engine by now

    def test_a_faster_change_that_owes_a_check_is_not_carried(self):
        job = code.load(self.job())
        job["owed"] = ["backend-ops"]
        code.save(job)
        self.assertEqual(self.waits(), [])

    def test_a_carry_goes_on_from_the_step_that_is_left(self):
        self.job()
        left = ["bump run p1 --budget-minutes N", "bump adopt p1", "bump commit p1"]
        for cut, ran, waits in (("new", ["bump new llama --carry c1"], [("carry", "c1", "p1")]), ("run", left[:1], [("carry", "c1", "p1")])):
            self.hands.cut = cut
            self.assertEqual((self.works()["steps"][-1]["state"], self.hands.ran, self.waits()), ("stopped", ran, waits))
        self.hands.cut, self.hands.fails = None, "commit"
        self.assertEqual((self.works()["steps"][-1]["state"], self.hands.ran, self.waits()), ("failed", left, [("carry", "c1", "p1")]))
        self.hands.fails, self.hands.cut = None, "adopt"  # the commit is not left for later: an install that the night was stopped for would be refused beside the adoption
        self.assertEqual(self.works()["steps"][-1]["undo"], ["bump", "p1"])
        self.assertEqual((self.hands.ran, self.waits()), (left[2:], []))

    def test_a_stop_while_the_engine_is_replaced_waits_for_the_commit(self):
        self.job()
        self.hands.cut = "adopt"
        step = self.works()["steps"][-1]
        self.assertEqual((self.hands.ran[-1], step["state"], step["undo"]), ("bump commit p1", "done", ["bump", "p1"]))

    def not_faster(self, word: str, says: str) -> None:
        self.job()
        self.words = {"u2": word}
        doc = self.works()
        [step] = doc["steps"]
        self.assertEqual((self.hands.ran[-1], step["state"], step["result"], step["undo"], self.waits()), ("bump run p1 --budget-minutes N", "done", says, None, []))
        self.moves()
        self.assertEqual(self.waits(), [self.ITEM])

    def test_a_carry_that_was_not_faster_is_tried_again_only_on_another_pin(self):
        self.not_faster("no difference measured", "nessuna differenza misurata")

    def test_a_carry_that_was_slower_is_tried_again_only_on_another_pin(self):
        self.not_faster("slower", "più lento")

    def test_the_job_of_a_person_is_not_carried(self):
        self.persons.add(self.job())
        self.assertEqual(self.waits(), [])
        self.carry("c1")  # nor is what they began gone on with
        self.assertEqual(self.waits(), [])

    def test_what_is_no_proof_is_no_carry(self):
        self.job(words={"u2": "no difference measured"})
        self.assertEqual(self.waits(), [])

    def test_a_carry_on_an_engine_that_changed_since_is_begun_anew(self):
        self.carry(self.job())
        self.assertEqual(self.waits(), [("carry", "c1", "p1")])
        with open(os.path.join(self.patch_dir, "0009-of-a-person.patch"), "w", encoding="utf-8") as stream:
            stream.write("x")
        self.assertEqual(self.waits(), [self.ITEM])

    def test_a_pause_stops_a_carry_by_its_batch(self):
        """The one of the night's own is lifted; one of a person stays."""
        self.job()
        bump.new("llama", note=self.notes.append, carry="c1")
        batches = batch.batch_root()
        with mock.patch.object(pause, "_holder", lambda: "b2"), mock.patch.object(batch, "pause") as asked, mock.patch.object(upgrade, "_alive", lambda child: False), mock.patch.object(night.gate, "stop_leftover", lambda child, grace_s: "ended"):
            night._ended({"argv": ["bump-run", "p1", "--budget-minutes", "9"], "pgid": 1, "start_ticks": 1, "job": None})
        asked.assert_called_once_with("b2")
        self.assertTrue(os.path.isdir(batches))
        real = batch.run

        def stops(batch_id, config, note=print):
            fsio.write_json(os.path.join(batches, batch_id, "BATCH.json"), {**batch.Batch.open(batch_id).read(), "state": "paused"})
            batch.pause(batch_id)
        with mock.patch.object(batch, "run", stops):
            doc = self.works()
        self.assertEqual((doc["steps"][0]["state"], doc["steps"][0]["result"], self.waits()), ("done", nightpage.NOT_ENDED, []))  # the night was not stopped, so somebody else paused it
        nightwork.Night.open(doc["id"]).write({**doc, "steps": [{**doc["steps"][0], "state": "stopped"}]})
        self.assertEqual(self.waits(), [("carry", "c1", "p1")])
        with mock.patch.object(batch, "run", real):
            self.assertEqual(self.works()["steps"][0]["undo"], ["bump", "p1"])
        self.assertFalse(os.path.exists(os.path.join(batches, "b2", batch.PAUSE_FILE)))

    def test_a_press_takes_a_carry_back(self):
        self.job()
        first = self.works()
        second = self.carried(self.job(line=25, goal="Second change", patches=[self.a, self.b, self.c, self.CARRIED]))
        self.assertEqual((self.undoes(first), bumpfile.load("p1")["state"]), ((1, bumpadopt.LATER_CARRY), "adopted"))
        self.undo(second)
        self.assertEqual(self.undoes(first), (0, "Sono tornato al motore di prima: vale dal prossimo avvio del modello."))
        doc = nightwork.Night.open(first["id"]).read()
        self.assertTrue(doc["steps"][0]["undone"])
        self.assertRegex(self.pages(doc), r"v: u2 105,5 tok/s, prima 100,5\. L'ho tolto il \d\d/\d\d\.")
        self.assertEqual((self.undoes(first), self.subjects()[0]), ((1, "Non c'è niente da togliere."), "build(llama): without %s again (overgear bump p1 undone)" % self.CARRIED[:-6]))
        self.assertNotIn(self.CARRIED, os.listdir(self.patch_dir))
        self.assertEqual(self.waits(), [])  # he took it back: it does not come again by itself
        self.moves()
        self.assertEqual(self.waits(), [])


class UndoTest(NightBase):
    """The way back."""

    def landed(self) -> tuple:
        name = self.clue()
        doc = self.night()
        return name, doc, str(len(doc["steps"]))

    def test_a_press_takes_a_repair_back(self):
        name, doc, step = self.landed()
        before = self.head()
        path = self.job("nano", ["series"], state="running")
        code_, _, err = self.cli("night", "--undo", doc["id"], step)
        self.assertEqual((code_, self.head()), (1, before))
        self.assertIn("nano is running", err)
        os.unlink(path)
        self.time += timedelta(days=1)
        code_, out, err = self.cli("night", "--undo", doc["id"], step)
        self.assertEqual((code_, out.splitlines()[-1], err), (0, "Ho tolto la riparazione: vale dal prossimo riavvio del PC.", ""))
        with open(os.path.join(self.repo, "firemine", "matrix.py"), encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "wrong\n")
        doc = nightwork.Night.open(doc["id"]).read()
        self.assertTrue(doc["steps"][-1]["undone"])
        self.assertIn("- Corregge il conto della memoria della scheda. Vale dal prossimo riavvio del PC. L'ho tolta il 24/12.\n", self.page(doc))
        self.assertEqual(nightwork.for_a_person(self.config), [ERROR_IT + " La correzione è stata tolta."])
        for words in ((doc["id"], step), (doc["id"], "99"), (doc["id"], "0"), (doc["id"], "x"), ("n99", "1"), (doc["id"], "1"), ("../n1", "1")):
            with self.subTest(words), mock.patch.dict(os.environ, {cli.PRESS_LOG: "/x"}):
                code_, out, err = self.cli("night", "--undo", *words)
                self.assertEqual((code_, out, err.splitlines()[-1]), (1, "", "Non c'è niente da togliere."))
        self.assertEqual(name, doc["steps"][-1]["what"])

    def test_what_can_be_taken_back_is_there_for_two_weeks(self):
        from firemine import overgear_link
        link = overgear_link.Link({"repo_root": self.repo, "state_dir": self.work}, lambda line: None, lambda: None, lambda model: True, lambda: [])
        link.root = self.root
        name, doc, step = self.landed()
        now = self.time.astimezone().timestamp()
        with mock.patch.object(overgear_link.time, "time", side_effect=lambda: now + self.days * 86400):
            self.days = 13
            self.assertEqual(link.state()["night"]["undo"], [{"night": doc["id"], "step": int(step), "says": doc["steps"][-1]["says"]}])
            self.assertEqual((link.state()["night"]["id"], link.state()["night"]["text"]), (doc["id"], self.page(doc)))
            self.days = 15
            self.assertEqual(link.state()["night"]["undo"], [])
        self.assertTrue(name)


if __name__ == "__main__":
    unittest.main()
