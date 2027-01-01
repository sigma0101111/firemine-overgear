"""Tests of `settle`: what the driver of a campaign decides at each step of its ten phases, by the written rules. What the runner of an upgrade does with it is in test_upgradephases.py.

`PhasesBase` is a campaign that goes through its phases on the fake machine of test_upgrade.py. The commands of overgear are the real ones and leave their real files (`PhasesHands`). What needs the card or hours is a
job, and a job is played when it is waited for, from the tables of the test: the refusals of a file, the speed of each engine, the gain of each arm of the screen, the words of each confirmation, the verdict of
the gate. The report of the profile, the engine's own check, the adoption and the bump are played too: they read the logs of an engine, or change the launcher that runs. No network, no engine, no detached job.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import functools
import hashlib
import itertools
import json
import os
import re
import shlex
import shutil
import types
import unittest
from unittest import mock

from firemine import matrix, supervisor
from overgear import (adopt, arms, campaign, changes, choose, cli, duel, enginecheck, find, fsio, gate, improve, jobs, knobs, launcher, ncnumerics, numerics, paths, phases, powerlog, profile, quality, screen, series, settle, stats,
                      trees, upgrade, upgrademeasure, variants)

from . import test_choose
from .test_upgrade import REAL_PHASES, FakeHands, UpgradeBase, slurp, write_model

MILLION, HALF = 1048576, 524288
NOON, LATER = "2026-12-22T12:00:00+01:00", "2126-12-22T12:00:00+01:00"  # before a person's word of now, and after it
ROOTED = ("intake", "baseline", "profile", "screen", "confirm", "numerics")  # the commands that read the machine: `--root` is where the tests keep theirs
STUCK = "launcher answered 503 card_stuck: %s" % supervisor.CARD_STUCK
NO, NOT_RUN = stats.NO_DIFFERENCE, "not evaluated (arm base2 failed)"
FASTER, SAME, SLOWER = {"u2": (stats.FASTER, 5.0), "u5": (NO, 1.0)}, {"u2": (NO, 1.0), "u5": (NO, 1.0)}, {"u2": (stats.SLOWER, -5.0), "u5": (NO, 1.0)}


def read(*names: str):
    with open(os.path.join(*names), encoding="utf-8") as stream:
        return json.load(stream)


def cure(kind: str, **change) -> dict:
    """An entry of the plan of a round of `improve`, as IMPROVE.json has it: a change that was better when it was tried. `kind` is what it does to the answers: `drafts` (the target verifies every one), `bitwise`, `rounding`."""
    change = {"options": {}, "extra_args": [], "env": {}, "ladder": None, "patches": [], "variant": None, "says": None, **change}
    values = change["ladder"]["values"] if change["ladder"] else [None]
    return {"id": "arm " + " ".join(changes.words(change)), "kind": "arm", "state": "tried", "change": change, "tries": [{"value": value, "says": "better"} for value in values], "best": len(values) - 1,
            "cure": {"kind": "arm", "exact": "rounding" if kind == "drafts" else kind, "numerics": knobs.DRAFTS_VERIFIED if kind == "drafts" else "kl"}}


def fake_sha(path: str) -> str:
    """What the tests say that the sha256 of a file is: of its name, because the files are sparse and of many GB."""
    return hashlib.sha256(os.path.realpath(path).encode()).hexdigest()


class PhasesHands(FakeHands):
    """The hands of a runner that drives a campaign: a command runs in this process on the tree of the fake machine, and a job is played by the test when it is waited for."""

    def __init__(self, test: PhasesBase):
        super().__init__()
        self.test = test

    def real(self, argv: list) -> tuple:
        return super().real([*argv, "--root", self.test.root] if argv[0] in ROOTED else argv)

    def wait(self, dossier, job_id: str) -> int:
        self.waited.append((dossier.state["slug"], job_id))
        return self.test.play_job(dossier, job_id)


class PhasesBase(UpgradeBase):
    """The tables of a campaign, and what plays its jobs from them. Without a word of a test: 4 refusals in 100, `llama-vulkan` the faster of the two engines that run the file, a screen with no faster arm, every
    confirmation faster on `u2`, every gate passed."""

    def setUp(self):
        super().setUp()
        self.hands = PhasesHands(self)
        self.hands.plays.update({"duel": self.play_duel, "duel-run": self.play_duel_run, "drafters-vocab": self.play_vocab, "profile-report": self.play_profile_report, "ncnumerics": self.play_ncnumerics,
                                 "adopt": self.play_adopt})
        self.refusals = {}  # of a file, by its quantization
        self.speeds, self.disturbed, self.failed = {"llama-vulkan": (75.1, 120.0), "llama-hip": (60.0, 90.0)}, set(), {}  # tok/s of `u2` and `u5` for each engine of the baseline
        self.away = set()  # the engines of the baseline that had memory off a card with room for it
        self.moves = {}  # of the screen: `{arm: {workload: gain in percent}}`
        self.confirms = {}  # of an A-B-B-A: `{its name: {workload: (word, gain in percent)}}`
        self.gate = {}  # `{arm: whether it passes}`
        self.record = {"passed": True}  # what the engine's own check of strata-nemochonk writes that `own_record` does not
        self.ends = {}  # how the next jobs of a command end in place of their work: `{its first word: [(exit code, log), ...]}`
        self.busy = 0  # how many times his chat has started an engine when `adopt` begins
        self.stops = []  # how many commands had run each time that the upgrade took the launcher's card, which stops its engine
        for patch in (mock.patch.object(upgrade.Runner, "_phases", REAL_PHASES), mock.patch.object(jobs, "submit", self.submit), mock.patch.object(phases, "hash_files", self.hash_files),
                      mock.patch.object(quality, "load_prompts", return_value=["say it"] * quality.PROMPT_COUNT), mock.patch.object(enginecheck, "_pull_requests", return_value={}),
                      mock.patch.object(enginecheck, "_open_bugs", return_value=None),
                      mock.patch.object(launcher, "reservation", self.reserved),
                      mock.patch.object(settle.prompt_steps, "needed", return_value=False),  # the larger steps of a prompt are measured by real starts: `test_the_steps_of_a_prompt_are_measured_before_the_screen`
                      mock.patch.object(upgrademeasure, "searches", return_value=False),  # an engine that the loop cannot work on: the search is test_upgrademeasure.py's
                      mock.patch.object(matrix, "MTP_VOCAB_DIR", os.path.join(self.repo, "vocab")),
                      mock.patch.object(cli, "build_parser", functools.cache(cli.build_parser))):  # made for each of the twenty commands of a campaign, it is most of the time of a test
            patch.start()
            self.addCleanup(patch.stop)

    # ---- what the machine would do

    @contextlib.contextmanager
    def reserved(self, base_url: str, by: str, reason: str, **more):
        """The launcher's card for as long as the body runs: the engine of his chat is stopped before that."""
        self.stops.append(len(self.hands.ran))
        self.given_back()
        more["note"](launcher.RESERVED)
        yield launcher.Hold("r1")

    def given_back(self) -> None:
        """What the engine of his chat gives back when it stops: nothing, on a machine that has room beside it."""

    def hash_files(self, files: list, note=print) -> list:
        return [{"path": path, "size": os.stat(path).st_size, "mtime_ns": os.stat(path).st_mtime_ns, "sha256": fake_sha(path)} for path in files]

    def submit(self, made, argv: list) -> str:
        """The file of a job that runs, in this process: `PhasesHands.wait` plays it."""
        path = self.job(made.dir, [str(word) for word in argv], state="running", pid=os.getpid(), pid_start=gate.start_ticks(os.getpid()), exit_code=None, finished=None)
        job_id = os.path.basename(path).removesuffix(".json")
        made.add_job(job_id)
        return job_id

    def play_job(self, dossier, job_id: str) -> int:
        path = os.path.join(dossier.dir, "jobs", job_id + ".json")
        job = read(path)
        if job["state"] == "running":
            ends = self.ends.get(job["argv"][0])
            code, log = ends.pop(0) if ends else (self.played(job["argv"]), "")
            fsio.write_text(job["log"], log)
            fsio.write_json(path, {**job, "state": "failed" if code else "done", "exit_code": code, "finished": "2026-12-22T11:00:00+01:00"})
            return code
        return job["exit_code"]

    def played(self, argv: list) -> int:
        """Do the work of a job; its exit code."""
        made = campaign.Campaign.open(paths.campaign_root(), argv[2] if argv[0] == "series" else argv[1])
        if argv[0] == "refusals-run":
            self.count(made, self.refusals.get(made.state["invariants"]["quant"], 4))
        elif argv[0] == "drafters-vocab-run":
            os.makedirs(matrix.MTP_VOCAB_DIR, exist_ok=True)
            fsio.write_text(os.path.join(matrix.MTP_VOCAB_DIR, read(made.dir, "drafters", "DRAFTERS.json")["mtp"]["vocab_name"]), "1\n")
        elif argv[0] == "series":
            return self.measured(made, argv[3])
        elif argv[0] == "numerics-run":
            return self.judged(made, argv[argv.index("--name") + 1] if "--name" in argv else "numerics")
        elif argv[0] == "ncnumerics-run":
            fsio.write_json(ncnumerics.record_path(made.dir), {**dict.fromkeys(ncnumerics.RECORD_KEYS), **self.own_record(made), **self.record})
            return 0 if self.record["passed"] else numerics.NOT_PASSED_CODE
        else:
            raise AssertionError("nobody plays the job %s" % argv)
        return 0

    def own_record(self, made) -> dict:
        """The record of strata-nemochonk's own check for the arm of its plan, which passed, with all that `ncnumerics.require` looks at: the engine and the command line of now, the files of a reference, enough rows."""
        directory, files, counted = os.path.join(made.dir, "engine-numerics"), {}, ncnumerics.limits()["min_counted"]
        for name in (numerics.IDS_FILE, numerics.REF_FILE, ncnumerics.LONG_FILE):
            fsio.write_text(os.path.join(directory, name), name)
            files[name] = ncnumerics._sha256_of(os.path.join(directory, name))
        arm = arms.ArmSpec(**read(directory, "PLAN.json")["arm"], workloads=[])
        return {"engine": ncnumerics.ENGINE, "version": ncnumerics.RECORD_VERSION, "made": "2026-12-22T12:00:00+01:00", "trial": False, "trial_reasons": [], "why": [], "model": made.state["invariants"]["files"],
                "binary": {"sha256": ncnumerics.engine_identity(self.launcher_config)}, "limits": ncnumerics.limits(), "rules": ncnumerics.judged_rules(), "options": ncnumerics.arm_options(self.launcher_config, arm),
                "engine_argv": ncnumerics.start_argv({}), "reference": {"kv_type": None, "ids_sha256": files[numerics.IDS_FILE], "rows_sha256": files[numerics.REF_FILE]}, "positions": {"of_prompts": 12},
                "figures": {**{path: {"engine": {"mean": 0.00907, "top1": 95.1}, "floor": {"mean": 0.01026}} for path in ncnumerics.PATHS}, "counted": counted},
                "long": {"class": "within", "ids_sha256": files[ncnumerics.LONG_FILE]}, "rows": [{"path": path, "counted": counted} for path in ncnumerics.PATHS]}

    def count(self, made, refusals: int, judge: str = quality.JUDGE) -> None:
        answers = [{"prompt_index": number, "refusal": number < refusals, "caution": False, "judged": "x", "judged_on": "answer", "max_tokens": 512} for number in range(100)]
        os.makedirs(quality.quality_dir(made), exist_ok=True)
        fsio.write_json(quality.refusals_file(made), {"written": "2026-12-22T11:00:00+01:00", "prompts_sha256": quality.PROMPTS_SHA256, "model_id": "m", "judge": judge, "prompts": 100, "refusals": refusals,
                                                      "cautions": 0, "asked_again": 0, "asked_long": 0, "answers": answers})

    def measured(self, made, sid: str) -> int:
        """RESULT.json of a series from the tables of the test, and the exit code of its job."""
        plan = read(made.dir, "series", sid, "SERIES.json")
        found = {arm["name"]: {"failed": self.failed.get(arm["name"]), "disturbed": arm["name"] in self.disturbed, "off_card": "not all on the card, which had room for it: ..." if arm["name"] in self.away else None,
                               "summary": {}, "prompt_reading": {}} for arm in plan["arms"]}
        compare = []
        if sid == "baseline":
            for name, arm in found.items():
                arm["summary"] = {cell: {"n": 10, "median": speed} for cell, speed in zip(("u2", "u5"), self.speeds[name])}
        for entry in plan["compare"]:
            new = entry["new"][0]
            if sid.startswith("screen"):
                moved = {cell: self.moves.get(new, {}).get(cell, 0.0) for cell in entry["workloads"]}
                cells = {cell: (stats.FASTER if gain > 3 else stats.SLOWER if gain < -3 else NO, gain) for cell, gain in moved.items()}
            else:
                cells = self.confirms.get(sid, FASTER)
            compare.append({cell: {"word": word, "old": {name: {"n": 10, "median": 75.1} for name in entry["old"]}, "new": {name: {"n": 10, "median": 75.1 * (1 + gain / 100)} for name in entry["new"]}}
                            for cell, (word, gain) in cells.items()})
        fsio.write_json(os.path.join(made.dir, "series", sid, "progress.json"), {"finished": list(found), "timing": {}, "disturbed": {}, "running": None})
        fsio.write_json(os.path.join(made.dir, "series", sid, "RESULT.json"), {"sid": sid, "kind": plan["kind"], "arms": found, "compare": compare})
        return series.NOT_EVALUATED_CODE if any(cell["word"].startswith("not evaluated") for entry in compare for cell in entry.values()) else 0

    def judged(self, made, where: str) -> int:
        """NUMERICS.json: what `numerics-run` writes, with the arms of its plan."""
        plan, base, found = read(made.dir, where, "PLAN.json"), {"mean": 0.0113, "top1": 98.5}, {}
        limits = os.path.join(made.dir, where, "RULES.json")
        for name in [arm["name"] for arm in plan["arms"]]:
            passes = self.gate.get(name, True)
            found[name] = {"pass": passes, "ratio": 1.02 if passes else 2.65, "top1_points": -0.1, "reasons": [] if passes else ["mean KL20 is 2.65 times the base's"], "arm": {"mean": 0.0115, "top1": 98.4}, "base": base}
        fsio.write_json(os.path.join(made.dir, where, "NUMERICS.json"), {"base_name": plan["base"]["name"], "floor": 0.0001, "limits_changed": numerics.limits_changed(read(limits)) if os.path.isfile(limits) else None,
                                                                         "base": base, "arms": found})
        return 0 if all(arm["pass"] for arm in found.values()) else numerics.NOT_PASSED_CODE

    # ---- the commands that are played

    def play_duel_run(self, argv: list) -> tuple:
        """The report of a duel whole, as `quality` reads it."""
        super().play_duel_run(argv)
        directory = os.path.join(duel.duel_root(), argv[-1])
        plan, doc = read(directory, "PLAN.json"), read(directory, "DUEL.json")
        paths_, reference = {entry["label"]: entry["path"] for entry in plan["candidates"]}, plan["reference"]["path"]
        doc["reference"] = {"path": reference, "size": os.path.getsize(reference), "parts": self.hash_files([reference])}
        doc["thinking"].update(unfinished=[], unanswered=[], closed_here=[], thought_tokens_max=1024)
        for label, entry in doc["candidates"].items():
            entry["all"].update(top1=98.5, flips=0.2, target_lp_change=-0.01, outside_mass=0.001, ref_outside_mass=0.001)
            entry.update(parts=self.hash_files([paths_[label]]), mean_interval=[entry["all"]["mean"] * 0.9, entry["all"]["mean"] * 1.1])
        fsio.write_json(os.path.join(directory, "DUEL.json"), doc)
        return 0, ""

    def play_vocab(self, argv: list) -> tuple:
        """`drafters-vocab` without its look at the tools of the llama.cpp that is built here."""
        return 0, "next: scripts/overgear wait %s %s\n" % (argv[1], self.submit(campaign.Campaign.open(paths.campaign_root(), argv[1]), ["drafters-vocab-run", argv[1]]))

    def play_profile_report(self, argv: list) -> tuple:
        made = campaign.Campaign.open(paths.campaign_root(), argv[1])
        engine = read(made.dir, "series", "profile", "SERIES.json")["arms"][0]["engine"]
        os.makedirs(os.path.join(made.dir, "profile"), exist_ok=True)
        top = [{"name": name, "count": 1, "total_us": 6920.0 * share, "share": share} for name, share in (("MUL_MAT_VEC q8_0 m=9216", 0.2728), ("MUL_MAT_ADD", 0.1429), ("RMS_NORM_MUL", 0.1345), ("CONCAT", 0.1))]
        fsio.write_json(os.path.join(made.dir, "profile", "PROFILE.json"), {"arm": "base", "engine": engine, "llama": {"decode": {"nodes": 677, "total_us": 6920.0, "top": top}, "warnings": []}, "speed_note": ""})
        return 0, ""

    def play_ncnumerics(self, argv: list) -> tuple:
        args = cli.build_parser().parse_args(argv)
        made = campaign.Campaign.open(paths.campaign_root(), args.slug)
        try:  # what the real one asks before it plans
            numerics.check_tool(ncnumerics.reference_engine(self.launcher_config, "nemochonk"))
        except numerics.NumericsError as why:
            return 1, "overgear: %s\n" % why
        made.start_phase("numerics")
        os.makedirs(os.path.join(made.dir, "engine-numerics"), exist_ok=True)
        fsio.write_json(os.path.join(made.dir, "engine-numerics", "PLAN.json"), {"arm": read(args.arm)})
        if args.again:
            os.unlink(ncnumerics.record_path(made.dir))
            made.report_made("numerics")
            made.journal("ncnumerics-again", args.again + "\nthe check is made again")
        return 0, "next: scripts/overgear wait %s %s\n" % (args.slug, self.submit(made, ["ncnumerics-run", args.slug]))

    def play_adopt(self, argv: list) -> tuple:
        """`adopt`: refused while an engine runs at the launcher; else its report and its own decision."""
        args = cli.build_parser().parse_args(argv)
        made, arm = campaign.Campaign.open(paths.campaign_root(), args.slug), read(args.arm)
        made.start_phase("adopt")
        if self.busy:
            self.busy -= 1
            return 1, "overgear: %s http://127.0.0.1:1 (its log ...): stop it\n" % settle.BUSY
        try:  # what the real one refuses of an arm and of what the numerics say of it
            spec = adopt._arm(args.arm, read(made.dir, "intake.json")["model"].get("id", arm["model_id"]))
            start = ncnumerics.start_arm(self.launcher_config, spec)
            if spec.engine == ncnumerics.ENGINE:
                ncnumerics.require(made, self.launcher_config, start, root=self.root)
            else:
                adopt._numerics_text(made, spec, adopt._plan_start(start, self.launcher_config, self.root, made.state["invariants"]))
        except (adopt.AdoptError, ncnumerics.NcNumericsError) as why:
            return 1, "overgear: %s\n" % why
        os.makedirs(os.path.join(made.dir, "adopt"), exist_ok=True)
        calibration = {"choice": arm["engine"], "quick": {"median": 77.0}, "engines": [{"engine": arm["engine"], "state": "measured", "decode_tok_s": 77.0}]}
        fsio.write_json(os.path.join(made.dir, "adopt", "ADOPT.json"), {"arm": {"file": args.arm, **{key: arm[key] for key in ("name", "model_id", "engine", "options", "config_patch")}}, "start": {key: arm[key] for key in ("engine", "options", "config_patch")},
                                                                        "calibration": calibration, "commit": "c" * 40})
        made.decide("adopt", "adopted %s (%s) for m: u2 78.9 tok/s, commit %s" % (arm["name"], arm["engine"], "c" * 40))
        return 0, "next: %s\n" % made.next_step()

    def no_tool(self) -> None:
        """The program that scores the answers is not there until its script has run."""
        missing = [True]

        def check(engine):
            if missing:
                raise numerics.NumericsError("/ref_tool is missing")
            return "/ref_tool"

        self.hands.plays["scripts/build-ref-tool.sh"] = lambda argv: (missing.clear(), (0, ""))[1]
        patch = mock.patch.object(numerics, "check_tool", check)
        patch.start()
        self.addCleanup(patch.stop)

    # ---- the campaign

    def taken(self, name: str = "Test-Model-7B-abliterated-Q4_K_M.gguf", context: int = MILLION, moe: bool = False, **more) -> upgrade.Upgrade:
        """An upgrade that takes up the campaign `mine`, new, of a file that a finished duel has scored: with `moe` a mixture of experts that the card has no room for. `more` goes in the header of the file."""
        for place in (os.path.join(paths.campaign_root(), "mine"), os.path.join(duel.duel_root(), "theirs")):
            shutil.rmtree(place, ignore_errors=True)
        self.hands.ran.clear()
        self.file = write_model(os.path.join(self.work, name), 40 if moe else 17, moe=moe, **more)
        self.mine = campaign.Campaign.create(paths.campaign_root(), self.file, "Q4_K_M", context, "mine")
        self.play_duel(["duel", "--reference=" + write_model(os.path.join(self.work, "Test-Model-7B-Q8_0.gguf"), 60 if moe else 30, moe=moe), "--candidate=Q4_K_M=" + self.file, "--", "theirs"])
        return self.made(None, campaign="mine")

    def after(self, phase: str, do) -> None:
        """Let `do` happen as soon as a phase of the campaign was closed: what a driver does there, or what changes on the machine."""
        def closes(argv):
            code = self.hands.real(argv)
            if argv[2] == phase:
                do()
            return code

        self.hands.plays.update({"decide": closes, "skip": closes})

    def files(self, *names: str) -> list[str]:
        """The files of the arms of a driver, which are those of the campaign."""
        return [os.path.join(self.mine.dir, "arms-input", name + ".json") for name in names]

    def write_arm(self, name: str, over: str, change: dict, called: str | None = None) -> None:
        """The file of an arm of a driver's: the arm of the file `over` with a change, which is called as its file is, or `called`."""
        source, path = self.files(over, name)
        fsio.write_json(path, {**read(source), "name": called or name, **change})

    def compare(self, sid: str, old: str, new: str, change: dict) -> None:
        """A driver compares his arm `new`, which is the arm `old` with a change, in the phase `confirm`."""
        self.write_arm(new, old, change)
        self.hands.real(["confirm", "mine", sid, *(word for side in zip(("--old", "--new"), self.files(old, new)) for word in side), "--workloads", "w1,u2,u5,w4"])
        self.play_job(self.mine, self.mine.running_job())

    def compare_later(self, sid: str, old: str, new: str, change: dict, ended: str) -> None:
        """A comparison that he makes when `confirm` is closed, and that ended then."""
        self.write_arm(new, old, change)
        self.hands.real(["series", "new", "mine", sid, "--abba", *self.files(old, new), "--workloads", "u2,u5"])
        self.measured(self.mine, sid)
        os.utime(os.path.join(self.mine.dir, "series", sid, "RESULT.json"), (datetime.datetime.fromisoformat(ended).timestamp(),) * 2)

    def judge(self, base: str, arm: str, name: str = "numerics", *rules: str) -> None:
        """A driver's gate of two of his arms: the phase itself, or the measurement `name` of its own, with limits of his when there are `rules`."""
        self.hands.real(["numerics", "mine", *(word for side in zip(("--base", "--arm"), self.files(base, arm)) for word in side), "--name", name, *itertools.chain(*(("--rule", rule) for rule in rules))])
        self.play_job(self.mine, self.mine.running_job())

    def close(self, phase: str, how: str = "skip") -> None:
        """A driver closes a phase in words of his own."""
        self.hands.real([how, "mine", phase, "the driver: it is as I want it"])

    def loop(self, ended: str, *rounds: tuple) -> None:
        """A loop of `improve` that ended then, with the arms that a gate of his can be of as files: its start (`start`), the winner of each round (`r1`, ...) and the arm that it stands at (`whole`)."""
        self.improve(*rounds, ended=ended)
        doc = read(self.mine.dir, "improve", "IMPROVE.json")
        for name, arm in {"start": doc["start"]["arm"], "whole": doc["base"]["arm"], **{"r%d" % turn["n"]: turn["winner"]["arm"] for turn in doc["rounds"] if turn["winner"]}}.items():
            fsio.write_json(self.files(name)[0], {key: value for key, value in arm.items() if key != "workloads"})

    def left(self, *steps: tuple) -> dict:
        """The record of an upgrade that goes on from what a driver did when it had decided the screen: `steps` are what he did, each `(the method, its arguments)`."""
        made = self.taken()
        self.after("screen", lambda: [do(*args) for do, *args in steps])
        return self.go(made)

    def journal(self, doc: dict) -> str:
        """What the upgrade wrote for whoever looks for the cause of a question."""
        return slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md"))

    def driven(self, *compared: tuple) -> upgrade.Upgrade:
        """An upgrade that finds what a driver compared in `confirm`, each `(the series, the change)`: his arm `own` is the base with the first change, `both` is `own` with the second one too."""
        made = self.taken()
        self.after("screen", lambda: [self.compare(sid, old, new, change) for (sid, change), old, new in zip(compared, ("base", "own"), ("own", "both"))])
        return made

    def improve(self, *rounds: tuple, since: int = 0, back: int = 0, start: dict | None = None, ended: str = "2026-12-22T09:00:00+01:00", **changed) -> None:
        """IMPROVE.json of a loop that begins from the arm that `improve` begins from now (or from `start`), as the real ones are: each round `(what the proof of its winner says, the changes that won it)`, each over the one
        before and `ended` then, and a last round that nothing won. After the first `since` rounds a person gave the loop that same start again (`improve --base`), and a later check of the base took the last `back`
        winners back.
        `changed` are the fields of the arm that the loop stands at that its rounds did not set."""
        begun, origin = improve.base_arm(campaign.Campaign.open(paths.campaign_root(), "mine"), self.launcher_config)
        begun = best = arms.ArmSpec(**{**dataclasses.asdict(begun), **(start or {})})
        found, bases = [], [begun]
        for number, (says, cures) in enumerate(rounds, 1):
            sid, best = "improve-r%d-best" % number, begun if number == since + 1 else best
            old, best = best, dataclasses.replace(functools.reduce(changes.with_change, [improve._laid(each, improve._best(each)["value"]) for each in cures], best), name=sid)
            classes = improve.Loop._sides({"plan": cures}, [each["id"] for each in cures], old, old)[2]
            proof = {"says": says, "name": ("%s-exact" if classes == ["bitwise"] else "numerics-%s") % sid if classes else None, "directory": None, "file": None, "sentence": "round %d was judged" % number, "classes": classes}
            ids = [each["id"] for each in cures]
            found.append({"n": number, "started": ended, "base": {"arm": dataclasses.asdict(old), "from": "x"}, "workloads": ["u2", "u5"], "plan": cures, "winner": {"arm": dataclasses.asdict(best), "sid": sid, "cures": ids},
                          "series": [{"sid": sid, "cures": ids, "outcome": "faster", "proof": proof}], "ended": ended})
            bases.append(best)
        kept = [each["winner"]["sid"] for each in found]
        last = {"n": len(found) + 1, "winner": None, "plan": [], "series": [], **({"base_checks": [{"winner": kept[-back], "outcome": "slower", "back": kept[-back:]}]} if back else {})}
        doc = {"schema": 1, "workloads": ["u2", "u5"], "engine": best.engine, "start": {"arm": {**dataclasses.asdict(begun), "name": "start"}, "from": origin}, "start_rounds": since,
               "base": {"arm": {**dataclasses.asdict(bases[-1 - back]), **changed}, "from": "x"}, "runs": [{"finished": True}], "rounds": [*found, last]}
        os.makedirs(os.path.join(self.mine.dir, "improve"), exist_ok=True)
        fsio.write_json(os.path.join(self.mine.dir, "improve", "IMPROVE.json"), doc)

    def ran(self, *names: str) -> list:
        """The commands of the campaign that ran, without its name, the texts of its decisions and the directory of its arms; of those named alone, when some are."""
        found = []
        for argv in self.hands.ran:
            if argv[0] in ("find", "fetch", "duel", "new"):
                continue
            words = [re.sub(r"^.*/arms-input/(.*)\.json$", r"\1", word) for word in argv if word not in ("mine", self.slug())]
            found.append(" ".join(words[:2] if words[0] in ("decide", "skip") else words))
        return [line for line in found if not names or line.split()[0] in names]

    def slug(self) -> str:
        return next((argv[1] for argv in reversed(self.hands.ran) if argv[0] == "intake"), "mine")

    def decided(self, phase: str, word: str = "decide") -> str:
        """The text of the last decision about a phase, or of its `skip`."""
        return next(argv[3] for argv in reversed(self.hands.ran) if argv[0] == word and argv[2] == phase)

    def arm(self, name: str, slug: str = "mine") -> dict:
        return read(paths.campaign_root(), slug, "arms-input", name + ".json")


ONE = ["intake", "decide intake", "refusals", "quality --duel theirs", "decide quality", "engines", "decide engines", "drafters", "decide drafters", "baseline", "decide baseline"]
TWO = ["profile --arm base", "profile-report", "decide profile", "screen --base base", "screen-report", "decide screen"]
CONFIRM = "--workloads w1,u2,u5,w4"


class DecisionTest(PhasesBase):
    def intake(self, changes: dict) -> None:
        """Let the intake say this of some engines: the real command, with `{engine: what is different in its row}`."""
        def play(argv):
            code, path = self.hands.real(argv), os.path.join(self.mine.dir, "intake.json")
            doc = read(path)
            for name, change in changes.items():
                doc["engines"][name].update(change)
            fsio.write_json(path, doc)
            return code

        self.hands.plays["intake"] = play

    def test_each_decision_holds_its_figures_and_is_in_the_plan(self):
        self.refusals = {"Q4_K_M": quality.REFUSALS_MAX}  # as many as the limit lets
        self.moves = {"xfer": {"u2": 5}, "kvq8": {"u2": 4}, "mmvq_off": {"u2": -6}}
        self.go(self.taken())
        plan = slurp(os.path.join(self.mine.dir, "PIANO.md"))
        figures = {"intake": ("1.048.576", "llama-vulkan e llama-hip", "Non sono per l'architettura llama: strata, "), "quality": ("rifiuta 10 richieste su 100 (limite 10)", "theirs", "98,5 %"),
                   "engines": ("llama-vulkan", "llama-hip"), "drafters": ("0 repository",), "baseline": ("llama-vulkan, 94,93 tok/s", "73,48 di llama-hip"),
                   "profile": ("MUL_MAT_VEC q8_0 m=9216 27,3 %", "MUL_MAT_ADD 14,3 %", "RMS_NORM_MUL 13,5 %"), "screen": ("xfer (+5,0 %)", "kvq8 (+4,0 %)", "più lenti: mmvq_off"),
                   "confirm": ("same: Si tiene: u2 più veloce, da 75,1 a 78,9 tok/s (+5,0 %)", "numbers: Si tiene", "avanti con numbers"),
                   "numerics": ("numbers contro same", "0,01150 contro 0,01130", "1,02 volte")}
        for phase, parts in figures.items():
            with self.subTest(phase):
                text = self.decided(phase)
                for part in parts:
                    self.assertIn(part, text)
                self.assertTrue(text.endswith(" (upgrade u1)"), text)
                self.assertEqual(plan.split("\n## %s\n" % phase)[1].split("\n## ")[0].strip(), "- " + text)
                self.assertEqual(campaign.Campaign.open(paths.campaign_root(), "mine").state["phases"][phase]["decision"], text)
        self.assertNotIn("CONCAT", self.decided("profile"))  # the fourth

    def test_no_survivor_adopts_the_baselines_arm(self):
        """As the campaign of the 4B ended (`skip` with "no survivor", twice, and the arm of the sweep)."""
        doc = self.go(self.taken())
        self.assertEqual(self.ran(), [*ONE, *TWO, "skip confirm", "skip numerics", "adopt --arm base"])
        self.assertEqual((self.decided("confirm", "skip"), self.decided("numerics", "skip")), ("no survivor (upgrade u1)",) * 2)
        base = self.arm("base")
        self.assertEqual((base["name"], base["engine"], base["options"], "workloads" in base), ("llama-vulkan", "llama-vulkan", {"max_context": MILLION}, False))
        self.assertIn("nessuna lo rende più veloce", self.said_of(doc, "screen"))

    def test_a_disturbed_arm_that_read_faster_is_measured_against_the_winner(self):
        """Muse's: left out in silence, the arm that ran beside a noise crowns the slower engine."""
        self.speeds["llama-hip"], self.disturbed = (90.0, 130.0), {"llama-hip"}
        for words, first in ((FASTER, "llama-hip"), (SLOWER, "llama-vulkan"), ({"u2": (stats.FASTER, 5.0), "u5": (NOT_RUN, 0.0)}, "llama-vulkan")):
            with self.subTest(first):
                self.confirms = {"baseline-again": words, "baseline-again-again": words}
                doc = self.go(self.taken())
                again = ["series new %s --abba llama-vulkan llama-hip --workloads u2,u5" % sid for sid in ("baseline-again", "baseline-again-again")[:1 + (words["u5"][0] == NOT_RUN)]]
                self.assertEqual([line for line in self.ran("series")], again)
                self.assertEqual((self.arm("base")["name"], self.arm("base")["engine"], self.arm("base")["options"]), (first, first, {"max_context": MILLION}))
                for part in ("llama-hip, 108,17 tok/s, è stato misurato con la macchina occupata", "u2 più lento" if words is SLOWER else "u2 più veloce", "Si parte da %s." % first):
                    self.assertIn(part, self.decided("baseline"))
                self.assertIn("baseline", [rule["what"] for rule in doc["rules"]])
                self.assertIn("con " + first, self.said_of(doc, "adopt"))  # and it stays the base of what follows

    def test_an_engine_whose_memory_was_off_a_card_with_room_is_measured_again_and_he_reads_why(self):
        self.speeds["llama-hip"], self.away = (90.0, 130.0), {"llama-hip"}
        self.confirms = {"baseline-again": FASTER}
        doc = self.go(self.taken())
        self.assertEqual(self.ran("series"), ["series new baseline-again --abba llama-vulkan llama-hip --workloads u2,u5"])
        self.assertIn("llama-hip, 108,17 tok/s, aveva una parte della memoria nella RAM invece che sulla scheda, dove c'era posto", self.decided("baseline"))
        self.assertEqual([rule["says"] for rule in doc["rules"] if rule["what"] == "baseline"],
                         ["llama-hip aveva una parte della memoria nella RAM invece che sulla scheda: l'ho misurato di nuovo contro llama-vulkan, e resta llama-hip."])

    def test_a_step_that_was_not_kept_gives_way_to_its_best(self):
        self.moves, self.confirms = {"kvq8": {"u2": 5}, "mmvq_off": {"u2": 4}}, {"numbers": SLOWER}
        self.go(self.taken())
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm numbers --old base --new numbers " + CONFIRM, "confirm numbers-best --old base --new numbers-best " + CONFIRM,
                                                                    "numerics --base base --arm numbers-best", "adopt --arm numbers-best"])
        both, best = self.arm("numbers")["config_patch"]["llama"]["llama-vulkan"], self.arm("numbers-best")["config_patch"]["llama"]["llama-vulkan"]
        self.assertEqual((sorted(both), sorted(best)), (["env", "kv_type"], ["kv_type"]))
        for part in ("numbers: Non si tiene: u2 più lento", "numbers-best: Si tiene"):
            self.assertIn(part, self.decided("confirm"))
        # neither: the baseline's arm
        self.confirms["numbers-best"] = SAME
        self.go(self.taken())
        self.assertEqual(self.ran("numerics", "adopt")[-1], "adopt --arm base")
        self.assertIn("avanti con llama-vulkan", self.decided("confirm"))
        self.assertEqual(self.decided("numerics", "skip"), "no survivor (upgrade u2)")

    def test_the_gated_step_and_the_numerics_are_over_the_arm_kept_before(self):
        self.moves = {"xfer": {"u2": 5}, "kvq8": {"u2": 4}}
        doc = self.go(self.taken())
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm same --old base --new same " + CONFIRM, "confirm numbers --old same --new numbers " + CONFIRM,
                                                                    "numerics --base same --arm numbers", "adopt --arm numbers"])
        env = {"GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "1"}
        self.assertEqual([self.arm(name)["config_patch"]["llama"]["llama-vulkan"] for name in ("same", "numbers")], [{"env": env}, {"env": env, "kv_type": "q8_0"}])
        self.assertEqual(self.said_of(doc, "confirm"), "Confermate: da 75,1 a 77,3 token al secondo (+3,0 %)")
        # a change that needs no gate is alone: nothing is judged
        self.moves = {"xfer": {"u2": 5}}
        self.go(self.taken())
        self.assertEqual(self.ran("numerics", "adopt")[-1], "adopt --arm same")
        self.assertIn("bitwise", self.decided("numerics", "skip"))
        # the first step is not kept: the gated one is over the baseline's
        self.moves, self.confirms = {"xfer": {"u2": 5}, "kvq8": {"u2": 4}}, {"same": SLOWER}
        self.go(self.taken())
        self.assertEqual(self.ran("confirm", "numerics", "adopt")[-3:], ["confirm numbers --old base --new numbers " + CONFIRM, "numerics --base base --arm numbers", "adopt --arm numbers"])

    def test_a_series_that_was_not_evaluated_is_made_once_more(self):
        self.moves, self.confirms = {"xfer": {"u2": 5}}, {"same": {"u2": (stats.FASTER, 5.0), "u5": (NOT_RUN, 0.0)}}
        self.go(self.taken())
        self.assertEqual(self.ran("confirm", "adopt"), ["confirm same --old base --new same " + CONFIRM, "confirm same-again --old base --new same " + CONFIRM, "adopt --arm same"])
        self.assertEqual(self.arm("same")["name"], "same")  # the name of the arm in the second series too, by which `adopt` finds its figures
        # not the second time either: it does not count as kept, and it is said
        self.confirms["same-again"] = self.confirms["same"]
        doc = self.go(self.taken())
        self.assertEqual(self.ran("confirm", "skip", "adopt"), ["confirm same --old base --new same " + CONFIRM, "confirm same-again --old base --new same " + CONFIRM, "skip numerics", "adopt --arm base"])
        self.assertIn("same-again: Senza verdetto", self.decided("confirm"))
        self.assertIn("confirm", [rule["what"] for rule in doc["rules"]])

    def test_exit_code_3_is_read_from_the_result(self):
        """A job that ends with it has done its work: a cell that the rule does not need was not evaluated, and the change is kept."""
        self.moves, self.confirms = {"xfer": {"u2": 5}}, {"same": {**FASTER, "w4": (NOT_RUN, 0.0)}}
        self.go(self.taken())
        self.assertEqual(self.ran("confirm", "adopt"), ["confirm same --old base --new same " + CONFIRM, "adopt --arm same"])
        self.assertIn("arm base2 failed", self.decided("confirm"))
        self.assertIn(series.NOT_EVALUATED_CODE, [read(self.mine.dir, "jobs", name)["exit_code"] for name in os.listdir(os.path.join(self.mine.dir, "jobs")) if name.endswith(".json")])

    def test_a_failed_numerics_adopts_its_base_and_says_so(self):
        self.moves, self.gate = {"xfer": {"u2": 5}, "kvq8": {"u2": 4}}, {"numbers": False}
        doc = self.go(self.taken())
        self.assertEqual(self.ran("numerics", "adopt"), ["numerics --base same --arm numbers", "adopt --arm same"])
        for part in ("non passa", "2.65 times the base's", "Resta fuori llama.llama-vulkan.kv_type=q8_0", "si installa same"):
            self.assertIn(part, self.decided("numerics"))
        self.assertIn("non la uso", self.said_of(doc, "numerics"))
        self.assertIn("numerics", [rule["what"] for rule in doc["rules"]])

    def test_the_program_that_scores_is_built_first(self):
        """The step `tool` of an upgrade had it for the duel: a bump leaves it out of date, and a campaign that was taken up may never have had one."""
        self.moves = {"kvq8": {"u2": 4}}
        self.no_tool()
        self.go(self.taken())
        self.assertEqual(self.ran("scripts/build-ref-tool.sh", "numerics", "adopt"), ["scripts/build-ref-tool.sh llama vulkan", "numerics --base base --arm numbers", "adopt --arm numbers"])

    def his_gate(self, base: str, arm: str, *then) -> dict:
        """The record of an upgrade whose numerics a driver began, of two arms of his choice, when it had closed `confirm`; `then` is what he does, or what happens, after that."""
        def drives():
            self.write_arm("own", "base", Q8)
            self.write_arm("named", "base", SHORT, called=self.arm("base")["name"])  # another arm, with the very name of the one in `base`
            self.judge(base, arm)
            for step in then:
                step()

        made = self.taken()
        self.after("confirm", drives)
        return self.go(made)

    def test_what_a_driver_judged_of_another_arm_decides_nothing(self):
        """His gate was of an arm that is not the one to adopt, whose answers nothing can change: the phase is closed with that, and not with a question."""
        self.moves = {"xfer": {"u2": 5}}
        doc = self.his_gate("base", "own")
        self.assertEqual((doc["state"], self.ran("numerics", "skip", "adopt"), self.said_of(doc, "numerics")), ("done", ["skip numerics", "adopt --arm same"], "Nessun cambio tocca le risposte"))
        self.assertIn("leaves the answers as they are", self.decided("numerics", "skip"))
        # it was of the arm to adopt, over another one than the arm whose answers it can change: the phase has its report, so the gate is a measurement of its own
        self.moves = {"kvq8": {"u2": 4}}
        for base, passes, adopted in (("own", True, "numbers"), ("named", True, "numbers"), ("named", False, "base")):
            with self.subTest(base, passes=passes):
                self.gate = {"numbers": passes}
                doc = self.his_gate(base, "numbers")
                self.assertEqual((doc["state"], self.ran("numerics", "skip", "adopt")), ("done", ["numerics --base base --arm numbers --name numerics-" + doc["id"], "skip numerics", "adopt --arm " + adopted]))
                self.assertIn("numbers contro llama-vulkan", self.decided("numerics", "skip"))

    def test_a_gate_of_its_own_is_made_once(self):
        """Its job was cut: it goes on from its files. And one that is there and says nothing of the arm would say nothing the second time either."""
        self.moves = {"kvq8": {"u2": 4}}
        doc = self.his_gate("named", "numbers", lambda: self.ends.update({"numerics-run": [(1, "a power cut")]}))
        name = "numerics-" + doc["id"]
        self.assertEqual((doc["state"], self.ran("numerics", "run", "skip", "adopt")),
                         ("done", ["numerics --base base --arm numbers --name " + name, "run -- numerics-run --name " + name, "skip numerics", "adopt --arm numbers"]))
        doc = self.his_gate("named", "numbers", lambda: self.ends.update({"numerics-run": [(1, "a power cut")]}), self.no_tool)  # and an engine was moved since his
        self.assertEqual([line.split()[0] for line in self.ran("scripts/build-ref-tool.sh", "numerics", "run", "skip", "adopt")], ["scripts/build-ref-tool.sh", "numerics", "run", "skip", "adopt"])
        doc = self.his_gate("named", "numbers", lambda: self.write_arm("short", "base", SHORT), lambda: self.judge("base", "short", "numerics-u3"))
        self.assertEqual((doc["id"], doc["state"], [rule["what"] for rule in doc["rules"]], self.ran("numerics", "run", "skip", "adopt")), ("u3", "done", ["numerics"], ["skip numerics", "adopt --arm base"]))
        self.assertIn("Le risposte di numbers non sono state giudicate. Resta fuori", self.decided("numerics", "skip"))

    def test_a_drafter_that_was_kept_is_the_base_of_what_follows(self):
        """A model with a head of its own and a drafter on the disk: which of the two drafts is confirmed first, alone."""
        os.makedirs(os.path.join(self.models, "Test-DFlash"))
        write_model(os.path.join(self.models, "Test-DFlash", "dflash-Test-Q4_K_M.gguf"), 0.5, drafter=True)
        self.moves = {"xfer": {"u2": 5}}
        self.go(self.taken(**HEAD))
        self.assertEqual(self.ran("drafters", "drafters-vocab", "decide")[3:7], ["drafters", "drafters-vocab", "drafters", "decide drafters"])  # the list of the words that a head drafts is made first
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm drafter --old base --new drafter " + CONFIRM, "confirm same --old drafter --new same " + CONFIRM, "adopt --arm same"])
        self.assertEqual((self.arm("drafter")["options"], self.arm("same")["options"]), ({"max_context": MILLION, "drafter": "dflash2"},) * 2)
        self.assertIn("dflash-Test-Q4_K_M.gguf", self.decided("drafters"))
        self.confirms = {"drafter": SLOWER}
        self.go(self.taken(**HEAD))
        self.assertEqual(self.ran("confirm")[-1], "confirm same --old base --new same " + CONFIRM)

    def test_a_published_drafter_is_brought_to_a_campaign_that_was_taken_up(self):
        """The step `drafter` of an upgrade looks for it before the files are chosen; a campaign that is taken up never had that step."""
        self.site.publish("z/Test-Model-7B-DFlash-GGUF", {"dflash-Test-Model-7B-Q8_0.gguf": (0.9, {"drafter": True}), "dflash-Test-Model-7B-Q4_K_M.gguf": (0.5, {"drafter": True})})
        doc = self.go(self.taken())
        phase = [argv for argv in self.hands.ran if argv[0] in ("find", "fetch", "drafters") or argv[:3] == ["decide", "mine", "drafters"]]
        self.assertEqual([argv[0] for argv in phase], ["drafters", "find", "fetch", "drafters", "decide"])
        self.assertEqual(phase[2][-2:], ["z/Test-Model-7B-DFlash-GGUF", "Q4_K_M"])
        self.assertEqual(self.said_of(doc, "drafters"), "Ho il file che lo fa scrivere più in fretta")
        self.assertEqual([[part["path"] for part in record["files"]] for record in doc["brought"]], [[self.local("z/Test-Model-7B-DFlash-GGUF", "dflash-Test-Model-7B-Q4_K_M.gguf")]])
        # one that the site does not give is done without
        shutil.rmtree(self.models)
        self.site.broken = ["https://huggingface.co/z: HTTP 403 "]
        doc = self.go(self.taken())
        self.assertEqual((self.said_of(doc, "drafters"), [rule["what"] for rule in doc["rules"]]), ("Nessun file lo fa scrivere più in fretta", ["drafter"]))
        # nor does an upgrade that had that step take one that came out since: its context was chosen for a card without it
        had = {**doc, "rules": [], "asked": {**doc["asked"], "campaign": None}}
        self.assertIn("scrive senza bozze", settle._Rules(campaign.Campaign.open(paths.campaign_root(), "mine"), self.launcher_config, had)._drafters(["decide"])[3])

    def test_a_find_of_before_the_models_were_told_apart_is_made_again(self):
        """The campaign that is taken up can have the find of its drafter from days ago, with none of the fields that a file is chosen by now: every try would fail on it."""
        self.site.publish("z/Test-Model-7B-DFlash-GGUF", {"dflash-Test-Model-7B-Q4_K_M.gguf": (0.5, {"drafter": True})})
        real, made = self.hands.real, []

        def older(argv, *rest):
            code, text = real(argv, *rest)
            if argv[0] == "drafters" and not made:
                command = shlex.split(json.loads(slurp(os.path.join(paths.campaign_root(), "mine", "drafters", "DRAFTERS.json")))["published"][0]["find"])[1:]
                made.append(command)
                real(command)
                path = os.path.join(find.find_root(), next(word for word in command[1:] if not word.startswith("-")), find.FIND_FILE)
                found = json.loads(slurp(path))
                del found["models"]
                for repo in found["repos"]:
                    del repo["beyond"]
                fsio.write_json(path, found)
            return code, text

        upgraded = self.taken()
        self.hands.plays["drafters"] = older
        doc = self.go(upgraded)
        self.assertTrue(made)
        self.assertEqual([argv[0] for argv in self.hands.ran if argv[0] in ("find", "fetch")], ["find", "fetch"])
        self.assertEqual(self.said_of(doc, "drafters"), "Ho il file che lo fa scrivere più in fretta")

    def test_a_published_drafter_that_does_not_fit_is_the_last_one(self):
        """Made for another size of the family, or for an engine that is not here: one download says so, and what else is published is not tried. So it is of the nearest name, however small the file of another is: a search
        finds the name of this model in that of a larger one too, and in that of one that was made from it."""
        other = {"drafter": True, "dflash.embedding_length": 128}
        for repo, names in (("x/Test-Model-17B-DFlash-GGUF", {"17B-Q4_K_M": 0.1}), ("z/Test-Model-7B-DFlash-GGUF", {"7B-Q8_0": 0.9, "7B-Q4_K_M": 0.5}), ("y/Test-Model-7B-Coder-DFlash-GGUF", {"7B-Coder-Q8_0": 0.4, "7B-Coder-Q5_K_M": 0.2})):
            self.site.publish(repo, {"dflash-Test-Model-%s.gguf" % name: (size, other) for name, size in names.items()})
        doc = self.go(self.taken())
        phase = [argv[0] for argv in self.hands.ran if argv[0] in ("find", "fetch", "drafters") or argv[:3] == ["decide", "mine", "drafters"]]
        self.assertEqual((phase, self.site.downloads), (["drafters", "find", "fetch", "drafters", "decide"], [("z/Test-Model-7B-DFlash-GGUF", "dflash-Test-Model-7B-Q4_K_M.gguf")]))
        for part in ("dflash-Test-Model-7B-Q4_K_M.gguf", "no drafter fits this model", "Scrive senza bozze"):
            self.assertIn(part, self.decided("drafters"))
        self.assertEqual((doc["state"], self.said_of(doc, "drafters")), ("done", "Nessun file lo fa scrivere più in fretta"))
        # and when the larger model's is all that there is, nothing is brought
        self.site.repos = {repo: found for repo, found in self.site.repos.items() if repo.startswith("x/")}
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], len(self.site.downloads)), ("done", 1))
        self.assertIn("(0 repository di questo modello)", self.decided("drafters"))

    def test_the_file_of_an_arm_that_a_driver_wrote_stays(self):
        """Seven of eleven campaigns have an `arms-input/base.json` of their driver's, and the commands of their journals name it. One that holds the very arm is what the commands take."""
        self.moves = {"xfer": {"u2": 5}}
        other, same = {"max_context": 4096}, {"max_context": MILLION}
        for options, names, used in ((other, ["base"], "base-u1"), (None, ["base"], "base-u2"), (same, ["base"], "base"), (other, ["base", "base-u4"], "base-u4-2")):
            with self.subTest(used):
                made, his = self.taken(), {}

                def writes(options=options, names=names, his=his):  # as soon as the model has an id
                    arm = {"name": "llama-vulkan", "model_id": read(self.mine.dir, "intake.json")["model"]["id"], "engine": "llama-vulkan", "options": options}
                    for name in names:
                        his[os.path.join(self.mine.dir, "arms-input", name + ".json")] = json.dumps(arm) if options else "{"
                    os.makedirs(os.path.join(self.mine.dir, "arms-input"))
                    for path, text in his.items():
                        fsio.write_text(path, text)

                self.after("intake", writes)
                doc = self.go(made)
                self.assertEqual((doc["state"], self.ran("profile", "screen", "confirm", "adopt")),
                                 ("done", ["profile --arm " + used, "screen --base " + used, "confirm same --old %s --new same %s" % (used, CONFIRM), "adopt --arm same"]))
                self.assertEqual({path: slurp(path) for path in his}, his)
                self.assertEqual((self.arm(used)["name"], self.arm(used)["options"]), ("llama-vulkan", same))

    def test_what_a_driver_compared_is_not_made_again(self):
        self.moves = {"xfer": {"u2": 5}}
        transfer = {"config_patch": {"llama": {"llama-vulkan": {"env": {"GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "1"}}}}}
        short = {"options": {"max_context": MILLION, "ubatch": 256}}
        # what he did not keep: the same change is not tried once more under another name
        self.confirms = {"c1": SLOWER}
        self.go(self.driven(("c1", transfer)))
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["adopt --arm base"])
        self.assertIn("c1: Non si tiene: u2 più lento", self.decided("confirm"))
        # what he kept is the arm that goes on; nobody wrote whether it can change the answers, so the gate judges it
        self.confirms = {}
        self.go(self.driven(("c1", short)))
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm same --old own --new same " + CONFIRM, "numerics --base base --arm same", "adopt --arm same"])
        self.assertEqual(self.arm("same")["options"], short["options"])
        # two of his, the second over the first: they are read in the order in which they ended, whatever their names are
        self.go(self.driven(("c2", short), ("c1", {"config_patch": {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}})))
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm same --old both --new same " + CONFIRM, "numerics --base base --arm same", "adopt --arm same"])
        # what he kept and `adopt` would refuse stops nothing
        self.go(self.driven(("c1", {"env": {"GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "1"}})))
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm same --old base --new same " + CONFIRM, "adopt --arm same"])
        self.assertIn("Un avvio con env non si installa.", self.decided("confirm"))
        # one that has the name of a step and compared something else is his all the same
        self.go(self.driven(("same", short)))
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm same-again --old own --new same " + CONFIRM, "numerics --base base --arm same", "adopt --arm same"])
        self.assertEqual(self.arm("same")["options"], short["options"])
        # one of a loop is not: the record of the loop says what it kept
        self.go(self.driven(("improve-r1-bundle", short)))
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm same --old base --new same " + CONFIRM, "adopt --arm same"])
        self.assertEqual(self.arm("same")["options"], {"max_context": MILLION})

    def test_an_arm_that_the_launcher_would_not_start_is_not_kept(self):
        """`confirm` would refuse it, and the campaign would stop at a question."""
        self.moves, refuses, real = {"xfer": {"u2": 5}, "kvq8": {"u2": 4}}, ["same"], phases.check_arms

        def check(config, specs, root, made):
            if specs[0].name in refuses:
                raise phases.PhaseError("arm same: it does not fit")
            return real(config, specs, root, made)

        with mock.patch.object(phases, "check_arms", check):
            self.go(self.taken())
            self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm numbers --old base --new numbers " + CONFIRM, "numerics --base base --arm numbers", "adopt --arm numbers"])
            self.assertIn("same: arm same: it does not fit", self.decided("confirm"))
            refuses.clear()  # there is room for it by now: the phase is closed, and what was compared in it stays what it was
            found = settle._Rules(campaign.Campaign.open(paths.campaign_root(), "mine"), self.launcher_config, {"id": "u1", "duel": None, "remedies": []})._standing()
            self.assertEqual((found.arm.name, found.over.name, found.make), ("numbers", "llama-vulkan", None))
            # none of them can: the phase has nothing to do
            refuses += ["same", "numbers"]
            self.go(self.taken())
        self.assertEqual(self.ran()[-3:], ["skip confirm", "skip numerics", "adopt --arm base"])
        self.assertIn("same: arm same: it does not fit", self.decided("confirm", "skip"))

    def test_an_engine_blocked_by_the_memory_goes_to_the_baseline(self):
        """The intake reads the memory that is free then; the baseline counts what the chat's engine leaves when it stops."""
        full = {"runnable": False, "usable": False, "memory_problems": ["12.0 GB of RAM are free, it takes 20.0"]}
        self.intake({"llama-vulkan": full, "llama-hip": full})
        doc = self.go(self.taken())
        self.assertEqual(self.ran(), [*ONE, *TWO, "skip confirm", "skip numerics", "adopt --arm base"])
        for part in ("non lo fa andare nessun motore", "Fermi: llama-vulkan: 12.0 GB of RAM are free"):
            self.assertIn(part, self.decided("intake"))
        for part in ("memoria", "llama-vulkan: 12.0 GB of RAM are free"):
            self.assertIn(part, self.decided("engines"))
        self.assertIn("memoria", self.said_of(doc, "engines"))
        # a build that is missing is no memory: the intake is made once more, for an engine that is there by now, and then the engine is waited for
        missing = {**full, "problems": ["the engine is not built"]}
        self.intake({"llama-vulkan": missing, "llama-hip": missing})
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], doc["waits_for"], [line.split()[0] for line in self.ran()[-4:]]), ("waits", "Aspetto che si possa avviare il motore che sa farlo funzionare.", ["engines", "reopen", "intake", "decide"]))

    def test_an_engine_that_does_not_hold_the_context_is_not_said_to_run_it(self):
        """Muse's at a million tokens: `llama-hip` runs the file, with 700,416 at most."""
        self.intake({"llama-hip": {"usable": False, "problems": ["max_context 1048576 does not fit: 700416 tokens at most"]}})
        doc = self.go(self.taken())
        for phase in ("intake", "engines"):
            with self.subTest(phase):
                self.assertIn("Fermi: llama-hip: max_context 1048576 does not fit: 700416 tokens at most.", self.decided(phase))
        self.assertIn("Lo fanno andare llama-vulkan (llama, versione ", self.decided("engines"))
        self.assertNotIn("llama-hip (", self.decided("engines"))
        self.assertEqual([self.said_of(doc, phase) for phase in ("intake", "engines")], ["Letto: un motore lo può far andare", "Lo fa andare llama-vulkan"])

    def test_screen_again_gets_its_word_and_its_base(self):
        """The fastest value of a knob was the last of its ladder: the next ones are tried, under a name of their own."""
        self.moves = {"ub1024": {"u2": 5}, "ub1536": {"u2": 6}, "ub2048": {"u2": 7}}
        self.go(self.taken())
        ran = self.ran()
        first = ran.index("screen --base base")
        again = [line for line in ran if "--again" in line]
        self.assertEqual(again[0], "screen --base base --again a --knobs ub")
        self.assertEqual(ran[first + 1:first + 4], ["screen-report", again[0], "screen-report"])
        self.assertEqual([line.split()[4] for line in again], ["a", "b"][:len(again)])
        self.assertEqual(self.arm("base")["name"], "llama-vulkan")
        self.assertIn("ub2048 (+7,0 %)", self.decided("screen"))
        self.assertEqual(self.arm("numbers")["options"], {"max_context": MILLION, "ubatch": 2048})

    def test_the_steps_of_a_prompt_are_measured_before_the_screen(self):
        """The knob `short_ubatch` tries what `steps` finds. An engine that did not say what it would reserve costs the campaign that one knob."""
        for code, said in ((0, ""), (1, "overgear: the engine did not say what it would reserve on the card: its log is empty\n")):
            with self.subTest(code=code), mock.patch.object(settle.prompt_steps, "needed", side_effect=lambda app, spec: not self.ran("steps")) as needed:
                self.hands.plays["steps"] = lambda argv, code=code, said=said: (code, said)
                doc = self.go(self.taken())
                self.assertEqual(doc["state"], "done")
                ran = self.ran()
                self.assertEqual(ran[ran.index("decide profile") + 1:][:3], ["steps %s --engine llama-vulkan --context %d" % (self.arm("base")["model_id"], MILLION), "screen --base base", "screen-report"])
                self.assertEqual((len(self.ran("steps")), needed.call_args.args[1].options), (1, {"max_context": MILLION}))

    def offloaded(self, *failures: str) -> dict:
        """The record of an upgrade whose intake says of llama-vulkan and llama-hip what that of ds41-iq1s said (2026-12-28), in whose registry are no steps: experts in the RAM on both. The first `steps` end with `failures`,
        the others well."""
        made, said = self.taken(context=HALF), list(failures)
        self.intake({engine: {"config": {"max_context": HALF, "cpu_moe_layers": 36, "no_repack": True}} for engine in ("llama-vulkan", "llama-hip")})
        known = set()

        def steps(argv):
            if said:
                return 1, "overgear: %s\n" % said.pop(0)
            known.add(argv[argv.index("--engine") + 1])
            return 0, ""

        self.hands.plays["steps"] = steps
        for patch in (mock.patch.object(settle.prompt_steps, "needed", side_effect=lambda app, spec: spec.engine in trees.LLAMA_ENGINES and spec.engine not in known), mock.patch.object(upgrade, "BUSY_S", 0.0)):
            patch.start()
            self.addCleanup(patch.stop)
        return self.go(made)

    def test_the_steps_come_before_the_baseline(self):
        """The launcher gives the larger steps to a start with experts in the RAM as soon as they are measured: after the baseline, what it and the loop measured would be of another start than the one that is adopted."""
        doc = self.offloaded()
        ran, model = self.ran(), self.arm("base")["model_id"]
        asked = ["steps %s --engine %s --context %d" % (model, engine, HALF) for engine in ("llama-vulkan", "llama-hip")]
        self.assertEqual((doc["state"], ran[ran.index("decide drafters") + 1:][:4]), ("done", [*asked, "baseline", "decide baseline"]))
        self.assertEqual(self.ran("steps"), asked)  # and no more of them at the screen

    def test_steps_that_an_engine_does_not_say_are_asked_of_the_others(self):
        """The one that is adopted may be another engine, which says them. The one that did not is asked no more in this campaign: measured at the screen, they would change the start that the baseline has measured."""
        silent, broken = "the engine did not say what it would reserve on the card: 120 s passed", "Il motore llama-vulkan non parte dopo l'aggiornamento: manca la libreria libvulkan.so.1."
        for failures, out in (((silent,), ["llama-vulkan"]), ((broken,), ["llama-vulkan"]), ((silent, silent), ["llama-vulkan", "llama-hip"])):
            with self.subTest(failures):
                doc = self.offloaded(*failures)
                ran, model = self.ran(), self.arm("base")["model_id"]
                asked = ["steps %s --engine %s --context %d" % (model, engine, HALF) for engine in ("llama-vulkan", "llama-hip")]
                self.assertEqual((doc["state"], ran[ran.index("decide drafters") + 1:][:4]), ("done", [*asked, "baseline", "decide baseline"]))
                self.assertEqual((self.ran("steps"), settle.used(doc, "steps", "mine")), (asked, out))
                self.assertEqual([(rule["what"], rule["names"]) for rule in doc["rules"]], [("steps", [engine]) for engine in out])

    def test_the_steps_wait_for_whoever_has_the_card(self):
        doc = self.offloaded("card not free after 3600 s: VRAM in use by process 7")
        ran = self.ran()
        self.assertEqual((doc["state"], [line.split()[0] for line in ran[ran.index("decide drafters") + 1:][:5]]), ("done", ["steps", "steps", "steps", "baseline", "decide"]))
        self.assertEqual([rule["what"] for rule in doc["rules"]], ["busy"])

    def test_steps_that_the_machine_stopped_are_no_answer_of_the_engine(self):
        """A power-off, a missing clock limit, a card that does not answer: the next measurement would be stopped too, and by then the baseline would have begun without them."""
        doc, argv = self.taken().read(), ["steps", "m", "--engine", "llama-vulkan", "--context", str(MILLION)]
        for said, limits in (("%s at 03:12 with `overgear steps m` under way" % upgrade.WENT_OFF, []), ("the card's clock has no limit.", ["il limite"]), (STUCK, [])):
            with self.subTest(said), mock.patch.object(upgrade, "missing_limits", return_value=limits):
                self.assertIsNone(settle.refused(self.mine, self.launcher_config, doc, argv, "overgear: %s\n" % said))
        with self.assertRaises(choose.Unsettled) as raised:
            settle.refused(self.mine, self.launcher_config, doc, argv, "overgear: the engine did not say it\n")
        self.assertEqual((raised.exception.question, raised.exception.names), ("steps", ["llama-vulkan"]))

    def test_the_steps_wait_for_a_card_that_does_not_answer(self):
        """Nothing but a restart of the PC ends that: the baseline does not begin before it, and the same engine is asked again after it."""
        with mock.patch.object(powerlog, "boot_id", return_value="boot-1"):
            doc = self.offloaded(STUCK)
        self.assertEqual((doc["state"], doc["wait"]["what"], self.ran("baseline"), len(self.ran("steps"))), ("waits", "card", [], 1))
        with mock.patch.object(powerlog, "boot_id", return_value="boot-2"):
            doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual((doc["state"], doc["rules"], self.ran()[-1].split()[0]), ("done", [], "adopt"))
        self.assertEqual([line.split()[3] for line in self.ran("steps")], ["llama-vulkan", "llama-vulkan", "llama-hip"])

    def test_a_screen_with_no_value_left_is_decided(self):
        """Its series ran and its report is there: it is no phase with nothing to do."""
        self.moves, none = {"ub1024": {"u2": 5}}, "no knob arm to try on llama-vulkan: ub1536 was left out by the recipe (slower)"
        self.hands.plays["screen"] = lambda argv: (1, "overgear: %s\n" % none) if "--again" in argv else self.hands.real(argv)
        self.go(self.taken())
        self.assertEqual(self.ran("screen", "screen-report", "skip", "adopt"), ["screen --base base", "screen-report", "screen --base base --again a --knobs ub", "adopt --arm numbers"])
        for part in ("ub1024 (+5,0 %)", "Altri valori: %s." % none):
            self.assertIn(part, self.decided("screen"))

    def test_a_screen_with_no_arm_is_skipped(self):
        recipe = ("no knob arm to try on llama-vulkan: ub128 was left out by the recipe (slower). Every value that applies was left out by overgear/recipes/one.json: to skip the phase with the recipe as the reason, run: "
                  "scripts/overgear skip mine screen \"overgear/recipes/one.json judged every knob value slower or without effect\"; to screen them anyway, run this command again with --no-recipe")
        for said, why in (("no knob arm to try on llama-vulkan: ub does not apply (needs a card)",) * 2, ("strata has no knob catalog (the engines that have one are llama-vulkan)",) * 2,
                          (recipe, "overgear/recipes/one.json judged every knob value slower or without effect")):
            with self.subTest(why):
                self.hands.plays["screen"] = lambda argv, said=said: (1, "overgear: %s\n" % said)
                doc = self.go(self.taken())
                self.assertEqual(self.ran()[-4:], ["skip screen", "skip confirm", "skip numerics", "adopt --arm base"])
                self.assertEqual(self.decided("screen", "skip"), "%s (upgrade %s)" % (why, doc["id"]))

    def test_an_engine_with_no_logger_is_not_profiled(self):
        self.speeds["llama-hip"] = (90.0, 130.0)
        doc = self.go(self.taken())
        self.assertEqual(self.ran()[len(ONE):len(ONE) + 3], ["profile --arm base", "skip profile", "screen --base base"])
        self.assertEqual(self.decided("profile", "skip"), "llama-hip prints no window anatomy (upgrade u1)")
        self.assertIn("non dice", self.said_of(doc, "profile"))

    def test_the_words_of_a_refusal_are_those_that_the_commands_print(self):
        """No engine runs in these tests: other words would make a failure of a phase that has nothing to do, and a question of an adoption that is to be tried again."""
        for module, words in ((adopt, settle.BUSY), (enginecheck, settle.NO_ENGINE), *zip((profile, screen, screen), settle.NOTHING_TO_DO), *((ncnumerics, words) for words in (settle.NOT_PASSED, settle.OF_NOW, settle.REMADE))):
            self.assertIn(words, slurp(module.__file__))
        self.assertEqual(adopt.report_files(types.SimpleNamespace(dir="/x"))[0], "/x/adopt/ADOPT.json")

    def test_a_contradicted_knob_is_left_out_and_the_others_go_on(self):
        """It is left out by the rule for it (`overgear.remedies`), and the screen goes on with the others."""
        self.moves = {"xfer": {"u2": 5}, "ub1024": {"u2": 5}}
        real = self.hands.real

        def report(argv):
            code = real(argv)
            path = os.path.join(self.mine.dir, "screen", "SCREEN.json")
            doc = read(path)
            for arm in doc["arms"]:
                arm["contradiction"] = "its class is bitwise and its probe differs" if arm["name"] == "xfer" else None
            fsio.write_json(path, doc)
            return code

        self.hands.plays["screen-report"] = report
        doc = self.go(self.taken())
        self.assertEqual(([rule["what"] for rule in doc["rules"]], self.ran()[-5:]), (["contradiction"], ["confirm numbers --old base --new numbers " + CONFIRM, "decide confirm", "numerics --base base --arm numbers", "decide numerics", "adopt --arm numbers"]))
        self.assertEqual([line.split(" --knobs ")[-1] for line in self.ran("screen")[1:]], ["ub"])  # what is left has its other values measured
        self.assertIn("ubatch", self.arm("numbers")["options"])
        self.assertIn("(fuori: vk_xfer, di cui la prova dice il contrario del catalogo)", self.decided("screen"))

    # ---- quality

    def test_a_quality_line_without_a_placeholder_is_settled(self):
        """The line may name the campaign alone: `quality <slug>` finds the duels of the file itself."""
        with mock.patch.dict(campaign.COMMAND_LINES, {"quality": "quality {slug}"}):
            self.go(self.taken())
        self.assertEqual(self.ran()[:len(ONE)], ONE)

    def test_the_duel_of_the_upgrade_is_the_first_one(self):
        """`quality` takes the figures of the file from the first duel that has it."""
        self.taken()
        self.play_duel(["duel", "--reference=" + os.path.join(self.work, "Test-Model-7B-Q8_0.gguf"), "--candidate=Q4_K_M=" + self.file, "--", "another"])
        for own, ran in ((None, "quality --duel another --duel theirs"), ("theirs", "quality --duel theirs --duel another")):
            with self.subTest(own):
                made = self.taken()
                made.write({**made.read(), "duel": own})
                self.go(made)
                self.assertEqual(self.ran("quality"), [ran])
                self.assertIn("Nel confronto %s il suo KL20" % ran.split()[2], self.decided("quality"))

    def test_a_file_that_no_duel_scored_has_no_verdict(self):
        made = self.taken()
        shutil.rmtree(duel.duel_root())
        doc = self.go(made)
        self.assertEqual(([rule["what"] for rule in doc["rules"]], self.ran()[:4]), (["kl"], [*ONE[:2], "refusals", "skip quality"]))
        # nor has one whose duel scored nothing but its thoughts
        self.thinking = "forced"
        doc = self.go(self.taken())
        self.assertEqual(([rule["what"] for rule in doc["rules"]], self.ran()[:5]), (["kl"], [*ONE[:4], "skip quality"]))

    def test_a_count_of_another_judge_is_judged_again(self):
        made = self.taken()
        self.hands.plays["refusals"] = lambda argv: (self.count(self.mine, 12, "markers"), (0, ""))[1] if len(argv) == 2 else self.hands.real(argv)
        self.go(made)
        self.assertEqual(self.ran()[2:5], ["refusals", "refusals --rejudge", "quality --duel theirs"])

    def test_a_model_that_refuses_is_his_to_want(self):
        """Not one of his models refuses: it is installed on his words, which go in the report as he picked them."""
        self.refusals = {"Q4_K_M": 40}
        doc = self.go(self.taken(name="Test-Model-7B-Q4_K_M.gguf"))
        self.assertEqual((doc["state"], doc["ask"]["what"], doc["ask"]["answers"][0]), ("asks", "abliterated", "Usalo così com'è"))
        self.assertIn("40 richieste su 100", doc["ask"]["says"])
        made = self.answer(doc, 1)
        made.write({**made.read(), "answered": [{"id": doc["ask"]["id"], "what": "abliterated", "answer": 1, "text": doc["ask"]["answers"][0], "at": "2026-12-22T12:00:00+01:00"}]})
        doc = self.go(made)
        self.assertEqual(self.ran("quality"), ["quality --duel theirs", "quality --duel theirs --not-abliterated-ok=Usalo così com'è"])
        self.assertIn("«Usalo così com'è»", self.decided("quality"))
        self.assertEqual(self.ran()[-1], "adopt --arm base")
        # the answer that took another model is no word for this one
        made = self.taken(name="Test-Model-7B-Q4_K_M.gguf")
        made.write({**made.read(), "answered": [{"id": "u2-q1", "what": "abliterated", "answer": 1, "text": "Usa Test-Model-7B-Q4_K_M", "at": "2026-12-22T12:00:00+01:00"}]})
        doc = self.go(made)
        self.assertEqual((doc["state"], doc["ask"]["what"], self.ran("quality")), ("asks", "abliterated", ["quality --duel theirs"]))


THREADS, BATCH = cure("bitwise", options={"threads": 12}), cure("rounding", options={"ubatch": 1024}, ladder={"option": "ubatch", "values": [1024, 2048]})
KERNEL, QUEUE = cure("rounding", env={"GGML_VK_DISABLE_MMVQ": "1"}), cure("bitwise", env={"GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "1"})
DRAFTS = cure("drafts", options={"spec": 4})
Q8 = {"config_patch": {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}}
QUEUED, BOTH = ({"config_patch": {"llama": {"llama-vulkan": {**more, "env": {"GGML_VK_ASYNC_USE_TRANSFER_QUEUE": "1"}}}}} for more in ({}, {"kv_type": "q8_0"}))  # the same bits, and `Q8` over them
SHORT, THREADED = {"options": {"max_context": MILLION, "ubatch": 256}}, {"options": {"max_context": MILLION, "threads": 14}}  # one that no knob makes, and one that changes no answer
CHANGED = "Un'impostazione più veloce cambiava le risposte: resta com'era."
BESIDE = "Un'impostazione più veloce (%s) resta fuori: il controllo delle risposte è stato chiuso a mano e non la comprende."
HEAD = {"llama.nextn_predict_layers": 1, "llama.block_count": 3}  # of a model that drafts by itself: the head is the last of its layers


class LoopTest(PhasesBase):
    """A campaign whose `improve` loop kept an arm before the upgrade took it up, as that of Muse at a million tokens."""

    def improved(self, *rounds: tuple, header: dict | None = None, **more) -> upgrade.Upgrade:
        made = self.taken(**(header or {}))
        self.after("baseline", lambda: self.improve(*rounds, **more))
        return made

    def test_the_arm_an_improve_loop_kept_is_the_base(self):
        """One change of the arithmetic that its proof passed, with one that keeps the bits: nothing is left to judge."""
        doc = self.go(self.improved(("passed", [BATCH, THREADS]), ("passed", [DRAFTS]), header=HEAD))
        self.assertEqual((self.ran()[-9:], self.said_of(doc, "numerics")), ([*TWO, "skip confirm", "skip numerics", "adopt --arm base"], "Le risposte non cambiano"))  # one of them can change some, and was judged
        self.assertEqual((self.arm("base")["name"], self.arm("base")["options"]), ("improve-r2-best", {"max_context": MILLION, "ubatch": 2048, "threads": 12, "spec": 4}))  # `adopt` finds its figures by the name of its series
        self.assertEqual(self.decided("numerics", "skip"), "round 1 was judged; round 2 was judged (upgrade u1)")

    def test_what_a_loop_could_not_prove_is_judged_against_its_start(self):
        for passes, adopted in ((True, "base"), (False, "llama-vulkan")):
            with self.subTest(adopted):
                self.gate = {"improve-r1-best": passes}
                self.go(self.improved(("not made", [BATCH])))
                self.assertEqual(self.ran("numerics", "adopt"), ["numerics --base llama-vulkan --arm base", "adopt --arm " + adopted])
                self.assertEqual(self.arm("llama-vulkan")["options"], {"max_context": MILLION})  # the loop's start, under the name that the baseline gave it
        # one round of several without a proof is enough, and what is kept after it is judged against the arm before that round, which is what is gone back to
        self.moves = {"kvq8": {"u2": 4}}
        self.go(self.improved(("passed", [QUEUE]), ("not made", [BATCH])))
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm numbers --old base --new numbers " + CONFIRM, "numerics --base improve-r1-best --arm numbers", "adopt --arm numbers"])

    def test_what_an_arm_lacks_counts_as_what_it_has(self):
        """A comparison can take a setting out, as well as put one in."""
        plain = arms.ArmSpec(name="plain", model_id="m", engine="llama-vulkan", options={"max_context": MILLION}, extra_argv=[], env={}, workloads=[])
        for change, alters in ((Q8, True), ({"options": {"max_context": MILLION, "threads": 14}}, False), ({"options": {"max_context": MILLION, "drafter": "dflash2"}}, False), ({"engine": "llama-hip"}, True)):
            other = dataclasses.replace(plain, **change)
            self.assertEqual((settle._alters(plain, other), settle._alters(other, plain)), (alters, alters), change)

    def test_two_changes_of_the_arithmetic_are_judged_together(self):
        """Each was compared with the arm before it, and passed: 1.1 times of 1.1 times is nobody's figure."""
        two = (("passed", [BATCH]), ("passed", [KERNEL]))
        for passes, adopted in ((True, "base"), (False, "llama-vulkan")):
            with self.subTest(adopted):
                self.gate = {"improve-r2-best": passes}
                self.go(self.improved(*two))
                self.assertEqual(self.ran("numerics", "decide", "adopt")[-3:], ["numerics --base llama-vulkan --arm base", "decide numerics", "adopt --arm " + adopted])
        # the loop was given its start again after the first of them, which no proof judged: what it has now is the second, alone
        doc = self.go(self.improved(("not made", [BATCH]), ("passed", [KERNEL]), since=1))
        self.assertEqual((self.ran("numerics", "skip", "adopt"), self.decided("numerics", "skip")), (["skip confirm", "skip numerics", "adopt --arm base"], "round 2 was judged (upgrade %s)" % doc["id"]))
        # and the other way round: a later check of its base took the second one back
        doc = self.go(self.improved(("passed", [BATCH]), ("not made", [KERNEL]), back=1))
        self.assertEqual((self.ran("numerics", "skip", "adopt"), self.decided("numerics", "skip")), (["skip confirm", "skip numerics", "adopt --arm base"], "round 1 was judged (upgrade %s)" % doc["id"]))
        self.assertEqual((self.arm("base")["name"], self.arm("base")["options"], self.arm("base")["config_patch"]), ("improve-r1-best", {"max_context": MILLION, "ubatch": 2048}, None))
        # one of the loop, and one that is confirmed over it
        self.moves = {"kvq8": {"u2": 4}}
        self.go(self.improved(two[0]))
        self.assertEqual(self.ran("confirm", "numerics", "adopt"), ["confirm numbers --old base --new numbers " + CONFIRM, "numerics --base llama-vulkan --arm numbers", "adopt --arm numbers"])

    def test_what_the_tool_has_no_word_for_goes_in_the_base_of_the_gate(self):
        """A thread count changes no answer, and the program that scores the answers has none: the arm is compared with the start that has it too, and the start is what is gone back to."""
        for rounds in ((("not made", [BATCH]), ("passed", [THREADS])), (("not made", [BATCH, THREADS]),)):
            name = "improve-r%d-best" % len(rounds)
            for passes, ran in ((True, ["decide numerics", "adopt --arm base"]), (False, ["skip numerics", "adopt --arm llama-vulkan"])):
                with self.subTest(name, passes=passes):
                    self.gate = {name: passes}
                    doc = self.go(self.improved(*rounds))
                    self.assertEqual((doc["state"], self.ran()[-3:]), ("done", ["numerics --base %s-base --arm base" % name, *ran]))
                    self.assertEqual(self.arm(name + "-base")["options"], {"max_context": MILLION, "threads": 12})
        self.assertIn("La verifica non passa", self.decided("numerics", "skip"))
        self.assertIn("non la uso", self.said_of(doc, "numerics"))
        # when it came first, the arm of its own series is what is gone back to: it has figures, and its answers are those of the start
        self.gate = {"improve-r2-best": False}
        self.go(self.improved(("passed", [THREADS]), ("not made", [BATCH])))
        self.assertEqual(self.ran()[-3:], ["numerics --base improve-r1-best --arm base", "decide numerics", "adopt --arm improve-r1-best"])
        # what it has no word for is the very change that is to be judged: no command can say anything of it
        doc = self.go(self.improved(("not made", [cure("rounding", extra_args=["--swa-full"])])))
        self.assertEqual((doc["state"], [rule["what"] for rule in doc["rules"]], self.ran("numerics", "adopt")), ("done", ["numerics"], ["adopt --arm llama-vulkan"]))
        self.assertIn("--swa-full is not measurable", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))

    def test_the_same_bits_that_nobody_compared(self):
        """A change that promises them, whose proof could not be made: the gate judges it when it has a word for it, and else its class decides, as for an arm of the screen that no probe compared."""
        self.go(self.improved(("not made", [QUEUE]), ("passed", [THREADS])))
        self.assertEqual(self.ran("numerics", "adopt"), ["numerics --base improve-r2-best-base --arm base", "adopt --arm base"])
        self.assertEqual((self.arm("improve-r2-best-base")["options"], self.arm("improve-r2-best-base")["config_patch"]), ({"max_context": MILLION, "threads": 12}, None))
        self.go(self.improved(("not made", [THREADS])))
        self.assertEqual(self.ran("numerics", "adopt"), ["adopt --arm base"])

    def test_an_arm_of_a_loop_that_cannot_be_adopted_is_left(self):
        """A build that is not the launcher's, a file of this campaign's own directory: the hours of the phases after it would be spent on an arm that `adopt` refuses."""
        build = {"id": "improve-llama-abc", "family": "llama", "flavour": "vulkan", "binaries": {"server_bin": self.launcher_config["llama"]["llama-vulkan"]["server_bin"]}, "tree": {"dest": self.work, "patches": []}}
        with mock.patch.object(variants, "load", return_value=build):
            # the launcher's build is behind the patches of the repository: the loop puts one of its own under its base, whether anything won or not
            for rounds, why in (((), ""), ((("passed", [THREADS]),), ". L'avvio tenuto da improve resta fuori: un avvio con variant non si installa.")):
                with self.subTest(rounds=len(rounds)):
                    doc = self.go(self.improved(*rounds, variant="improve-llama-abc"))
                    self.assertEqual((doc["state"], self.ran()[len(ONE):], self.arm("base")["name"], self.arm("base")["options"]),
                                     ("done", [*TWO, "skip confirm", "skip numerics", "adopt --arm base"], "llama-vulkan", {"max_context": MILLION}))
                    self.assertEqual(self.decided("confirm", "skip"), "no survivor%s (upgrade %s)" % (why, doc["id"]))
                    self.assertEqual([rule["what"] for rule in doc["rules"]], ["improve"] if why else [])
        made = self.taken()
        self.after("baseline", lambda: self.improve(("passed", [cure("drafts", extra_args=["--draft-vocab", os.path.join(self.mine.dir, "improve", "draft-vocab.txt")])])))
        self.go(made)
        self.assertEqual((self.ran()[-1], self.arm("base")["name"]), ("adopt --arm base", "llama-vulkan"))
        self.assertIn("draft-vocab.txt", self.decided("confirm", "skip"))
        # and one that began from another engine than the baseline chose: nobody compared the two
        self.speeds["llama-hip"] = (90.0, 130.0)
        self.go(self.improved(("passed", [THREADS])))
        self.assertEqual((self.ran()[-1], self.arm("base")["name"]), ("adopt --arm base", "llama-hip"))
        self.assertIn("llama-vulkan", self.decided("confirm", "skip"))

    def test_the_start_of_a_loop_is_judged_too(self):
        """A driver kept a change in `confirm` and closed it, and the loop begins from what he kept: its proofs are of what it added."""
        def kept(change, *more):
            made = self.taken()

            def drives():
                self.compare("c1", "base", "own", change)
                self.hands.real(["decide", "mine", "confirm", "the driver: own is kept"])
                for each in more:
                    self.hands.real(each)
                    self.play_job(self.mine, self.mine.running_job())
                self.improve(("passed", [THREADS]))

            self.after("screen", drives)
            return made

        for passes, ran in ((True, ["decide numerics", "adopt --arm base-%s"]), (False, ["skip numerics", "adopt --arm llama-vulkan"])):
            with self.subTest(passes):
                self.gate = {"improve-r1-best": passes}
                doc = self.go(kept(Q8))  # `base` is the arm of the profile and the screen, which came before the loop
                self.assertEqual(self.ran()[-3:], ["numerics --base improve-r1-best-base --arm base-" + doc["id"], ran[0], ran[1] % doc["id"] if passes else ran[1]])
        # a numerics of his has passed that very arm against the one before it: only what keeps the bits came after
        own = [os.path.join(self.mine.dir, "arms-input", name + ".json") for name in ("base", "own")]
        self.gate = {}
        doc = self.go(kept(Q8, ["numerics", "mine", "--base", own[0], "--arm", own[1], "--name", "numerics-own"]))
        self.assertEqual(self.ran()[-2:], ["skip numerics", "adopt --arm base-" + doc["id"]])
        self.assertIn("0,01150 contro 0,01130", self.decided("numerics", "skip"))
        # nor does a change that leaves the answers as they are need any
        doc = self.go(kept({"options": {"max_context": MILLION, "threads": 14}}))
        self.assertEqual(self.ran()[-2:], ["skip numerics", "adopt --arm base-" + doc["id"]])
        # two that he kept, of which the first leaves the answers as they are: that one has figures, and is what is gone back to
        made, self.gate = self.taken(), {"improve-r1-best": False}
        self.after("screen", lambda: (self.compare("c1", "base", "own", {"options": {"max_context": MILLION, "threads": 14}}), self.compare("c2", "own", "both", Q8), self.improve(("passed", [QUEUE]))))
        doc = self.go(made)
        self.assertEqual(self.ran("numerics", "adopt"), ["numerics --base own --arm base-" + doc["id"], "adopt --arm own"])
        self.assertRegex(self.decided("confirm"), r"^c1: Si tiene.* c2: Si tiene.*\. Si va avanti con improve-r1-best\. ")
        # a start that was given to the loop, and that no comparison led to
        self.gate = {}
        given = {"start": {"options": {"max_context": MILLION, "ubatch": 256}, "config_patch": None}}
        self.go(self.improved(("passed", [QUEUE]), **given))
        self.assertEqual(self.ran("numerics", "adopt"), ["numerics --base llama-vulkan --arm base", "adopt --arm base"])
        # what a driver had kept over the arm of before is of a start that is not there any more: it is said, and counts for nothing
        made = self.taken()
        self.after("screen", lambda: (self.compare("c1", "base", "own", Q8), self.improve(("passed", [QUEUE]), **given)))
        doc = self.go(made)
        self.assertEqual(self.ran("numerics", "adopt"), ["numerics --base llama-vulkan --arm base-" + doc["id"], "adopt --arm base-" + doc["id"]])
        self.assertEqual(self.decided("confirm"), "Hanno giudicato un altro avvio, e non contano: c1. Si va avanti con improve-r1-best. (upgrade %s)" % doc["id"])

    def test_what_a_loop_kept_after_a_person_closed_the_numerics_is_left(self):
        """`adopt` takes from a phase that a person decided only an arm that its report judged."""
        made = self.taken()
        own = [os.path.join(self.mine.dir, "arms-input", name + ".json") for name in ("base", "own")]

        def drives():
            self.compare("c1", "base", "own", Q8)
            self.hands.real(["decide", "mine", "confirm", "the driver: own is kept"])
            self.hands.real(["numerics", "mine", "--base", own[0], "--arm", own[1]])
            self.play_job(self.mine, self.mine.running_job())
            self.hands.real(["decide", "mine", "numerics", "the driver: it passes"])
            self.improve(("passed", [THREADS]))

        self.after("screen", drives)
        doc = self.go(made)
        self.assertEqual((doc["state"], self.ran()[-1], [(rule["what"], rule["says"]) for rule in doc["rules"]]),
                         ("done", "adopt --arm own", [("improve", "Un avvio più veloce trovato prima non si può installare: resta fuori.")]))

    def test_a_word_of_a_person_is_of_what_was_kept_before_it(self):
        """He closed the numerics in words of his own, as the campaign of the 4B and that of Muse at a million tokens did, the one days before its loop and the other after it."""
        unjudged = [("numerics", "Nessuno ha controllato le risposte di un'impostazione più veloce: resta com'era.")]

        def goes(adopted: str, rules: list, *steps) -> None:
            doc = self.left(*steps)
            self.assertEqual((doc["state"], self.ran()[-2:], [(rule["what"], rule["says"]) for rule in doc["rules"]]), ("done", ["decide screen", "adopt --arm " + adopted.replace("u#", doc["id"])], rules))

        for says, ended, adopted, rules in (("not made", NOON, "base-u#", []), ("not made", LATER, "llama-vulkan", unjudged), ("passed", LATER, "base-u#", [])):
            with self.subTest("a loop", says=says, ended=ended):
                goes(adopted, rules, (self.close, "confirm"), (self.close, "numerics"), (self.loop, ended, (says, [BATCH])))
        for ended, adopted, rules in ((NOON, "both", []), (LATER, "own", unjudged)):
            with self.subTest("a comparison", ended=ended):
                goes(adopted, rules, (self.compare, "c1", "base", "own", THREADED), (self.close, "confirm", "decide"), (self.close, "numerics"), (self.compare_later, "later", "own", "both", Q8, ended))
        # what he took as it is, a later loop begins from: the proof of one change is enough again, and without it that is what is gone back to
        for says, adopted, rules in (("passed", "base-u#", []), ("not made", "own", unjudged)):
            with self.subTest("a loop after a comparison", says=says):
                goes(adopted, rules, (self.compare, "c1", "base", "own", Q8), (self.close, "confirm", "decide"), (self.close, "numerics"), (self.loop, LATER, (says, [BATCH])))
        # and a report that does not pass says more than his word
        self.gate = {"own": False}
        goes("base", [("numerics", CHANGED)], (self.compare, "c1", "base", "own", Q8), (self.close, "confirm", "decide"), (self.judge, "base", "own"), (self.close, "numerics", "decide"))


class ReportTest(PhasesBase):
    """What the reports of the gate say of an arm that more than one change led to. What a report does not pass is not adopted, whoever closed the phase and whichever of the arms before it that one was judged against."""

    def goes(self, adopted: str, closes: str | None, rules: tuple, *steps) -> dict:
        """An upgrade goes on from what a driver did (`left`) to the adoption of the arm in the file `adopted`: `closes` is the word with which it closes the numerics (None: he had closed them), `rules` are what the user reads
        that was decided for him. The record of the upgrade."""
        doc = self.left(*steps)
        ran = self.ran("numerics", "run", "decide", "skip", "adopt")
        self.assertEqual((doc["state"], ran[ran.index("decide screen") + 1:], tuple(rule["says"] for rule in doc["rules"])),
                         ("done", [*([closes + " numerics"] if closes else []), "adopt --arm " + adopted.replace("u#", doc["id"])], rules))
        return doc

    def test_the_gate_of_the_whole_counts_in_either_order(self):
        """PROCEDURE.md has the last arm judged against the winner of the baseline. One of his two changes keeps the bits, and that report says the same of the whole when this one came first."""
        beside = BESIDE % "GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1"
        ends = {"left": [(self.judge, "base", "both")], "decided": [(self.judge, "base", "both"), (self.close, "numerics", "decide")], "skipped": [(self.judge, "base", "both", "numerics-whole"), (self.close, "numerics")]}
        for change, fails in ((QUEUED, {"left": ("own", "skip", (CHANGED,)), "decided": ("base", None, (CHANGED, beside)), "skipped": ("own", None, (CHANGED,))}),
                              (Q8, {"left": ("base", "decide", (CHANGED,)), "decided": ("base", None, (CHANGED,)), "skipped": ("base", None, (CHANGED,))})):
            for passes, (how, end) in itertools.product((True, False), ends.items()):
                with self.subTest(change=change, passes=passes, how=how):
                    self.gate = {"both": passes}
                    doc = self.goes(*(("both", "decide" if how == "left" else None, ()) if passes else fails[how]), (self.compare, "c1", "base", "own", change), (self.compare, "c2", "own", "both", BOTH),
                                    (self.close, "confirm", "decide"), *end)
                    if how == "left":
                        self.assertIn("both contro llama-vulkan", self.decided("numerics", "decide" if passes else fails[how][1]))
                        self.assertEqual(self.said_of(doc, "numerics"), "Le risposte non cambiano" if passes else "Un'impostazione cambiava le risposte: non la uso")

    def test_the_gate_of_all_that_a_loop_kept_counts(self):
        """Two winners of the arithmetic, each proved over the arm before it: at its end `improve` has the driver judge the two together against its start, and that says more than the two proofs, and than the words with which he
        closes the phase."""
        ends = {"left": [(self.judge, "start", "whole")], "decided": [(self.judge, "start", "whole"), (self.close, "numerics", "decide")], "skipped": [(self.judge, "start", "whole", "numerics-whole"), (self.close, "numerics")]}
        for rounds in ((("passed", [BATCH]), ("passed", [KERNEL])), (("not made", [BATCH]),)):
            for passes, (how, end) in itertools.product((True, False), ends.items()):
                with self.subTest(rounds=len(rounds), passes=passes, how=how):
                    self.gate = {"improve-r%d-best" % len(rounds): passes}
                    adopted, closes = ("base-u#", "decide") if passes else ("start" if how == "decided" else "llama-vulkan", "skip")
                    self.goes(adopted, closes if how == "left" else None, () if passes else (CHANGED,), (self.close, "confirm"), (self.loop, NOON, *rounds), *end)
        self.assertEqual((self.arm("llama-vulkan")["options"], self.arm("start")["name"], self.arm("start")["options"]), ({"max_context": MILLION}, "start", {"max_context": MILLION}))

    def test_a_report_says_more_than_the_proof_of_a_loop(self):
        """Nobody closed the phase by hand. The loop proved its one winner over its own start, and the report of the phase judges it against the arm of the baseline, whose answers are those of that start."""
        self.gate = {"improve-r1-best": False}
        doc = self.goes("own", "skip", (CHANGED,), (self.compare, "c1", "base", "own", QUEUED), (self.close, "confirm", "decide"), (self.loop, NOON, ("passed", [BATCH])), (self.judge, "base", "whole"))
        for part in ("La verifica non passa", "Resta fuori ubatch=2048: si installa own."):
            self.assertIn(part, self.decided("numerics", "skip"))
        self.assertEqual(self.said_of(doc, "numerics"), "Un'impostazione cambiava le risposte: non la uso")

    def test_a_report_against_any_arm_that_stood_before_counts(self):
        """Not only the one before the first change that can alter the answers: a gate over the change before it, or over what a person had taken since."""
        for passes in (True, False):
            with self.subTest(passes=passes):
                # the first of two changes of the arithmetic nobody judged: his word takes it, and not the second one, which does not pass over it
                self.gate = {"both": passes}
                self.goes("both" if passes else "own", None, () if passes else (CHANGED,), (self.compare, "c1", "base", "own", SHORT), (self.compare, "c2", "own", "both", Q8), (self.close, "confirm", "decide"),
                          (self.judge, "own", "both"), (self.close, "numerics", "decide"))
                # what he took, a loop began from: its proof is of what it added, and the report is of all of it
                self.gate = {"improve-r1-best": passes}
                self.goes("base-u#" if passes else "own", None, () if passes else (CHANGED,), (self.compare, "c1", "base", "own", Q8), (self.close, "confirm", "decide"), (self.close, "numerics"),
                          (self.loop, LATER, ("passed", [BATCH])), (self.judge, "base", "whole", "numerics-whole"))

    def test_a_report_over_an_arm_in_between_asks_for_the_gate_of_the_whole(self):
        """Nobody closed the phase. A trial passed his first change, and the report of the phase does not pass the same bits over it: what that says of the two together nobody judged."""
        for passes, adopted in ((True, "both"), (False, "own")):
            with self.subTest(passes=passes):
                self.gate = {"both": False}
                doc = self.left((self.compare, "c1", "base", "own", Q8), (self.judge, "base", "own", "numerics-own"), (self.compare, "c2", "own", "both", BOTH), (self.close, "confirm", "decide"),
                                (self.judge, "own", "both"), (self.gate.update, {"both": passes}))
                self.assertEqual((doc["state"], self.ran()[-3:]), ("done", ["numerics --base base --arm both --name numerics-" + doc["id"], "skip numerics", "adopt --arm " + adopted]))
                self.assertIn("both contro llama-vulkan", self.decided("numerics", "skip"))

    def test_what_is_made_over_an_arm_that_does_not_pass(self):
        """It has the change that the report was of. What he keeps over it says nothing of that, nor do his words, until a report passes the whole."""
        self.gate, own = {"own": False}, [(self.compare, "c1", "base", "own", Q8), (self.judge, "base", "own", "numerics-own")]
        for change in (SHORT, BOTH):
            with self.subTest(change=change):
                steps = [*own, (self.compare, "c2", "own", "both", change), (self.close, "confirm", "decide")]
                self.goes("base", None, (CHANGED,), *steps, (self.close, "numerics"))
                self.goes("both", None, (), *steps, (self.judge, "base", "both", "numerics-both"), (self.close, "numerics"))

    def test_the_same_bits_that_a_report_fails(self):
        """The class of the knob promises them, and what was measured says that they are not."""
        self.gate, steps = {"own": False}, [(self.compare, "c1", "base", "own", QUEUED), (self.close, "confirm", "decide"), (self.judge, "base", "own")]
        self.goes("base", None, (CHANGED,), *steps, (self.close, "numerics", "decide"))
        self.goes("base", "decide", (CHANGED,), *steps)
        self.assertIn("La verifica non passa", self.decided("numerics"))

    def test_a_decided_report_gives_its_arms_by_their_names_there(self):
        """The file of a driver calls the arm of the baseline `base`, as all seven of the real ones do, and `adopt` takes from a phase that a person decided only what its report names."""
        for passes, how, adopted, name in ((True, "decided", "own", "own"), (False, "decided", "base-u#", "base"), (False, "left", "base", "llama-vulkan")):
            with self.subTest(passes=passes, how=how):
                self.gate = {"own": passes}
                doc = self.goes(adopted, "skip" if how == "left" else None, () if passes else (CHANGED,), (self.write_arm, "his", "base", {}, "base"), (self.compare, "c1", "his", "own", Q8), (self.close, "confirm", "decide"),
                                (self.judge, "his", "own"), *([(self.close, "numerics", "decide")] if how == "decided" else []))
                found = self.arm(adopted.replace("u#", doc["id"]))
                self.assertEqual((found["name"], found["options"], bool(found["config_patch"])), (name, {"max_context": MILLION}, passes))

    def test_what_was_kept_beside_a_decided_report_stays_out(self):
        """A thread count changes no answer, so nothing has to prove it, and the program that scores the answers has no word for it: the report does not name the arm that has it, and `adopt` would refuse that one each time."""
        own = [(self.compare, "c1", "base", "own", Q8), (self.close, "confirm", "decide")]
        later = (self.compare_later, "later", "own", "both", THREADED, LATER)
        self.goes("own", None, (BESIDE % "threads=14",), *own, (self.judge, "base", "own"), (self.close, "numerics", "decide"), later)
        self.goes("both", None, (), *own, (self.judge, "base", "own", "numerics-own"), (self.close, "numerics"), later)  # a phase that he skipped names nothing
        # the report names no arm that stood: `adopt` is not asked at all, and whoever looks for the cause reads it
        doc = self.left(*own, (self.write_arm, "other", "base", SHORT), (self.write_arm, "third", "other", Q8), (self.judge, "other", "third"), (self.close, "numerics", "decide"))
        self.assertEqual((doc["state"], doc["ask"]["what"], doc["ask"]["names"]["step"], self.ran("adopt")), ("asks", "failed", "adopt", []))
        self.assertIn("with a report of other, third, and neither own nor an arm that stood before it passed there", self.journal(doc))

    def test_a_decided_report_does_not_bring_back_an_arm_that_failed(self):
        """Its base is an arm that a trial had not passed. The whole passed one trial and not the report of the phase: no arm that this names may be installed, and somebody has to look at the figures."""
        doc = self.left((self.gate.update, {"own": False}), (self.compare, "c1", "base", "own", Q8), (self.judge, "base", "own", "numerics-own"), (self.compare, "c2", "own", "both", SHORT),
                        (self.close, "confirm", "decide"), (self.judge, "base", "both", "numerics-both"), (self.gate.update, {"both": False}), (self.judge, "own", "both"), (self.close, "numerics", "decide"))
        self.assertEqual((doc["state"], doc["ask"]["what"], doc["ask"]["names"]["step"], self.ran("adopt")), ("asks", "failed", "adopt", []))
        # nor do his words, when the phase has no report: what is gone back to is what passed since
        self.gate = {"own": False}
        self.goes("both", None, (CHANGED,), (self.compare, "c1", "base", "own", QUEUED), (self.judge, "base", "own", "numerics-own"), (self.compare, "c2", "own", "both", BOTH), (self.judge, "base", "both", "numerics-both"),
                  (self.compare, "c3", "both", "all", {**BOTH, **SHORT}), (self.close, "confirm", "decide"), (self.gate.update, {"all": False}), (self.judge, "own", "all", "numerics-all"), (self.close, "numerics"))

    def test_a_decided_report_of_what_a_loop_kept(self):
        """It names no arm but those that it judged: one that the loop had kept before its last, or one that was kept over the loop's. The loop is what led to both, and is not left out for the one that the report does not name."""
        loop = [(self.close, "confirm"), (self.loop, NOON, ("passed", [BATCH]), ("passed", [THREADS]))]
        self.goes("improve-r1-best", None, (BESIDE % "threads=12",), *loop, (self.judge, "start", "r1"), (self.close, "numerics", "decide"))
        over = [(self.loop, NOON, ("passed", [BATCH])), (self.compare, "c1", "whole", "own", BOTH), (self.close, "confirm", "decide")]
        for passes, adopted, rules in ((True, "own", ()), (False, "start", (CHANGED,))):
            with self.subTest(passes=passes):
                self.gate = {"own": passes}
                self.goes(adopted, None, rules, *over, (self.judge, "start", "own"), (self.close, "numerics", "decide"))

    def test_what_is_gone_back_to_is_the_last_arm_that_a_report_passed(self):
        """Not all that was kept since the first change that can alter the answers: what a gate passed against the arm before that change is as good as it."""
        self.gate, steps = {"own": True, "both": False}, [(self.compare, "c1", "base", "own", Q8), (self.compare, "c2", "own", "both", SHORT), (self.close, "confirm", "decide")]
        self.goes("own", None, (CHANGED,), *steps, (self.judge, "base", "own"), (self.judge, "base", "both", "numerics-both"), (self.close, "numerics", "decide"))
        self.goes("own", None, (CHANGED,), *steps, (self.judge, "base", "own", "numerics-own"), (self.judge, "base", "both", "numerics-both"), (self.close, "numerics"))
        self.goes("own", "skip", (CHANGED,), *steps, (self.judge, "base", "own", "numerics-own"), (self.judge, "base", "both"))
        self.assertIn("Resta fuori ubatch=256: si installa own.", self.decided("numerics", "skip"))
        # the proof of a round of a loop is such a report: the two winners do not pass together, and the first one had passed alone
        self.gate = {"improve-r1-best": True, "improve-r2-best": False}
        self.goes("improve-r1-best", "skip", (CHANGED,), (self.close, "confirm"), (self.loop, NOON, ("passed", [BATCH]), ("passed", [KERNEL])), (self.judge, "start", "r1", "numerics-improve-r1-best"), (self.judge, "start", "whole"))
        # of two reports that it does not pass, over the arm of the baseline and over the one before it, the second says that its own change is why: a person had taken what stood before that
        self.gate = {"both": False}
        self.goes("own", None, (CHANGED,), *steps, (self.judge, "base", "both", "numerics-both"), (self.judge, "own", "both"), (self.close, "numerics", "decide"))

    def test_a_measurement_with_other_limits_is_no_verdict(self):
        """`numerics --rule` gives one plan limits of its own. What passed them has not passed those of the project, and the gate is run; what a person gave the phase itself is its verdict, and the decision says with which."""
        limits = ("kl.max_ratio=3", "notes=its own noise is wide")
        for passes, adopted in ((True, "own"), (False, "base")):
            with self.subTest(passes=passes):
                self.gate = {}
                doc = self.left((self.compare, "c1", "base", "own", Q8), (self.close, "confirm", "decide"), (self.judge, "base", "own", "numerics-own", *limits), (self.gate.update, {"own": passes}))
                self.assertEqual((doc["state"], self.ran()[-3:]), ("done", ["numerics --base base --arm own", "decide numerics", "adopt --arm " + adopted]))
                self.assertNotIn("kl.max_ratio", self.decided("numerics"))
        self.gate = {}
        self.goes("own", "decide", (), (self.compare, "c1", "base", "own", Q8), (self.close, "confirm", "decide"), (self.judge, "base", "own", "numerics", *limits))
        self.assertIn("con altri limiti, kl.max_ratio 3 (default ", self.decided("numerics"))


class MemoryTest(PhasesBase):
    """A mixture of experts in host RAM: whether a knob applies to it follows the memory that is free, and his chat takes it and gives it back between two measurements."""

    def big(self) -> upgrade.Upgrade:
        self.moves = {"readahead_on": {"u2": 6}, "kvq8": {"u2": 4}}
        self.write_meminfo(avail_kb=56 << 20)
        return self.taken(moe=True)

    def falls(self) -> None:
        """His chat loads its model: `readahead_on` is a knob of an arm that is read into memory, and there is no room for that now."""
        self.write_meminfo(avail_kb=9 << 20)

    def given_back(self) -> None:
        self.write_meminfo(avail_kb=56 << 20)

    def test_what_was_confirmed_is_what_is_adopted_whatever_memory_is_free(self):
        real, whole = self.play_job, ["confirm same --old base --new same " + CONFIRM, "confirm numbers --old same --new numbers " + CONFIRM, "decide confirm", "numerics --base same --arm numbers", "decide numerics", "adopt --arm numbers"]

        def plays(dossier, job_id):
            code = real(dossier, job_id)
            if " ".join(read(dossier.dir, "jobs", job_id + ".json")["argv"]) == when:
                self.falls()
            return code

        for when in ("series run mine same", "series run mine numbers", "confirm", "numerics-run mine", "numerics"):  # the end of a job, or a decision
            with self.subTest(when):
                made = self.big()
                self.after(when, self.falls)
                with mock.patch.object(self, "play_job", plays):
                    self.go(made)
                self.assertEqual(self.ran()[-6:], whole)
                adopted = read(self.hands.ran[-1][-1])
                self.assertEqual((adopted["options"], adopted["config_patch"]), ({"max_context": MILLION, "expert_readahead": True}, Q8["config_patch"]))

    def test_the_arms_of_a_report_are_known_when_the_memory_is_not_free(self):
        """A person decided the phase with a report that his arm did not pass. His chat holds the memory again, and the command line of each arm is another than the one in the report: they are known by their names, and `adopt`,
        which runs when the card was given back, compares the lines."""
        decided, skipped = ("numerics", "decide"), ("numerics-own", "skip")  # the report is of the phase, or a trial that does not pass, whatever he wrote after it
        for passes, (where, how), adopted, name in ((False, decided, "base-u#", "base"), (True, decided, "own", "own"), (False, skipped, "base", "llama-vulkan")):
            with self.subTest(passes=passes, where=where):
                self.gate, made = {"own": passes}, self.big()
                steps = [(self.write_arm, "his", "base", {}, "base"), (self.compare, "c1", "his", "own", Q8), (self.close, "confirm", "decide"), (self.judge, "his", "own", where), (self.close, "numerics", how), (self.falls,)]
                self.after("screen", lambda steps=steps: [do(*args) for do, *args in steps])
                doc = self.go(made)
                adopted = adopted.replace("u#", doc["id"])
                self.assertEqual((doc["state"], self.ran()[-2:], self.arm(adopted)["name"]), ("done", ["decide screen", "adopt --arm " + adopted], name))

    def test_an_arm_that_a_decision_does_not_name_is_not_adopted(self):
        """The files of the comparisons and the decision say two things: a person looks at them."""
        self.moves = {"xfer": {"u2": 5}}
        made = self.taken()

        def later():
            files = [os.path.join(self.mine.dir, "arms-input", name + ".json") for name in ("same", "other")]
            fsio.write_json(files[1], {**read(files[0]), "name": "other", "options": {"max_context": MILLION, "threads": 14}})
            self.hands.real(["series", "new", "mine", "later", "--abba", *files, "--workloads", "u2,u5"])
            self.measured(self.mine, "later")

        self.after("confirm", later)
        doc = self.go(made)
        self.assertEqual((doc["state"], doc["ask"]["what"], self.ran("adopt")), ("asks", "failed", []))
        self.assertIn("lead to the arm other, and the decision of confirm goes on with same", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))
        # a person closed the comparisons in words of his own, and the decision about the numerics is the one that names an arm
        made = self.taken()

        def drives():
            self.compare("c1", "base", "same", Q8)
            self.hands.real(["decide", "mine", "confirm", "the driver: it is kept"])
            self.after("numerics", later)

        self.after("screen", drives)
        doc = self.go(made)
        self.assertEqual((doc["state"], doc["ask"]["what"], self.ran()[-3:]), ("asks", "failed", ["decide screen", "numerics --base base --arm same", "decide numerics"]))
        self.assertIn("lead to the arm other, and the decision of numerics installs same", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))


class NemochonkTest(PhasesBase):
    """strata-nemochonk, which is not built on the fake machine: a campaign with the records of Nano's, whose screen is closed. What a start of the engine would be is the test's; what is asked of its record is the real rule."""

    def nano(self, choice: str = "strata-nemochonk", faster: bool = True, winner: str = "strata-nemochonk") -> upgrade.Upgrade:
        shutil.rmtree(os.path.join(paths.campaign_root(), "mine"), ignore_errors=True)
        self.hands.ran.clear()
        self.mine = made = campaign.Campaign.create(paths.campaign_root(), self.model, "MXFP4_MOE", MILLION, "mine")
        report, plan, result = (test_choose.fixture(name) for name in ("screen-nano", "series-screen-nano", "baseline-nano"))
        for name, arm in result["arms"].items():
            arm["failed"] = None if name == winner else "it stopped"
            arm["summary"].setdefault("u5", arm["summary"]["u2"])
        for arm in report["arms"]:
            arm["verdicts"] = arm["verdicts"] if faster else {cell: NO for cell in arm["verdicts"]}
        first = {key: value for key, value in plan["arms"][0].items() if key != "name"}
        swept = [{**first, "name": name} if name == "strata-nemochonk" else dataclasses.asdict(test_choose.start(name, model_id=first["model_id"], options=first["options"])) for name in result["arms"]]
        files = {"intake.json": {"model": {"mtp": True, "moe": True, "arch": "nemochonk"}, "choice": choice, "engines": {}},
                 "drafters/DRAFTERS.json": test_choose.HEAD, "screen/SCREEN.json": report, "screen/CANDIDATES.json": {"base": first, "row": {"spec": 3}}, "series/screen/SERIES.json": plan, "series/baseline/RESULT.json": result,
                 "series/baseline/SERIES.json": {"sid": "baseline", "kind": "sweep", "compare": [], "arms": swept}}
        for path, doc in files.items():
            os.makedirs(os.path.dirname(os.path.join(made.dir, path)), exist_ok=True)
            fsio.write_json(os.path.join(made.dir, path), doc)
        for phase in campaign.PHASES[:7]:
            made.start_phase(phase)
            made.decide(phase, "as it was", force="the test")
        return self.made(None, campaign="mine")

    def setUp(self):
        super().setUp()
        self.binary, self.argv = "the build of today", ["nemochonk", "--chunk", "4096"]
        for patch in (mock.patch.object(phases, "check_arms", return_value={}), mock.patch.object(adopt, "_plan_start", return_value={}), mock.patch.object(ncnumerics, "engine_identity", lambda config: self.binary),
                      mock.patch.object(ncnumerics, "planned_launch", lambda *args: {"args": []}), mock.patch.object(ncnumerics, "start_argv", lambda launch: list(self.argv)),
                      mock.patch.object(ncnumerics, "_checks_text", lambda record: "failed: mean KL20 0.03000 (at most 0.01539)")):
            patch.start()
            self.addCleanup(patch.stop)

    def given_back(self) -> None:
        self.argv[-1] = "4096"

    def comes_back(self) -> None:
        """His chat has its engine again: a start of this one would have a smaller chunk now."""
        self.argv[-1] = "2048"

    def reasons(self) -> list:
        """The commands from the first check of the engine on, each with the reason that it was given."""
        found = self.ran()
        return found[next(number for number, line in enumerate(found) if line.startswith("ncnumerics")):]

    def test_strata_nemochonk_always_has_its_engine_record(self):
        """`adopt` refuses the engine without it: with no survivor too, and when the line that `next` prints is about the engine that the intake chose."""
        for choice, faster, ran in (("strata-nemochonk", True, ["confirm bundle --old base --new bundle " + CONFIRM, "decide confirm", "ncnumerics --arm bundle", "decide numerics", "adopt --arm bundle"]),
                                    ("strata-nemochonk", False, ["skip confirm", "ncnumerics --arm base", "decide numerics", "adopt --arm base"]),
                                    ("llama-next-hip", False, ["skip confirm", "ncnumerics --arm base", "decide numerics", "adopt --arm base"])):
            with self.subTest(choice, faster=faster):
                self.go(self.nano(choice, faster))
                self.assertEqual(self.ran(), ran)
                self.assertIn("mean KL20 0.00907", self.decided("numerics"))
        self.assertEqual(self.arm("base")["name"], "strata-nemochonk")
        # and an arm of llama.cpp has none, although the intake chose strata-nemochonk
        self.go(self.nano("strata-nemochonk", False, winner="llama-next-hip"))
        self.assertEqual(self.ran(), ["skip confirm", "skip numerics", "adopt --arm base"])

    def test_the_program_that_makes_its_reference_is_built_first(self):
        """The reference is another engine's work: a llama.cpp that reads the architecture."""
        self.no_tool()
        self.go(self.nano(faster=False))
        self.assertEqual(self.ran(), ["skip confirm", "scripts/build-ref-tool.sh llama-next vulkan", "ncnumerics --arm base", "decide numerics", "adopt --arm base"])

    def test_and_before_the_check_is_made_again(self):
        """A driver left his check undecided. The engine was built again since, so its record is of another one, and so was the llama.cpp that makes the reference, whose program is out of date."""
        made = self.nano(faster=False)
        os.makedirs(os.path.join(self.mine.dir, "arms-input"))
        fsio.write_json(self.files("base")[0], {key: value for key, value in read(self.mine.dir, "series", "baseline", "SERIES.json")["arms"][0].items() if key != "workloads"})
        self.mine.skip("confirm", "nothing")
        self.play_ncnumerics(["ncnumerics", "mine", "--arm", self.files("base")[0]])
        self.play_job(self.mine, self.mine.running_job())
        self.binary = "the build of tonight"
        self.no_tool()
        doc = self.go(made)
        script, again, *rest = self.ran()
        self.assertEqual((doc["state"], script, rest), ("done", "scripts/build-ref-tool.sh llama-next vulkan", ["decide numerics", "adopt --arm base"]))
        self.assertRegex(again, r"^ncnumerics --arm base --again the engine's numerics record .* judged another engine")
        self.assertEqual(slurp(os.path.join(self.mine.dir, "DIARIO.md")).count("judged another engine"), 1)

    def test_a_record_that_is_not_of_the_arm_to_adopt_is_made_again(self):
        """`adopt` takes none of an earlier version of the check, of other options or of an older build of the engine, and none that is a trial. A campaign that was taken up can have any of them."""
        for wrong, why in (({"version": 1}, "is a record of an earlier version of this check"), ({"options": {"spec": 1}}, "was made with other options than the adopted arm's"),
                           ({"binary": {"sha256": "the build of yesterday"}}, "judged another engine"), ({"trial": True, "trial_reasons": ["3 prompts"]}, "is a trial (3 prompts)")):
            with self.subTest(why):
                def play(argv, wrong=wrong):
                    if "--again" in argv:
                        for key in wrong:
                            del self.record[key]
                    return self.play_ncnumerics(argv)

                made = self.nano()
                self.record.update(wrong)
                self.hands.plays["ncnumerics"] = play
                doc = self.go(made)
                first, again = self.ran("ncnumerics")
                self.assertEqual((doc["state"], first, self.ran()[-2:]), ("done", "ncnumerics --arm bundle", ["decide numerics", "adopt --arm bundle"]))
                self.assertRegex(again, r"^ncnumerics --arm bundle --again [^`]*%s[^`]* \(upgrade u\d\)$" % re.escape(why))  # and not what the command that refused says to type

    def test_a_record_that_adopt_refuses_is_made_again_once(self):
        """The engine was built again after the decision, which stays what it was: `adopt` looks at the engine of now."""
        self.after("numerics", lambda: setattr(self, "binary", "the build of tonight"))
        doc = self.go(self.nano())
        why = "the engine's numerics record %s judged another engine (the executable or the tree of the Python server has changed since) (upgrade u1)" % ncnumerics.record_path(self.mine.dir)
        self.assertEqual((doc["state"], doc["questions"], self.reasons()), ("done", 0, ["ncnumerics --arm bundle", "decide numerics", "adopt --arm bundle", "reopen numerics " + why, "ncnumerics --arm bundle --again " + why,
                                                                                       "decide numerics", "adopt --arm bundle"]))
        self.assertEqual({step["state"] for step in doc["steps"]}, {"done"})
        # a second time for the same reason is a question: each time is a load of 55 GB and hours of the card are no answer
        self.after("numerics", lambda: setattr(self, "binary", self.binary + ", again"))
        doc = self.go(self.nano())
        self.assertEqual((doc["ask"]["names"], [line.split()[0] for line in self.reasons()]), ({"step": "adopt", "why": "numerics"}, ["ncnumerics", "decide", "adopt", "reopen", "ncnumerics", "decide", "adopt"]))
        self.assertIn("judged another engine", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))
        # and so is one that a person did without: what he closed cannot be set back
        self.after("confirm", lambda: self.mine.skip("numerics", "the engine is known"))
        doc = self.go(self.nano())
        self.assertEqual((doc["ask"]["names"], self.ran()[-1]), ({"step": "adopt", "why": "numerics"}, "adopt --arm bundle"))

    def test_the_card_that_his_chat_holds_is_no_reason_to_check_again(self):
        """The command line of the engine follows the memory of the card that is free: the job of the check had it all, and `adopt` has it all again."""
        real = self.play_job
        with mock.patch.object(self, "play_job", lambda *job: (self.given_back(), real(*job), self.comes_back())[1]):
            doc = self.go(self.nano())
        self.assertEqual((doc["state"], self.reasons()), ("done", ["ncnumerics --arm bundle", "decide numerics", "adopt --arm bundle"]))

    def test_a_check_that_was_set_back_is_made_again_for_its_reason(self):
        self.busy = 100
        with mock.patch.object(upgrade, "BUSY_S", 0):
            doc = self.go(self.nano(faster=False))
        self.assertEqual((doc["wait"]["what"], self.ran("ncnumerics")), ("busy", ["ncnumerics --arm base"]))
        self.busy = 0
        self.mine.reopen("numerics", "a game ran beside it")
        self.go(self.answer(doc, 1))
        self.assertEqual(self.ran()[-3:], ["ncnumerics --arm base --again a game ran beside it", "decide numerics", "adopt --arm base"])

    def test_what_a_driver_kept_before_a_loop_counts(self):
        """The loop began from it, so it is in the arm that is adopted, which its own check judges whole."""
        made = self.nano(faster=False)
        os.makedirs(os.path.join(self.mine.dir, "arms-input"))
        fsio.write_json(os.path.join(self.mine.dir, "arms-input", "base.json"), {key: value for key, value in read(self.mine.dir, "series", "baseline", "SERIES.json")["arms"][0].items() if key != "workloads"})
        self.compare("c1", "base", "own", {"options": {"max_context": MILLION, "chunk": 2048}})
        self.improve(("passed", [cure("rounding", options={"cpu_threads": 12})]))
        doc = self.go(made)
        self.assertEqual((doc["state"], self.ran()[-4:]), ("done", ["decide confirm", "ncnumerics --arm base-u1", "decide numerics", "adopt --arm base-u1"]))
        self.assertRegex(self.decided("confirm"), r"^c1: Si tiene.*\. Si va avanti con improve-r1-best\. ")
        self.assertRegex(self.said_of(doc, "confirm"), "^Confermate: da ")

    def test_a_record_that_does_not_pass_is_not_settled(self):
        """Whether its figures are good enough is a judgement that no rule makes: when no arm that stood before passes either it is a question, and the journal names the record by the time at which it was made."""
        self.record.update(passed=False, why=["the read path is outside: mean KL20 0.03000"])
        doc = self.go(self.nano())
        self.assertEqual((doc["ask"]["what"], doc["ask"]["names"]["step"], doc["ask"]["names"]["why"], self.ran()[-1].split()[:3]), ("failed", "numerics", "numerics", ["ncnumerics", "--arm", "base"]))
        self.assertIn("2026-12-22T12:00:00+01:00", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))


if __name__ == "__main__":
    unittest.main()
