"""Tests of `overgear.hours`: what each hold of the GPU is for, the ledger of a campaign, its hours by phase, and the arms that they went to.

No GPU, no engine and no launcher: the campaigns, the lab and the GPU lock are files of a temporary cache directory, the minutes are those of a clock that the test moves, and the load logs are written here line
by line or cut from a real one (fixtures/hours: the 19 steps of the first campaign that ran whole under the load log, with its six jobs). `arms.json` there has the arms of three real campaigns, each file cut to what
the hours read of it, and the ledgers of two: that of the small model whole, with the plan of its screen, and what the third took for its fourth round and for a series that was refused."""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
import os
import re
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from overgear import cli, gate, hours, improve, paths, powerlog, series
from overgear.campaign import ENV_JOB, Campaign

BOOT, OLD = "b0070004-0000-4000-8000-000000000000", "b0070002-0000-4000-8000-000000000000"  # the boot that the tests run in, and one before it
FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "hours")
REAL = "muse-glimmer-1-5-30b-heretic-q4-k-m"  # the campaign of the load log of the fixture
SMALL, LONG = "qwen3-5-2b-heretic-bf16", "muse-glimmer-1-5-q4-k-m-1m"  # the two whose ledgers are in it


def read(path: str) -> str:
    with open(path, encoding="utf-8") as stream:
        return stream.read()


def write(path: str, text: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(text)
    return path


def at(minute: float) -> str:
    """The time `minute` minutes after the noon of 2026-12-21."""
    return (datetime(2026, 12, 21, 12, tzinfo=timezone(timedelta(hours=1))) + timedelta(minutes=minute)).isoformat(timespec="seconds")


def begin(minute: float, step: str, pid: int = 100, campaign: str | None = "t1", job: str | None = None, gpu: bool = True) -> str:
    return "# begin " + json.dumps({"at": at(minute), "pid": pid, "step": step, "campaign": campaign, "job": job, "state": {}, "gpu": gpu})


def end(minute: float, pid: int = 100) -> str:
    return "# end " + json.dumps({"at": at(minute), "pid": pid})


def figures(minute: float) -> str:
    return at(minute) + " gpu_w 170 junc 59 mem 70 sclk 1911 busy 99 cpu_c 96 cpu_mhz 5177 load 14.96"


def gone() -> int:
    """The pid of a process that has ended."""
    process = subprocess.Popen(["true"])
    process.wait()
    return process.pid


class HoursBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.clock = 1000.0
        self.notes: list = []
        for patch in (mock.patch.dict(os.environ, {"XDG_CACHE_HOME": tmp.name}), mock.patch.object(powerlog, "boot_id", return_value=BOOT), mock.patch.object(hours, "_clock", lambda: self.clock)):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop(ENV_JOB, None)
        self.addCleanup(powerlog._EXAMINED.clear)
        self.campaign = self.create("t1")

    def create(self, slug: str) -> Campaign:
        return Campaign.create(paths.campaign_root(), "/models/a.gguf", "Q8_0", 4096, slug)

    def ledger(self, slug: str = "t1") -> list:
        return Campaign.open(paths.campaign_root(), slug).state["hours"]

    def job(self, job_id: str, argv: list, started: str | None = None, finished: str | None = None, dossier: str | None = None, **more) -> str:
        """The path of the file of a job of the campaign `t1`, or of another dossier. A job of before the load log has no `boot_id`."""
        job = {"id": job_id, "argv": argv, "state": "done" if finished else "running", "started": started or at(0), **({"finished": finished} if finished else {}), **more}
        return write(os.path.join(dossier or self.campaign.dir, "jobs", job_id + ".json"), json.dumps(job))

    def log(self, *lines: str, boot: str = OLD) -> str:
        """The path of the load log of `boot` with these lines under its header."""
        return write(os.path.join(powerlog.power_dir(), powerlog.short(boot) + ".log"), "\n".join(["# boot " + json.dumps({"boot_id": boot, "kernel": "7.2.9", "at": at(-60)}), *lines]) + "\n")

    def hold(self, minutes: float, step: str, slug: str | None = "t1") -> None:
        """A hold of the GPU lock that lasts `minutes`."""
        with series.gpu_lock(self.notes.append, step, slug):
            self.clock += minutes * 60

    def cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()


class RecordedBase(HoursBase):
    """The real campaigns of the fixtures."""

    def recorded(self, slug: str) -> Campaign:
        """The campaign `slug` with its arms, and its ledger when the fixture has one."""
        campaign, kept = self.create(slug), json.loads(read(os.path.join(FIXTURES, "arms.json")))[slug]
        for name, record in kept["files"].items():
            write(os.path.join(campaign.dir, name), json.dumps(record))
        for entry in kept.get("hours", []):
            campaign.add_hold(entry)
        return campaign

    def real(self) -> Campaign:
        """The campaign of the load log, with its jobs and the log of its boot."""
        campaign = self.recorded(REAL)
        for job in json.loads(read(os.path.join(FIXTURES, "jobs.json")).replace("<campaign>", campaign.dir)):
            write(os.path.join(campaign.dir, "jobs", job["id"] + ".json"), json.dumps(job))
        write(os.path.join(powerlog.power_dir(), "b0070001.log"), read(os.path.join(FIXTURES, "power.log")).replace("<campaign>", campaign.dir))
        return campaign

    def report(self, slug: str, *more: str) -> list:
        """The lines of `ORE.md` that the command writes."""
        self.assertEqual(self.cli("hours", slug, *more)[0], 0)
        return read(os.path.join(paths.campaign_root(), slug, "ORE.md")).splitlines()


class PlaceTest(unittest.TestCase):
    def test_every_step_that_a_hold_has_is_placed(self):
        rows = [
            ("series baseline of x", "series", ("baseline", "-")),
            ("series profile of x", "series", ("profile", "-")),
            ("series screen of x", "series", ("screen", "-")),
            ("series screen-p2 of x", "series", ("screen", "-")),  # `screen --again p2` adds it to the phase
            ("series drafter of x", "series", ("confirm", "drafter")),
            ("series confirm of x", "series", ("confirm", "confirm")),
            ("series exam-x1 of x", "batch", ("confirm", "exam-x1")),
            ("overgear refusals-run x", "refusals-run", ("quality", "-")),
            ("overgear drafters-vocab-run x", "drafters-vocab-run", ("drafters", "-")),
            ("numerics of x", "numerics-run", ("numerics", "-")),
            ("numerics of x", "batch", ("numerics", "-")),
            ("ncnumerics of x", "ncnumerics-run", ("numerics", "-")),
            ("overgear adopt x --arm B.json", "adopt", ("adopt", "-")),
            ("overgear explore c23a of x", "explore-run", ("by hand", "explore")),
            ("overgear same s1 of x", "same-run", ("by hand", "same")),
            ("overgear kernel k1 of x", "kernel-run", ("by hand", "kernel")),
            ("overgear probe pbase of x", "probe-run", ("by hand", "probe")),
            ("overgear experts trace tr1 of x", "experts", ("by hand", "experts")),
            ("overgear experts simulate tr1", "experts", ("by hand", "experts")),
            ("overgear machine", None, ("by hand", "machine")),
            # the loop
            ("series improve-r1-profile of x", "improve-run", ("improve", "profile")),
            ("series improve-r1-pair of x", "improve-run", ("improve", "pair")),
            ("series improve-r2-pair-2 of x", "improve-run", ("improve", "pair")),
            ("series improve-r1-bundle of x", "improve-run", ("improve", "series")),
            ("series improve-r1-best of x", "improve-run", ("improve", "series")),
            ("series improve-r1-best-exact of x", "improve-run", ("improve", "proof")),
            ("numerics of x", "improve-run", ("improve", "proof")),
            ("ncnumerics of x", "improve-run", ("improve", "proof")),
            ("overgear explore improve-r1-e3 of x", "improve-run", ("improve", "explorations")),
            ("overgear explore improve-r1-alive1 of x", "improve-run", ("improve", "explorations")),
            ("overgear experts trace improve-r1-trace of x", "improve-run", ("improve", "search")),
            ("overgear improve simulate improve-r1-trace of x", "improve-run", ("improve", "search")),
            ("overgear improve build improve-llama-0123456789ab of x", "improve-run", ("improve", "build")),
            ("overgear improve of x: which series ran this start", "improve-run", ("improve", "planning")),
            ("overgear machine", "improve-run", ("improve", "other")),
            ("overgear improve-run x --budget-minutes 480", "improve-run", ("improve", "other")),  # while `drafters.make_list` holds the lock
            # with no job, or with its file gone, the step decides alone
            ("series baseline of x", None, ("baseline", "-")),
            ("series c1 of x", None, ("confirm", "c1")),
            ("overgear adopt x --arm B.json", None, ("adopt", "-")),
            ("overgear refusals-run improve-r1-7b", None, ("quality", "-")),  # a model's name is no step of the loop
            ("series improve-r1-pair of x", None, ("improve", "pair")),
            ("series improve-r1-best of x", "series", ("improve", "series")),  # what a stop left of the loop, finished by hand
            ("overgear improve of x: which series ran this start", None, ("improve", "planning")),
            ("overgear improve-run x --budget-minutes 480", None, ("improve", "other")),
            # a step that nobody listed
            ("overgear night n1", "night", ("by hand", "night")),
            ("overgear night n1", "improve-run", ("improve", "other")),
            ("mend llama", None, ("by hand", "mend")),
            ("series", None, ("by hand", "series")),
            ("overgear", None, ("by hand", "-")),
            ("", None, ("by hand", "-")),
            ("", "improve-run", ("improve", "other")),
        ]
        for step, command, wanted in rows:
            with self.subTest(step=step, command=command):
                self.assertEqual(hours.place(step, command), wanted)

    def test_a_phase_that_the_table_names_has_a_row_in_the_report(self):
        """Whoever adds a kind of work to `JOB_PHASES` gives it a phase that `by_phase` and `ORE.md` know: another one would be left out of the first and stop the second."""
        self.assertLessEqual(set(hours.JOB_PHASES.values()), set(hours.ORDER))


class RealLogTest(RecordedBase):
    def test_the_load_log_of_a_real_campaign_adds_up(self):
        found = hours.entries(self.real())
        self.assertEqual(len(found), 18)  # the 19th step is the CPU reference of its proof, which held no GPU
        self.assertAlmostEqual(sum(entry["minutes"] for entry in found), 308.1, delta=0.1)
        phases = hours.by_phase(found)
        self.assertEqual(list(phases), ["quality", "baseline", "confirm", "improve", "by hand"])
        for phase, minutes in {"quality": 102.5, "baseline": 16.7, "confirm": 28.2, "improve": 159.9, "by hand": 0.8}.items():
            self.assertAlmostEqual(phases[phase], minutes, delta=0.1, msg=phase)
        parts: dict = {}
        for entry in found:
            if entry["phase"] == "improve":
                parts[entry["part"]] = parts.get(entry["part"], 0.0) + entry["minutes"]
        self.assertEqual(set(parts), {"explorations", "series", "profile", "pair", "planning"})  # no `proof`
        for part, minutes in {"explorations": 64.3, "series": 51.5, "profile": 22.4, "pair": 21.7, "planning": 0.0}.items():
            self.assertAlmostEqual(parts[part], minutes, delta=0.1, msg=part)
        self.assertEqual([entry["job"] for entry in found[:6]], ["j1", "j2", "j2", "j3", "j4", "j5"])
        self.assertEqual({entry["job"] for entry in found[6:]}, {"j6"})
        self.assertEqual({entry["cut"] for entry in found}, {False})

    def test_the_report_of_it_is_the_italian_line_and_the_table(self):
        self.real()
        self.assertEqual(self.report(REAL), [
            "In tutto 5,1 ore di GPU; la voce più lunga è quality, 33 %.",
            "",
            "| phase | part | holds | minutes | share | arms | minutes per arm | spared |",
            "|---|---|---:|---:|---:|---:|---:|---|",
            "| quality | - | 1 | 102.5 | 33 % | - | - | - |",
            "| baseline | - | 2 | 16.7 | 5 % | 2 | 8.3 | 0 |",
            "| confirm | drafter | 1 | 28.2 | 9 % | 4 | 7.1 | 0 |",
            "| improve | explorations | 6 | 64.3 | 21 % | 6 | 10.7 | 0 |",
            "| improve | series | 1 | 51.5 | 17 % | 4 | 12.9 | 0 |",
            "| improve | profile | 2 | 22.4 | 7 % | 2 | 11.2 | 0 |",
            "| improve | pair | 2 | 21.7 | 7 % | 2 | 10.9 | 0 |",
            "| improve | planning | 1 | 0.0 | 0 % | - | - | - |",
            "| by hand | probe | 2 | 0.8 | 0 % | 2 | 0.4 | 0 |",
            "| **total** | | 18 | 308.1 | | 22 | | 0 |"])


class ArmsTest(RecordedBase):
    """The arms that the hours went to: how many ran, how long one took, and which ones a rule spared."""

    def arm(self, name: str, started: float | None, **more) -> None:
        """The record of an arm, `name` its directory in the dossier of `t1`."""
        write(os.path.join(self.campaign.dir, name, "arm.json"), json.dumps({"started": None if started is None else at(started), "failed": None, "stopped": None, **more}))

    def held(self, minute: float, minutes: float, step: str, cut: bool = False) -> None:
        phase, part = hours.place(step, None)
        self.campaign.add_hold({"started": at(minute), "minutes": minutes, "phase": phase, "part": part, "step": step, "job": None, "cut": cut})

    def test_a_small_model_against_a_large_one_by_arm(self):
        """The 2B took 72.5 minutes and Muse 308.1. An arm of the profile took 3.5 minutes against 11.2, which is the model's speed; the arms that did not run are another part. The screen of the 2B did not try the
        micro-batch, because the loop had: ub128, ub256 and ub1024."""
        self.real()
        self.recorded(SMALL)
        lines = self.report(SMALL, "--against", REAL)
        self.assertEqual(lines[lines.index("Only %s ran: screen, adopt. Only %s ran: confirm, by hand." % (SMALL, REAL)) + 2:], [
            "The arms of %s against those of %s, and what the difference of the minutes comes from: how many arms ran whole, how long one took, and the rest, which is of the arms that did not." % (SMALL, REAL),
            "",
            "| phase | part | arms | minutes per arm | spared | how many | how long | the rest |",
            "|---|---|---|---|---|---:|---:|---:|",
            "| baseline | - | 2 against 2 | 2.2 against 8.3 | 0 against 0 | +0.0 | -12.2 | +0.0 |",
            "| screen | - | 10 against 0 | 1.4 against - | 3 left to the loop against 0 | +14.1 | +0.0 | +0.0 |",
            "| confirm | drafter | 0 against 4 | - against 7.1 | 0 against 0 | -28.2 | +0.0 | +0.0 |",
            "| improve | profile | 2 against 2 | 3.5 against 11.2 | 0 against 0 | +0.0 | -15.4 | +0.0 |",
            "| improve | pair | 2 against 2 | 3.2 against 10.9 | 0 against 0 | +0.0 | -15.4 | +0.0 |",
            "| improve | explorations | 1 against 6 | 3.2 against 10.7 | 0 against 0 | -53.6 | -7.5 | +0.0 |",
            "| improve | series | 0 against 4 | - against 12.9 | 0 against 0 | -51.5 | +0.0 | +0.0 |",
            "| by hand | probe | 0 against 2 | - against 0.4 | 0 against 0 | -0.8 | +0.0 | +0.0 |",
            "| **total** | | 17 against 22 | | 3 left to the loop against 0 | -120.1 | -50.6 | +0.0 |",
            "",
            "No arm ran in the rest of the difference: quality -65.0, adopt +0.1, improve (planning) +0.0."])
        self.assertIn("| improve | profile | 2 | 7.0 | 10 % | 2 | 3.5 | 0 | 22.4 | -15.4 |", lines)

    def test_what_a_rule_spared_is_named_and_is_not_the_speed_of_an_arm(self):
        """The fourth round of the third campaign: the second companion of the profile read one workload of three, both explorations were stopped after the first, and of a series that was refused three arms did not run."""
        self.recorded(LONG)
        lines = self.report(LONG)
        for row in ("| confirm | short1 | 1 | 0.0 | 0 % | 0 | - | 3 not run |",
                    "| improve | pair | 2 | 18.2 | 59 % | 2 | 9.1 | 0 |",
                    "| improve | profile | 2 | 10.2 | 33 % | 2 | 9.4 | 1 cut short |",  # 0.9 minutes of the companion are no speed of an arm
                    "| improve | explorations | 2 | 2.2 | 7 % | 2 | - | 2 cut short |",
                    "| **total** | | 7 | 30.6 | | 6 | | 3 not run, 3 cut short |"):
            self.assertIn(row, lines)

    def test_a_spared_arm_is_in_the_rest_and_not_in_the_speed(self):
        """Muse and the same Muse with the rule that cut the second companion short: one whole arm less, 0.9 minutes of it, and an arm that was 1.8 minutes quicker."""
        self.real()
        self.recorded(LONG)
        self.assertIn("| improve | profile | 2 against 2 | 9.4 against 11.2 | 1 cut short against 0 | -11.2 | -1.8 | +0.9 |", self.report(LONG, "--against", REAL))

    def test_an_arm_counts_in_the_hold_that_it_ran_in(self):
        """A hold of several arms is shared out by their starts. What ran in a hold that nobody knows (a batch of before the ledger) has no minutes, and so is no arm of the report."""
        self.held(0, 30, "series c1 of t1")
        self.held(100, 10, "overgear explore e1 of t1")
        for name, started in {"A1": 1, "B1": 11, "B2": 19, "A2": 60}.items():
            self.arm("series/c1/arms/" + name, started)
        self.arm("series/c2/arms/A1", 5)  # another series, whose hold is not known
        self.arm("explore/e1", 101)
        self.arm("explore/c1", 500)  # an exploration that is called as the series is
        lines = self.report("t1")
        self.assertIn("| confirm | c1 | 1 | 30.0 | 75 % | 3 | 10.0 | 0 |", lines)
        self.assertIn("| by hand | explore | 1 | 10.0 | 25 % | 1 | 10.0 | 0 |", lines)

    def test_the_arms_of_a_series_that_the_loop_put_aside_are_of_its_hold(self):
        """The loop renames a pair that cannot be read (`series/<sid>-off-card-1`) and makes it again under the same step: the hold keeps the first name."""
        self.held(0, 30, "series improve-r1-pair of t1")
        self.held(40, 20, "series improve-r1-pair of t1")
        self.held(70, 8, "series again-disturbed-2 of t1")
        for sid, started in {"improve-r1-pair-off-card-1": 1, "improve-r1-pair": 41}.items():
            self.arm("series/%s/arms/base1" % sid, started)
            self.arm("series/%s/arms/base2" % sid, started + 9)
        self.arm("series/again-disturbed-2/arms/A1", 71)  # a series that was called so from the beginning
        lines = self.report("t1")
        self.assertIn("| improve | pair | 2 | 50.0 | 86 % | 4 | 12.5 | 0 |", lines)
        self.assertIn("| confirm | again-disturbed-2 | 1 | 8.0 | 14 % | 1 | 8.0 | 0 |", lines)

    def test_every_reason_to_put_a_series_aside_is_known(self):
        words = re.findall(r'_aside\(\w+, result, "([a-z-]+)"', read(improve.__file__))
        self.assertEqual(sorted({"failed", *words}), sorted(hours.ASIDE))  # "failed" is the one that `_aside` takes when nobody says another

    def test_an_arm_that_did_not_end_well_is_counted_and_gives_no_length(self):
        """The first run of a disturbed arm took the card as the second did. An arm that failed ended early, and the hold that a kill cut has an arm with no record."""
        self.held(0, 40, "series c1 of t1")
        self.arm("series/c1/arms/A1/disturbed", 0)
        self.arm("series/c1/arms/A1", 10)
        self.arm("series/c1/arms/B1", 20, failed="the engine exited with -6 during a request")
        self.arm("series/c1/arms/B2", None, failed="refused before the engine started: not run: arm B1 failed, so no comparison of arm B2 can be judged")
        self.arm("series/c1/arms/A2", None, failed="refused before the engine started: it does not fit")
        self.held(50, 90, "series c1 of t1", cut=True)
        self.arm("series/c1/arms/C1", 51)
        self.assertIn("| confirm | c1 | 2 (1 cut) | 130.0 | 100 % | 4 | 10.0 | 1 not run |", self.report("t1"))

    def test_the_minutes_after_the_last_arm_that_has_a_record_are_of_none(self):
        """The first hold of series nv1 of DeepSeek: the old arm took 19.2 minutes, and the new one was stopped by hand 20.1 minutes later. A hold that is ended so is not cut, and the arm that was in it has no record."""
        self.held(0, 39.3, "series nv1 of t1")
        self.arm("series/nv1/arms/nvme1", 0.1)
        begins, ends = (datetime.fromisoformat(at(minute)).timestamp() for minute in (0.0, 19.2))
        write(os.path.join(self.campaign.dir, "series", "nv1", "progress.json"), json.dumps({"finished": ["nvme1"], "timing": {"nvme1": {"start": begins, "end": ends, "failed": False}}}))
        self.assertIn("| confirm | nv1 | 1 | 39.3 | 100 % | 1 | 19.2 | 0 |", self.report("t1"))

    def test_what_the_recipe_left_out_of_a_screen_is_spared(self):
        self.held(0, 12, "series screen of t1")
        self.held(20, 6, "series screen-p2 of t1")
        for name, started in {"screen/arms/base1": 0, "screen/arms/kvq8": 6, "screen-p2/arms/base1": 20}.items():
            self.arm("series/" + name, started)
        first = {"knob": "ubatch", "value": "ub1024", "reason": "slower"}
        write(os.path.join(self.campaign.dir, "screen", "CANDIDATES.json"), json.dumps({"by_recipe": [first, {**first, "value": "ub2048"}]}))
        write(os.path.join(self.campaign.dir, "screen", "CANDIDATES-p2.json"), json.dumps({"by_recipe": [first]}))  # the same value, left out again
        self.assertIn("| screen | - | 2 | 18.0 | 100 % | 3 | 6.0 | 2 left out by the recipe |", self.report("t1"))

    def test_a_screen_that_a_recipe_left_nothing_of_is_what_the_recipe_spared(self):
        """The next model like the 2B: the recipe that the 2B left judges the eight values that its screen tried, and the loop has tried the micro-batch. No arm is left, the phase is skipped and holds nothing: that is the
        largest saving that a recipe can make, ten arms and 14.1 minutes, and `0` there would call it none."""
        self.recorded(SMALL)
        following, kept = self.create("next"), json.loads(read(os.path.join(FIXTURES, "arms.json")))[SMALL]
        left = {"kv": ("kvf16", "kvq8"), "queue_off": ("queue_off",), "vk_nodes": ("nodes50", "nodes200"), "vk_mmvq": ("mmvq_off", "mmvq_force"), "vk_xfer": ("xfer",)}
        kept["files"]["screen/CANDIDATES.json"]["by_recipe"] = [{"knob": knob, "value": value, "reason": "slower"} for knob, values in left.items() for value in values]
        for name, record in kept["files"].items():
            if not name.startswith("series/screen/"):
                write(os.path.join(following.dir, name), json.dumps(record))
        for entry in kept["hours"]:
            if entry["phase"] != "screen":
                following.add_hold({**entry, "step": entry["step"].replace(SMALL, "next")})
        spared = "8 left out by the recipe, 3 left to the loop"
        lines = self.report("next", "--against", SMALL)
        for row in ("| screen | - | 0 | 0.0 | 0 %% | 0 | - | %s | 14.1 | -14.1 |" % spared,
                    "| screen | - | 0 against 10 | - against 1.4 | %s against 3 left to the loop | -14.1 | +0.0 | +0.0 |" % spared,
                    "| **total** | | 7 against 17 | | %s against 3 left to the loop | -14.1 | +0.0 | +0.0 |" % spared):
            self.assertIn(row, lines)
        self.assertIn("| screen | - | 0 | 0.0 | 0 % | 0 | - | " + spared + " |", self.report("next"))  # and with nothing beside it

    def test_a_knob_left_to_the_loop_counts_the_values_that_the_screen_would_have_tried(self):
        """Not those of a knob that does not apply to the base, nor a value that the base has already."""
        self.held(0, 12, "series screen of t1")
        kept = json.loads(read(os.path.join(FIXTURES, "arms.json")))[SMALL]["files"]
        plan = kept["screen/CANDIDATES.json"]
        write(os.path.join(self.campaign.dir, "intake.json"), json.dumps(kept["intake.json"]))
        for base, said in (({}, "3 left to the loop"), ({"ubatch": 256}, "2 left to the loop")):
            row = {"base": {**plan["base"], "options": {**plan["base"]["options"], **base}}, "row": {**plan["row"], **base}}
            write(os.path.join(self.campaign.dir, "screen", "CANDIDATES.json"), json.dumps({**plan, **row}))
            self.assertIn("| screen | - | 1 | 12.0 | 100 %% | 0 | - | %s |" % said, self.report("t1"))
        write(os.path.join(self.campaign.dir, "screen", "CANDIDATES.json"), json.dumps({**plan, "without": ["ub_moe", "ub_cache"]}))
        self.assertIn("| screen | - | 1 | 12.0 | 100 % | - | - | - |", self.report("t1"))


class LedgerTest(HoursBase):
    """What a hold adds to `stato.json` when it ends."""

    def test_a_hold_adds_its_minutes_and_its_wait_is_not_counted(self):
        os.makedirs(os.path.dirname(paths.gpu_lock_path()))
        holder = open(paths.gpu_lock_path(), "a", encoding="utf-8")
        self.addCleanup(holder.close)
        fcntl.flock(holder, fcntl.LOCK_EX)

        def note(text: str) -> None:
            if text == gate.LOCK_WAIT_NOTE:  # another command holds the GPU for half an hour more
                self.clock += 1800
                holder.close()

        with series.gpu_lock(note, "series c1 of t1", "t1"):
            self.assertEqual(self.ledger(), [])
            self.clock += 750
        [entry] = self.ledger()
        self.assertEqual(list(entry), ["started", "minutes", "phase", "part", "step", "job", "cut"])
        self.assertIsNotNone(datetime.fromisoformat(entry.pop("started")).tzinfo)
        self.assertEqual(entry, {"minutes": 12.5, "phase": "confirm", "part": "c1", "step": "series c1 of t1", "job": None, "cut": False})

    def test_a_count_under_the_lock_alone_is_the_campaigns(self):
        """`refusals-run` takes the lock with no campaign's name: its job says whose hold it is."""
        job = self.job("j3", ["refusals-run", "t1"], boot_id=BOOT)
        with mock.patch("sys.argv", ["__main__.py", "refusals-run", "t1"]), mock.patch.dict(os.environ, {ENV_JOB: job}):
            with series.gpu_lock(self.notes.append):
                self.clock += 600
        [entry] = self.ledger()
        self.assertEqual((entry["phase"], entry["part"], entry["step"], entry["job"], entry["minutes"]), ("quality", "-", "overgear refusals-run t1", "j3", 10.0))

    def test_a_series_in_a_batch_counts_for_its_campaign(self):
        self.job("j1", ["series", "run", "t1", "baseline"], at(0), at(16))  # the campaign's own `j1`, of before the load log
        batch_job = self.job("j1", ["batch", "run", "b1", "--here"], dossier=os.path.join(paths.lab_root(), "batches", "b1"), boot_id=BOOT)
        with mock.patch.dict(os.environ, {ENV_JOB: batch_job}), series.gpu_lock(self.notes.append, "batch b1"):
            self.clock += 300  # the checks of the batch's own jobs
            with hours.counted("series exam-x1 of t1", "t1", self.notes.append):
                self.clock += 1200
        [entry] = self.ledger()
        self.assertEqual((entry["phase"], entry["part"], entry["job"], entry["minutes"]), ("confirm", "exam-x1", None, 20.0))
        self.assertEqual(hours.by_phase(hours.entries(self.campaign)), {"baseline": 16.0, "confirm": 20.0})

    def test_a_duel_and_a_batch_add_to_no_campaign(self):
        """`gpu_hold` passes the duel's own name as the campaign's, and a duel may be called what a campaign is called."""
        duel = self.job("j1", ["duel-run", "t1"], dossier=os.path.join(paths.campaign_root(), "duels", "t1"), boot_id=BOOT)
        own = self.job("j2", ["duel-run", "t1"], boot_id=BOOT)  # the same as a job of the campaign: `run t1 -- duel-run t1`
        steps = ("duel t1", "batch t1", "exams verify t1")
        for job in (duel, own):
            with mock.patch.dict(os.environ, {ENV_JOB: job}):
                for step in steps:
                    self.hold(10, step)
        self.assertEqual(self.ledger(), [])
        self.log(*(line for number, step in enumerate(steps) for line in (begin(number * 20, step, job=duel), end(number * 20 + 10), begin(number * 20 + 10, step, job=own), end(number * 20 + 20))))
        self.assertEqual(hours.entries(self.campaign), [])

    def test_a_ledger_that_cannot_be_written_fails_no_hold(self):
        ran = []
        own = KeyError("the body's own")
        with mock.patch.object(Campaign, "add_hold", side_effect=OSError(28, "No space left on device")):
            with series.gpu_lock(self.notes.append, "series c1 of t1", "t1"):
                ran.append(1)
            with self.assertRaises(KeyError) as caught, series.gpu_lock(self.notes.append, "series c1 of t1", "t1"):
                raise own
        write(os.path.join(self.campaign.dir, "stato.json"), "{")  # and a dossier that cannot be read
        with series.gpu_lock(self.notes.append, "series c1 of t1", "t1"):
            ran.append(2)
        with series.gpu_lock(mock.Mock(side_effect=OSError(28, "No space left on device")), "series c1 of t1", "t1"):  # and a full disk, which takes no line of the job's log either
            ran.append(3)
        self.assertEqual(ran, [1, 2, 3])
        self.assertIs(caught.exception, own)
        self.assertEqual(len(self.notes), 3, self.notes)
        for text in self.notes:
            self.assertRegex(text, r"\Athe hours of the campaign lack this hold \((OSError|CampaignError): [^\n]*\)[^\n]*\Z")

    def test_a_hold_that_ends_in_an_error_counts(self):
        with self.assertRaises(KeyError), series.gpu_lock(self.notes.append, "series c1 of t1", "t1"):
            self.clock += 90
            raise KeyError("x")
        self.assertEqual([entry["minutes"] for entry in self.ledger()], [1.5])
        self.assertEqual(self.notes, [])

    def test_a_hold_of_no_campaign_is_counted_nowhere_and_says_nothing(self):
        self.hold(5, "overgear machine", None)
        self.hold(5, "series s1 of nobody", "nobody")  # no such dossier
        with mock.patch.dict(os.environ, {ENV_JOB: self.job("j1", ["bump-run", "p1"], dossier=os.path.join(paths.lab_root(), "bumps", "p1"), boot_id=BOOT)}):
            self.hold(5, "bump build p1", None)
        self.assertEqual((self.ledger(), self.notes), ([], []))


class LoadLogTest(HoursBase):
    """What the load logs have and the ledger lacks, and the jobs of before them."""

    def test_a_hold_that_was_killed_is_counted_once_and_marked_cut(self):
        job = self.job("j1", ["series", "run", "t1", "c1"], boot_id=BOOT)
        self.log(begin(0, "series c1 of t1", pid=gone(), job=job), figures(0), figures(9.5), begin(30, "series s1 of t2", campaign="t2"), figures(30), end(50), boot=BOOT)
        wanted = {"started": at(0), "minutes": 9.5, "phase": "confirm", "part": "c1", "step": "series c1 of t1", "job": "j1", "cut": True}  # its own last line, not the other hold's
        self.assertEqual(hours.entries(self.campaign), [wanted])
        for _ in range(2):  # the command puts it in the ledger, and finds it there the second time
            self.assertEqual(self.cli("hours", "t1")[0], 0)
            self.assertEqual(self.ledger(), [wanted])
        self.assertEqual(hours.entries(self.campaign), [wanted])
        self.assertIn("| confirm | c1 | 1 (1 cut) | 9.5 | 100 % | - | - | - |", read(os.path.join(self.campaign.dir, "ORE.md")))

    def test_a_step_of_the_cpu_after_a_killed_hold_adds_no_minute_to_it(self):
        """A CPU reference that began seven hours after the kill, and the build of a batch before its own hold, write their figures in the same log: the killed hold ends at its own last line, in the ledger for good."""
        job = self.job("j1", ["series", "run", "t1", "c1"], boot_id=BOOT)
        killed = (begin(0, "series c1 of t1", pid=gone(), job=job), figures(0), figures(9.5))
        reference = (begin(420, "numerics reference of t2", pid=101, campaign="t2", gpu=False), figures(420), figures(495), end(495, pid=101))
        build = (begin(60, "batch build of base variant v1", pid=102, campaign=None, gpu=False), figures(60), figures(74), begin(74, "batch b1", pid=102, campaign=None), figures(74), end(90, pid=102))
        for what, after in {"nothing after it": reference, "another hold after it": (*reference, begin(500, "series s1 of t2", campaign="t2"), figures(500), end(510)), "the build of a batch, then its hold": build}.items():
            with self.subTest(what):
                self.log(*killed, *after, boot=BOOT)
                self.assertEqual([(entry["minutes"], entry["cut"]) for entry in hours.entries(self.campaign)], [(9.5, True)])
        self.assertEqual(self.cli("hours", "t1")[0], 0)
        self.assertEqual([entry["minutes"] for entry in self.ledger()], [9.5])

    def test_a_hold_with_no_end_is_cut_unless_it_can_run_now(self):
        cases = {"its process is gone": (BOOT, gone(), ()), "it is of another boot, where the pid was another's": (OLD, os.getpid(), ()),
                 "its process lives, and the lock was given again": (BOOT, os.getpid(), (begin(30, "series s1 of t2", campaign="t2"), end(50)))}
        for what, (boot, pid, after) in cases.items():
            with self.subTest(what):
                path = self.log(begin(0, "series c1 of t1", pid=pid), figures(0), figures(4), *after, boot=boot)
                self.assertEqual([(entry["minutes"], entry["cut"]) for entry in hours.entries(self.campaign)], [(4.0, True)])
                os.unlink(path)
        self.log(begin(0, "series c1 of t1"))  # it was gone before its first line
        self.assertEqual([(entry["minutes"], entry["cut"]) for entry in hours.entries(self.campaign)], [(0.0, True)])

    def test_a_hold_that_runs_now_is_not_cut(self):
        with mock.patch.object(powerlog, "ACTIVE", True), series.gpu_lock(self.notes.append, "series c1 of t1", "t1"):
            self.assertEqual(hours.entries(self.campaign), [])
            code, out, _ = self.cli("hours", "t1")
            self.assertEqual(code, 0)
            self.assertRegex(out, r"(?m)^now: `series c1 of t1` holds the GPU since \S+, \d+\.\d minutes: not in the table$")
            self.assertNotIn("now:", read(os.path.join(self.campaign.dir, "ORE.md")))  # the file is read when it no longer is
            self.assertEqual(self.ledger(), [])
            self.clock += 60
        self.assertEqual([(entry["minutes"], entry["cut"]) for entry in hours.entries(self.campaign)], [(1.0, False)])  # over: the ledger and the log have it, and it is one
        self.assertNotIn("now:", self.cli("hours", "t1")[1])
        self.assertEqual(len(self.ledger()), 1)

    def test_a_step_that_was_refused_is_no_hold(self):
        with mock.patch.object(powerlog, "ACTIVE", True), mock.patch.object(powerlog, "guard", side_effect=powerlog.PowerOffError("the machine went off")):
            with self.assertRaises(powerlog.PowerOffError), series.gpu_lock(self.notes.append, "series c1 of t1", "t1"):
                self.fail("the body ran")
        self.assertEqual((self.ledger(), hours.entries(self.campaign)), ([], []))

    def test_a_job_of_before_the_load_log_counts_whole(self):
        self.job("j1", ["series", "run", "t1", "baseline"], at(0), at(16.5))
        self.job("j2", ["series", "resume", "t1", "c1"], at(20), at(30))
        self.job("j3", ["explore-run", "t1", "/a/arm.json", "--name", "e1"], at(40), at(45))
        self.job("j4", ["batch", "run", "b1", "--here"], at(50), at(60))  # of no phase: what it ran for a campaign is in no job of its own
        self.job("j5", ["series", "run", "t1", "c2"], at(70))  # no end
        self.job("j6", ["series", "new", "t1", "c3"], at(70), at(71))  # it ran nothing
        self.assertEqual(hours.entries(self.campaign), [
            {"started": at(0), "minutes": 16.5, "phase": "baseline", "part": "-", "step": "series baseline of t1", "job": "j1", "cut": False},
            {"started": at(20), "minutes": 10.0, "phase": "confirm", "part": "c1", "step": "series c1 of t1", "job": "j2", "cut": False},
            {"started": at(40), "minutes": 5.0, "phase": "by hand", "part": "explore", "step": "overgear explore-run t1 /a/arm.json --name e1", "job": "j3", "cut": False}])
        self.assertEqual(self.cli("hours", "t1")[0], 0)
        self.assertEqual(self.ledger(), [])  # their files stay in the dossier: they are read again each time

    def test_a_job_that_held_no_gpu_counts_nothing(self):
        """A job that names its boot ran under the load log, so one that has no hold there held no GPU: it took what another made, or ended before its hold."""
        self.job("j1", ["same-run", "t1", "/a/arm.json"], at(0), at(2), boot_id=OLD)
        self.job("j2", ["numerics-run", "t1"], at(10), at(90), boot_id=None)  # the boot's id could not be read
        self.log(begin(10, "numerics reference of t1", gpu=False), figures(80), end(90))
        self.assertEqual(hours.entries(self.campaign), [])

    def test_the_ledger_and_the_log_are_matched_one_for_one(self):
        step = "overgear improve of t1: which series ran this start"
        self.campaign.add_hold({"started": at(0.6), "minutes": 0.05, "phase": "improve", "part": "planning", "step": step, "job": None, "cut": False})
        self.log(begin(0, step, pid=gone()), figures(0.4), begin(0.5, step), end(0.55), begin(40, step), end(41))
        found = hours.entries(self.campaign)
        self.assertEqual([(entry["started"], entry["minutes"], entry["cut"]) for entry in found], [(at(0.6), 0.05, False), (at(0), 0.4, True), (at(40), 1.0, False)])

    def test_an_entry_and_a_hold_of_the_log_are_the_same_when_they_began_within_a_minute(self):
        self.log(begin(0, "series c1 of t1"), end(30))
        self.campaign.add_hold({"started": at(1), "minutes": 29.0, "phase": "confirm", "part": "c1", "step": "series c1 of t1", "job": None, "cut": False})
        self.assertEqual([entry["minutes"] for entry in hours.entries(self.campaign)], [29.0])
        self.log(begin(-0.1, "series c1 of t1"), end(30))
        self.assertEqual([entry["minutes"] for entry in hours.entries(self.campaign)], [29.0, 30.1])

    def test_a_hold_is_of_one_campaign_alone(self):
        """The name that a hold gives comes before the dossier of its job, in the log as in the ledger: a hold that was killed goes where it would have gone."""
        self.create("t2")
        upgrade = self.job("j1", ["upgrade-run", "u1"], dossier=os.path.join(paths.lab_root(), "upgrades", "u1"), boot_id=OLD)
        self.log(begin(0, "series c1 of t2", campaign="t2", job=self.job("j1", ["series", "run", "t2", "c1"], boot_id=OLD)), end(10),
                 begin(20, "series baseline of t2", campaign="t2", job=upgrade), figures(25))
        self.assertEqual(hours.entries(self.campaign), [])
        found = hours.entries(Campaign.open(paths.campaign_root(), "t2"))
        self.assertEqual([(entry["step"], entry["minutes"], entry["job"], entry["cut"]) for entry in found], [("series c1 of t2", 10.0, None, False), ("series baseline of t2", 5.0, None, True)])

    def test_a_job_whose_file_is_gone_leaves_its_step_to_decide(self):
        self.log(begin(0, "overgear refusals-run t1", campaign=None, job=os.path.join(self.campaign.dir, "jobs", "j9.json")), end(10))
        self.assertEqual([(entry["phase"], entry["job"]) for entry in hours.entries(self.campaign)], [("quality", "j9")])


class CommandTest(HoursBase):
    def test_two_campaigns_are_compared_by_row(self):
        self.create("t2")
        self.hold(60, "series baseline of t1")
        self.hold(30, "series improve-r1-best of t1")
        self.hold(10, "numerics of t1")
        self.hold(40, "series baseline of t2", "t2")
        self.hold(35, "series improve-r1-best of t2", "t2")
        self.hold(5, "series screen of t2", "t2")
        code, out, _ = self.cli("hours", "t1", "--against", "t2")
        self.assertEqual(code, 0)
        text = read(os.path.join(self.campaign.dir, "ORE.md"))
        self.assertTrue(out.startswith(text))
        self.assertEqual(text.splitlines(), [
            "In tutto 1,7 ore di GPU; la voce più lunga è baseline, 60 %.",
            "",
            "| phase | part | holds | minutes | share | arms | minutes per arm | spared | t2 | difference |",
            "|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
            "| baseline | - | 1 | 60.0 | 60 % | - | - | - | 40.0 | +20.0 |",
            "| screen | - | 0 | 0.0 | 0 % | - | - | - | 5.0 | -5.0 |",
            "| numerics | - | 1 | 10.0 | 10 % | - | - | - | 0.0 | +10.0 |",
            "| improve | series | 1 | 30.0 | 30 % | - | - | - | 35.0 | -5.0 |",
            "| **total** | | 3 | 100.0 | | - | | - | 80.0 | +20.0 |",
            "",
            "Only t1 ran: numerics. Only t2 ran: screen."])
        self.assertFalse(os.path.exists(os.path.join(paths.campaign_root(), "t2", "ORE.md")))  # the other one is only read

    def test_the_command_keeps_what_only_the_log_had(self):
        """The load logs of 30 boots are kept, and the hours of a campaign are the baseline of the ones after it."""
        path = self.log(begin(0, "series baseline of t1"), end(16), begin(20, "overgear probe p1 of t1", pid=gone()), figures(21))
        code, first, _ = self.cli("hours", "t1")
        self.assertEqual(code, 0)
        text = read(os.path.join(self.campaign.dir, "ORE.md"))
        self.assertEqual(sum(entry["minutes"] for entry in self.ledger()), 17.0)
        os.unlink(path)
        self.assertEqual(self.cli("hours", "t1"), (0, first, ""))
        self.assertEqual(read(os.path.join(self.campaign.dir, "ORE.md")), text)
        self.assertEqual(len(self.ledger()), 2)

    def test_the_duels_that_the_quality_report_cites_have_a_line_of_their_own_and_are_not_in_the_total(self):
        self.hold(30, "series baseline of t1")
        write(os.path.join(self.campaign.dir, "quality", "QUALITY.json"), json.dumps({"duels": [{"name": "d1", "rows": []}, {"name": "d2", "rows": []}, {"name": "d3", "rows": []}]}))
        self.log(begin(0, "duel d1", campaign="d1"), end(20), begin(30, "duel d1", campaign="d1", pid=gone()), figures(31.5), begin(40, "duel d10", campaign="d10"), end(50))
        self.job("j1", ["duel-run", "d2"], at(0), at(83), dossier=os.path.join(paths.campaign_root(), "duels", "d2"))  # of before the load log, or of a boot whose log is gone
        self.cli("hours", "t1")
        text = read(os.path.join(self.campaign.dir, "ORE.md"))
        self.assertIn("| **total** | | 1 | 30.0 | | - | | - |\n", text)
        self.assertEqual(text.splitlines()[-1], "Not in the total, because other campaigns may cite them too: duel d1, 21.5 minutes; duel d2, 83.0 minutes; duel d3, minutes not known.")

    def test_a_campaign_with_no_hold_says_so(self):
        self.assertEqual(self.cli("hours", "t1")[0], 0)
        self.assertEqual(read(os.path.join(self.campaign.dir, "ORE.md")), "Nessuna ora di GPU: questa campagna non ha ancora tenuto la scheda.\n")

    def test_what_cannot_be_compared_is_an_error_of_one_line(self):
        for argv, says in ((("hours", "nobody"), "no campaign 'nobody'"), (("hours", "t1", "--against", "nobody"), "no campaign 'nobody'"), (("hours", "t1", "--against", "t1"), "another campaign")):
            with self.subTest(argv=argv):
                code, _, err = self.cli(*argv)
                self.assertEqual(code, 1)
                self.assertRegex(err, r"\Aovergear: [^\n]*%s[^\n]*\n\Z" % says)
        self.assertFalse(os.path.exists(os.path.join(self.campaign.dir, "ORE.md")))

    def test_the_command_is_one_of_overgears(self):
        self.assertIn("hours", cli.MODULES)


if __name__ == "__main__":
    unittest.main()
