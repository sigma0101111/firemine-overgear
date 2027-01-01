"""Tests of `improve`, the loop that profiles, tries the cures and goes on until nothing is left to gain.

The loop itself runs on made-up hands (`FakeHands`): a world is a table of what each engine option does to the speed of each workload, the findings that its profile has, and what a step
leaves on the disk (an exploration or a series that is done is done, whoever asks again), so that a loop can be killed at any step and taken up again, and the arms that really ran can be
counted. The real hands are tested below with the real `explore` and `series` over a stand-in for the arm, and no engine starts anywhere.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from firemine import classify, config as firemine_config
from firemine.registry import Registry
from firemine.supervisor import CARD_STUCK
from overgear import adopt, answers, arms, campaign, changes, cli, code, cookbook, drafters, experts, explore, findings, flags, fsio, handoff, improve, jobs, kernel, knobs, launcher, machine, ncnumerics, numerics, phases, powerlog, profile, rules, scout, series, stats, steps, trees, variants
from overgear import workloads as catalog
from tests.launcher import fixtures

from . import fast
from .test_arms import CONTEXT, TIMING_ENGINE
from .test_counters import MEASURED, THREE, measured, start_of
from .test_explore import OFF_CARD, OFF_CARD_SAYS, around, made_up, sent
from .test_ncnumerics import NcBase, TEMPLATE
from .test_findings import MACHINE
from .test_numerics import NumericsBase
from .test_phases import PhasesBase
from .test_profile import CONC_BLOCK, repeated
from .test_series import unused_port

ENGINE = "strata-nemochonk"
SECTION = "strata_nemochonk"
BASE_SPEEDS = {"u2": 80.0, "u5": 110.0, "ccn": 100.0, "w4": 60.0, "ccn.read": 800.0, "w4.read": 900.0}  # the prompt readings are for the hands that look at them (`ColdHands`)


class Killed(BaseException):
    """The loop's process dies here."""


def arm(**fields) -> arms.ArmSpec:
    return arms.ArmSpec(**{"name": "start", "model_id": "m", "engine": ENGINE, "options": {"max_context": 4096}, "extra_argv": [], "env": {}, "workloads": ["u2"], **fields})


def args_of(spec: arms.ArmSpec) -> list:
    """What the arm adds to the start, in words: the engine's arguments, then its options (`ubatch=1024`) and variables."""
    return changes.words(changes.of_arm(spec))


def cure_arm(*words: str, ladder: dict | None = None, what: str = "an option") -> dict:
    return {"kind": "arm", "extra_args": list(words), "what": what, **({"ladder": ladder} if ladder else {})}


def cure_option(value: int, name: str = "ubatch", ladder: list | None = None, **more) -> dict:
    return {"kind": "arm", "options": {name: value}, "what": "an option of the launcher", **({"ladder": {"option": name, "values": ladder}} if ladder else {}), **more}


def finding(name: str, *cures: dict, part: str = "trunk", workload: str | None = None, says: str | None = None) -> dict:
    return {"id": name, "part": part, "workload": workload, "value": 0.4, "min": 0.15, "direction": "over", "says": says or "%s is slow: 40 %% of a step" % name, "cures": list(cures)}


def seed(change: dict, gain: float = 9.0, campaign: str = "cousin", exact: str | None = "rounding", numerics: str | None = None) -> dict:
    """What won on a model like this one, as `cookbook_advice.seeds` says it."""
    return {"key": improve.cure_key({"kind": "arm", **change}), "change": change, "class": {"exact": exact, "numerics": numerics}, "what": "what a series called faster in %s" % campaign,
            "why": "`%s` was faster in %s (2026-12-19, u2 +%.1f %%)" % (" ".join(changes.words(change)), campaign, gain)}


def loss(change: dict, skips: bool = True, campaign: str = "cousin") -> dict:
    """What a series called slower, as `cookbook_advice.lost` says it."""
    return {"settings": changes.settings(change), "why": "`%s` was slower in %s (2026-12-19, u2 -4.0 %%)" % (" ".join(changes.words(change)), campaign), "skips": skips}


MAKE = {"kind": "make", "what": "the draft vocabulary", "file": "{draft_vocab}", "command": "scripts/make-mtp-vocab.py", "unless_flag": "--draft-vocab"}
USE = cure_arm("--draft-vocab", "{draft_vocab}", what="read only those rows")
SIMULATE = {"kind": "simulate", "what": "the expert rule", "command": "scripts/overgear experts simulate"}
PORT = {"kind": "port", "what": "the wider instruction set", "patch": "scripts/strata-nemochonk-patches/0002-avx512.patch"}
FOREIGN = {"kind": "port", "what": "fuse the kernels", "patch": "scripts/strata-patches/0007-fewer-launches.patch"}
PATCH = {"kind": "patch", "what": "write a faster kernel"}
WORDS = {"kind": "words", "says": "faster RAM"}
STEPS = "1024:270336,2048:131072"  # what llama-vulkan said of DeepSeek V4.1 Flash at 524,288 tokens, with experts of 36 layers in the RAM (`overgear steps`, 2026-12-29)
ADOPTED = "the arm that the campaign adopted (numbers)"  # where the start of a loop is from after an adoption


class World:
    """What the loop acts on: `gains` is {a word of the engine's arguments, or a patch: {workload: factor}} (a word counts when it is in the arm's arguments), `rules` are functions of the
    arm's words that give a factor more (cures that cancel each other), `series_gains` replaces a gain when the arm is judged in a series (better alone, slower there)."""

    def __init__(self, findings, gains: dict, rules: tuple = (), series_gains: dict | None = None, parts: tuple = ()):
        self.findings = findings if callable(findings) else lambda words: findings
        self.gains, self.rules, self.series_gains, self.parts = gains, rules, series_gains or {}, list(parts)
        self.binary, self.configured = "b1", "config 1"
        self.variants: dict = {}
        self.ran: list = []  # what really ran, in order: a step that finds its result done does not run
        self.done: dict = {}
        self.series: dict = {}  # "<sid>/<arm>" -> (the arm's words and variant, binary)
        self.jobs: list = []
        self.worked: dict = {}
        self.seen: dict = {}  # {the key of a cure: what the cookbook says of an exploration of it that gave nothing or was worse}
        self.seeds: list = []  # what won on models like this one, as `cookbook_advice.seeds` says it (`seed`)
        self.lost: list = []  # what a series called slower, as `cookbook_advice.lost` says it (`loss`)
        self.reopened: list = []  # what the campaign closed under other conditions, as `improve.reopened` says it
        self.elsewhere: dict = {}  # {the number of a round: what is another now than when it ran, as `conditions.changed` says it}
        self.launcher: dict = {}  # the options that the launcher chose for the start by itself: the base does not say them
        self.unknown: set = set()  # flags that the engine does not have
        self.fails: set = set()
        self.hung = False  # no engine starts
        self.behind = False  # the launcher's build has other patches than the repository: no arm of it runs
        self.unjudged = 0  # how many of the next series have no verdict (a disturbed machine)
        self.withheld = 0
        self.loud: set = set()  # the explorations and the series, by name, that the machine was not quiet for
        self.broken: set = set()  # words of an arm whose answers are not the model's (`overgear.answers`)
        self.far = 0  # how many of the next explorations find their engine far from the base's (`overgear.same`): no timed arm
        self.engine = ENGINE
        self.steps: str | None = None  # the larger steps for a prompt that the launcher gives the start once they are measured; None for a start that it gives none
        self.proofs: dict = {}  # {the id of a series: what its proof says (`passed`, `not passed`, `not made`)}: a series that is not here passes
        self.proved: list = []  # (the series, the name and the engine's words of the arm that was proved), in order

    def speeds(self, spec: arms.ArmSpec, judged: bool = False) -> dict:
        return self.speeds_of(args_of(spec), spec.variant, judged)

    def speeds_of(self, words: list, variant: str | None, judged: bool = False) -> dict:
        words = words + (self.variants[variant] if variant else [])
        found = dict(BASE_SPEEDS)
        pairs = {" ".join(pair) for pair in zip(words, words[1:])} | set(words)
        for key, gain in self.gains.items():
            if key in pairs:
                gain = self.series_gains.get(key, gain) if judged else gain
                found = {workload: speed * (gain if isinstance(gain, float) else gain.get(workload, 1.0)) for workload, speed in found.items()}
        for rule in self.rules:
            found = {workload: speed * rule(pairs) for workload, speed in found.items()}
        return found


class FakeHands:
    """The hands of a loop on a `World`. `die` is the number of the call at which the process dies, after the call has done its work and before the loop hears of it (`before`: before its work); with `one_step` it dies after the first work that was not done before."""

    def __init__(self, world: World, die: int | None = None, before: bool = False, stop_at: str | None = None, root: str | None = None, one_step: bool = False):
        self.world, self.die, self.before, self.calls, self.stop_at, self.root, self.one_step = world, die, before, 0, stop_at, root, one_step

    def _once(self, name: str, work):
        self.calls += 1
        if self.calls == self.die and self.before:
            raise Killed(name)
        new = name not in self.world.done
        if new:
            self.world.ran.append(name)
            self.world.done[name] = work()
        if self.stop_at == name:
            with open(os.path.join(self.root, improve.STOP_FILE), "w", encoding="utf-8") as stream:
                stream.write("now")
        if self.calls == self.die or (self.one_step and new):
            raise Killed(name)
        return copy.deepcopy(self.world.done[name])

    def rounds_taken(self):
        return max([int(re.match(r"improve-r(\d+)-", name).group(1)) for name in self.world.done if re.match(r"improve-r(\d+)-", name)] or [0])

    def identity(self, spec):
        given = [self.world.steps] if "steps" in self.world.done else []
        return {"binary": self.world.binary + ("+" + spec.variant if spec.variant else ""), "launch": " ".join([self.world.configured, *args_of(spec), *given])}

    def lacks_steps(self, spec):
        return self.world.steps is not None and "steps" not in self.world.done

    def measure_steps(self, spec, notes):
        self._once("steps", lambda: self.world.steps)

    def runnable(self, spec):
        if spec.variant or not self.world.behind:
            return spec
        return dataclasses.replace(spec, variant=self._once("build the base", lambda: self.world.variants.update({"v-base": []}) or "v-base"))

    def settings(self, spec):
        return changes.choices(changes.of_arm(spec))

    def profile(self, spec, sid):
        return self._once(sid, lambda: {"sid": sid, "file": "/dossier/%s/PROFILE.json" % sid})

    def findings(self, profile, spec):
        start = {"flags": changes.start_flags(["engine", *changes.engine_args(spec)]), "options": {**self.world.launcher, **spec.options}, "env": changes.engine_env(spec)}
        return {"start": start, "parts": copy.deepcopy(self.world.parts), "findings": copy.deepcopy(self.world.findings(args_of(spec) + (self.world.variants[spec.variant] if spec.variant else []))), "notes": []}

    def worked(self, engine):
        return dict(self.world.worked)

    def seen(self, engine):
        return dict(self.world.seen)

    def seeds(self, engine):
        return copy.deepcopy(self.world.seeds)

    def lost(self, engine):
        return copy.deepcopy(self.world.lost)

    def reopened(self, engine):
        return copy.deepcopy(self.world.reopened)

    def elsewhere(self, round_):
        return dict(self.world.elsewhere.get(round_["n"], {}))

    def against(self, spec, workloads):
        for name, (words, variant, binary) in reversed(list(self.world.series.items())):
            if (words, variant, binary) == (args_of(spec), spec.variant, self.world.binary):
                return name
        return None

    def pair(self, spec, sid, workloads):
        def run():
            self.world.series[sid + "/base1"] = (args_of(spec), spec.variant, self.world.binary)
            return sid + "/base1"
        return self._once(sid, run)

    def begun(self, sid):
        return sid in self.world.done

    def check(self, spec):
        for word in args_of(spec):
            if word in self.world.unknown:
                raise improve.Refused("the engine's help has no %s" % word)

    def explore(self, spec, against, workloads, name, whole=False):
        def run():
            record = {"says": "unclear", "cells": {}, "failed": None, "stopped": None, "incomparable": [], "withheld": None, "notes": []}
            words, variant, binary = self.world.series[against]
            if binary != self.world.binary:
                return {**record, "incomparable": ["engine binary: another one"]}
            if set(args_of(spec)) & self.world.fails or self.world.hung:
                return {**record, "failed": "engine exited 1 before it was ready"}
            base, speeds = self.world.speeds_of(words, variant), self.world.speeds(spec)
            for workload in workloads:
                if record["stopped"]:
                    record["cells"][workload] = {"says": "unclear", "why": "not run: " + record["stopped"], "requests": {}}
                    continue
                speed = speeds[workload]
                change = speed / base[workload] - 1
                record["cells"][workload] = {"says": "better" if change > 0.02 else "worse" if change < -0.02 else "unclear", "median": speed, "base_median": base[workload], "vs_base": change}
                if change < -0.06 and workload != workloads[-1] and not whole:  # as `explore.far_worse`
                    record["stopped"] = "%s is far under the base" % workload
            said = {cell["says"] for cell in record["cells"].values()}
            record["says"] = "better" if "better" in said and "worse" not in said else "worse" if "worse" in said and "better" not in said else "unclear"
            if set(args_of(spec)) & self.world.broken:
                says = "9 of 22 answers ended before the token limit more often in it than in the base: the engine may no longer compute the model"
                for cell in record["cells"].values():  # as `explore._judged`: the figures stay, and no cell has a word
                    cell["says"] = "unclear"
                return {**record, "says": "unclear", "withheld": says, "answers": {"says": says, "pairs": [], "not_compared": []}}
            if self.world.withheld or name in self.world.loud:
                self.world.withheld -= bool(self.world.withheld)
                return {**record, "says": "unclear", "withheld": "the machine was not quiet"}
            if self.world.far:
                self.world.far -= 1
                return {**record, "says": "unclear", "cells": {}, "withheld": "far: the new engine does not compute the base's distributions", "same": {"says": "far", "sentence": "far: ..."}}
            return record
        return self._once(name, run)

    def judge(self, base, new, sid, workloads):
        def run():
            if self.world.unjudged or sid in self.world.loud:
                self.world.unjudged -= bool(self.world.unjudged)
                return {"verdicts": {workload: "not evaluated (arm disturbed)" for workload in workloads}, "change_pct": {}}
            old, changed = self.world.speeds(base, True), self.world.speeds(new, True)
            change = {workload: (changed[workload] / old[workload] - 1) * 100 for workload in workloads if workload in old}
            self.world.series[sid + "/old1"] = (args_of(base), base.variant, self.world.binary)
            self.world.series[sid + "/new1"] = (args_of(new), new.variant, self.world.binary)
            return {"verdicts": {workload: stats.FASTER if value > 3 else stats.SLOWER if value < -3 else stats.NO_DIFFERENCE for workload, value in change.items()}, "change_pct": change}
        return self._once(sid, run)

    def make(self, cure, spec):
        return self._once("make " + cure["file"], lambda: {cure["file"].strip("{}"): "/made/list.txt"})

    def simulate(self, cure, spec, name):
        values = [value for value in ("128", "256") if (value,) != self.settings(spec).get("--expert-heat")]  # only a rule that costs less than the base's own is worth an arm
        return self._once("simulate " + name, lambda: {"extra_args": ["--expert-heat", values[0]], "ladder": {"flag": "--expert-heat", "values": values}, "says": "the best rule is --expert-heat %s" % values[0]})

    def build(self, spec, patches):
        known = (self.world.variants[spec.variant] if spec.variant else []) + patches
        name = "v-" + "-".join(sorted(os.path.basename(patch)[:4] for patch in known))

        def run():
            self.world.variants[name] = known
            return name
        return self._once("build " + name, run)

    def prove(self, spec, sid, base=None, bitwise=None, classes=None):
        """The proof of the arm that a series called faster: it passes unless the world says another word. What it says is the world's, and the arm that it was made for is the series'. A llama.cpp arm is given
        the arm that its numbers are compared with, that arm with the cures that promise the same bits, and the classes of what differs."""
        def run():
            says = self.world.proofs.get(sid, improve.PASSED)
            self.world.proved.append((sid, spec.name, args_of(spec)) + (() if base is None else (args_of(base), args_of(bitwise), classes)))
            return {"says": says, "name": sid, "directory": "/dossier/engine-numerics-%s" % sid, "file": None if says == improve.NOT_MADE else "/dossier/engine-numerics-%s/ENGINE-NUMERICS.json" % sid,
                    "sentence": {improve.PASSED: "figures of %s" % sid, improve.NOT_PASSED: "the decode path is degraded", improve.NOT_MADE: "the engine has no --dump-list"}[says]}
        return self._once("prove " + sid, run)

    def next_steps(self, spec, whole=None):
        self.world.whole = whole
        return ["adopt %s" % " ".join(args_of(spec))] + ([] if whole is None or not whole["proofs"] else ["numerics %s" % ", ".join(proof["says"] for proof in whole["proofs"])])

    def family_job(self, label, family, profile, why, recipe=True):
        def run():
            self.world.jobs.append((label, family, profile["sid"], why, *([] if recipe else ["whatever the recipe says"])))
            return "c%d" % len(self.world.jobs)
        return self._once("job " + label, run)

    def port_job(self, label, engine, patch, why):
        def run():
            self.world.jobs.append((label, engine, patch, why))
            return "c%d" % len(self.world.jobs)
        return self._once("job " + label, run)

    def upstream_jobs(self, label, engine, about):
        def run():
            self.world.jobs.append((label, about))
            return "b%d" % len(self.world.jobs)
        return self._once("job " + label, run)

    def code_job(self, label, goal, engine, test, faster=False):
        def run():
            self.world.jobs.append((label, goal))
            return "c%d" % len(self.world.jobs)
        return self._once("job " + label, run)


class Clock:
    """A clock that a test moves: every look at it is `step` seconds later."""

    def __init__(self, step: float = 0.0):
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class LoopBase(unittest.TestCase):
    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.dir = held.name
        self.said: list = []

    def loop(self, world: World, hands: FakeHands | None = None, budget: float = 480, clock=None, base: arms.ArmSpec | None = None, workloads: list | None = None, recipe: bool = True, origin: str = "the arm of the test") -> dict:
        """One process of the loop, from what the directory holds; returns IMPROVE.json. `recipe` is false for `improve --no-recipe`, `origin` says where the start of a new one is from."""
        doc = improve.load(self.dir) or improve.fresh("slug", base or arm(), origin, workloads or ["u2", "u5", "ccn"])
        doc["recipe"] = recipe
        improve.Loop(self.dir, doc, hands or FakeHands(world), note=self.said.append, clock=clock or Clock()).run(budget)
        return self.doc()

    def doc(self) -> dict:
        with open(os.path.join(self.dir, improve.IMPROVE_JSON), encoding="utf-8") as stream:
            return json.load(stream)

    def text(self) -> str:
        with open(os.path.join(self.dir, improve.IMPROVE_MD), encoding="utf-8") as stream:
            return stream.read()

    def ask(self, **asked) -> None:
        """What `improve` with other workloads or other rules (`asked`: the keys of the document) does to the document of a loop: a round that is open is closed, because its figures are of the ones before."""
        doc = improve.load(self.dir)
        if not doc["rounds"][-1]["ended"]:
            doc["rounds"][-1].update(ended=improve._now(), rebuilt=True, why="other %s was asked for while the round was open" % " and ".join(asked))
        fsio.write_json(os.path.join(self.dir, improve.IMPROVE_JSON), {**doc, **asked})

    def give(self, *workloads: str) -> None:
        self.ask(workloads=list(workloads))

    def begin_at(self, spec: arms.ArmSpec) -> None:
        """What `improve --base` does to the document of a loop that ended: another start, and the rounds of before stay."""
        doc = improve.load(self.dir)
        begun = {"arm": dataclasses.asdict(spec), "from": "the arm file other.json"}
        fsio.write_json(os.path.join(self.dir, improve.IMPROVE_JSON), {**doc, "start": begun, "base": copy.deepcopy(begun), "start_rounds": len(doc["rounds"])})

    @staticmethod
    def values_tried(doc: dict) -> list:
        """Round by round, what each cure of the plan tried: `[{id: [its values]}]`."""
        return [{entry["id"]: [each["value"] for each in entry["tries"]] for entry in round_["plan"]} for round_ in doc["rounds"]]

    def words(self, doc: dict | None = None) -> list:
        return args_of(arms.ArmSpec(**(doc or self.doc())["base"]["arm"]))


def settled(found: list):
    """The findings of a world whose cures stop being asked for when the start has them: what `findings.ask` does."""
    def ask(words: list) -> list:
        left = []
        for each in found:
            cures = [cure for cure in each["cures"] if not (cure["kind"] == "arm" and changes.words(cure)[0] in words) and not (cure.get("unless_flag") in words)
                     and not (cure["kind"] == "port" and cure["patch"] in words) and not (cure["kind"] == "simulate" and "--expert-heat" in words)]
            left.append({**each, "cures": cures})
        return left
    return ask


def following(found: list):
    """The findings of a world whose ladders begin after the value that the start has, so that at the last one they ask for nothing, and whose other cures stop being asked for when the start has them: what `findings.ask` does."""
    def ask(words: list) -> list:
        options = dict(word.split("=") for word in words if "=" in word)
        start = {"flags": changes.start_flags(["engine", *(word for word in words if "=" not in word)]), "options": {name: int(value) for name, value in options.items()}}
        asked = [{**each, "cures": [findings._after_the_start(cure, start) if cure.get("ladder") else cure for cure in each["cures"]]} for each in found]
        return [{**each, "cures": [cure for cure in each["cures"] if not changes.held(cure, start) and cure.get("patch") not in words]} for each in asked]
    return ask


class RoundTest(LoopBase):
    """One round, in its order: the profile, the findings, the cures, the bundle, the next base."""

    def test_a_loop_that_begins_anew_numbers_its_rounds_after_the_files_of_an_older_loop(self):
        # 2026-12-21: the IMPROVE.json of the night was moved away for a new start, and the new loop took the night's finished improve-r1-profile for its own
        world = World(settled([finding("experts", cure_arm("--elastic", "1"), part="trunk")]), {"--elastic": 1.0})
        world.done["improve-r1-profile"] = "an older loop's profile"
        world.done["improve-r4-best"] = "an older loop's series"
        doc = self.loop(world)
        self.assertEqual(doc["rounds"][0]["n"], 5)
        self.assertEqual(world.ran[0], "improve-r5-profile")
        self.assertNotIn("improve-r1-profile", world.ran)

    def test_an_adopted_start_is_measured_before_its_first_profile(self):
        """The launcher gives the larger steps to the start as soon as they are measured: between the profile of the base and its arms they would change the base of the round."""
        world = World(settled([finding("experts", cure_arm("--elastic", "1"), part="trunk")]), {"--elastic": 1.10})
        world.steps = STEPS
        doc = self.loop(world, origin=ADOPTED)
        self.assertEqual(world.ran[:3], ["steps", "improve-r1-profile", "improve-r1-pair"])
        self.assertEqual((world.ran.count("steps"), [round_["launch"] for round_ in doc["rounds"]]), (1, ["config 1 " + STEPS, "config 1 --elastic 1 " + STEPS]))
        self.assertEqual((self.words(doc), doc["rounds"][0]["notes"]), (["--elastic", "1"], []))

    def test_the_start_of_an_installation_is_not_measured(self):
        """Its steps are measured before the baseline. When the engine did not say them there, the baseline, the loop and the adoption are all of the start without them."""
        world = World(settled([finding("experts", cure_arm("--elastic", "1"), part="trunk")]), {"--elastic": 1.10})
        world.steps = STEPS
        doc = self.loop(world, origin="the arm file /mine/arms-input/base.json")
        self.assertEqual((world.ran[0], world.ran.count("steps"), self.words(doc)), ("improve-r1-profile", 0, ["--elastic", "1"]))

    def test_what_was_kept_over_an_adopted_start_is_not_measured_and_the_start_that_nothing_beat_is(self):
        """The engine did not say its steps in the first call. The series of a winner compared starts without them, and `adopt` would refuse it; with no winner nothing rests on them, but the profile is another start's."""
        for gain, ran in ((1.10, []), (1.0, ["steps", "improve-r3-profile"])):
            with self.subTest(gain=gain):
                for name in os.listdir(self.dir):
                    os.unlink(os.path.join(self.dir, name))
                world = World(settled([finding("experts", cure_arm("--elastic", "1"), part="trunk")]), {"--elastic": gain})
                self.loop(world, origin=ADOPTED)
                before, world.steps = list(world.ran), STEPS
                self.loop(world)
                self.assertEqual(world.ran[len(before):], ran)

    def test_the_better_cures_are_bundled_judged_once_and_are_the_next_base(self):
        world = World(settled([finding("experts", cure_arm("--elastic", "1"), part="trunk"), finding("drafts", cure_arm("--lookup", "3"), cure_arm("--deep", "5"), part="drafts")]),
                      {"--elastic": 1.10, "--lookup": 1.0, "--deep": 1.06})
        doc = self.loop(world)
        self.assertEqual(world.ran[:6], ["improve-r1-profile", "improve-r1-pair", "improve-r1-e1", "improve-r1-e2", "improve-r1-e3", "improve-r1-bundle"])
        first = doc["rounds"][0]
        self.assertEqual([(entry["id"], entry["state"], entry["tries"][0]["says"]) for entry in first["plan"]],
                         [("arm --elastic 1", "tried", "better"), ("arm --lookup 3", "tried", "unclear"), ("arm --deep 5", "tried", "better")])
        self.assertEqual(first["series"][0]["cures"], ["arm --elastic 1", "arm --deep 5"])
        self.assertEqual((first["series"][0]["outcome"], first["winner"]["sid"]), ("faster", "improve-r1-bundle"))
        self.assertEqual(self.words(doc), ["--elastic", "1", "--deep", "5"])
        self.assertEqual(doc["base"]["from"], "series improve-r1-bundle")
        # round 2 starts from the winner, beside the winner's own arms: no pair is made again; nothing is left to try, and the loop ends
        self.assertEqual(world.ran[6:], ["prove improve-r1-bundle", "improve-r2-profile"])
        self.assertEqual((doc["rounds"][1]["base"]["from"], doc["runs"][0]["finished"]), ("series improve-r1-bundle", True))
        self.assertIn("no finding has a cure left", doc["runs"][0]["why"])

    def test_the_cures_go_arm_make_simulate_port_and_a_made_file_is_in_the_arm_that_names_it(self):
        world = World(settled([finding("isa", PORT, part="trunk"), finding("experts", SIMULATE, WORDS, part="trunk"), finding("head", MAKE, USE, part="drafts"), finding("idle", cure_arm("--elastic", "1"), part="memory")]),
                      {"--elastic": 1.03, "--draft-vocab": 1.05, "--expert-heat 128": 1.04, "--expert-heat 256": 1.02, PORT["patch"]: 1.2})
        doc = self.loop(world)
        self.assertEqual(world.ran[2:10], ["improve-r1-e1", "make {draft_vocab}", "improve-r1-e2", "simulate improve-r1-trace", "improve-r1-e3", "improve-r1-e4", "build v-0002", "improve-r1-e5"])
        tries = [(entry["kind"], [args["arm"]["config_patch"][SECTION]["extra_args"] if args["arm"]["config_patch"] else [] for args in entry["tries"]]) for entry in doc["rounds"][0]["plan"]]
        self.assertEqual(tries, [("arm", [["--elastic", "1"]]), ("make", [["--draft-vocab", "/made/list.txt"]]), ("simulate", [["--expert-heat", "128"], ["--expert-heat", "256"]]), ("port", [[]])])
        self.assertEqual(self.words(doc), ["--elastic", "1", "--draft-vocab", "/made/list.txt", "--expert-heat", "128"])
        self.assertEqual(doc["rounds"][0]["notes"], [])
        self.assertEqual(doc["base"]["arm"]["variant"], "v-0002")
        self.assertIn("faster RAM", self.text())  # what only a person can do is told

    def test_findings_with_more_of_their_time_as_room_come_first_within_a_kind(self):
        world = World([finding("small", cure_arm("--a", "1"), part="head"), finding("none", cure_arm("--b", "1"), part="memory"), finding("large", cure_arm("--c", "1"), part="trunk")], {},
                      parts=({"part": "trunk", "view": "timers", "ms": 18.0, "floor_ms": 8.0, "room_ms": 10.0, "room_share": 0.5, "bound": False, "error": None},
                             {"part": "head", "view": "timers", "ms": 2.0, "floor_ms": 1.0, "room_ms": 1.0, "room_share": 0.05, "bound": False, "error": None}))
        self.assertEqual([entry["id"] for entry in self.loop(world)["rounds"][0]["plan"]], ["arm --c 1", "arm --a 1", "arm --b 1"])

    def test_a_cure_that_two_findings_name_is_tried_once_for_both(self):
        world = World([finding("experts", cure_arm("--elastic", "1")), finding("idle", cure_arm("--elastic", "1"), part="memory")], {"--elastic": 1.0})
        doc = self.loop(world)
        self.assertEqual([(entry["id"], entry["findings"]) for entry in doc["rounds"][0]["plan"]], [("arm --elastic 1", ["experts", "idle"])])
        self.assertEqual(world.ran.count("improve-r1-e1"), 1)

    def test_a_cure_that_worked_on_this_engine_before_goes_first_whatever_its_kind(self):
        world = World([finding("experts", cure_arm("--elastic", "1"), SIMULATE)], {})
        world.worked = {improve.cure_key(SIMULATE): "faster in nano-1 (2026-12-19, ccn +6.0 %)"}
        doc = self.loop(world)
        self.assertEqual([entry["kind"] for entry in doc["rounds"][0]["plan"]], ["simulate", "arm"])
        self.assertIn("faster in nano-1", self.text())

    def test_a_cure_that_an_exploration_of_this_engine_saw_nothing_in_goes_after_the_others_of_its_kind_and_is_not_left_out(self):
        world = World([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1")), finding("c", cure_arm("--c", "1"))], {"--a": 1.0})
        world.seen = {improve.cure_key(cure_arm("--a", "1")): "`--a 1` was worse in nano-1 (2026-12-19, u2 -5.3 %)"}
        doc = self.loop(world)
        self.assertEqual([entry["id"] for entry in doc["rounds"][0]["plan"]], ["arm --b 1", "arm --c 1", "arm --a 1"])
        self.assertEqual([entry["state"] for entry in doc["rounds"][0]["plan"]], ["tried", "tried", "tried"])  # nothing is left out: it is tried, later
        self.assertEqual([entry["seen"] for entry in doc["rounds"][0]["plan"]], [None, None, "`--a 1` was worse in nano-1 (2026-12-19, u2 -5.3 %)"])
        self.assertIn("was worse in nano-1", self.text())

    def test_a_cure_that_worked_is_first_then_the_ones_not_tried_then_the_ones_that_gave_nothing_before_whatever_the_kind(self):
        world = World([finding("experts", cure_arm("--elastic", "1"), SIMULATE), finding("c", cure_arm("--c", "1"))], {})
        world.worked = {improve.cure_key(cure_arm("--c", "1")): "faster in nano-1 (2026-12-19, ccn +6.0 %)"}
        world.seen = {improve.cure_key(cure_arm("--elastic", "1")): "`--elastic 1` gave nothing in nano-1 (2026-12-19, u2 +0.1 %)"}
        self.assertEqual([entry["id"] for entry in self.loop(world)["rounds"][0]["plan"]], ["arm --c 1", improve.cure_key(SIMULATE), "arm --elastic 1"])

    def test_at_most_six_explorations_a_round_and_the_rest_wait_for_the_next(self):
        world = World([finding("f%d" % number, cure_arm("--x%d" % number, "1")) for number in range(8)], {})
        doc = self.loop(world)
        self.assertEqual([len([entry for entry in round_["plan"] if entry["state"] == "tried"]) for round_ in doc["rounds"]], [6, 2])
        self.assertEqual([name for name in world.ran if "-e" in name], ["improve-r1-e%d" % number for number in range(1, 7)] + ["improve-r2-e1", "improve-r2-e2"])
        self.assertNotIn("improve-r2-profile", world.ran)  # the same base on the same engine: its profile is the one of round 1
        self.assertNotIn("improve-r2-pair", world.ran)

    def test_a_series_of_this_start_and_binary_is_the_base_of_the_explorations_and_no_pair_is_made(self):
        world = World([finding("f", cure_arm("--a", "1"))], {})
        world.series["s9/B1"] = ([], None, "b1")
        self.assertEqual(self.loop(world)["rounds"][0]["against"], "s9/B1")
        self.assertNotIn("improve-r1-pair", world.ran)

    def test_the_long_prompt_is_judged_in_the_series_and_not_explored_when_another_workload_reads_a_prompt(self):
        self.assertEqual(improve.explored_workloads(["u2", "u5", "ccn", "w4"]), ["u2", "u5", "ccn"])
        self.assertEqual(improve.explored_workloads(["u2", "w4"]), ["u2", "w4"])  # nothing else would see a cure of the prompt reading


class LadderTest(LoopBase):
    LADDER = {"flag": "--min-p", "values": ["0.3", "0.5", "0.7"]}

    def tried(self, gains: dict, others: int = 0) -> tuple:
        world = World([finding("f%d" % number, cure_arm("--x%d" % number, "1")) for number in range(others)] + [finding("few", cure_arm("--depth", "5", "--min-p", "0.3", ladder=self.LADDER))], gains)
        doc = self.loop(world)
        entry = [each for each in doc["rounds"][0]["plan"] if "--depth" in each["id"]][0]
        return [each["value"] for each in entry["tries"]], entry, doc, world

    def test_it_goes_on_while_the_value_is_better_than_the_last_one(self):
        values, entry, doc, _ = self.tried({"--min-p 0.3": 1.04, "--min-p 0.5": 1.07, "--min-p 0.7": 1.05})
        self.assertEqual(values, ["0.3", "0.5", "0.7"])
        self.assertEqual(entry["tries"][entry["best"]]["value"], "0.5")
        self.assertEqual(self.words(doc), ["--depth", "5", "--min-p", "0.5"])

    def test_it_stops_at_a_value_that_is_no_better_than_the_one_before(self):
        self.assertEqual(self.tried({"--min-p 0.3": 1.07, "--min-p 0.5": 1.04, "--min-p 0.7": 1.30})[0], ["0.3", "0.5"])

    def test_it_stops_at_a_first_value_that_is_not_better(self):
        values, entry, *_ = self.tried({"--min-p 0.5": 1.30})
        self.assertEqual((values, entry["best"]), (["0.3"], None))

    def test_every_value_counts_among_the_six_and_the_next_round_goes_on_from_the_next_value(self):
        values, entry, doc, _ = self.tried({"--min-p 0.3": 1.04, "--min-p 0.5": 1.07, "--min-p 0.7": 1.13}, others=4)
        self.assertEqual((values, entry["values_left"]), (["0.3", "0.5"], ["0.7"]))
        self.assertEqual(entry["id"], "arm --depth 5 --min-p 0.3/0.5/0.7")
        again = [each for each in doc["rounds"][1]["plan"] if "--depth" in each["id"]][0]
        self.assertEqual([each["value"] for each in again["tries"]], ["0.7"])
        self.assertEqual(self.words(doc), ["--depth", "5", "--min-p", "0.7"])


class OptionsTest(LoopBase):
    """A cure that is an option of the launcher: the arm asks for it in `options`, where the matrix plans the memory for it, and everything that the loop does with a cure's words it does with it."""

    def test_the_ladder_of_an_option_is_explored_and_kept_like_a_flags(self):
        world = World([finding("read", cure_option(1024, ladder=[1024, 2048]))], {"ubatch=1024": 1.05, "ubatch=2048": 1.09})
        doc = self.loop(world)
        entry = doc["rounds"][0]["plan"][0]
        self.assertEqual((entry["id"], entry["key"], [each["value"] for each in entry["tries"]]), ("arm ubatch=1024/2048", "arm ubatch", [1024, 2048]))
        self.assertEqual([each["arm"]["options"] for each in entry["tries"]], [{"max_context": 4096, "ubatch": 1024}, {"max_context": 4096, "ubatch": 2048}])
        self.assertEqual((doc["base"]["arm"]["options"], doc["base"]["arm"]["config_patch"]), ({"max_context": 4096, "ubatch": 2048}, None))
        text = self.text()
        self.assertIn("an option of the launcher: `ubatch=1024`", text)
        self.assertIn("The arm now: series improve-r1-best, `ubatch=2048`", text)
        self.assertIn("with `ubatch=2048`", text)  # the base of the second round

    def test_an_option_an_argument_and_a_variable_are_bundled_in_one_arm(self):
        variable = {"kind": "arm", "env": {"GGML_VK_X": "1"}, "what": "a variable"}
        world = World(settled([finding("a", cure_option(1024)), finding("b", cure_arm("--b", "1")), finding("c", variable)]), {"ubatch=1024": 1.05, "--b": 1.09, "GGML_VK_X=1": 1.04})
        doc = self.loop(world)
        self.assertEqual([(each["sid"], each["cures"]) for each in doc["rounds"][0]["series"]], [("improve-r1-bundle", ["arm ubatch=1024", "arm --b 1", "arm GGML_VK_X=1"])])
        self.assertEqual((doc["base"]["arm"]["options"], doc["base"]["arm"]["config_patch"]), ({"max_context": 4096, "ubatch": 1024}, {SECTION: {"extra_args": ["--b", "1"], "env": {"GGML_VK_X": "1"}}}))

    def test_two_cures_of_one_option_are_alternatives_and_the_better_stays(self):
        world = World(settled([finding("a", cure_option(3, "spec")), finding("b", cure_option(4, "spec", **{"extra_args": ["--p-min", "0.6"]}))]), {"spec=3": 1.05, "spec=4": 1.09})
        doc = self.loop(world)
        self.assertEqual([(each["sid"], each["cures"]) for each in doc["rounds"][0]["series"]], [("improve-r1-best", ["arm --p-min 0.6 spec=4"])])
        self.assertIn("arm spec=3 sets spec to another value than a cure that gave more", " ".join(doc["rounds"][0]["notes"]))

    def test_two_variables_that_are_one_setting_are_not_bundled(self):
        cures = [{"kind": "arm", "env": {name: "1"}, "what": "the integer kernels"} for name in ("GGML_VK_FORCE_MMVQ", "GGML_VK_DISABLE_MMVQ")]
        world = World(settled([finding("a", *cures, cure_arm("--b", "1"))]), {"GGML_VK_FORCE_MMVQ=1": 1.05, "GGML_VK_DISABLE_MMVQ=1": 1.07, "--b": 1.04})
        doc = self.loop(world)
        self.assertEqual([(each["sid"], each["cures"]) for each in doc["rounds"][0]["series"]], [("improve-r1-bundle", ["arm GGML_VK_DISABLE_MMVQ=1", "arm --b 1"])])
        self.assertIn("arm GGML_VK_FORCE_MMVQ=1 sets ", " ".join(doc["rounds"][0]["notes"]))


class ValuesTest(LoopBase):
    """What was tried is known by the values that were tried: two ladders of one setting are two cures, whichever finding asks for them and in whichever round."""

    @staticmethod
    def spec_of(words: list) -> int:
        return next((int(word.split("=")[1]) for word in words if word.startswith("spec=")), 3)

    def test_a_ladder_that_begins_where_another_one_ended_is_tried(self):
        """The knob of the number of drafts ends at 5 and a drafter that writes a block goes on from there (7, 11, 15): the second ladder is of the same option, and none of its values was tried."""
        def ask(words: list) -> list:
            now = self.spec_of(words)
            return [finding("short-drafts", cure_option(*((4, "spec", [4, 5]) if now < 5 else (7, "spec", [7, 11, 15]))))] if now in (3, 5) else []
        world = World(ask, {"spec=4": 1.05, "spec=5": 1.09, "spec=7": 1.20, "spec=11": 1.15})
        doc = self.loop(world)
        self.assertEqual([[(entry["id"], [each["value"] for each in entry["tries"]]) for entry in round_["plan"]] for round_ in doc["rounds"]],
                         [[("arm spec=4/5", [4, 5])], [("arm spec=7/11/15", [7, 11])], []])
        self.assertEqual(doc["base"]["arm"]["options"]["spec"], 7)

    def test_two_findings_that_ask_for_opposite_directions_are_two_cures_and_the_bundle_takes_one_value(self):
        both = [finding("few-accepted", cure_option(2, "spec", [2, 0]), workload="u2"), finding("short-drafts", cure_option(4, "spec", [4, 5]), workload="u5")]
        world = World(lambda words: both if self.spec_of(words) == 3 else [], {"spec=2": {"u2": 1.05}, "spec=4": {"u5": 1.06}, "spec=5": {"u5": 1.12}})
        doc = self.loop(world)
        first = doc["rounds"][0]
        self.assertEqual([(entry["id"], entry["findings"], [each["value"] for each in entry["tries"]]) for entry in first["plan"]], [("arm spec=2/0", ["few-accepted"], [2, 0]), ("arm spec=4/5", ["short-drafts"], [4, 5])])
        self.assertEqual([(each["sid"], each["cures"]) for each in first["series"]], [("improve-r1-best", ["arm spec=4/5"])])
        self.assertIn("arm spec=2/0 sets spec to another value than a cure that gave more", " ".join(first["notes"]))
        self.assertEqual(doc["base"]["arm"]["options"]["spec"], 5)

    def test_one_ladder_that_two_findings_ask_for_is_one_cure(self):
        world = World([finding(name, cure_option(2, "spec", [2, 0])) for name in ("few", "again")], {})
        self.assertEqual([(entry["id"], entry["findings"]) for entry in self.loop(world)["rounds"][0]["plan"]], [("arm spec=2/0", ["few", "again"])])

    def test_a_later_round_tries_only_the_values_that_none_before_did(self):
        """After 2 (worse) and 4, 5 (better), the base drafts 5 and asks for fewer: 4, 2 and 0 were tried or closed, 3 is what an earlier base had, and only 1 is new."""
        def ask(words: list) -> list:
            now = self.spec_of(words)
            return [finding("short", cure_option(4, "spec", [4, 5])), finding("few", cure_option(2, "spec", [2, 0]))] if now == 3 else [finding("few", cure_option(4, "spec", [4, 3, 2, 1, 0]))] if now == 5 else []
        world = World(ask, {"spec=4": 1.05, "spec=5": 1.09, "spec=2": 0.90})
        doc = self.loop(world, base=arm(options={"max_context": 4096, "spec": 3}))
        self.assertEqual([(entry["id"], [each["value"] for each in entry["tries"]]) for entry in doc["rounds"][1]["plan"]], [("arm spec=4/3/2/1/0", [1])])

    def test_a_cure_that_the_base_had_already_is_no_word_on_the_others_that_it_had(self):
        """The finding does not see that the arm has `--a`, and the round refuses it. The next base has neither `--a` nor `--b`: only the first was asked for before."""
        world = World(lambda words: [finding("f", cure_arm("--a", "1"), *([] if "--a" in words else [cure_arm("--b", "1")]))], {})
        doc = self.loop(world, base=changes.with_args(arm(), ["--b", "1", "--a", "1"]))
        self.assertEqual([(entry["id"], entry["why"]) for entry in doc["rounds"][0]["plan"]], [("arm --a 1", "the base has it already")])
        begun, start = len(doc["rounds"]), {"arm": dataclasses.asdict(arm()), "from": "the arm file"}
        fsio.write_json(os.path.join(self.dir, improve.IMPROVE_JSON), {**doc, "start": start, "base": start, "start_rounds": begun})
        self.assertEqual(self.values_tried(self.loop(world))[begun], {"arm --b 1": [None]})

    def test_a_value_that_a_ladder_tried_is_not_tried_again_as_a_cure_of_its_own(self):
        world = World(lambda words: [finding("a", cure_option(4, "spec", [4, 5])), finding("b", cure_arm("--x", "1"))] if not words else [finding("a", cure_option(4, "spec")), finding("c", cure_option(4, "spec", **{"extra_args": ["--p", "1"]}))],
                      {"--x": 1.05})
        doc = self.loop(world)
        self.assertEqual([entry["id"] for entry in doc["rounds"][1]["plan"]], ["arm --p 1 spec=4"])  # another change of which 4 is a part is another cure


class LeftToTryTest(LoopBase):
    """What the machine kept from a word is tried again, and nothing else is: a value that an exploration or a series judged stays judged, whatever became of the values beside it."""

    LADDER = {"flag": "--a", "values": ["1", "2"]}

    def test_a_value_that_was_withheld_is_tried_again_and_the_one_that_a_series_judged_is_not(self):
        """The first value is better and a series finds no difference; the second had no word because the machine was not quiet. Offered whole again, the ladder cost an exploration and an A-B-B-A of the first value."""
        world = World([finding("a", cure_arm("--a", "1", ladder=self.LADDER))], {"--a 1": 1.05, "--a 2": 1.01}, series_gains={"--a 1": 1.0})
        world.loud = {"improve-r1-e2"}
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc), [{"arm --a 1/2": ["1", "2"]}, {"arm --a 1/2": ["2"]}])
        self.assertEqual([name for name in world.ran if "-e" in name or "-best" in name], ["improve-r1-e1", "improve-r1-e2", "improve-r1-best", "improve-r2-e1"])
        first = doc["rounds"][0]["plan"][0]
        self.assertEqual((first["state"], first["values_left"], first["unjudged"]), ("tried", ["2"], False))

    def test_a_value_that_was_withheld_is_kept_when_it_has_its_word(self):
        world = World(settled([finding("a", cure_arm("--a", "1", ladder=self.LADDER))]), {"--a 1": 1.05, "--a 2": 1.12}, series_gains={"--a 1": 1.0})
        world.loud = {"improve-r1-e2"}
        doc = self.loop(world)
        self.assertEqual((doc["base"]["from"], self.words(doc)), ("series improve-r2-best", ["--a", "2"]))

    def test_the_values_after_the_one_that_was_withheld_are_still_to_be_tried(self):
        world = World([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3"]}))], {"--a 1": 1.05, "--a 2": 1.08, "--a 3": 1.12}, series_gains={"--a 1": 1.0, "--a 3": 1.0})
        world.loud = {"improve-r1-e2"}
        self.assertEqual(self.values_tried(self.loop(world)), [{"arm --a 1/2/3": ["1", "2"]}, {"arm --a 1/2/3": ["2", "3"]}])

    def test_a_series_without_a_verdict_leaves_the_value_that_it_was_to_judge_and_not_the_others(self):
        world = World(settled([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3"]}))]), {"--a 1": 1.05, "--a 2": 1.09, "--a 3": 1.02})
        world.unjudged = 1
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc)[:2], [{"arm --a 1/2/3": ["1", "2", "3"]}, {"arm --a 1/2/3": ["2"]}])
        self.assertEqual([[each["outcome"] for each in round_["series"]] for round_ in doc["rounds"][:2]], [[None], ["faster"]])
        self.assertEqual(self.words(doc), ["--a", "2"])

    def test_a_rule_whose_second_value_was_withheld_is_not_searched_again_for_the_same_base(self):
        world = World([finding("experts", SIMULATE)], {"--expert-heat 128": 1.05}, series_gains={"--expert-heat 128": 1.0})
        world.loud = {"improve-r1-e2"}
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc), [{"simulate the expert rule": ["128", "256"]}, {"simulate the expert rule": ["256"]}])
        self.assertEqual([name for name in world.ran if name.startswith("simulate")], ["simulate improve-r1-trace"])

    def test_a_rule_that_had_no_word_is_searched_again_when_the_base_is_another_one(self):
        """The trace is of the engine as the base starts it: the rules that it ranks first are not those of the base before."""
        world = World(settled([finding("b", cure_arm("--b", "1")), finding("experts", SIMULATE)]), {"--b": 1.10})
        world.loud = {"improve-r1-e2"}
        doc = self.loop(world)
        self.assertEqual(doc["base"]["from"], "series improve-r1-best")
        self.assertEqual([name for name in world.ran if name.startswith("simulate")], ["simulate improve-r1-trace", "simulate improve-r2-trace"])
        self.assertEqual(self.values_tried(doc)[1], {"simulate the expert rule": ["128"]})

    def test_the_search_that_the_base_of_now_had_is_not_made_again_for_a_rule_that_it_did_not_rank(self):
        class Ranked(FakeHands):
            """Beside `--b` the first rule, which the start left without a word, costs no less than the base's own."""

            def simulate(self, cure, spec, name):
                found = super().simulate(cure, spec, name)
                return {**found, "extra_args": ["--expert-heat", "256"], "ladder": {"flag": "--expert-heat", "values": ["256"]}} if "--b" in args_of(spec) else found

        world = World(settled([finding("b", cure_arm("--b", "1")), finding("experts", SIMULATE)]), {"--b": 1.10})
        world.loud = {"improve-r1-e2"}
        doc = self.loop(world, Ranked(world))
        self.assertEqual(self.values_tried(doc), [{"arm --b 1": [None], "simulate the expert rule": ["128"]}, {"simulate the expert rule": ["256"]}, {}])

    def test_what_a_search_saw_beside_another_base_is_no_word_here_while_it_left_a_rule(self):
        """The bundle with the first rule got no verdict, so the rules are searched for again beside the winner of that round, where the machine was not quiet for the first one. The second one gave nothing beside the start, and
        gives more here."""
        world = World(settled([finding("b", cure_arm("--b", "1")), finding("experts", SIMULATE)]), {"--b": 1.10, "--expert-heat 128": 1.05}, rules=(lambda words: 1.09 if {"--b", "--expert-heat 256"} <= words else 1.0,))
        world.loud = {"improve-r1-bundle", "improve-r2-e1"}
        doc = self.loop(world)
        self.assertEqual([tried.get(improve.cure_key(SIMULATE)) for tried in self.values_tried(doc)], [["128", "256"], ["128"], ["128", "256"], None])
        self.assertEqual(self.words(doc), ["--b", "1", "--expert-heat", "256"])

    def test_a_search_that_was_refused_is_not_made_again_for_the_same_base_and_is_for_another(self):
        """Nano's round 5 of 2026-12-31: the ceiling said that no rule is worth an arm, so the cure has no change, and round 6 on the same start ended the job with an AttributeError."""
        for gain, searched in ((1.0, ["simulate improve-r1-trace"]), (1.10, ["simulate improve-r1-trace", "simulate improve-r2-trace"])):
            with self.subTest(gain=gain), tempfile.TemporaryDirectory() as self.dir:
                world = World(settled([finding("b", cure_arm("--b", "1")), finding("experts", SIMULATE)]), {"--b": gain})
                hands = FakeHands(world)

                def refuse(cure, spec, name):
                    world.ran.append("simulate " + name)
                    raise improve.Refused("no better rule is worth an arm")

                hands.simulate = refuse
                doc = self.loop(world, hands)
                self.assertEqual([name for name in world.ran if name.startswith("simulate")], searched)
                self.assertEqual(self.values_tried(doc)[-1], {})
                self.assertIn("no finding has a cure left", doc["runs"][0]["why"])

    def refusing(self, world: World, error: improve.Refused) -> FakeHands:
        """Hands that refuse the first arm with a micro-batch of 2048."""
        hands, left = FakeHands(world), [error]

        def explore_(spec, *args):
            if spec.options.get("ubatch") == 2048 and left:
                raise left.pop()
            return FakeHands.explore(hands, spec, *args)

        hands.explore = explore_
        return hands

    def test_a_later_value_that_the_machine_had_no_room_for_at_that_moment_is_tried_by_a_later_round(self):
        world = World(settled([finding("read", cure_option(1024, ladder=[1024, 2048]))]), {"ubatch=1024": 1.05, "ubatch=2048": 1.12}, series_gains={"ubatch=1024": 1.0})
        doc = self.loop(world, self.refusing(world, improve.Refused("the memory left cannot hold it", again=True)))
        self.assertEqual(self.values_tried(doc)[:2], [{"arm ubatch=1024/2048": [1024]}, {"arm ubatch=1024/2048": [2048]}])
        self.assertEqual((doc["rounds"][0]["plan"][0]["state"], doc["rounds"][0]["plan"][0]["values_left"]), ("tried", [2048]))
        self.assertIn("arm ubatch=1024/2048: the memory left cannot hold it", doc["rounds"][0]["notes"])
        self.assertEqual(doc["base"]["arm"]["options"]["ubatch"], 2048)

    def test_a_later_value_that_does_not_fit_whatever_the_moment_is_not(self):
        world = World([finding("read", cure_option(1024, ladder=[1024, 2048]))], {"ubatch=1024": 1.05}, series_gains={"ubatch=1024": 1.0})
        doc = self.loop(world, self.refusing(world, improve.Refused("the context does not fit")))
        self.assertEqual((self.values_tried(doc), doc["rounds"][0]["plan"][0]["values_left"]), ([{"arm ubatch=1024/2048": [1024]}, {}], None))
        self.assertIn("no finding has a cure left", doc["runs"][0]["why"])

    def test_a_winner_that_cannot_be_tried_here_leaves_the_values_before_it(self):
        """The ladder begins at the value that won on a model like this one (2048): refused, it stops the values after it and not the ones before, and a later round asks for them again only when the reason was the moment's."""
        name = "arm ubatch=1024/2048/4096"
        for again, left, second in ((False, None, {}), (True, [2048, 4096], {name: [2048, 4096]})):
            with self.subTest(again=again), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World([finding("read", cure_option(1024, ladder=[1024, 2048, 4096]))], {"ubatch=1024": 1.05, "ubatch=2048": 1.12, "ubatch=4096": 1.03}, series_gains={"ubatch=1024": 1.0})
                world.seeds = [seed({"options": {"ubatch": 2048}})]
                doc = self.loop(world, self.refusing(world, improve.Refused("the memory cannot hold it", again=again)))
                first = doc["rounds"][0]["plan"][0]
                self.assertEqual((self.values_tried(doc)[:2], first["state"], first["values_left"], first["refused"]), ([{name: [1024]}, second], "tried", left, [2048]))
                self.assertEqual(doc["rounds"][0]["notes"], [name + ": the memory cannot hold it"])
                self.assertEqual(doc["base"]["arm"]["options"].get("ubatch"), 2048 if again else None)

    def test_a_cure_of_which_no_value_can_be_tried_is_refused_with_the_last_reason(self):
        world = World([finding("f", cure_arm("--a", "1", ladder=self.LADDER))], {})
        world.seeds, world.unknown = [seed({"extra_args": ["--a", "2"]})], {"--a"}
        doc = self.loop(world)
        self.assertEqual([(entry["state"], entry["why"], entry["tries"], entry["refused"]) for entry in doc["rounds"][0]["plan"]], [("refused", "the engine's help has no --a", [], ["2", "1"])])
        self.assertEqual((doc["rounds"][0]["notes"], self.values_tried(doc)), (["arm --a 1/2: the engine's help has no --a"], [{"arm --a 1/2": []}, {}]))

    def test_a_winner_whose_word_was_withheld_leaves_the_values_before_it_and_is_tried_again(self):
        world = World([finding("a", cure_arm("--a", "1", ladder=self.LADDER))], {"--a 1": 1.05, "--a 2": 1.12}, series_gains={"--a 1": 1.0})
        world.seeds, world.loud = [seed({"extra_args": ["--a", "2"]})], {"improve-r1-e1"}
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[:2], doc["rounds"][0]["plan"][0]["values_left"]), ([{"arm --a 1/2": ["2", "1"]}, {"arm --a 1/2": ["2"]}], ["2"]))
        self.assertEqual(self.words(doc), ["--a", "2"])

    def test_a_ladder_that_goes_on_from_the_winner_ends_at_the_value_that_did_not_fit(self):
        """The first value is kept, and the finding asks for the ones above it: the next one was refused, so that road is at its end, and not at a value that is still to be tried or beyond it."""
        world = World(lambda words: [finding("read", cure_option(2048, ladder=[2048, 4096]) if words else cure_option(1024, ladder=[1024, 2048, 4096]))], {"ubatch=1024": 1.05, "ubatch=2048": 1.12, "ubatch=4096": 1.20})
        self.assertEqual(self.values_tried(self.loop(world, self.refusing(world, improve.Refused("the context does not fit")))), [{"arm ubatch=1024/2048/4096": [1024]}, {}])

    def test_a_cure_whose_answers_are_not_the_models_is_a_cure_that_was_tried(self):
        """The word is withheld for what the engine computes, and not for the machine: the next round would find the same answers, at the price of an arm and of one of its six explorations."""
        world = World([finding("a", cure_arm("--a", "1"))], {"--a": 1.24})
        world.broken = {"--a"}
        doc = self.loop(world)
        self.assertEqual([name for name in world.ran if "-e" in name], ["improve-r1-e1"])
        entry = doc["rounds"][0]["plan"][0]
        self.assertEqual((entry["state"], entry["best"], entry["values_left"], entry["unjudged"]), ("tried", None, None, False))
        self.assertIn("no finding has a cure left", doc["runs"][0]["why"])
        self.assertIn("the engine may no longer compute the model", self.text())

    def test_and_so_is_one_that_was_stopped_too(self):
        """Its cells have no word, the one that stopped it neither: that says nothing against what is known of the engine."""
        world = World([finding("a", cure_arm("--a", "1"))], {"--a": 0.90})
        world.broken = {"--a"}
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc), bool(doc["rounds"][0]["plan"][0]["tries"][0]["stopped"])), ([{"arm --a 1": [None]}, {}], True))


class ClosedRoundTest(LoopBase):
    """A round that is closed while it is open (other workloads, other rules, another configuration) leaves to the next one what it had found: a cure that was better is still to be judged until a series settles it, however
    the round ended."""

    def two(self, gains: dict | None = None, **more) -> World:
        return World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), gains or {"--a": 1.05, "--b": 1.09}, **more)

    def stopped(self, world: World, at: str) -> None:
        """The loop of `world` with a round that is open: a person stopped it, and `at` was the last step that it made."""
        doc = self.loop(world, FakeHands(world, stop_at=at, root=self.dir), workloads=["u2", "u5", "ccn", "w4"])
        self.assertEqual((world.ran[-1], doc["runs"][0]["stopped"], doc["rounds"][0]["ended"]), (at, True, None))

    def test_a_cure_that_was_better_is_judged_by_the_next_round_whatever_closed_the_one_that_found_it(self):
        """A stop before the series, then `improve --workloads` without the long prompt to make it shorter: the loop ended at once with nothing kept, because a cure that has its exploration counted as tried, and so did one
        whose series was `faster` and whose numbers were not proved yet."""
        moments = {"after its exploration": "improve-r1-e1", "before the series": "improve-r1-e2", "before the proof": "improve-r1-best"}
        closings = {"other workloads": lambda world: self.give("u2", "u5", "ccn"), "other rules": lambda world: self.ask(rules={"runs": 3}), "another configuration": lambda world: setattr(world, "configured", "config 2")}
        for moment, at in moments.items():
            for closing, close in closings.items():
                with self.subTest(moment, closed_by=closing), tempfile.TemporaryDirectory() as directory:
                    self.dir, world = directory, self.two({"--a": 1.10})
                    self.stopped(world, at)
                    close(world)
                    doc = self.loop(world)
                    self.assertEqual((doc["rounds"][0]["rebuilt"], doc["rounds"][0]["winner"]), (True, None))
                    self.assertEqual(self.values_tried(doc)[1], {"arm --a 1": [None], **({"arm --b 1": [None]} if at == "improve-r1-e1" else {})})  # `--b` gave nothing: it is tried once
                    self.assertEqual((doc["base"]["from"], self.words(doc)), ("series improve-r2-best", ["--a", "1"]))

    def test_the_value_that_was_better_goes_before_what_was_left_of_its_ladder(self):
        world = World(settled([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3", "4"]}))]), {"--a 1": 1.04, "--a 2": 1.08, "--a 3": 1.12})
        world.loud = {"improve-r1-e3"}
        self.stopped(world, "improve-r1-e3")
        self.give("u2", "u5", "ccn")
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc)[:2], [{"arm --a 1/2/3/4": ["1", "2", "3"]}, {"arm --a 1/2/3/4": ["2", "3", "4"]}])
        self.assertEqual(self.words(doc), ["--a", "3"])

    def test_a_bundle_that_does_not_stand_has_not_judged_the_cure_that_gave_most(self):
        """It has a series of its own after the bundle: a round that is closed before that one, or where the machine kept it from a verdict, has settled the other cures of the bundle and not this one."""
        for way in ("closed before it", "no verdict"):
            with self.subTest(way), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, self.two(rules=(lambda words: 1 / (1.05 * 1.09) if {"--a", "--b"} <= words else 1.0,))
                if way == "no verdict":
                    world.loud = {"improve-r1-best"}
                else:
                    self.stopped(world, "improve-r1-bundle")
                    self.ask(rules={"runs": 3})
                doc = self.loop(world)
                self.assertEqual([each["outcome"] for each in doc["rounds"][0]["series"]], ["none", None] if way == "no verdict" else ["none"])
                self.assertEqual((self.values_tried(doc)[1], self.words(doc)), ({"arm --b 1": [None]}, ["--b", "1"]))

    def test_a_bundle_whose_numbers_did_not_pass_refuses_the_other_cures_and_not_the_one_that_gave_most(self):
        """Nothing says which cure of the bundle broke the numbers, and the one that gave most is asked alone: until its own series has said something it is not refused, and the others are, also when the round is closed there."""
        for way in ("closed before it", "no verdict"):
            with self.subTest(way), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, self.two()
                world.proofs = {"improve-r1-bundle": improve.NOT_PASSED}
                if way == "no verdict":
                    world.loud = {"improve-r1-best"}
                else:
                    self.stopped(world, "prove improve-r1-bundle")
                    self.give("u2", "u5", "ccn")
                doc = self.loop(world)
                if way == "no verdict":
                    self.assertEqual([(entry["id"], entry["state"]) for entry in doc["rounds"][0]["plan"]], [("arm --a 1", "refused"), ("arm --b 1", "tried")])
                self.assertEqual((self.values_tried(doc)[1], self.words(doc)), ({"arm --b 1": [None]}, ["--b", "1"]))

    def test_a_ladder_that_the_closing_cut_goes_on_where_it_was(self):
        """The first value is worse than the second, which is the best so far and is still to be judged; the third had not begun. All three were explored again."""
        world = World(settled([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3"]}))]), {"--a 1": 1.04, "--a 2": 1.08, "--a 3": 1.02})
        self.stopped(world, "improve-r1-e2")
        self.ask(rules={"runs": 3})
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[:2], self.words(doc)), ([{"arm --a 1/2/3": ["1", "2"]}, {"arm --a 1/2/3": ["2", "3"]}], ["--a", "2"]))

    def test_a_ladder_that_the_closing_cut_goes_on_whatever_another_one_did_not_reach(self):
        """Two ladders of one setting meet at the value that is the best. One had stopped before it, which says nothing of what the other one comes to from its side: the second one lost it, and the loop kept the value above."""
        world = World(settled([OtherStartTest.UP, OtherStartTest.DOWN]), {"--a 5": 1.10, "--a 6": 1.05})
        self.stopped(world, "improve-r1-e2")
        self.ask(rules={"runs": 3})
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[:2], self.words(doc)), ([{"arm --a 4/5": ["4"], "arm --a 6/5": ["6"]}, {"arm --a 6/5": ["6", "5"]}], ["--a", "5"]))

    def test_a_value_that_gave_most_by_one_ladder_is_judged_alone_whatever_its_bundle_said_of_another(self):
        """Two ladders came to it, and both were in the bundle that does not stand: its verdict is the last word on the cure of the one that gave no more, and not on the value, which is still to be judged by itself."""
        world = World(settled([OtherStartTest.UP, OtherStartTest.DOWN, finding("b", cure_arm("--b", "1"))]), {"--a 4": 1.04, "--a 5": 1.10, "--a 6": 1.05, "--b": 1.06},
                      rules=(lambda words: 1 / (1.10 * 1.06) if {"--a 5", "--b"} <= words else 1.0,))
        self.stopped(world, "improve-r1-bundle")
        self.ask(rules={"runs": 3})
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[1], self.words(doc)), ({"arm --a 4/5": ["5"]}, ["--a", "5"]))

    def test_what_a_cure_needs_before_its_arm_is_made_once_whatever_the_closing_cut(self):
        """The trace and the search of the expert rules, the file and the variant are of this start and binary: also when the round was closed before the first exploration, or in the middle of the ladder."""
        cases = {"simulate improve-r1-trace": (SIMULATE,), "make {draft_vocab}": (MAKE, USE), "build v-0002": (PORT,)}
        for made, cures in cases.items():
            for at in (made, "improve-r1-e1"):
                with self.subTest(made, closed_after=at), tempfile.TemporaryDirectory() as directory:
                    self.dir, world = directory, World(settled([finding("f", *cures)]), {"--expert-heat 128": 1.05, "--expert-heat 256": 1.02, "--draft-vocab": 1.05, PORT["patch"]: 1.05})
                    self.stopped(world, at)
                    self.ask(rules={"runs": 3})
                    hands = FakeHands(world)
                    asked = []
                    for name in ("simulate", "make", "build"):
                        setattr(hands, name, lambda *args, _name=name: asked.append(_name) or getattr(FakeHands, _name)(hands, *args))
                    doc = self.loop(world, hands)
                    self.assertEqual([name for name in world.ran if name.startswith(("simulate", "make"))], [made] if made != "build v-0002" else [])
                    self.assertEqual(asked, ["build"] if made == "build v-0002" else [])  # the variant is asked for by the series alone
                    self.assertEqual([each["value"] for each in doc["rounds"][1]["plan"][0]["tries"]], ["128", "256"] if made.startswith("simulate") else [None])
                    self.assertEqual(doc["base"]["from"], "series improve-r2-best")

    def test_a_search_whose_process_died_before_its_first_arm_has_its_whole_ladder(self):
        world = World(settled([finding("experts", SIMULATE)]), {"--expert-heat 128": 1.05, "--expert-heat 256": 1.10})
        hands = FakeHands(world)
        hands.check = mock.Mock(side_effect=Killed("before the first arm"))
        with self.assertRaises(Killed):
            self.loop(world, hands)
        self.ask(rules={"runs": 3})
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[1], self.words(doc)), ({improve.cure_key(SIMULATE): ["128", "256"]}, ["--expert-heat", "256"]))
        self.assertEqual([name for name in world.ran if name.startswith("simulate")], ["simulate improve-r1-trace"])

    def test_what_the_closed_round_had_found_comes_back_where_the_findings_name_it_and_the_workloads_that_stay_showed_it(self):
        """The two conditions that the documents say: the profile of the next round may not ask for the cure any more, and a cure that was better on a workload that is gone was better nowhere else."""
        world = self.two({"--a": {"ccn": 1.20}, "--b": {"u2": 1.10}})
        self.stopped(world, "improve-r1-e2")
        self.give("u2", "u5")
        self.assertEqual(self.values_tried(self.loop(world))[1], {"arm --b 1": [None]})
        with tempfile.TemporaryDirectory() as directory:
            self.dir, world = directory, self.two({"--a": 1.10, "--b": 1.10})
            self.stopped(world, "improve-r1-e2")
            world.findings = settled([finding("b", cure_arm("--b", "1"))])
            self.give("u2", "u5")
            self.assertEqual(self.words(self.loop(world)), ["--b", "1"])

    def test_what_the_closed_round_had_settled_is_settled(self):
        """A cure that its series found no difference in, one that is in the base since the round's own winner, and one that the bundle left out for another value of the same flag that gave more."""
        job = finding("kernels", PATCH, part="card kernels")  # its code job is a step after the series: a stop there leaves the round open
        cases = {"no difference": ([finding("a", cure_arm("--a", "1")), job], {"--a": 1.05}, {"--a": 1.0}, "improve-r1-best", {"patch kernels": []}, []),
                 "the winner's": ([finding("a", cure_arm("--a", "1")), job], {"--a": 1.05}, None, "prove improve-r1-best", {"patch kernels": []}, ["--a", "1"]),
                 "left out": ([finding("a", cure_arm("--depth", "4")), finding("b", cure_arm("--depth", "6"))], {"--depth 4": 1.05, "--depth 6": 1.09}, None, "improve-r1-best", {"arm --depth 6": [None]}, ["--depth", "6"])}
        for what, (found, gains, judged, at, tried, base) in cases.items():
            with self.subTest(what), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World(found, gains, series_gains=judged)
                self.stopped(world, at)
                self.ask(rules={"runs": 3})
                doc = self.loop(world)
                self.assertEqual((doc["rounds"][0]["rebuilt"], self.values_tried(doc)[1], self.words(doc)), (True, tried, base))


class LeftBehindTest(LoopBase):
    """What a round left of a ladder is tried although the base has gone past it: the findings of a base that has a later value ask for none of the values before it."""

    WHOLE, ONE = "arm --depth 5 --min-p 0.3/0.5/0.7", "arm --depth 5 --min-p %s"
    FEW = finding("few", cure_arm("--depth", "5", "--min-p", "0.3", ladder={"flag": "--min-p", "values": ["0.3", "0.5", "0.7"]}))
    WON = seed({"extra_args": ["--depth", "5", "--min-p", "0.7"]})
    READ = finding("read", cure_option(1024, ladder=[1024, 2048]))

    @staticmethod
    def full(others: int, asked, gains: dict, *seeds: dict) -> World:
        """A world whose first round has `others` explorations to make before those of the finding `asked` (or of a function of the arm's words that gives the findings)."""
        before = following([finding("f%d" % number, cure_arm("--x%d" % number, "1")) for number in range(others)])
        world = World(lambda words: before(words) + (asked(words) if callable(asked) else following([asked])(words)), gains)
        world.seeds = [seed({"extra_args": ["--x%d" % number, "1"]}, 50.0 - number) for number in range(others)] + list(seeds)
        return world

    def tried(self, doc: dict) -> list:
        return [{name: values for name, values in round_.items() if "--x" not in name} for round_ in self.values_tried(doc)]

    def test_wherever_the_limit_cuts_a_ladder_that_begins_at_the_value_that_won_the_others_have_their_turn(self):
        """0.7 won on a model like this one and wins here, and the best is 0.5: the loop ends with it as it does without the recipe. Beside the base with 0.7, 0.3 is no better, which says nothing of 0.5."""
        for others, tried in ((3, [{self.WHOLE: ["0.7", "0.3", "0.5"]}, {}]), (4, [{self.WHOLE: ["0.7", "0.3"]}, {self.ONE % "0.5": [None]}, {}]),
                              (5, [{self.WHOLE: ["0.7"]}, {self.ONE % "0.3": [None], self.ONE % "0.5": [None]}, {}]), (6, [{self.WHOLE: []}, {self.WHOLE: ["0.7", "0.3", "0.5"]}, {}])):
            for recipe in (True, False):
                with self.subTest(others=others, recipe=recipe), tempfile.TemporaryDirectory() as directory:
                    self.dir = directory
                    doc = self.loop(self.full(others, self.FEW, {"--min-p 0.3": 1.03, "--min-p 0.5": 1.09, "--min-p 0.7": 1.05}, self.WON), recipe=recipe)
                    self.assertEqual(self.words(doc), ["--depth", "5", "--min-p", "0.5"])
                    if recipe:
                        self.assertEqual(self.tried(doc), tried)

    def test_a_value_that_had_no_word_has_its_turn_when_a_later_one_is_in_the_base(self):
        """2048 won on a model like this one and wins here. The word on 1024, which is better, was withheld, or the machine had no room for it at that moment."""
        for refused in (False, True):
            with self.subTest(refused=refused), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World(following([self.READ]), {"ubatch=1024": 1.12, "ubatch=2048": 1.05})
                world.seeds, world.loud = [seed({"options": {"ubatch": 2048}})], set() if refused else {"improve-r1-e2"}
                hands, left = FakeHands(world), [improve.Refused("the memory left cannot hold it", again=True)] if refused else []

                def check(spec):
                    if spec.options.get("ubatch") == 1024 and left:
                        raise left.pop()

                hands.check = check
                doc = self.loop(world, hands)
                self.assertEqual((doc["rounds"][0]["plan"][0]["values_left"], doc["rounds"][1]["base"]["arm"]["options"]["ubatch"]), ([1024], 2048))
                self.assertEqual(self.values_tried(doc), [{"arm ubatch=1024/2048": [2048] if refused else [2048, 1024]}, {"arm ubatch=1024": [None]}, {}])
                self.assertEqual(doc["base"]["arm"]["options"]["ubatch"], 1024)

    def test_what_is_left_of_a_ladder_that_began_at_the_value_that_won_is_tried_also_when_its_finding_is_gone(self):
        """0.7 took the turn of 0.5, and 0.3 wins: a base with a cutoff has no such finding any more. Without the recipe, 0.5 was explored after 0.3."""
        for recipe in (True, False):
            with self.subTest(recipe=recipe), tempfile.TemporaryDirectory() as directory:
                self.dir = directory
                doc = self.loop(self.full(4, lambda words: [] if "--min-p" in words else [self.FEW], {"--min-p 0.3": 1.09, "--min-p 0.5": 1.15, "--min-p 0.7": 1.05}, self.WON), recipe=recipe)
                self.assertEqual(self.words(doc), ["--depth", "5", "--min-p", "0.5"])

    @staticmethod
    def short(words: list) -> list:
        """The finding of a knob: it asks for the numbers over the start's, 4 and 5, and past them for none."""
        left = [value for value in (4, 5) if value > ValuesTest.spec_of(words)]
        return [finding("short", cure_option(left[0], "spec", left))] if left else []

    def test_a_ladder_whose_place_another_winner_took_leaves_the_values_that_it_did_not_come_to(self):
        """What won there is 7, past the last value of the ladder. The limit cuts it after 4, or it waits whole, or the machine has no room for any of it at that moment."""
        for others, room, tried in ((4, True, [{"arm spec=7": [None], "arm spec=4/5": [4]}, {"arm spec=5": [None]}, {}]), (5, True, [{"arm spec=7": [None], "arm spec=4/5": []}, {"arm spec=4": [None], "arm spec=5": [None]}, {}]),
                                    (0, False, [{"arm spec=7": [None], "arm spec=4/5": []}, {"arm spec=4": [None], "arm spec=5": [None]}, {}])):
            with self.subTest(others=others, room=room), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, self.full(others, self.short, {"spec=4": 1.04, "spec=5": 1.13, "spec=7": 1.08}, seed({"options": {"spec": 7}}))
                hands, left = FakeHands(world), [] if room else [improve.Refused("the memory left cannot hold it", again=True)]

                def check(spec):
                    if spec.options.get("spec") == 4 and left:
                        raise left.pop()

                hands.check = check
                doc = self.loop(world, hands)
                self.assertEqual((self.tried(doc), doc["rounds"][0]["plan"][-1]["unjudged"], doc["base"]["arm"]["options"]["spec"]), (tried, not room, 5))

    def test_a_ladder_of_one_value_and_a_round_that_kept_no_start(self):
        """Four drafts at the start: the ladder is 5 alone, and 7 took its place. The rounds of before 2026-12-22 do not say what their engine started with: a ladder of more values has its way by itself."""
        for spec, kept, tried in ((4, True, [{"arm spec=5": [None]}, {}]), (3, False, [{"arm spec=4": [None], "arm spec=5": [None]}, {}])):
            with self.subTest(spec=spec), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, self.full(5, self.short, {"spec=4": 1.04, "spec=5": 1.13, "spec=7": 1.08}, seed({"options": {"spec": 7}}))
                doc = self.loop(world, FakeHands(world, stop_at="prove improve-r1-best", root=self.dir), base=arm(options={"max_context": 4096, "spec": spec}))
                if not kept:
                    del doc["rounds"][0]["start"]
                    fsio.write_json(os.path.join(self.dir, improve.IMPROVE_JSON), doc)
                doc = self.loop(world)
                self.assertEqual((self.tried(doc)[1:], doc["base"]["arm"]["options"]["spec"]), (tried, 5))

    def test_what_a_round_that_was_closed_while_it_was_open_had_not_come_to_is_tried_once_the_base_has_gone_past_it(self):
        """The round had tried 3, which was better, and was closed for other rules or for a workload more. In the next one another finding's 9 wins, and no finding asks for 5 or 7 beside it. 3 has its word."""
        for asked in ({"rules": {"verdict.max_others_cores": 20}}, {"workloads": ["u2", "u5", "ccn"]}):
            with self.subTest(**asked), tempfile.TemporaryDirectory() as self.dir:
                world = World(following([self.DRAFTS]), {"spec=3": 1.03, "spec=7": 1.12, "spec=9": 1.08})
                doc = self.loop(world, FakeHands(world, stop_at="improve-r1-e1", root=self.dir), workloads=["u2", "u5"])
                self.assertEqual([(entry["state"], len(entry["tries"]), entry["values_left"]) for entry in doc["rounds"][0]["plan"]], [("waiting", 1, None)])
                self.ask(**asked)
                world.findings = following([finding("more", cure_option(9, "spec"))])
                doc = self.loop(world)
                self.assertEqual((self.values_tried(doc)[1:3], self.left_by(doc)[2]), ([{"arm spec=9": [None]}, {"arm spec=5": [None], "arm spec=7": [None]}], {"arm spec=5": 1, "arm spec=7": 1}))

    def test_what_the_limit_left_of_a_round_on_fewer_workloads_is_tried_on_the_ones_of_now(self):
        """The word on 3 is of the workloads of that round, and 5 had none on any."""
        world = self.full(4, self.DRAFTS, self.BEST_IS_5, seed({"options": {"spec": 7}}))
        self.loop(world, FakeHands(world, stop_at="prove improve-r1-best", root=self.dir), workloads=["u2", "u5"])
        self.give("u2", "u5", "ccn")
        doc = self.loop(world)
        self.assertEqual((self.tried(doc)[0], self.left_by(doc)[1], doc["base"]["arm"]["options"]["spec"]), ({"arm spec=3/5/7": [7, 3]}, {"arm spec=5": 1}, 5))

    def test_a_value_that_a_later_round_closed_is_not_left(self):
        """The ladder waited whole; in the next round 4 is no better, which closes 5, and 7 wins."""
        doc = self.loop(self.full(6, lambda words: self.short(words) + ([finding("more", cure_option(7, "spec"))] if ValuesTest.spec_of(words) != 7 else []), {"spec=5": 1.05, "spec=7": 1.10}))
        self.assertEqual(self.tried(doc), [{"arm spec=4/5": [], "arm spec=7": []}, {"arm spec=4/5": [4], "arm spec=7": [None]}, {}])

    def test_a_value_that_the_base_has_or_that_an_earlier_base_had_is_not_left(self):
        """5 won with one word more, and then 7 took its place: the ladder that waited for its turn leaves 4 alone."""
        world = self.full(5, lambda words: self.short(words) + ([finding("more", cure_option(7, "spec"))] if ValuesTest.spec_of(words) == 5 else []), {"spec=5": 1.05, "spec=7": 1.12}, seed({"extra_args": ["--p", "1"], "options": {"spec": 5}}))
        doc = self.loop(world)
        self.assertEqual((self.tried(doc), [round_["base"]["arm"]["options"].get("spec") for round_ in doc["rounds"]]),
                         ([{"arm --p 1 spec=5": [None], "arm spec=4/5": []}, {"arm spec=7": [None], "arm spec=4": [None]}, {}], [None, 5, 7]))

    def test_a_ladder_that_a_winner_of_its_setting_alone_went_past_is_tried_with_its_other_words(self):
        """0.5 alone won on a model like this one and wins here before the ladder, of five drafts too, has its turn: from there its finding asks for 0.7, and 0.3, which is the best, comes before it."""
        doc = self.loop(self.full(5, self.FEW, {"--min-p 0.3": 1.12, "--min-p 0.5": 1.05, "--min-p 0.7": 1.02}, seed({"extra_args": ["--min-p", "0.5"]})))
        self.assertEqual(self.tried(doc)[:2], [{"arm --min-p 0.5": [None], self.WHOLE: []}, {self.ONE % "0.7": ["0.7"], self.ONE % "0.3": [None], self.ONE % "0.5": [None]}])
        self.assertEqual(self.words(doc), ["--depth", "5", "--min-p", "0.3"])

    def test_a_value_that_a_recipe_left_out_is_tried_by_a_call_without_the_recipes_although_the_base_has_a_later_one(self):
        """The round says so: `improve --no-recipe tries it`. A call that hears the recipes tries it when they do not call it slower any more."""
        for recipe in (False, True):
            with self.subTest(recipe=recipe), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World(following([finding("f", cure_option(2, "spec", [2, 3, 4]))]), {"spec=2": 1.04, "spec=3": 1.20, "spec=4": 1.09})
                world.lost = [loss({"options": {"spec": 3}})]
                doc = self.loop(world)
                self.assertEqual((self.values_tried(doc), doc["rounds"][1]["notes"]), ([{"arm spec=2/3/4": [2, 4]}, {}], ["arm spec=3: left out, %s; improve --no-recipe tries it" % world.lost[0]["why"]]))
                if recipe:
                    world.lost = []
                doc = self.loop(world, recipe=recipe)
                self.assertEqual((self.values_tried(doc)[2:], doc["base"]["arm"]["options"]["spec"]), ([{"arm spec=3": [None]}, {}], 3))

    def test_a_cure_that_a_recipe_left_out_whole_is_tried_by_a_call_without_the_recipes_although_no_finding_asks_for_it_any_more(self):
        """The round says so. Four drafts at the start, 5 is the one value of its ladder, and 7, of another one, wins; or it is a flag, and the base with another one has no such finding. A call that hears the recipes tries it when they
        do not call it slower any more."""
        def drafts(words: list) -> list:
            return [finding("short", *(cure_option(values[0], "spec", values) for values in ([5], [7, 11]) if values[0] > ValuesTest.spec_of(words)))]

        def flags(words: list) -> list:
            return [] if "--y" in words else [finding("f", cure_arm("--x", "1"), cure_arm("--y", "1"))]

        for ask, change, gains, tried in ((drafts, {"options": {"spec": 5}}, {"spec=5": 1.15, "spec=7": 1.08}, [{"arm spec=7/11": [7, 11]}, {}]), (flags, {"extra_args": ["--x", "1"]}, {"--x 1": 1.15, "--y 1": 1.08}, [{"arm --y 1": [None]}, {}])):
            for recipe in (False, True):
                with self.subTest(change=change, recipe=recipe), tempfile.TemporaryDirectory() as directory:
                    name, self.dir, world = "arm " + " ".join(changes.words(change)), directory, World(ask, gains)
                    world.lost = [loss(change)]
                    doc = self.loop(world, base=arm(options={"max_context": 4096, "spec": 4}))
                    self.assertEqual((self.values_tried(doc), [round_["notes"] for round_ in doc["rounds"]]), (tried, [["%s: left out, %s; improve --no-recipe tries it" % (name, world.lost[0]["why"])]] * 2))
                    self.assertEqual([[(entry["id"], entry.get("left_by")) for entry in round_["left_out"]] for round_ in doc["rounds"]], [[(name, None)], [(name, 1)]])
                    if recipe:
                        world.lost = []
                    doc = self.loop(world, recipe=recipe)
                    self.assertEqual((self.values_tried(doc)[2:], self.left_by(doc)[2:]), ([{name: [None]}, {}], [{name: 1}, {}]))
                    self.assertIn(changes.words(change)[-1], self.words(doc))

    def test_what_a_recipe_left_out_of_a_cure_that_a_proof_refused_was_not_tried(self):
        """The numbers of 4 did not pass, which refuses the values that were tried. 3 was not: the call without the recipes tries it, as the round says."""
        world = World(following([finding("f", cure_option(2, "spec", [2, 3, 4]))]), {"spec=2": 1.04, "spec=3": 1.20, "spec=4": 1.09})
        world.lost, world.proofs = [loss({"options": {"spec": 3}})], {"improve-r1-best": "not passed"}
        self.assertEqual(self.values_tried(self.loop(world)), [{"arm spec=2/3/4": [2, 4]}, {}])
        doc = self.loop(world, recipe=False)
        self.assertEqual((self.values_tried(doc)[2:], doc["base"]["arm"]["options"]["spec"]), ([{"arm spec=2/3/4": [3]}, {}], 3))

    def test_a_value_that_was_left_hears_the_recipes_of_now_and_a_call_without_them_tries_it(self):
        """The loop is stopped after its first round; at the next call a series of another campaign has called 0.5 slower."""
        world = self.full(4, self.FEW, {"--min-p 0.3": 1.03, "--min-p 0.5": 1.09, "--min-p 0.7": 1.05}, self.WON)
        doc = self.loop(world, FakeHands(world, stop_at="prove improve-r1-best", root=self.dir))
        self.assertEqual((len(doc["rounds"]), self.words(doc)), (1, ["--depth", "5", "--min-p", "0.7"]))
        world.lost = [loss({"extra_args": ["--depth", "5", "--min-p", "0.5"]})]
        doc = self.loop(world)
        self.assertEqual((self.tried(doc)[1:], doc["rounds"][1]["notes"]), ([{}], ["%s: left out, %s; improve --no-recipe tries it" % (self.ONE % "0.5", world.lost[0]["why"])]))
        doc = self.loop(world, recipe=False)
        self.assertEqual((self.tried(doc)[2:], self.words(doc)), ([{self.ONE % "0.5": [None]}, {}], ["--depth", "5", "--min-p", "0.5"]))

    def test_what_was_left_on_another_binary_is_left_until_a_round_on_any_has_tried_it(self):
        """The patch that wins beside 2048 makes another binary, on which 1024, whose word was withheld on the first, is tried. On a third binary it is not left any more: what a round tried on another is the findings' to ask for."""
        world = World(following([self.READ, finding("isa", PORT)]), {"ubatch=1024": 1.05, "ubatch=2048": 1.05, PORT["patch"]: 1.10})
        world.seeds, world.loud = [seed({"options": {"ubatch": 2048}})], {"improve-r1-e2"}
        doc = self.loop(world)
        self.assertEqual([round_["binary"] for round_ in doc["rounds"]], ["b1", "b1+v-0002", "b1+v-0002"])
        self.assertEqual(self.values_tried(doc)[1:], [{"arm ubatch=1024": [None]}, {}])
        world.binary = "b2"
        self.assertEqual(self.values_tried(self.loop(world))[3:], [{}])

    DRAFTS = finding("short", cure_option(3, "spec", [3, 5, 7]))
    BEST_IS_5 = {"spec=3": 1.03, "spec=5": 1.09, "spec=7": 1.05}

    def left_by(self, doc: dict) -> list:
        """Round by round, the cures that a round before left: `[{id: that round}]`."""
        return [{entry["id"]: entry["left_by"] for entry in round_["plan"] if "left_by" in entry} for round_ in doc["rounds"]]

    def test_the_word_of_an_earlier_binary_says_nothing_of_a_value_that_a_round_left_after_it(self):
        """No number of drafts gave anything on the first engine, and the ladder closed 5 there. A patch wins in the same call, or the engine is built again before the next one: there 5 is the best, 7 wins first, and 5 is left, for a word
        that was withheld or by the limit. So it is when the engine is built once more after the round that left it."""
        for patched, again in ((True, False), (False, False), (False, True)):
            for recipe in (True, False):
                with self.subTest(patched=patched, again=again, recipe=recipe), tempfile.TemporaryDirectory() as directory:
                    self.dir = directory
                    if patched:
                        only_there = [lambda pairs: next((gain for word, gain in self.BEST_IS_5.items() if word in pairs), 1.0) if PORT["patch"] in pairs else 1.0]
                        world = World(following([self.DRAFTS, finding("isa", PORT)]), {PORT["patch"]: 1.10}, rules=only_there)
                        world.seeds, world.loud = [seed({"options": {"spec": 7}})], {"improve-r2-e%d" % (3 if recipe else 2)}
                    else:
                        world = self.full(4, self.DRAFTS, {}, seed({"options": {"spec": 7}}))
                        self.loop(world, recipe=recipe)
                        world.binary, world.gains = "b2", self.BEST_IS_5
                    if again:
                        self.loop(world, FakeHands(world, stop_at="prove improve-r3-best", root=self.dir), recipe=recipe)
                        world.binary = "b3"
                    doc = self.loop(world, recipe=recipe)
                    self.assertEqual(doc["base"]["arm"]["options"]["spec"], 5)
                    if recipe:
                        self.assertEqual(self.left_by(doc), [{}, {}, {"arm spec=5": 2}, {}] if patched else [{}, {}, {}, {"arm spec=5": 3}, {}])

    def test_what_a_base_of_an_earlier_binary_had_is_left_by_a_round_on_the_one_of_now(self):
        """On the first engine 7 took the place of 5. On the next one fewer drafts are better: the ladder goes down from 5, 4 won on a model like this one and wins, and the word on 5, the best, is withheld."""
        for recipe in (True, False):
            with self.subTest(recipe=recipe), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World(following([finding("more", cure_option(7, "spec")), finding("few", cure_option(5, "spec", [5, 4, 3]))]), {"spec=7": 1.10})
                self.assertEqual(self.loop(world, base=arm(options={"max_context": 4096, "spec": 5}), recipe=recipe)["base"]["arm"]["options"]["spec"], 7)
                world.binary, world.gains, world.seeds, world.loud = "b2", {"spec=5": 1.15, "spec=4": 1.09}, [seed({"options": {"spec": 4}})], {"improve-r3-e3"} if recipe else set()
                doc = self.loop(world, recipe=recipe)
                self.assertEqual(doc["base"]["arm"]["options"]["spec"], 5)
                if recipe:
                    self.assertEqual((self.values_tried(doc)[2:], self.left_by(doc)[2:]), ([{"arm spec=5/4/3": [4, 3, 5]}, {"arm spec=5": [None]}, {}], [{}, {"arm spec=5": 3}, {}]))

    def test_a_value_that_was_left_on_this_binary_waits_for_a_word_on_it(self):
        """The first call ends after its first round, the second is on another engine, where 5 gives nothing, and the third is on the first one again: 5 has no word there, and it is the best."""
        world = self.full(4, self.DRAFTS, self.BEST_IS_5, seed({"options": {"spec": 7}}))
        self.loop(world, FakeHands(world, stop_at="prove improve-r1-best", root=self.dir))
        world.binary, world.gains = "b2", {}
        self.assertEqual(self.tried(self.loop(world)), [{"arm spec=3/5/7": [7, 3]}, {"arm spec=5": [None]}, {}])
        world.binary, world.gains = "b1", self.BEST_IS_5
        doc = self.loop(world)
        self.assertEqual((self.tried(doc)[3:], self.left_by(doc)[3:], doc["base"]["arm"]["options"]["spec"]), ([{"arm spec=5": [None]}, {}], [{"arm spec=5": 1}, {}], 5))

    def test_of_a_ladder_that_waited_only_what_its_round_had_to_try_is_left_on_another_binary(self):
        """On the first engine 5 gave nothing, and in the next round the ladder of another finding holds 5 and 6: 6 waits, 8 wins, and the engine is built again."""
        def ask(words: list) -> list:
            if "--x0" not in words:
                return [finding("first", cure_arm("--x0", "1")), finding("short", cure_option(5, "spec"))]
            return [finding("f%d" % number, cure_arm("--y%d" % number, "1")) for number in range(5)] + [finding("more", cure_option(8, "spec")), finding("deep", cure_option(5, "spec", [5, 6]))] if "spec=8" not in words else []

        world = World(ask, {"--x0": 1.05, "spec=8": 1.05})
        doc = self.loop(world, FakeHands(world, stop_at="prove improve-r2-best", root=self.dir))
        self.assertEqual([(entry["id"], entry["state"], entry["values"]) for entry in doc["rounds"][1]["plan"][-1:]], [("arm spec=5/6", "waiting", [6])])
        world.binary = "b2"
        self.assertEqual(self.values_tried(self.loop(world))[2:], [{"arm spec=6": [None]}, {}])

    def test_what_another_cure_of_the_round_that_left_it_tried_is_not_left_on_another_binary(self):
        """The limit came after 4, which one finding asked for by itself, and the ladder of another one, 4 and 5, waits whole. 7 wins, and the engine is built again."""
        asked = [finding("one", cure_option(4, "spec")), finding("two", cure_option(4, "spec", [4, 5]))]
        world = self.full(4, lambda words: asked if "spec=7" not in words else [], {"spec=7": 1.08}, seed({"options": {"spec": 7}}))
        self.assertEqual(self.tried(self.loop(world, FakeHands(world, stop_at="prove improve-r1-best", root=self.dir))), [{"arm spec=7": [None], "arm spec=4": [None], "arm spec=4/5": []}])
        world.binary = "b2"
        self.assertEqual(self.tried(self.loop(world))[1:], [{"arm spec=5": [None]}, {}])

    def begin_with(self, world: World, binary: str, ask, gains: dict, spec: int, engine: str = ENGINE) -> None:
        """What `improve --base` does to the document of a loop that ended, with an arm of so many drafts, and the world from there on."""
        doc, start = improve.load(self.dir), {"arm": dataclasses.asdict(arm(engine=engine, options={"max_context": 4096, "spec": spec})), "from": "the arm file"}
        fsio.write_json(os.path.join(self.dir, improve.IMPROVE_JSON), {**doc, "engine": engine, "start": start, "base": start, "start_rounds": len(doc["rounds"])})
        world.binary, world.findings, world.gains, world.seeds = binary, ask, gains, []

    def test_a_value_that_a_later_base_had_is_not_left(self):
        """The base of the second engine has the 5 that the first one left, and 9 takes its place: a series judged it, and the third engine does not ask for it."""
        world = self.full(4, self.DRAFTS, self.BEST_IS_5, seed({"options": {"spec": 7}}))
        self.loop(world, FakeHands(world, stop_at="prove improve-r1-best", root=self.dir))
        self.begin_with(world, "b2", following([finding("more", cure_option(9, "spec"))]), {"spec=9": 1.10}, 5)
        self.assertEqual(self.values_tried(self.loop(world))[1:], [{"arm spec=9": [None]}, {}])
        world.binary = "b3"
        self.assertEqual(self.values_tried(self.loop(world))[3:], [{}])

    def test_what_an_engine_left_is_of_that_engine_alone(self):
        """`improve --base` with an arm of another engine, whose finding asks for 5 as well, and then with one of the first engine, which was built again: its 5 still has no word."""
        world = self.full(4, self.DRAFTS, self.BEST_IS_5, seed({"options": {"spec": 7}}))
        self.loop(world, FakeHands(world, stop_at="prove improve-r1-best", root=self.dir))
        self.begin_with(world, "b2", lambda words: [], {}, 7, engine="llama-vulkan")
        self.assertEqual(self.values_tried(self.loop(world))[1:], [{}])
        self.begin_with(world, "b3", lambda words: [finding("own", cure_option(5, "spec"))] if "spec=7" in words else [], {}, 7, engine="llama-vulkan")
        self.assertEqual(self.values_tried(self.loop(world))[2:], [{"arm spec=5": [None]}, {}])
        self.begin_with(world, "b4", lambda words: [], self.BEST_IS_5, 7)
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[4:], self.left_by(doc)[4:], doc["base"]["arm"]["options"]["spec"]), ([{"arm spec=5": [None]}, {}], [{"arm spec=5": 1}, {}], 5))

    def test_a_value_that_was_left_and_another_cure_that_give_one_arm_are_one_cure(self):
        """0.5 had no word in the first round, neither with five drafts nor alone, which another finding or a recipe asks for. The base of the second round has the five drafts: there the two are one arm, explored once."""
        alone = cure_arm("--min-p", "0.5")
        for more, seeds, loud, second in (([finding("switch", alone)], [], (3, 4), "arm --min-p 0.5"), ([], [seed({"extra_args": alone["extra_args"]}, 20.0)], (1, 4), self.ONE % "0.5")):
            with self.subTest(second), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World(following([self.FEW, *more]), {"--min-p 0.3": 1.03, "--min-p 0.5": 1.09, "--min-p 0.7": 1.05})
                world.seeds, world.loud = [*seeds, self.WON], {"improve-r1-e%d" % number for number in loud}
                doc = self.loop(world)
                self.assertEqual(self.values_tried(doc), [{self.WHOLE: ["0.7", "0.3", "0.5"], "arm --min-p 0.5": [None]}, {second: [None]}, {}])
                self.assertEqual(([entry["worked"] for entry in doc["rounds"][1]["plan"]], doc["rounds"][1]["winner"]["cures"], self.words(doc)), ([each["why"] for each in seeds] or [None], [second], ["--depth", "5", "--min-p", "0.5"]))

    def test_a_value_that_was_left_is_tried_when_its_arm_was_under_other_words(self):
        """The other finding's cure gave nothing in the second round, where it was the same arm, and another one won: beside the next base it is not run again with the words of the ladder that left it."""
        asked = [self.FEW, finding("switch", cure_arm("--min-p", "0.5"))]
        world = World(lambda words: following(asked + ([finding("late", cure_arm("--y", "1"))] if "--depth" in words else []))(words), {"--min-p 0.3": 1.03, "--min-p 0.7": 1.05, "--y 1": 1.10})
        world.seeds, world.loud = [self.WON], {"improve-r1-e3", "improve-r1-e4"}
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc)[1:], [{"arm --min-p 0.5": [None], "arm --y 1": [None]}, {}])
        self.assertEqual(self.words(doc), ["--depth", "5", "--min-p", "0.7", "--y", "1"])

    def test_a_cure_that_was_the_same_arm_beside_an_old_base_and_is_another_beside_this_one_is_tried(self):
        """Beside five drafts, `spec=5 --min-p 0.3` was the arm that `--min-p 0.3` alone would have been. It was better, and `spec=7`, with which it cannot be in one arm, was better still. Beside the new base the switch alone is an arm that nothing ran."""
        both, alone = {**cure_option(5, "spec"), "extra_args": ["--min-p", "0.3"]}, cure_arm("--min-p", "0.3")
        world = World(lambda words: [finding("few", both), finding("more", cure_option(7, "spec"))] if "spec=7" not in words else [] if "--min-p" in words else [finding("switch", alone)], {"--min-p 0.3": 1.18, "spec=7": 1.20})
        doc = self.loop(world, base=arm(options={"max_context": 4096, "spec": 5}))
        self.assertEqual(self.values_tried(doc), [{"arm --min-p 0.3 spec=5": [None], "arm spec=7": [None]}, {"arm --min-p 0.3": [None]}, {}])
        self.assertEqual(self.words(doc), ["--min-p", "0.3", "spec=7"])

    def test_a_drafter_that_won_with_the_launchers_own_count_of_drafts_is_tried_beside_a_higher_one(self):
        """The recipes hold `drafter=dflash2 spec=3` and `spec=5`; the launcher starts with the other drafter at 3. Both are better and clash, 5 is kept, and there the finding asks for the drafter alone."""
        def ask(words: list) -> list:
            return [finding("few-accepted", cure_option("dflash2", "drafter"))] if "spec=5" in words and "drafter=dflash2" not in words else []

        world = World(ask, {"drafter=dflash2": 1.10, "spec=5": 1.12})
        world.launcher = {"drafter": "mtp", "spec": 3}
        world.seeds = [seed({"options": {"drafter": "dflash2", "spec": 3}}, 40.0), seed({"options": {"spec": 5}}, 12.0)]
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc), [{"arm drafter=dflash2 spec=3": [None], "arm spec=5": [None]}, {"arm drafter=dflash2": [None]}, {}])
        self.assertEqual({name: doc["base"]["arm"]["options"].get(name) for name in ("drafter", "spec")}, {"drafter": "dflash2", "spec": 5})

    def test_a_value_that_a_finding_asks_for_and_one_that_the_base_did_not_go_past_are_no_cure_of_their_own(self):
        """The base stays and the finding asks for the rest of the ladder. Or the finding is gone, and the base has not gone past what is left: of a ladder that no recipe touched and that was cut after a value that wins, or of one
        that waited whole, of which the recipe still asks for the value that won."""
        name = "arm n=1/2/3/4/5/6/7/8"
        world = World([finding("f", cure_option(1, "n", [1, 2, 3, 4, 5, 6, 7, 8]))], {"n=%d" % value: 1 + value / 20 for value in range(1, 8)}, series_gains={"n=7": 1.0})
        world.seeds = [seed({"options": {"n": 7}})]
        self.assertEqual(self.values_tried(self.loop(world)), [{name: [7, 8, 1, 2, 3, 4]}, {name: [5, 6]}, {}])
        with tempfile.TemporaryDirectory() as directory:
            self.dir = directory
            doc = self.loop(self.full(5, lambda words: [] if "--min-p" in words else [self.FEW], {"--min-p 0.3": 1.05, "--min-p 0.5": 1.09}))
            self.assertEqual((self.tried(doc), doc["rounds"][0]["plan"][-1]["values_left"], self.words(doc)), ([{self.WHOLE: ["0.3"]}, {}], ["0.5", "0.7"], ["--depth", "5", "--min-p", "0.3"]))
        with tempfile.TemporaryDirectory() as directory:
            self.dir = directory
            doc = self.loop(self.full(6, lambda words: [] if "--x0" in words else [self.FEW], {"--x0": 1.10}, self.WON))
            self.assertEqual(self.tried(doc), [{self.WHOLE: []}, {self.ONE % "0.7": [None]}, {}])

    def test_a_cure_that_was_left_says_the_last_round_that_left_it_and_what_it_was_for(self):
        """The ladder waited whole in the first round and was cut in the second."""
        doc = self.loop(self.full(10, self.FEW, {"--min-p 0.3": 1.03, "--min-p 0.5": 1.09, "--min-p 0.7": 1.05}, self.WON))
        self.assertEqual([[(entry["id"], entry.get("left_by")) for entry in round_["plan"] if "--x" not in entry["id"]] for round_ in doc["rounds"]], [[(self.WHOLE, None)], [(self.WHOLE, None)], [(self.ONE % "0.5", 2)], []])
        left, mine = doc["rounds"][1]["plan"][-1], doc["rounds"][2]["plan"][0]
        self.assertEqual(("ladder" in mine["cure"], changes.settings(mine["cure"])), (False, {"--depth": ("5",), "--min-p": ("0.5",)}))
        self.assertEqual({key: mine[key] for key in ("key", "kind", "findings", "part", "what", "reading")}, {key: left[key] for key in ("key", "kind", "findings", "part", "what", "reading")})
        self.assertIn("| an option: `--depth 5 --min-p 0.5` | few of round 2 | better |", self.text())

    def test_the_code_job_of_a_finding_waits_for_the_value_that_a_round_left_of_it(self):
        """In the second round the patch is all that the finding asks for: 0.5, which the first left, is a cure of the finding too, and it wins."""
        def asked(words: list) -> list:
            few, = following([self.FEW])(words)
            return [{**few, "cures": [*few["cures"], PATCH]}]

        world = self.full(4, asked, {"--min-p 0.3": 1.03, "--min-p 0.5": 1.09, "--min-p 0.7": 1.05}, self.WON)
        self.assertEqual(self.tried(self.loop(world)), [{self.WHOLE: ["0.7", "0.3"], "patch few": []}, {self.ONE % "0.5": [None], "patch few": []}, {"patch few": []}, {}])
        self.assertEqual([job[0] for job in world.jobs], ["improve-slug-few-r3"])

    def test_the_values_that_a_start_has_gone_past(self):
        """By their place in the ladder, or by their number for a start that has none of them, up or down; a ladder of one value has its way from what the start had when it was asked for."""
        for values, then, now, passed in (([2, 4, 8], None, 4, [2, 4]), ([2, 4, 8], None, 8, [2, 4, 8]), ([2, 4, 8], 1, 1, []), ([2, 4, 8], 1, 5, [2, 4]), ([2, 4, 8], 1, 9, [2, 4, 8]), ([2, 4, 8], None, None, []),
                                          ([15, 12, 8], 16, 16, []), ([15, 12, 8], 16, 12, [15, 12]), ([15, 12, 8], 16, 10, [15, 12]), (["0.5", "0.7"], None, "0.7", ["0.5", "0.7"]), (["0.5", "0.7"], None, "0.6", ["0.5"]), (["0.5", "0.7"], None, "0.50", []),
                                          ([5], 3, 7, [5]), ([5], 7, 3, [5]), ([5], 7, 9, []), ([5], 3, 4, []), ([5], None, 7, []), (["a", "b"], None, "c", []), (["a", "b"], None, "b", ["a", "b"])):
            with self.subTest(values=values, then=then, now=now):
                self.assertEqual(improve._passed({"option": "n", "values": values}, then, now), passed)


class WorkloadsTest(LoopBase):
    """`improve --workloads`: what a round learned is of the workloads that it ran, and a loop that is given others takes from it only what holds for them."""

    def test_a_cure_that_was_refused_for_the_workloads_is_tried_once_they_have_one_that_shows_it(self):
        """The refusal says to give `--workloads` with a workload that reads a prompt cold: doing so ended the loop in seconds, with the profile of the workloads before and the cure refused for good."""
        world = World([finding("read-chunk", CHUNK, part="read launches")], {"--chunk 2048": {"ccn": 1.10}}, parts=(READ_PART,))
        doc = self.loop(world, workloads=["u2", "u5"])
        self.assertEqual(([entry["state"] for entry in doc["rounds"][0]["plan"]], doc["runs"][0]["finished"]), (["refused"], True))
        refused = list(world.ran)
        self.give("u2", "u5", "ccn")
        doc = self.loop(world)
        self.assertEqual((doc["base"]["from"], self.words(doc)), ("series improve-r3-best", ["--chunk", "2048"]))
        self.assertEqual(world.ran[len(refused):len(refused) + 3], ["improve-r3-profile", "improve-r3-pair", "improve-r3-e1"])
        self.assertEqual(refused, ["improve-r1-profile"])  # and the refusal cost no arm of the base
        self.assertEqual([round_["workloads"] for round_ in doc["rounds"][:3]], [["u2", "u5"], ["u2", "u5"], ["u2", "u5", "ccn"]])
        text = self.text()
        self.assertIn("the arm of the test, on u2, u5. The engine binary is", text)
        self.assertIn("the arm of the test, on u2, u5, ccn. The engine binary is", text)

    def test_a_cure_that_gave_nothing_on_other_workloads_is_tried_on_the_ones_of_now(self):
        world = World(settled([finding("few", cure_arm("--lookup", "3"), part="drafts")]), {"--lookup": {"ccn": 1.20}})
        self.assertEqual(self.words(self.loop(world, workloads=["u2", "u5"])), [])
        self.give("u2", "u5", "ccn")
        self.assertEqual(self.words(self.loop(world)), ["--lookup", "3"])

    def test_a_loop_that_judges_on_fewer_workloads_profiles_them_and_tries_nothing_again(self):
        world = World([finding("a", cure_arm("--a", "1"))], {})
        self.loop(world)
        ran = list(world.ran)
        self.give("u2", "u5")
        doc = self.loop(world)
        self.assertEqual(world.ran[len(ran):], ["improve-r3-profile"])  # what is slow is asked of the workloads of now; what was tried was tried on them too
        self.assertTrue(doc["runs"][1]["finished"])

    def test_a_long_prompt_that_is_given_later_sends_back_to_a_series_what_one_judged_and_nothing_else(self):
        """An exploration and a profile leave the long prompt to the series when a coding session reads a prompt: they would see again what they saw."""
        world = World([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))], {"--a": {"u2": 1.05}}, series_gains={"--a": {"w4": 1.30}})
        doc = self.loop(world)
        self.assertEqual([each["outcome"] for each in doc["rounds"][0]["series"]], ["none"])
        ran = list(world.ran)
        self.give("u2", "u5", "ccn", "w4")
        doc = self.loop(world)
        self.assertEqual(world.ran[len(ran):], ["improve-r3-e1", "improve-r3-best", "prove improve-r3-best", "improve-r4-profile"])
        self.assertEqual((self.values_tried(doc)[2], self.words(doc)), ({"arm --a 1": [None]}, ["--a", "1"]))

    def test_a_long_prompt_that_is_given_later_sends_back_what_was_made_first_as_it_was_made(self):
        """The rule that a search found and the patch that a variant has are of this start and binary, as the value of a flag is: nothing is traced and simulated again, and the second rule, which gave nothing, stays tried."""
        for cure, key, tried in ((SIMULATE, "--expert-heat 128", {"simulate the expert rule": ["128"]}), (PORT, PORT["patch"], {"port 0002-avx512.patch": [None]})):
            with self.subTest(cure["kind"]), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World([finding("f", cure)], {key: 1.05}, series_gains={key: 1.0})
                self.loop(world)
                ran = list(world.ran)
                self.give("u2", "u5", "ccn", "w4")
                doc = self.loop(world)
                self.assertEqual((world.ran[len(ran):], self.values_tried(doc)[2]), (["improve-r3-e1", "improve-r3-best"], tried))

    def test_the_long_prompt_alone_is_a_workload_that_a_series_judged_and_no_exploration_saw(self):
        """The value that a series found no difference in is settled there. The others were seen on the other workloads alone, so they are tried, the ones of a search without a second search."""
        ladder = cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3"]})
        for cure, gains, judged, tried in ((ladder, {"--a 1": 1.05, "--a 2": 1.08}, {"--a 2": 1.0}, {"arm --a 1/2/3": ["1", "3"]}),
                                           (SIMULATE, {"--expert-heat 128": 1.05}, {"--expert-heat 128": 1.0}, {"simulate the expert rule": ["256"]})):
            with self.subTest(cure["kind"]), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World([finding("f", cure)], gains, series_gains=judged)
                self.loop(world, workloads=["u2", "u5", "ccn", "w4"])
                ran = list(world.ran)
                self.give("w4")
                self.assertEqual(self.values_tried(self.loop(world))[2], tried)
                self.assertEqual(world.ran[len(ran):len(ran) + 2], ["improve-r3-profile", "improve-r3-e1"])

    def test_a_value_that_any_round_settled_on_the_workloads_of_now_is_settled_and_no_other_is(self):
        """The rounds of one cure tried different values of it: the last one, which tried the rule that a series judges alone, says nothing of the other, which is the better one without the coding session."""
        world = World([finding("experts", SIMULATE)], {"--expert-heat 128": 1.05, "--expert-heat 256": {"u5": 1.12, "ccn": 0.9}}, series_gains={"--expert-heat 128": 1.0})
        self.loop(world)
        self.give("u2", "u5", "ccn", "w4")
        self.assertEqual(self.values_tried(self.loop(world))[2], {"simulate the expert rule": ["128"]})
        self.give("u2", "u5")
        rounds = len(self.doc()["rounds"])
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[rounds], self.words(doc)), ({"simulate the expert rule": ["256"]}, ["--expert-heat", "256"]))

    def test_a_rule_that_a_search_of_another_base_left_is_searched_for_again_whatever_became_of_the_others(self):
        """The second rule was the winner of a later round, and its word was taken for the whole search: the loop ended beside a rule that its own series had called faster on the workloads of now."""
        world = World([finding("experts", SIMULATE)], {"--expert-heat 128": {"u2": 1.05, "w4": 0.9}, "--expert-heat 256": {"w4": 1.05}})
        doc = self.loop(world, workloads=["u2", "u5"])
        self.assertEqual((self.values_tried(doc), self.words(doc)), ([{"simulate the expert rule": ["128", "256"]}, {}], ["--expert-heat", "128"]))
        self.give("u2", "u5", "w4")
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[2:], self.words(doc)), ([{"simulate the expert rule": ["256"]}, {}], ["--expert-heat", "256"]))
        self.give("u2")
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[4:], self.words(doc)), ([{"simulate the expert rule": ["128"]}, {}], ["--expert-heat", "128"]))
        self.assertEqual([name for name in world.ran if name.startswith("simulate")], ["simulate improve-r1-trace", "simulate improve-r5-trace"])  # one for each base that a rule was tried beside

    def test_a_rule_that_the_search_of_this_base_ranked_and_no_round_saw_on_the_workloads_of_now_is_tried_without_a_second_search(self):
        """The series of the first round had no verdict, so a second one judged the best rule of the same search, and kept it. The long prompt, which neither of them ran, takes it back: the rule below it, which only the first
        round explored, is what is left of that search."""
        world = World([finding("experts", SIMULATE)], {"--expert-heat 128": 1.05, "--expert-heat 256": {"ccn": 1.10, "w4": 0.9}})
        world.unjudged = 1
        self.assertEqual(self.words(self.loop(world, workloads=["ccn"])), ["--expert-heat", "256"])
        self.give("w4")
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[3], self.words(doc)), ({improve.cure_key(SIMULATE): ["128"]}, ["--expert-heat", "128"]))
        self.assertEqual([name for name in world.ran if name.startswith("simulate")], ["simulate improve-r1-trace"])

    @staticmethod
    def ranking(world: World, values: list, beside) -> FakeHands:
        """Hands whose search ranks `values` beside a base with the words that `beside` says yes to, and what any other hands rank beside the others."""
        hands = FakeHands(world)

        def simulate(cure, spec, name):
            found = FakeHands.simulate(hands, cure, spec, name)
            return {**found, "extra_args": ["--expert-heat", values[0]], "ladder": {"flag": "--expert-heat", "values": values}} if beside(args_of(spec)) else found

        hands.simulate = simulate
        return hands

    def test_a_rule_of_a_search_that_was_made_for_other_workloads_is_not_tried_beside_the_search_of_now(self):
        """The trace of the coding sessions ranked 128 and 256; the one of the long prompt, on the same start, 64 and 128. What is left there is the second search's to say."""
        world = World([finding("experts", SIMULATE)], {"--expert-heat 128": 1.0, "--expert-heat 256": {"w4": 1.1}, "--expert-heat 64": 1.0})
        self.loop(world, workloads=["ccn"])
        self.give("w4")
        doc = self.loop(world, self.ranking(world, ["64", "128"], lambda words: True))
        self.assertEqual([list(each.values()) for each in self.values_tried(doc)], [[["128"]], [], [["64"]], []])

    def test_a_rule_that_an_earlier_search_of_the_same_start_left_is_tried_whatever_the_last_one_ranked(self):
        """Its series had no verdict. The rules were searched for again for one workload more, and that search ranked others: without that workload the word of the first round counts again."""
        world = World(settled([finding("experts", SIMULATE)]), {"--expert-heat 128": {"ccn": 1.05}})
        world.loud = {"improve-r1-best"}
        self.loop(world, FakeHands(world, stop_at="improve-r1-best", root=self.dir), workloads=["ccn"])
        self.give("u2", "ccn")
        self.assertEqual(self.values_tried(self.loop(world, self.ranking(world, ["64", "256"], lambda words: True)))[1:], [{"simulate the expert rule": ["64"]}, {}])
        self.give("ccn")
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[3], self.words(doc)), ({"simulate the expert rule": ["128"]}, ["--expert-heat", "128"]))

    def test_a_rule_that_no_exploration_saw_on_the_workloads_of_now_is_searched_for_whatever_became_of_the_others(self):
        world = World([finding("experts", SIMULATE)], {"--expert-heat 128": {"w4": 1.10}, "--expert-heat 256": {"u5": 1.05}})
        world.unjudged = 1  # so the rule that wins has a round to itself, and that round says nothing of the other one
        doc = self.loop(world, workloads=["w4"])
        self.assertEqual((self.values_tried(doc), self.words(doc)), ([{"simulate the expert rule": ["128", "256"]}, {"simulate the expert rule": ["128"]}, {}], ["--expert-heat", "128"]))
        self.give("u2", "u5")
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[3:], self.words(doc)), ([{"simulate the expert rule": ["256"]}, {}], ["--expert-heat", "256"]))

    def test_what_is_left_of_a_search_is_tried_in_the_order_that_it_ranked_it(self):
        """The first rule won, a check took it back for the coding session, and the round that went on with the second one was closed before its arm. Without that session both are left. The second one, which gives nothing, went
        first and ended the ladder: the loop never asked for the rule that its own series had called faster."""
        world = World(settled([finding("experts", SIMULATE)]), {"--expert-heat 128": {"u2": 1.10, "ccn": 0.90}})
        self.assertEqual(self.words(self.loop(world, workloads=["u2"])), ["--expert-heat", "128"])
        self.give("u2", "u5", "ccn")
        hands = FakeHands(world)
        hands.check = mock.Mock(side_effect=Killed("before the first arm"))
        with self.assertRaises(Killed):
            self.loop(world, hands)
        self.assertEqual((self.doc()["rounds"][2]["plan"][0]["values"], self.words()), (["256"], []))
        self.give("u2", "u5")
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[3], self.words(doc)), ({"simulate the expert rule": ["128", "256"]}, ["--expert-heat", "128"]))

    def test_a_rule_that_was_better_waits_for_a_series_whatever_a_later_search_put_before_it(self):
        """The bundle that had it got no verdict. Beside the winner of that round the search put it after a rule that gave nothing there, and the ladder stopped at that one: this is no word on it, so beside the next winner the
        rules are searched for again. When that other rule came first from the beginning, and gives nothing beside the next winner either, it is asked for by itself after that."""
        first, late, key = settled([finding("b", cure_arm("--b", "1")), finding("experts", SIMULATE)]), settled([finding("c", cure_arm("--c", "1"))]), improve.cure_key(SIMULATE)
        for start, tried in ((["128", "256"], [["128", "256"], ["256"], ["128", "256"], None]), (["256", "128"], [["256", "128"], ["256"], ["256"], ["128"], None])):
            with self.subTest(start), tempfile.TemporaryDirectory() as self.dir:
                world = World(lambda words: first(words) + (late(words) if "--b" in words else []), {"--b": 1.10, "--c": 1.06, "--expert-heat 128": 1.05, "--expert-heat 256": 1.03},
                              rules=(lambda words: 1 / 1.03 if {"--b", "--expert-heat 256"} <= words else 1.0,))
                world.loud = {"improve-r1-bundle"}
                doc = self.loop(world, self.ranking(world, ["256", "128"], lambda words: words == ["--b", "1"] or start == ["256", "128"]))
                self.assertEqual([round_.get(key) for round_ in self.values_tried(doc)], tried)
                self.assertEqual(self.words(doc), ["--b", "1", "--c", "1", "--expert-heat", "128"])

    def test_a_rule_that_a_later_round_found_better_waits_for_a_series_whatever_an_earlier_one_said(self):
        """It gives nothing beside the start and something beside the winner, where the rules were searched for again for one workload more. The series there had no verdict. Without that workload the word of the first round
        counts again, and it is no word on what was found since."""
        world = World(settled([finding("b", cure_arm("--b", "1")), finding("experts", SIMULATE)]), {"--b": 1.10}, rules=(lambda words: 1.05 if {"--b", "--expert-heat 128"} <= words else 1.0,))
        world.loud = {"improve-r3-best"}
        self.assertEqual(self.values_tried(self.loop(world, workloads=["u2", "u5"])), [{"arm --b 1": [None], "simulate the expert rule": ["128"]}, {}])
        self.give("u2", "u5", "ccn")
        self.loop(world, FakeHands(world, stop_at="improve-r3-best", root=self.dir))
        self.give("u2", "u5")
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[2:4], self.words(doc)), ([{"simulate the expert rule": ["128", "256"]}, {"simulate the expert rule": ["128"]}], ["--b", "1", "--expert-heat", "128"]))

    def test_what_a_series_judged_is_not_asked_again_for_what_a_later_exploration_found(self):
        """The long prompt spoke against the cure in its series. For one workload more it was explored again, and that round was closed before the series: on the workloads that the first series ran nothing is new. Without the
        long prompt that series called it faster."""
        for cures, words in (((cure_arm("--a", "1"),), ["--a", "1"]), ((SIMULATE,), ["--expert-heat", "128"])):
            with self.subTest(cures[0]["kind"]), tempfile.TemporaryDirectory() as self.dir:
                world = World(settled([finding("f", *cures)]), {" ".join(words): {"ccn": 1.05, "w4": 0.9}})
                self.assertEqual([[judged["outcome"] for judged in round_["series"]] for round_ in self.loop(world, workloads=["u2", "ccn", "w4"])["rounds"]], [["mixed"], []])
                self.give("u2", "u5", "ccn", "w4")
                self.assertEqual(self.loop(world, FakeHands(world, stop_at="improve-r3-e1", root=self.dir))["rounds"][2]["plan"][0]["tries"][0]["says"], "better")
                self.give("u2", "ccn", "w4")
                doc = self.loop(world)
                self.assertEqual((self.values_tried(doc)[3:], self.words(doc)), ([{}], []))
                self.give("u2", "ccn")
                self.assertEqual(self.words(self.loop(world)), words)

    def test_a_cure_that_only_a_workload_that_is_gone_spoke_against_is_tried_again(self):
        """What was measured on the workloads that stay says `faster`, or `better`, and the loop ended with no cure left."""
        cases = {"in the series": (["u2", "u5", "ccn", "w4"], ["u2", "u5", "ccn"], {"--a": {"u2": 1.05}}, {"--a": {"u2": 1.05, "w4": 0.9}}),
                 "in the exploration": (["u2", "u5", "ccn"], ["u2", "u5"], {"--a": {"u2": 1.10, "u5": 1.10, "ccn": 0.95}}, None)}
        for where, (then, now, gains, judged) in cases.items():
            with self.subTest(where), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World(settled([finding("a", cure_arm("--a", "1"))]), gains, series_gains=judged)
                self.assertEqual(self.words(self.loop(world, workloads=then)), [])
                self.give(*now)
                self.assertEqual(self.words(self.loop(world)), ["--a", "1"])

    def test_a_bundle_that_only_a_workload_that_is_gone_spoke_against_is_made_again_whole(self):
        """The cure that gave most is one of its cures, although its own series, which was made because the bundle did not stand, found no difference."""
        world = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), {"--a": {"ccn": 1.05}, "--b": {"u2": 1.08}}, series_gains={"--a": {"ccn": 1.05, "w4": 0.9}, "--b": 1.0})
        doc = self.loop(world, workloads=["u2", "u5", "ccn", "w4"])
        self.assertEqual([(each["cures"], each["outcome"]) for each in doc["rounds"][0]["series"]], [(["arm --a 1", "arm --b 1"], "mixed"), (["arm --b 1"], "none")])
        self.give("u2", "u5", "ccn")
        self.assertEqual(self.words(self.loop(world)), ["--a", "1", "--b", "1"])

    def test_a_cure_that_a_bundle_settled_is_judged_by_itself_where_that_bundle_would_not_be_made(self):
        """`--a` gave most and spoiled the bundle, which settled `--b` with it. On the workloads of now `--a` is not better, or gives less than `--b`, or no exploration saw what it does there: nothing has said that `--b` is no good."""
        cases = {"the other is not better there": (["u2", "u5"], {"--a": {"ccn": 1.30}, "--b": {"u2": 1.08}}, {"--a": {"u2": 0.8}}, ()),
                 "the other gives less there": (["u2", "u5"], {"--a": {"ccn": 1.30, "u2": 1.03}, "--b": {"u2": 1.08}}, {"--a": 1.0}, (lambda words: 0.9 if {"--a", "--b"} <= words else 1.0,)),
                 "no exploration ran there": (["w4"], {"--a": 1.20, "--b": {"u2": 1.05, "w4": 1.10}}, {"--a": {"w4": 0.8}}, ())}
        for what, (now, gains, judged, rules) in cases.items():
            with self.subTest(what), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), gains, rules=rules, series_gains=judged)
                doc = self.loop(world, workloads=["u2", "u5", "ccn", "w4"])
                self.assertEqual(([each["cures"] for each in doc["rounds"][0]["series"]], self.words(doc)), ([["arm --a 1", "arm --b 1"], ["arm --a 1"]], []))
                self.give(*now)
                self.assertEqual(self.words(self.loop(world)), ["--b", "1"])

    def test_a_bundle_that_would_be_made_again_has_judged_its_cures(self):
        world = World([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))], {"--a": 1.08, "--b": {"u2": 1.05}}, series_gains={"--a": 1.0, "--b": 1.0})
        doc = self.loop(world, workloads=["u2", "u5", "ccn", "w4"])
        self.assertEqual([each["outcome"] for each in doc["rounds"][0]["series"]], ["none", "none"])
        ran = list(world.ran)
        self.give("u2", "u5")
        self.loop(world)
        self.assertEqual(world.ran[len(ran):], ["improve-r3-profile"])

    def test_the_prompt_reading_of_a_workload_goes_with_it(self):
        """The bundle of 2026-12-21 on strata-nemochonk: the prompt of the coding sessions was read 4.5 % faster and the long prompt 4.2 % slower."""
        none = stats.NO_DIFFERENCE
        world = World([finding("chunk", CHUNK)], {})
        hands = ReadingHands(world, cells={"u2": ("unclear", 0.0), "ccn.read": ("better", 0.30)},
                             verdicts={"u2": none, "u5": none, "ccn": none, "ccn.read": stats.FASTER, "w4": none, "w4.read": stats.SLOWER})
        self.assertEqual([each["outcome"] for each in self.loop(world, hands, workloads=["u2", "u5", "ccn", "w4"])["rounds"][0]["series"]], ["mixed"])
        self.give("u2", "u5", "ccn")
        self.assertEqual(self.values_tried(self.loop(world, hands))[2].get("arm --chunk 2048/4096", [])[:1], ["2048"])
        with tempfile.TemporaryDirectory() as directory:
            self.dir, world = directory, World([finding("chunk", CHUNK)], {})
            hands = ReadingHands(world, cells={"u2": ("better", 0.05), "ccn.read": ("worse", -0.10)})
            self.assertEqual(self.loop(world, hands)["rounds"][0]["series"], [])
            self.give("u2", "u5")
            self.assertEqual(self.values_tried(self.loop(world, hands))[2].get("arm --chunk 2048/4096", [])[:1], ["2048"])

    def test_what_the_workloads_that_stay_said_is_not_asked_again(self):
        """A series that is slower on one of them, and the values of a ladder whose best one a series found no difference in: the value before it was better than the base too, and gave less."""
        world = World([finding("a", cure_arm("--a", "1"))], {"--a": {"u2": 1.05}}, series_gains={"--a": {"u2": 1.05, "ccn": 0.9}})
        self.loop(world, workloads=["u2", "u5", "ccn", "w4"])
        ran = list(world.ran)
        self.give("u2", "u5", "ccn")
        self.loop(world)
        self.assertEqual(world.ran, ran)
        with tempfile.TemporaryDirectory() as directory:
            self.dir, world = directory, World([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3"]}))], {"--a 1": 1.05, "--a 2": 1.08}, series_gains={"--a 2": 1.0})
            self.assertEqual(self.values_tried(self.loop(world)), [{"arm --a 1/2/3": ["1", "2", "3"]}, {}])
            ran = list(world.ran)
            self.give("u2", "u5")
            self.loop(world)
            self.assertEqual(world.ran[len(ran):], ["improve-r3-profile"])

    def test_a_ladder_that_a_workload_that_is_gone_ended_goes_on(self):
        slow = {"ccn": 0.9}
        world = World(settled([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3"]}))]), {"--a 1": {"u2": 1.05, **slow}, "--a 2": {"u2": 1.10, **slow}, "--a 3": slow})
        self.assertEqual(self.values_tried(self.loop(world)), [{"arm --a 1/2/3": ["1"]}, {}])
        self.give("u2", "u5")
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[2], self.words(doc)), ({"arm --a 1/2/3": ["1", "2", "3"]}, ["--a", "2"]))

    def test_the_start_before_a_winner_is_settled_where_the_winner_was_measured_faster(self):
        """The winner drafts five and was faster on the long prompt alone. Without it nothing says that the three of the start before are slower, so a finding that asks for fewer drafts has them tried."""
        spec = ValuesTest.spec_of
        world = World(lambda words: [finding("drafts", cure_option(3 if spec(words) == 5 else 5, "spec"))], {"spec=5": {"u2": 1.05}}, series_gains={"spec=5": {"w4": 1.20}})
        doc = self.loop(world, base=arm(options={"max_context": 4096, "spec": 3}), workloads=["u2", "u5", "ccn", "w4"])
        self.assertEqual((self.values_tried(doc), doc["base"]["arm"]["options"]["spec"]), ([{"arm spec=5": [None]}, {}], 5))
        self.give("u2", "u5", "ccn")
        self.assertEqual(self.values_tried(self.loop(world))[2], {"arm spec=3": [None]})

    def test_a_cure_whose_numbers_did_not_pass_is_refused_whatever_the_workloads(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        world.proofs = {"improve-r1-best": improve.NOT_PASSED}
        self.loop(world, workloads=["u2", "u5"])
        ran = list(world.ran)
        self.give("u2", "u5", "ccn")
        self.loop(world)
        self.assertEqual(world.ran[len(ran):], ["improve-r3-profile"])

    def test_what_a_stopped_exploration_did_not_run_is_still_to_be_seen_by_a_loop_without_the_workload_that_stopped_it(self):
        """`--a 2` is 10 % slower on prose, so its arm ended there and never ran the coding sessions, where it is 20 % faster: that is the word of every loop with the prose, and a loop without it knows nothing of
        the value nor of the one after it. `--a 1` ran whole and a series judged it."""
        world = World(settled([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3"]}))]), {"--a 1": {"u5": 1.05}, "--a 2": {"u2": 0.90, "ccn": 1.20}}, series_gains={"--a 1": 1.0})
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc), [{"arm --a 1/2/3": ["1", "2"]}, {}])
        self.assertEqual([bool(each["stopped"]) for each in doc["rounds"][0]["plan"][0]["tries"]], [False, True])
        self.give("u2", "ccn")
        self.assertEqual(self.values_tried(self.loop(world))[2:], [{}])
        self.give("u5", "ccn")
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc)[3], {"arm --a 1/2/3": ["2", "3"]})
        self.assertEqual(self.words(doc), ["--a", "2"])

    def test_of_a_ladder_that_began_at_the_value_that_won_a_stopped_exploration_closed_the_rest_of_its_own_run(self):
        """`--a 2` won on a model like this one, `--a 3` was stopped by the prose and closed `--a 4`, and `--a 1`, which ran whole after them, gave nothing: a loop without the prose knows nothing of the 3 nor of the 4."""
        world = World(settled([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3", "4"]}))]), {"--a 2": {"u5": 1.05}, "--a 3": {"u2": 0.90, "ccn": 1.20}, "--a 4": {"ccn": 1.30}}, series_gains={"--a 2": 1.0})
        world.seeds = [seed({"extra_args": ["--a", "2"]})]
        self.assertEqual(self.values_tried(self.loop(world)), [{"arm --a 1/2/3/4": ["2", "3", "1"]}, {}])
        self.give("u5", "ccn")
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[2], self.words(doc)), ({"arm --a 1/2/3/4": ["3", "4"]}, ["--a", "4"]))

    def test_what_a_stopped_exploration_closed_is_tried_without_its_workload_although_the_base_has_gone_past_it(self):
        """The ladder of the test above, and `--a 5`, which another finding asks for, wins: beside it no finding asks for a value before it. Without the prose the 3 has no word, nor has the 4, which only the 3 closed."""
        ladder = finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3", "4"]}))
        world = World(settled([ladder, finding("more", cure_arm("--a", "5"))]), {"--a 2": {"u5": 1.05}, "--a 3": {"u2": 0.90, "ccn": 1.20}, "--a 4": {"ccn": 1.30}, "--a 5": {"u2": 1.10}})
        world.seeds = [seed({"extra_args": ["--a", "2"]})]
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc), self.words(doc)), ([{"arm --a 1/2/3/4": ["2", "3", "1"], "arm --a 5": [None]}, {}], ["--a", "5"]))
        self.give("u5", "ccn")
        doc = self.loop(world, recipe=False)
        self.assertEqual((self.values_tried(doc)[2], self.words(doc)), ({"arm --a 3": [None], "arm --a 4": [None]}, ["--a", "4"]))

    def test_a_code_job_is_made_once_whatever_the_workloads(self):
        world = World([finding("card-kernels", PATCH, part="card kernels")], {})
        self.loop(world, workloads=["u2", "u5"])
        self.give("u2", "u5", "ccn")
        self.loop(world)
        self.assertEqual([label for label, _ in world.jobs], ["improve-slug-card-kernels-r1"])

    def test_the_rounds_of_a_document_that_names_its_workloads_once_are_of_those(self):
        """The loops of before 2026-12-22 kept the workloads of the document alone: what they tried is not measured again."""
        world = World([finding("a", cure_arm("--a", "1"))], {})
        self.loop(world)
        doc, ran = self.doc(), list(world.ran)
        for round_ in doc["rounds"]:
            del round_["workloads"], round_["base_checks"], round_["sound"]
        fsio.write_json(os.path.join(self.dir, improve.IMPROVE_JSON), doc)
        self.assertEqual([(round_["workloads"], round_["base_checks"], round_["sound"]) for round_ in improve.load(self.dir)["rounds"]], [(["u2", "u5", "ccn"], [], 0)] * 2)
        self.loop(world)
        self.assertEqual(world.ran, ran)


class RecipeTest(LoopBase):
    """What the recipes say to a round: what won on a model like this one is tried first, also when no finding asks for it, what a series called slower there is left out, and `--no-recipe` hears none of it."""

    SPEC_5 = {"options": {"spec": 5}}

    @staticmethod
    def planned(doc: dict, number: int = 0) -> list:
        return [entry["id"] for entry in doc["rounds"][number]["plan"]]

    def test_a_new_models_first_round_tries_the_winners_of_its_traits_first(self):
        world = World([finding("experts", cure_arm("--a", "1"), SIMULATE)], {})
        world.seeds = [seed(self.SPEC_5, 14.5), seed({"extra_args": ["--depth", "5"], "env": {"NAME": "1"}}, 5.6, exact="bitwise", numerics="not asked")]
        doc = self.loop(world)
        first = doc["rounds"][0]["plan"]
        self.assertEqual([(entry["id"], entry["findings"], [each["name"] for each in entry["tries"]]) for entry in first],
                         [("arm spec=5", [], ["improve-r1-e1"]), ("arm --depth 5 NAME=1", [], ["improve-r1-e2"]), ("arm --a 1", ["experts"], ["improve-r1-e3"]), (improve.cure_key(SIMULATE), ["experts"], ["improve-r1-e4"])])
        self.assertEqual({key: first[1][key] for key in ("key", "kind", "part", "reading", "worked", "what")}, {
            "key": "arm --depth NAME", "kind": "arm", "part": None, "reading": False, "worked": "`--depth 5 NAME=1` was faster in cousin (2026-12-19, u2 +5.6 %)", "what": "what a series called faster in cousin"})
        self.assertEqual((first[1]["cure"]["exact"], first[1]["cure"]["numerics"], first[1]["tries"][0]["arm"]["config_patch"]),
                         ("bitwise", "not asked", {SECTION: {"extra_args": ["--depth", "5"], "env": {"NAME": "1"}}}))
        self.assertIn("| what a series called faster in cousin: `spec=5` | the recipes | unclear |", self.text())

    def test_at_most_three_winners_that_no_finding_asks_for_are_in_a_round_and_the_others_wait_for_the_next(self):
        world = World([finding("f%d" % number, cure_arm("--x%d" % number, "1")) for number in range(4)], {})
        world.seeds = [seed({"options": {"o%d" % number: 1}}, 10.0 - number) for number in range(5)]
        doc = self.loop(world)
        self.assertEqual([[(entry["id"], entry["state"]) for entry in round_["plan"]] for round_ in doc["rounds"]], [
            [("arm o0=1", "tried"), ("arm o1=1", "tried"), ("arm o2=1", "tried"), ("arm --x0 1", "tried"), ("arm --x1 1", "tried"), ("arm --x2 1", "tried"), ("arm --x3 1", "waiting")],
            [("arm o3=1", "tried"), ("arm o4=1", "tried"), ("arm --x3 1", "tried")]])

    def test_what_was_closed_under_other_conditions_is_tried_again_after_what_nobody_has_seen(self):
        """A value of the screen that no finding asks for, and a cure that an earlier round saw nothing in: that round ran on another PC."""
        world = World([finding("idle", cure_arm("--a", "1"))], {})
        doc = self.loop(world)
        self.assertEqual([self.planned(doc, number) for number in range(len(doc["rounds"]))], [["arm --a 1"], []])
        changed = {"disk": ("SLOW 1TB", "FAST 2TB")}
        world.elsewhere = {1: changed, 2: changed}
        world.reopened = [{"lever": "promote0", "key": "arm --promote", "change": {"extra_args": ["--promote", "0"]}, "class": {"exact": None, "numerics": None}, "what": "what it closed", "why": "promote0 was slower, but",
                           "changed": changed}, {"lever": "arm --a", "key": "arm --a", "change": None, "class": {"exact": None, "numerics": None}, "what": "what it closed", "why": "--a gave nothing, but", "changed": changed}]
        world.ran.clear()
        doc = self.loop(world)
        again = doc["rounds"][2]
        self.assertEqual([(entry["id"], entry["state"], entry["seen"], entry.get("lever")) for entry in again["plan"]], [("arm --a 1", "tried", None, None), ("arm --promote 0", "tried", "promote0 was slower, but", "promote0")])
        self.assertEqual(again["again"], ["promote0", "arm --a"])
        self.assertIn("what round 1 closed is asked again, because it ran under other conditions: disk SLOW 1TB then, disk FAST 2TB now", again["notes"])
        self.assertTrue(any("improve-r3-profile" in str(step) for step in world.ran), world.ran)  # the profile of the other PC is not this one's
        self.assertEqual(self.planned(doc, 3), [])  # once: the third round is of this PC

    def test_a_seed_that_a_finding_covers_or_the_start_holds_is_no_second_entry(self):
        world = World([finding("idle", cure_arm("--a", "1")), finding("short-drafts", cure_option(4, "spec", [4, 5]))], {"spec=4": 1.04, "spec=5": 1.09})
        world.seeds, world.launcher = [seed(self.SPEC_5), seed({"options": {"ubatch": 512}})], {"ubatch": 512}
        doc = self.loop(world)
        first = doc["rounds"][0]
        self.assertEqual([(entry["id"], entry["findings"], entry["worked"]) for entry in first["plan"]],
                         [("arm spec=4/5", ["short-drafts"], "`spec=5` was faster in cousin (2026-12-19, u2 +9.0 %)"), ("arm --a 1", ["idle"], None)])
        self.assertEqual((first["start"]["options"], first["base"]["arm"]["options"]), ({"ubatch": 512, "max_context": 4096}, {"max_context": 4096}))  # the launcher's own choice: the base does not say it
        self.assertEqual(doc["base"]["arm"]["options"], {"max_context": 4096, "spec": 5})
        self.assertEqual([self.planned(doc, number) for number in range(1, len(doc["rounds"]))], [[]])  # the winner is in the base now, and `--a` was tried

    def test_a_seed_is_what_it_adds_to_the_start(self):
        """The launcher drafts with the MTP head by itself, so `drafter=mtp spec=5` is 5 drafts here: the value of the finding's ladder. Two seeds that add the same are one, in this round and beside the next base. One that adds nothing
        is no value of a ladder that has it."""
        ladder, head = finding("short-drafts", cure_option(4, "spec", [4, 5])), {"drafter": "mtp"}
        world = World([ladder], {"spec=4": 1.04, "spec=5": 1.09})
        world.seeds, world.launcher = [seed({"options": {**head, "spec": 5}}, 9.0), seed({"options": head, "env": {"NAME": "1"}}, 5.0), seed({"env": {"NAME": "1"}}, 4.0)], head
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc), [{"arm spec=4/5": [5, 4], "arm drafter=mtp NAME=1": [None]}, {}])
        self.assertEqual([(entry["findings"], entry["worked"], entry.get("won")) for entry in doc["rounds"][0]["plan"]], [(["short-drafts"], world.seeds[0]["why"], 5), ([], world.seeds[1]["why"], None)])
        with tempfile.TemporaryDirectory() as directory:
            self.dir, world = directory, World([ladder], {})
            world.seeds, world.launcher = [seed({"options": {**head, "spec": 4}})], {**head, "spec": 4}
            self.assertEqual([(entry["id"], entry["worked"], "won" in entry) for entry in self.loop(world)["rounds"][0]["plan"]], [("arm spec=4/5", None, False)])

    def test_what_the_arm_says_is_had_already_although_the_start_leaves_it_out(self):
        """The `start` of an engine may leave out what the arm says (strata-nemochonk's has two options and no word of the configuration). The base has `--depth 5`: beside it, what a finding asks for with it and what won without it are
        one arm."""
        world = World([finding("few", cure_arm("--depth", "5", "--min-p", "0.5"))], {})
        world.seeds, hands = [seed({"extra_args": ["--min-p", "0.5"]})], FakeHands(world)
        hands.findings = lambda profile, spec: {**FakeHands.findings(hands, profile, spec), "start": {"flags": {}, "options": {}, "env": {}}}
        doc = self.loop(world, hands, base=arm(config_patch={SECTION: {"extra_args": ["--depth", "5"]}}))
        self.assertEqual([(entry["id"], entry["findings"], entry["worked"]) for entry in doc["rounds"][0]["plan"]], [("arm --depth 5 --min-p 0.5", ["few"], world.seeds[0]["why"])])

    def test_a_ladder_that_holds_the_value_that_won_begins_there(self):
        """The finding asks for 4 and then for 5, which won on a model like this one. Here 4 gives nothing: explored from its first value on, the ladder stopped before 5, and 5 counted as tried."""
        world = World([finding("short-drafts", cure_option(4, "spec", [4, 5]))], {"spec=5": 1.09})
        world.seeds = [seed(self.SPEC_5)]
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc), [{"arm spec=4/5": [5, 4]}, {}])
        entry = doc["rounds"][0]["plan"][0]
        self.assertEqual((entry["won"], entry["best"], entry["did"], entry["state"], entry["values_left"]), (5, 0, "spec=5", "tried", None))
        self.assertEqual((doc["rounds"][0]["winner"]["cures"], doc["base"]["arm"]["options"]["spec"]), (["arm spec=4/5"], 5))

    def test_a_ladder_whose_first_value_won_is_explored_as_it_was(self):
        world = World([finding("short-drafts", cure_option(4, "spec", [4, 5]))], {"spec=4": 1.04, "spec=5": 1.09})
        world.seeds = [seed({"options": {"spec": 4}})]
        doc = self.loop(world)
        entry = doc["rounds"][0]["plan"][0]
        self.assertEqual((self.values_tried(doc), entry["worked"], entry["won"]), ([{"arm spec=4/5": [4, 5]}, {}], world.seeds[0]["why"], 4))

    def test_the_values_before_the_one_that_won_are_explored_as_the_finding_asks_for_them_whatever_it_gave(self):
        """From the value that won on while each is better than the one before, then from the first value up to it: the loop explores what it would without the recipe, and what won."""
        for gains, tried, kept in (({}, [4, 2], None), ({"spec=2": 1.04, "spec=3": 1.08}, [4, 2, 3], 3), ({"spec=4": 1.06, "spec=5": 1.09, "spec=2": 1.03}, [4, 5, 2, 3], 5),
                                   ({"spec=4": 1.06, "spec=5": 1.05, "spec=2": 1.09, "spec=3": 1.12}, [4, 5, 2, 3], 3)):
            with self.subTest(gains=gains), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World([finding("short-drafts", cure_option(2, "spec", [2, 3, 4, 5]))], gains)
                world.seeds = [seed({"options": {"spec": 4}})]
                doc = self.loop(world)
                self.assertEqual(self.values_tried(doc), [{"arm spec=2/3/4/5": tried}, {}])
                self.assertEqual(doc["base"]["arm"]["options"].get("spec"), kept)

    def test_a_ladder_that_begins_at_the_value_that_won_and_that_the_limit_cuts_goes_on_in_the_next_round(self):
        """Cut before the values that come first, and cut before the last one: that one follows a value that was the best so far, and one of the first that gives nothing does not close it."""
        name = "arm n=1/2/3/4/5/6/7/8"
        for won, gains, left, tried in ((7, range(1, 8), [5, 6], [[7, 8, 1, 2, 3, 4], [5, 6]]), (2, range(2, 8), [8, 1], [[2, 3, 4, 5, 6, 7], [8, 1]])):
            with self.subTest(won=won), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World([finding("f", cure_option(1, "n", [1, 2, 3, 4, 5, 6, 7, 8]))], {"n=%d" % value: 1 + value / 20 for value in gains}, series_gains={"n=7": 1.0})
                world.seeds = [seed({"options": {"n": won}})]
                doc = self.loop(world)
                self.assertEqual((doc["rounds"][0]["plan"][0]["values_left"], self.values_tried(doc)[:2]), (left, [{name: values} for values in tried]))
                self.assertEqual([entry["worked"] for round_ in doc["rounds"] for entry in round_["plan"]], [world.seeds[0]["why"], None])  # the value that won has its word: it says nothing of the others

    def test_a_value_that_won_and_that_a_round_without_the_recipes_did_not_come_to_is_tried_by_one_that_hears_them(self):
        """The ladder stopped at 4, so 5 has no word: it is closed for the finding that asks for it after 4, and not for the recipe that says that it won."""
        world = World([finding("short-drafts", cure_option(4, "spec", [4, 5]))], {"spec=5": 1.09})
        world.seeds = [seed(self.SPEC_5)]
        self.assertEqual(self.values_tried(self.loop(world, recipe=False)), [{"arm spec=4/5": [4]}, {}])
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc)[2:], [{"arm spec=5": [None]}, {}])
        self.assertEqual(doc["base"]["arm"]["options"]["spec"], 5)

    def test_a_value_that_won_and_that_a_ladder_closed_is_tried_beside_what_is_left_of_a_longer_one(self):
        """Without the recipes 4 gave nothing, which closed 5. The finding of the next call asks for 6 too: that is what is left of its ladder, and 5, which won on a model like this one, is a cure of its own."""
        world = World([finding("short-drafts", cure_option(4, "spec", [4, 5]))], {"spec=5": 1.09})
        begun = len(self.loop(world, recipe=False)["rounds"])
        world.findings, world.seeds = lambda words: [finding("short-drafts", cure_option(4, "spec", [4, 5, 6]))], [seed(self.SPEC_5)]
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[0], self.values_tried(doc)[begun]), ({"arm spec=4/5": [4]}, {"arm spec=5": [None], "arm spec=4/5/6": [6]}))

    def test_a_value_that_won_after_one_that_could_not_be_tried_is_tried_by_a_round_that_hears_the_recipes(self):
        world = World([finding("f", cure_option(1, "n", [1, 2]))], {"n=2": 1.09})
        world.seeds, hands = [seed({"options": {"n": 2}})], FakeHands(world)

        def check(spec):
            if spec.options.get("n") == 1:
                raise improve.Refused("the matrix has no n of 1")

        hands.check = check
        doc = self.loop(world, hands, recipe=False)
        self.assertEqual([(entry["state"], entry["refused"]) for entry in doc["rounds"][0]["plan"]], [("refused", [1])])
        doc = self.loop(world, hands)
        self.assertEqual((self.values_tried(doc), doc["base"]["arm"]["options"].get("n")), ([{"arm n=1/2": []}, {}, {"arm n=2": [None]}, {}], 2))

    def test_a_winner_that_cannot_be_tried_here_is_not_offered_again(self):
        world = World([], {})
        world.seeds, world.unknown = [seed({"extra_args": ["--a", "2"]})], {"--a"}
        doc = self.loop(world)
        self.assertEqual([[(entry["id"], entry["state"], entry["refused"]) for entry in round_["plan"]] for round_ in doc["rounds"]], [[("arm --a 2", "refused", [None])], []])

    def test_a_winner_of_a_cure_whose_numbers_did_not_pass_is_not_offered(self):
        """The proof refused the cure with 1, and 3 was never explored, because 2 was no better or could not be tried: what a proof says is of the whole cure, whoever asks for it."""
        for unknown, tried in ((set(), ["1", "2"]), ({"2"}, ["1"])):
            with self.subTest(unknown=unknown), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World([finding("f", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2", "3"]}))], {"--a 1": 1.06})
                world.proofs, world.unknown = {"improve-r1-best": improve.NOT_PASSED}, unknown
                self.assertEqual(self.values_tried(self.loop(world)), [{"arm --a 1/2/3": tried}, {}])
                world.seeds = [seed({"extra_args": ["--a", "3"]})]
                self.assertEqual(self.values_tried(self.loop(world))[2:], [{}])

    def test_a_winner_that_only_a_finding_of_the_reading_asks_for_waits_for_a_workload_that_reads_a_prompt(self):
        """The cure is refused whole, before any of its values: no cell of this loop could show it, and the recipe does not send for it in the next round."""
        world = World(settled([finding("read-chunk", CHUNK, part="read launches")]), {"--chunk 4096": {"ccn": 1.10}}, parts=(READ_PART,))
        world.seeds = [seed({"extra_args": ["--chunk", "4096"]})]
        doc = self.loop(world, workloads=["u2", "u5"])
        self.assertEqual(([[(entry["id"], entry["state"]) for entry in round_["plan"]] for round_ in doc["rounds"]], world.ran), ([[("arm --chunk 2048/4096", "refused")], []], ["improve-r1-profile"]))
        self.give("u2", "u5", "ccn")
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[2], self.words(doc)), ({"arm --chunk 2048/4096": ["4096", "2048"]}, ["--chunk", "4096"]))

    def test_a_finding_that_asks_for_the_same_option_the_other_way_keeps_the_seed(self):
        """In both campaigns of 2026-12-22 `few-accepted` asked for `arm spec=2/0` and `short-drafts` for `arm spec=4/5`: one key, and the word of a win is of the value that won."""
        world = World([finding("few-accepted", cure_option(2, "spec", [2, 0]))], {})
        world.seeds = [seed(self.SPEC_5)]
        world.worked = {"arm spec": world.seeds[0]["why"]}  # what the cookbook says of the key
        self.assertEqual([(entry["id"], entry["worked"]) for entry in self.loop(world)["rounds"][0]["plan"]], [("arm spec=5", world.seeds[0]["why"]), ("arm spec=2/0", None)])

    def test_the_winners_go_by_their_gain_whoever_asks_for_them_and_before_what_worked_on_another_kind_of_model(self):
        world = World([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1")), finding("c", cure_arm("--c", "1"))], {})
        world.seeds = [seed(self.SPEC_5, 14.5), seed({"extra_args": ["--c", "1"]}, 5.6)]
        world.worked = {"arm --b": "`--b 1` was faster in stranger (2026-12-19, u2 +40.0 %)", "arm --c": world.seeds[1]["why"]}
        self.assertEqual(self.planned(self.loop(world)), ["arm spec=5", "arm --c 1", "arm --b 1", "arm --a 1"])

    def test_a_winner_that_was_tried_on_this_engine_or_that_an_earlier_base_had_is_not_tried_again(self):
        world = World(lambda words: [finding("a", cure_arm("--a", "1"))] if "--a" not in words else [], {"--a": 1.10})
        world.seeds = [seed(self.SPEC_5)]
        doc = self.loop(world, base=arm(options={"max_context": 4096, "spec": 3}))
        self.assertEqual([self.planned(doc, number) for number in range(len(doc["rounds"]))], [["arm spec=5", "arm --a 1"], []])
        world.seeds = [seed(self.SPEC_5), seed({"options": {"spec": 3}})]
        self.assertEqual(self.values_tried(self.loop(world))[2:], [{}])

    def test_a_winner_that_the_launcher_had_chosen_for_an_earlier_base_is_not_tried_again(self):
        """The base says its context alone and the launcher drafts 3 by itself: the series that called 5 faster measured 3 as its old side."""
        world = World([finding("short-drafts", cure_option(4, "spec", [4, 5]))], {"spec=4": 1.04, "spec=5": 1.09})
        world.seeds, world.launcher = [seed({"options": {"spec": 3}})], {"spec": 3}
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc), doc["base"]["arm"]["options"]), ([{"arm spec=4/5": [4, 5]}, {}], {"max_context": 4096, "spec": 5}))

    def test_what_an_earlier_base_had_is_tried_until_a_series_of_this_engine_on_these_workloads_put_another_in_its_place(self):
        """The base drafts 3 and a series calls 5 faster: 3 was its old side. With no winner, or on another binary, nothing judged 3. On a workload that the series did not have, the series that checks the base there has 3 for its old
        side as well: 3 is tried when that one has no verdict. The `start` of a round may leave out what the arm says (strata-nemochonk's has two options and no variable), so the arm is asked too."""
        def replaced(doc: dict) -> None:
            pass

        def no_winner(doc: dict) -> None:
            doc["rounds"][0]["winner"] = None

        def more_workloads(doc: dict) -> None:
            doc["workloads"].append("w4")

        for name, change, binary, loud, offered in (("replaced", replaced, "b1", False, []), ("no winner", no_winner, "b1", False, ["arm spec=3"]), ("another binary", replaced, "b2", False, ["arm spec=3"]),
                                                    ("workloads", more_workloads, "b1", False, []), ("workloads without a verdict", more_workloads, "b1", True, ["arm spec=3"])):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World([finding("short-drafts", cure_option(5, "spec"))], {"spec=5": 1.09})
                hands = FakeHands(world)
                hands.findings = lambda profile, spec: {**FakeHands.findings(hands, profile, spec), "start": {"flags": {}, "options": {}, "env": {}}}
                doc = self.loop(world, hands, base=arm(options={"max_context": 4096, "spec": 3}))
                self.assertEqual((doc["base"]["arm"]["options"]["spec"], doc["runs"][0]["finished"]), (5, True))
                change(doc)
                fsio.write_json(os.path.join(self.dir, improve.IMPROVE_JSON), doc)
                rounds = len(doc["rounds"])
                world.binary, world.seeds, world.loud = binary, [seed({"options": {"spec": 3}})], {"improve-r%d-check1" % number for number in range(rounds, rounds + 5)} if loud else set()
                self.assertEqual([entry["id"] for round_ in self.loop(world, hands)["rounds"][rounds:] for entry in round_["plan"] if entry["id"] == "arm spec=3"], offered)

    def test_a_seed_that_wins_goes_through_the_series_and_the_proof(self):
        world = World([finding("f", cure_arm("--a", "1"))], {"spec=5": 1.10})
        world.seeds = [seed(self.SPEC_5)]
        doc = self.loop(world)
        self.assertEqual(world.ran[:6], ["improve-r1-profile", "improve-r1-pair", "improve-r1-e1", "improve-r1-e2", "improve-r1-best", "prove improve-r1-best"])
        self.assertEqual((doc["rounds"][0]["winner"]["cures"], doc["rounds"][0]["series"][0]["proof"]["says"], doc["base"]["arm"]["options"]), (["arm spec=5"], "passed", {"max_context": 4096, "spec": 5}))
        self.assertEqual(self.planned(doc, 1), [])  # the start holds it now

    def test_a_seed_that_a_series_does_not_call_faster_is_not_kept(self):
        world = World([], {"spec=5": 1.10}, series_gains={"spec=5": 0.90})
        world.seeds = [seed(self.SPEC_5)]
        doc = self.loop(world)
        self.assertEqual((doc["rounds"][0]["series"][0]["outcome"], doc["rounds"][0]["winner"], doc["base"]["from"]), ("slower", None, "the arm of the test"))

    def test_a_seed_without_a_class_is_proved_as_rounding(self):
        for exact, numerics, compared in ((None, None, ([], [], ["rounding"])), ("bitwise", "not asked", ([], ["spec=5"], ["bitwise"])), ("rounding", DRAFTS, (["spec=5"], ["spec=5"], []))):
            with self.subTest(exact=exact, numerics=numerics), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World([], {"spec=5": 1.10})
                world.seeds = [seed(self.SPEC_5, exact=exact, numerics=numerics)]
                self.loop(world, base=arm(engine="llama-vulkan"), workloads=["u2", "u5"])
                self.assertEqual(world.proved, [("improve-r1-best", "improve-r1-best", ["spec=5"], *compared)])

    def test_a_value_that_lost_is_not_tried_and_the_round_says_so(self):
        world = World([finding("f", cure_option(2, "spec", [2, 3, 4])), finding("g", cure_arm("--a", "1"), PATCH)], {"spec=2": 1.04, "spec=3": 1.30, "spec=4": 1.08, "--a": 1.30})
        world.lost = [loss({"options": {"spec": 3}}), loss({"extra_args": ["--a", "1"]})]
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc), [{"arm spec=2/3/4": [2, 4], "patch g": []}, {}])
        self.assertEqual((doc["rounds"][0]["plan"][0]["left_out"], doc["base"]["arm"]["options"]["spec"]), ([3], 4))
        notes = ["arm spec=2/3/4: left out, `spec=3` was slower in cousin (2026-12-19, u2 -4.0 %); improve --no-recipe tries it", "arm --a 1: left out, `--a 1` was slower in cousin (2026-12-19, u2 -4.0 %); improve --no-recipe tries it"]
        self.assertEqual([round_["notes"] for round_ in doc["rounds"]], [notes, notes])
        self.assertIn("- " + notes[0], self.text())
        self.assertEqual([label for label, _ in world.jobs], ["improve-slug-g-r1"])  # its other cure lost: nothing holds the code job back
        self.assertEqual(doc["runs"][0]["why"], "no finding has a cure left to try on this engine")

    def test_what_a_recipe_left_out_is_tried_by_a_call_without_the_recipes(self):
        world = World([finding("f", cure_option(2, "spec", [2, 3, 4])), finding("g", cure_arm("--a", "1"))], {})
        world.lost = [loss({"options": {"spec": 3}}), loss({"extra_args": ["--a", "1"]})]
        self.assertEqual(self.values_tried(self.loop(world)), [{"arm spec=2/3/4": [2]}, {}])
        doc = self.loop(world, recipe=False)
        self.assertEqual(self.values_tried(doc)[2:], [{"arm spec=2/3/4": [3], "arm --a 1": [None]}, {}])  # 2 gave nothing, so 4 is settled; what was left out was never tried

    def test_what_a_recipe_left_out_of_two_ladders_that_are_left_one_arm_is_tried_by_a_call_without_the_recipes(self):
        """Two ladders meet at 5, and a recipe calls 4 and 6 slower: 5 is all that is left of both, one entry for the findings of both. It wins, and no finding asks for 4 or 6 beside it: the round says that a call without the recipes
        tries them, whichever of the two ladders they were of."""
        up, down = finding("up", cure_option(4, "spec", [4, 5])), finding("down", cure_option(6, "spec", [6, 5]))
        world = World(lambda words: [] if "spec=5" in words else [up, down], {"spec=5": 1.10, "spec=6": 1.20})
        world.lost = [loss({"options": {"spec": value}}) for value in (4, 6)]
        doc = self.loop(world)
        self.assertEqual([[(entry["id"], entry["findings"], [each["value"] for each in entry["tries"]]) for entry in round_["plan"]] for round_ in doc["rounds"]], [[("arm spec=4/5", ["up", "down"], [5])], []])
        doc = self.loop(world, recipe=False)
        self.assertEqual((self.values_tried(doc)[2:], doc["base"]["arm"]["options"]["spec"]), ([{"arm spec=4": [None], "arm spec=6": [None]}, {}], 6))

    def test_a_cure_that_was_slower_on_another_kind_of_model_is_tried_when_nothing_else_is_left(self):
        world = World([finding("a", cure_arm("--a", "1"), SIMULATE), finding("b", cure_arm("--b", "1")), finding("c", cure_option(2, "spec", [2, 3]))], {"spec=2": 1.04})
        world.seen = {"arm --b": "`--b 1` was worse in nano-1 (2026-12-19, u2 -5.3 %)"}
        world.lost = [loss({"extra_args": ["--a", "1"]}, skips=False), loss({"options": {"spec": 3}}, skips=False)]
        doc = self.loop(world)
        self.assertEqual(self.values_tried(doc)[0], {"arm spec=2/3": [2, 3], improve.cure_key(SIMULATE): ["128"], "arm --b 1": [None], "arm --a 1": [None]})  # 3 comes after a 2 that was better here
        self.assertEqual(self.planned(doc), ["arm spec=2/3", improve.cure_key(SIMULATE), "arm --b 1", "arm --a 1"])
        self.assertEqual([entry.get("lost") for entry in doc["rounds"][0]["plan"]], [None, None, None, "`--a 1` was slower in cousin (2026-12-19, u2 -4.0 %)"])
        self.assertEqual(doc["rounds"][0]["notes"], [])
        self.assertIn("| an option: `--a 1` | a | unclear | u2 +0.0 %, u5 +0.0 %, ccn +0.0 % | `--a 1` was slower in cousin", self.text())

    def test_nothing_lost_for_a_base_that_runs_another_build_than_the_launchers(self):
        world = World([finding("a", cure_arm("--a", "1"))], {})
        world.variants["v-0002"], world.lost = [], [loss({"extra_args": ["--a", "1"]})]
        doc = self.loop(world, base=arm(variant="v-0002"))
        self.assertEqual((self.values_tried(doc)[0], doc["rounds"][0]["notes"]), ({"arm --a 1": [None]}, []))

    def test_no_recipe_leaves_the_plan_as_the_profile_makes_it(self):
        world = World([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1")), finding("c", cure_arm("--c", "1"))], {})
        world.seeds, world.lost = [seed(self.SPEC_5)], [loss({"extra_args": ["--a", "1"]}), loss({"extra_args": ["--b", "1"]}, skips=False)]
        world.worked, world.seen = {"arm --c": "faster in nano-1"}, {"arm --a": "worse in nano-1"}
        doc = self.loop(world, recipe=False)
        self.assertEqual([(entry["id"], entry["state"], entry["worked"], entry["seen"]) for entry in doc["rounds"][0]["plan"]], [("arm --%s 1" % name, "tried", None, None) for name in "abc"])
        self.assertEqual((doc["recipe"], doc["rounds"][0]["notes"]), (False, []))


class ColdHands(FakeHands):
    """Hands whose explorations and series have the prompt reading of a workload that reads one cold as a cell of its own, as the real ones do."""

    @staticmethod
    def cells(workloads: list) -> list:
        return [*workloads, *(name + stats.READ_SUFFIX for name in workloads if name in ("ccn", "w4"))]

    def explore(self, spec, against, workloads, name, whole=False):
        return super().explore(spec, against, self.cells(workloads), name, whole)

    def judge(self, base, new, sid, workloads):
        return super().judge(base, new, sid, self.cells(workloads))


class BaseCheckTest(LoopBase):
    """A winner was kept on the workloads of its round. When the loop has one now that this round did not run, the winner is judged there before anything is tried beside it, against the arm that it took the place of: the loop does
    not stand against its own measurements, and no cure is forgotten for what another one did."""

    FEW, ALL = ["u2", "u5", "ccn"], ["u2", "u5", "ccn", "w4"]
    CHUNK = {"--chunk": {"ccn.read": 1.045, "w4.read": 0.958}}  # the bundle of 2026-12-21: the prompt of the coding sessions was read 4.5 % faster and the long prompt 4.2 % slower

    def one(self, gain=1.06) -> World:
        return World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": gain})

    def chain(self, first=1.06, second=1.06, third=None) -> World:
        """`--a`, then `--b` beside it (and `--c` beside both), each the winner of its own round: the machine was not quiet for the later ones in the rounds before."""
        gains = {name: gain for name, gain in (("--a", first), ("--b", second), ("--c", third)) if gain is not None}
        world = World(settled([finding(name[2:], cure_arm(name, "1")) for name in gains]), gains)
        world.loud = {"improve-r1-e2", "improve-r1-e3", "improve-r2-e2"}
        return world

    def grown(self, world: World, hands=FakeHands, **more) -> tuple:
        """The loop on few workloads, which kept something, then on one more; returns (IMPROVE.json, what the second call ran but for the profile of a new base)."""
        self.assertTrue(improve.won(self.loop(world, hands(world), workloads=self.FEW)))
        ran = list(world.ran)
        self.give(*self.ALL)
        doc = self.loop(world, hands(world), **more)
        return doc, [name for name in world.ran[len(ran):] if not name.endswith("-profile")]

    @staticmethod
    def checks(doc: dict) -> list:
        """What the checks of the base said: `[(the round, the series, its outcome, the winners that it took back)]`."""
        return [(round_["n"], check["sid"], check["outcome"], check["back"]) for round_ in doc["rounds"] for check in round_["base_checks"]]

    def test_a_base_that_a_series_called_slower_on_a_workload_that_comes_back_gives_way_without_an_arm(self):
        """Three calls: with the long prompt `--chunk` changes nothing for the better, without it it wins, and with it again the loop stood at it, against the series of its own first round, and said to adopt it."""
        world = World(settled([finding("chunk", cure_arm("--chunk", "4096"))]), self.CHUNK)
        doc = self.loop(world, ColdHands(world), workloads=self.ALL)
        self.assertEqual(([each["outcome"] for each in doc["rounds"][0]["series"]], self.words(doc)), (["mixed"], []))
        self.give(*self.FEW)
        self.assertEqual(self.words(self.loop(world, ColdHands(world))), ["--chunk", "4096"])
        ran = list(world.ran)
        self.give(*self.ALL)
        doc = self.loop(world, ColdHands(world))
        self.assertEqual((world.ran[len(ran):], self.words(doc), doc["base"]["from"], doc["next"]), ([], [], "the arm of the test", []))
        self.assertEqual(self.checks(doc), [(5, "improve-r1-best", "mixed", ["improve-r3-best"])])
        self.assertTrue(doc["runs"][2]["finished"])
        text = self.text()
        self.assertIn("Nothing was kept so far: the start is as it was (the arm of the test).", text)
        self.assertIn("- `--chunk 4096` (kept by series `improve-r3-best`, on u2, u5, ccn; then series `improve-r1-best` judged it: u2 no difference measured (+0.0 %)", text)
        self.assertIn("The arm `--chunk 4096` was kept by series `improve-r3-best`, which did not run w4. Series `improve-r1-best` compared it, on the workloads of now, with the arm that it took the place of "
                      "(the arm of the test: the launcher's own start): ", text)
        self.assertIn("w4.read slower (-4.2 %). It is slower on one of them: it is taken back, and the base is again the launcher's own start.", text)

    def test_a_base_that_is_slower_on_a_workload_that_is_given_later_gives_way_to_the_arm_before(self):
        world = World(settled([finding("chunk", cure_arm("--chunk", "4096"))]), self.CHUNK)
        doc, ran = self.grown(world, ColdHands)
        self.assertEqual((ran, self.words(doc), doc["next"]), (["improve-r3-check1"], [], []))  # one series, and the cure is not asked again of what it said
        self.assertEqual(self.checks(doc), [(3, "improve-r3-check1", "mixed", ["improve-r1-best"])])
        self.assertEqual((doc["rounds"][2]["base"]["from"], doc["rounds"][2]["launch"]), ("the arm of the test", doc["rounds"][0]["launch"]))
        ran = list(world.ran)
        self.assertEqual((self.words(self.loop(world, ColdHands(world))), world.ran), ([], ran))
        self.give(*self.FEW)  # and without the long prompt it is worth trying again
        self.assertEqual(self.words(self.loop(world, ColdHands(world))), ["--chunk", "4096"])

    def test_the_value_that_a_winner_of_fewer_workloads_took_the_place_of_is_the_base_again(self):
        world = World([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2"]}))], {"--a 1": {"ccn": 1.05}, "--a 2": {"u2": 0.9, "u5": 0.9, "ccn": 1.1}})
        self.assertEqual(self.words(self.loop(world, workloads=self.ALL)), ["--a", "1"])
        self.give("ccn")
        self.assertEqual(self.words(self.loop(world)), ["--a", "2"])
        ran = list(world.ran)
        self.give(*self.ALL)
        doc = self.loop(world)
        self.assertEqual((self.words(doc), doc["base"]["from"], doc["base"]["arm"]["name"]), (["--a", "1"], "series improve-r1-best", "improve-r1-best"))
        self.assertEqual(world.ran[len(ran):], ["improve-r5-check1"])
        self.assertEqual(doc["next"][0], "adopt --a 1")

    def test_a_base_that_is_faster_there_too_is_the_arm_of_that_series_and_is_not_judged_again(self):
        world = self.one()
        doc, ran = self.grown(world)
        self.assertEqual((ran, self.checks(doc)), (["improve-r3-check1"], [(3, "improve-r3-check1", "faster", [])]))
        self.assertEqual((doc["base"]["from"], doc["base"]["arm"]["name"], self.words(doc)), ("series improve-r3-check1", "improve-r3-check1", ["--a", "1"]))  # `adopt` reads the series that has the arm's name
        self.assertEqual(doc["next"], ["adopt --a 1", "numerics passed"])
        self.assertIn("- `--a 1` (series `improve-r1-best`:", self.text())
        self.assertIn("It is faster, and slower on none of them: it stays", self.text())
        ran = list(world.ran)
        for workloads in (self.ALL, self.FEW, self.ALL):
            self.give(*workloads)
            self.loop(world)
        self.assertEqual(world.ran, ran)

    def test_a_check_speaks_for_the_workloads_that_it_ran_and_not_for_one_that_comes_after_it(self):
        world = self.one({"u2": 1.06, "w4": 0.9})
        self.loop(world, workloads=["u2"])
        self.give("u2", "u5")
        self.assertEqual(self.checks(self.loop(world)), [(3, "improve-r3-check1", "faster", [])])
        self.give(*self.ALL)
        doc = self.loop(world)
        self.assertEqual((self.checks(doc)[1:], self.words(doc), doc["next"]), ([(4, "improve-r4-check1", "mixed", ["improve-r1-best"])], [], []))
        self.assertEqual(doc["rounds"][3]["base_checks"][0]["lacked"], ["u5", "ccn", "w4"])

    def test_a_base_that_no_workload_tells_from_the_arm_before_stays_and_the_last_steps_say_so(self):
        world = self.one()
        self.loop(world, workloads=self.FEW)
        world.series_gains = {"--a": 1.01}
        self.give(*self.ALL)
        doc = self.loop(world)
        self.assertEqual(self.checks(doc), [(3, "improve-r3-check1", "none", [])])
        self.assertEqual((doc["base"]["from"], doc["base"]["arm"]["name"], self.words(doc)), ("series improve-r1-best", "improve-r1-best", ["--a", "1"]))  # the series that `adopt` keeps an arm by is the one that called it faster
        self.assertEqual(doc["next"], ["Series `improve-r3-check1` compared the arm on u2, u5, ccn, w4 with the arm that it took the place of and measured no difference on any of them. What speaks for it is series "
                                       "`improve-r1-best`, on u2, u5, ccn.", "adopt --a 1", "numerics passed"])

    def test_a_base_without_a_verdict_is_asked_again_and_is_not_said_to_be_ready(self):
        world = self.one()
        world.loud = {"improve-r3-check1", "improve-r4-check1"}
        doc, ran = self.grown(world)
        self.assertEqual((ran, self.checks(doc)), (["improve-r3-check1", "improve-r4-check1"], [(3, "improve-r3-check1", None, []), (4, "improve-r4-check1", None, [])]))
        self.assertEqual(doc["rounds"][2]["why"], "no finding has a cure left to try on this engine, and the base is still to be judged on w4")
        self.assertEqual((self.words(doc), doc["base"]["from"]), (["--a", "1"], "series improve-r1-best"))
        self.assertEqual(doc["next"], ["No series judged what series `improve-r1-best` kept on all the workloads of the loop now: `scripts/overgear improve slug` compares it there with the arm that it took the place of before "
                                       "it tries anything else. Wait for that before you adopt the arm.", "adopt --a 1", "numerics passed"])
        self.assertIn("That is no verdict on w4: it stays, and the next round asks again.", self.text())
        doc = self.loop(world)
        self.assertEqual((self.checks(doc)[2:], doc["next"][0]), ([(5, "improve-r5-check1", "faster", [])], "adopt --a 1"))

    def test_a_check_with_a_verdict_on_the_other_workloads_alone_is_no_verdict(self):
        """The graphics driver paused the requests of the long prompt: what the series says of the others does not say that the base holds there."""
        class Paused(FakeHands):
            def judge(self, base, new, sid, workloads):
                found = super().judge(base, new, sid, workloads)
                return {**found, "verdicts": {**found["verdicts"], "w4": "not evaluated (1 of 6 w4 requests left to judge in all 4 arms, at least 3 needed)"}} if sid == "improve-r3-check1" else found

        doc, _ = self.grown(self.one(), Paused)
        self.assertEqual((self.checks(doc), doc["base"]["from"]), ([(3, "improve-r3-check1", None, []), (4, "improve-r4-check1", "faster", [])], "series improve-r4-check1"))

    def test_each_winner_of_a_base_is_judged_against_the_arm_that_it_took_the_place_of_the_first_one_first(self):
        doc, ran = self.grown(self.chain())
        self.assertEqual((ran, self.words(doc), doc["base"]["from"]), (["improve-r4-check1", "improve-r4-check2"], ["--a", "1", "--b", "1"], "series improve-r4-check2"))
        self.assertEqual([(check["winner"], check["old"]["from"], check["lacked"], check["outcome"]) for check in doc["rounds"][3]["base_checks"]],
                         [("improve-r1-best", "the arm of the test", ["w4"], "faster"), ("improve-r2-best", "series improve-r4-check1", ["w4"], "faster")])

    def test_what_one_winner_gains_does_not_hide_what_the_one_before_it_loses(self):
        """On the long prompt `--a` is 10 % slower and `--b` 25 % faster: the two together are faster than the start there, and `--b` alone is faster than the two."""
        doc, ran = self.grown(self.chain(first={"u2": 1.06, "w4": 0.9}, second={"u2": 1.06, "w4": 1.25}))
        self.assertEqual(self.checks(doc), [(4, "improve-r4-check1", "mixed", ["improve-r1-best", "improve-r2-best"])])
        self.assertEqual((self.words(doc), doc["base"]["from"]), (["--b", "1"], "series improve-r4-best"))

    def test_the_last_winner_alone_is_taken_back_when_the_arm_before_it_holds(self):
        """The long prompt is slower with `--b`. The loop goes back to the arm of `--a`, by the name of the series that speaks for it on these workloads, and not to the start, where everything would be asked for anew."""
        doc, ran = self.grown(self.chain(second={"u2": 1.06, "w4": 0.85}))
        self.assertEqual(self.checks(doc), [(4, "improve-r4-check1", "faster", []), (4, "improve-r4-check2", "mixed", ["improve-r2-best"])])
        self.assertEqual((self.words(doc), doc["base"]["from"], doc["base"]["arm"]["name"]), (["--a", "1"], "series improve-r4-check1", "improve-r4-check1"))
        self.assertEqual((ran, doc["rounds"][3]["plan"], doc["next"]), (["improve-r4-check1", "improve-r4-check2"], [], ["adopt --a 1", "numerics passed"]))  # `--b` beside `--a` is what the second check judged
        self.assertIn("It is slower on one of them: it is taken back, and the base is again `--a 1`.", self.text())

    def test_a_winner_that_stood_on_one_that_does_not_hold_is_judged_by_itself(self):
        doc, ran = self.grown(self.chain(first={"u2": 1.06, "w4": 0.85}))
        self.assertEqual(self.checks(doc), [(4, "improve-r4-check1", "mixed", ["improve-r1-best", "improve-r2-best"])])
        self.assertEqual((self.words(doc), doc["base"]["from"]), (["--b", "1"], "series improve-r4-best"))
        self.assertEqual(ran, ["improve-r4-check1", "improve-r4-e1", "improve-r4-best", "prove improve-r4-best"])  # `--a` is not asked again of what the check said
        text = self.text()
        self.assertIn("What was kept once and was taken back, because it is slower on a workload of a later round, or was kept on top of an arm that is:", text)
        self.assertIn("- `--a 1` (kept by series `improve-r1-best`, on u2, u5, ccn; then series `improve-r4-check1` judged it: u2 faster (+6.0 %)", text)
        self.assertIn("- `--b 1` (kept by series `improve-r2-best`, on u2, u5, ccn; then series `improve-r4-check1` judged `--a 1`, on top of which it was kept: u2 faster (+6.0 %)", text)
        self.assertIn("It is slower on one of them: it is taken back, with what series `improve-r2-best` kept on top of it, and the base is again the launcher's own start.", text)

    def test_what_stood_on_a_winner_that_is_taken_back_is_offered_again_beside_those_that_hold(self):
        doc, ran = self.grown(self.chain(second={"u2": 1.06, "w4": 0.85}, third=1.06))
        self.assertEqual(self.checks(doc), [(5, "improve-r5-check1", "faster", []), (5, "improve-r5-check2", "mixed", ["improve-r2-best", "improve-r3-best"])])
        self.assertEqual((self.words(doc), [round_["winner"]["sid"] for round_ in improve.won(doc)]), (["--a", "1", "--c", "1"], ["improve-r1-best", "improve-r5-best"]))
        self.assertEqual(ran, ["improve-r5-check1", "improve-r5-check2", "improve-r5-e1", "improve-r5-best", "prove improve-r5-best"])

    def test_what_was_slow_beside_a_winner_that_is_taken_back_is_tried_again_without_it(self):
        """`--a` and `--b` are cures of one part: each gives something alone, and `--b` beside `--a` was slower. On the long prompt `--a` is taken back, and nothing had seen `--b` without it, nor `--c`, which gives nothing there
        either: each is tried once more, and not again in the round after."""
        world = self.chain(first={"u2": 1.10, "w4": 0.85}, third=1.0)
        world.rules = (lambda pairs: 0.9 if {"--a 1", "--b 1"} <= pairs else 1.0,)
        doc, ran = self.grown(world)
        self.assertEqual([round_["winner"] and round_["winner"]["cures"] for round_ in doc["rounds"]], [["arm --a 1"], None, None, ["arm --b 1"], None])
        self.assertEqual(self.values_tried(doc)[1:], [{"arm --b 1": [None], "arm --c 1": [None]}, {"arm --c 1": [None]}, {"arm --b 1": [None], "arm --c 1": [None]}, {}])
        self.assertEqual((ran, self.words(doc)), (["improve-r4-check1", "improve-r4-e1", "improve-r4-e2", "improve-r4-best", "prove improve-r4-best"], ["--b", "1"]))

    def test_what_a_proof_refused_beside_a_winner_that_is_taken_back_stays_refused(self):
        world = self.chain(first={"u2": 1.10, "w4": 0.85})
        world.proofs = {"improve-r2-best": improve.NOT_PASSED}
        doc, ran = self.grown(world)
        self.assertEqual(([entry["state"] for entry in doc["rounds"][1]["plan"]], ran, self.words(doc)), (["refused"], ["improve-r4-check1"], []))

    def test_what_was_seen_beside_a_winner_that_is_there_again_is_not_asked_again(self):
        """`--b` gave nothing beside the winner, a setting or a patch. The long prompt took the winner back, and the user left the long prompt out again: the winner is kept once more, and `--b` has its word beside it, although the
        machine was not quiet for it in the round between."""
        for cure, key, place in ((cure_arm("--a", "1"), "--a", "e2"), (PORT, PORT["patch"], "e1")):
            with self.subTest(cure["kind"]), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World(settled([finding("a", cure), finding("b", cure_arm("--b", "1"))]), {key: {"u2": 1.10, "w4": 0.85}})
                world.loud = {"improve-r1-" + place, "improve-r5-" + place}
                doc, ran = self.grown(world, budget=3, clock=Clock(60))  # the check, and no exploration after it
                self.assertEqual((ran, self.checks(doc)), (["improve-r4-check1"], [(4, "improve-r4-check1", "mixed", ["improve-r1-best"])]))
                self.give(*self.FEW)
                doc = self.loop(world)
                self.assertEqual((self.values_tried({"rounds": doc["rounds"][4:]}), doc["base"]["from"]), ([{improve.Loop._id(cure): [None], "arm --b 1": [None]}, {}], "series improve-r5-best"))

    def test_a_winner_without_a_verdict_does_not_keep_the_next_one_from_its_check(self):
        world = self.chain()
        world.loud |= {"improve-r4-check1", "improve-r5-check1"}
        doc, ran = self.grown(world)
        self.assertEqual(self.checks(doc), [(4, "improve-r4-check1", None, []), (4, "improve-r4-check2", "faster", []), (5, "improve-r5-check1", None, [])])
        self.assertEqual((ran, self.words(doc), doc["base"]["from"]), (["improve-r4-check1", "improve-r4-check2", "improve-r5-check1"], ["--a", "1", "--b", "1"], "series improve-r4-check2"))
        self.assertTrue(doc["next"][0].startswith("No series judged what series `improve-r1-best` kept on all the workloads of the loop now: "), doc["next"])
        doc = self.loop(world)
        self.assertEqual((self.checks(doc)[3:], doc["base"]["from"], doc["next"][0]), ([(6, "improve-r6-check1", "faster", [])], "series improve-r4-check2", "adopt --a 1 --b 1"))

    def test_of_a_bundle_that_was_taken_back_the_best_cure_is_judged_alone(self):
        """As after a bundle that does not stand in its own round: the check is one more series of the winner's arm, and nothing asks for the two together again."""
        world = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), {"--a": 1.09, "--b": {"u2": 1.05, "w4": 0.8}})
        doc, ran = self.grown(world)
        self.assertEqual(ran, ["improve-r3-check1", "improve-r3-e1", "improve-r3-best", "prove improve-r3-best"])
        self.assertEqual([(entry["id"], entry["state"]) for entry in doc["rounds"][2]["plan"]], [("arm --a 1", "tried")])
        self.assertEqual((self.words(doc), doc["base"]["from"]), (["--a", "1"], "series improve-r3-best"))

    def test_a_value_that_the_base_was_faster_than_in_a_check_is_not_offered_again(self):
        """`--a 1` was kept on every workload, `--a 2` took its place on one, and holds on all of them: nothing is left to ask of `--a 1`, although the base has it no more."""
        world = World([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2"]}))], {"--a 1": {"ccn": 1.05}, "--a 2": {"u2": 0.9, "ccn": 1.12}}, series_gains={"--a 2": {"ccn": 1.12}})
        self.assertEqual(self.words(self.loop(world, workloads=self.ALL)), ["--a", "1"])
        self.give("ccn")
        self.assertEqual(self.words(self.loop(world)), ["--a", "2"])
        self.give(*self.ALL)
        doc = self.loop(world)
        self.assertEqual((self.checks(doc), self.words(doc)), ([(5, "improve-r5-check1", "faster", [])], ["--a", "2"]))
        self.assertEqual((doc["rounds"][4]["plan"], len(doc["rounds"])), ([], 5))

    def test_the_budget_is_looked_at_before_the_check_and_the_next_call_makes_it(self):
        world = self.one()
        doc, ran = self.grown(world, budget=2, clock=Clock(60))  # two steps of a minute: the engine of the base, and that of the arm before it
        self.assertEqual((ran, self.checks(doc), doc["rounds"][2]["ended"], doc["runs"][1]["finished"]), ([], [], None, False))
        self.assertTrue(doc["next"][0].startswith("No series judged what series `improve-r1-best` kept on all the workloads of the loop now: "), doc["next"])
        doc = self.loop(world)
        self.assertEqual((world.ran[-1], doc["base"]["from"], len(doc["rounds"])), ("improve-r3-check1", "series improve-r3-check1", 3))

    def test_killed_at_every_step_of_the_checks_it_goes_on_and_no_series_runs_twice(self):
        def begun(directory: str) -> World:
            self.dir, world = directory, self.chain(second={"u2": 1.06, "w4": 0.85}, third=1.06)
            world.loud |= {"improve-r5-check1"}
            self.loop(world, workloads=self.FEW)
            self.give(*self.ALL)
            return world

        with tempfile.TemporaryDirectory() as directory:
            whole = begun(directory)
            hands = FakeHands(whole)
            wanted = KilledTest.shape(self, self.loop(whole, hands))
        self.assertEqual(whole.ran[-7:], ["improve-r5-check1", "improve-r5-check2", "improve-r5-e1", "improve-r5-best", "prove improve-r5-best", "improve-r6-check1", "improve-r6-profile"])
        for before in (True, False):
            for die in range(1, hands.calls + 1):
                with self.subTest(call=die, before=before), tempfile.TemporaryDirectory() as directory:
                    world = begun(directory)
                    with self.assertRaises(Killed):
                        self.loop(world, FakeHands(world, die=die, before=before))
                    self.assertEqual((KilledTest.shape(self, self.loop(world)), world.ran), (wanted, whole.ran))

    @staticmethod
    def gone(world: World, *names: str) -> FakeHands:
        """Hands on a machine that has not the engine of the arms with those names any more."""
        hands = FakeHands(world)

        def runnable(spec):
            if spec.name in names:
                raise arms.ArmError("arm %r: no variant v-1" % spec.name)
            return FakeHands.runnable(hands, spec)

        hands.runnable = runnable
        return hands

    def test_an_arm_before_that_cannot_run_any_more_leaves_the_base_and_the_last_steps_say_so(self):
        world = self.one()
        doc, ran = self.grown(world, lambda world: self.gone(world, *(["start"] if world.done else [])))
        self.assertEqual((ran, self.checks(doc), self.words(doc), len(doc["rounds"])), ([], [(3, None, None, [])], ["--a", "1"], 3))
        self.assertIn("no finding has a cure left", doc["runs"][1]["why"])
        why = "one of the two cannot run any more (arm 'start': no variant v-1)"
        self.assertEqual(doc["next"][0], "No series judged what series `improve-r1-best` kept on all the workloads of the loop now, and the loop cannot compare it there with the arm that it took the place of: %s. Judge the arm "
                                         "there against the start that you would go back to (`scripts/overgear series new`) before you adopt it." % why)
        self.assertIn("Nothing compared it there with the arm that it took the place of (the arm of the test: the launcher's own start), and it stays: %s." % why, self.text())

    def test_an_arm_that_cannot_run_any_more_does_not_keep_the_others_from_their_check(self):
        """The arm of `--a --b` is gone: neither `--b` nor `--c`, which took its place, can be compared any more, and `--a` can. What had no verdict is asked again, and the last steps say both."""
        world = self.chain(third=1.06)
        world.loud |= {"improve-r5-check1", "improve-r6-check1"}
        doc, ran = self.grown(world, lambda world: self.gone(world, *(["improve-r2-best"] if world.done else [])))
        self.assertEqual((ran, self.words(doc)), (["improve-r5-check1", "improve-r6-check1"], ["--a", "1", "--b", "1", "--c", "1"]))
        self.assertEqual(self.checks(doc), [(number, sid, None, []) for number in (5, 6) for sid in ("improve-r%d-check1" % number, None, None)])
        self.assertIn("what series `improve-r1-best` kept on all the workloads of the loop now: `scripts/overgear improve slug` compares it", doc["next"][0])
        self.assertIn("what series `improve-r2-best` and `improve-r3-best` kept on all the workloads of the loop now, and the loop cannot compare it", doc["next"][1])


class OtherStartTest(LoopBase):
    """`improve --base`: another start after rounds of before. What a series called faster is settled only while the base has it, or what took its place."""

    OTHER = {"options": {"max_context": 4096, "spec": 2}}
    UP, DOWN = (finding(name, cure_arm("--a", values[0], ladder={"flag": "--a", "values": values})) for name, values in (("up", ["4", "5"]), ("down", ["6", "5"])))  # two ladders of one setting that meet at 5

    def test_a_winner_that_the_new_start_lacks_is_offered_again(self):
        """The loop ended at once with no cure left, and the start had not the cure that the loop itself had called faster."""
        for cures, key, words in (((cure_arm("--a", "1"),), "--a", ["--a", "1"]), ((MAKE, USE), "--draft-vocab", ["--draft-vocab", "/made/list.txt"]), ((SIMULATE,), "--expert-heat 128", ["--expert-heat", "128"]), ((PORT,), PORT["patch"], [])):
            with self.subTest(cures[0]["kind"]), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World(settled([finding("f", *cures)]), {key: 1.10})
                self.assertEqual(self.loop(world)["base"]["from"], "series improve-r1-best")
                self.begin_at(arm(**self.OTHER))
                doc = self.loop(world)
                self.assertEqual((doc["base"]["from"], self.words(doc)), ("series improve-r3-best", [*words, "spec=2"]))
                self.assertEqual(doc["base"]["arm"]["variant"], "v-0002" if cures[0] is PORT else None)
                self.assertEqual([round_["winner"]["sid"] for round_ in improve.won(doc)], ["improve-r3-best"])
                self.assertNotIn("(series `improve-r1-best`:", self.text())  # the arm of now has nothing of it

    def met(self, first: list, gains: dict, then: dict, **more) -> tuple:
        """A loop with the findings `first` keeps `--a 5`. A start that lacks it has the finding `then`, in a world with `more`; returns (the values that each round tried of its ladder there, the arm of the end)."""
        world = World(settled(first), gains)
        self.assertEqual(self.words(self.loop(world)), ["--a", "5"])
        self.begin_at(arm(**self.OTHER))
        vars(world).update(findings=settled([then]), **more)
        doc = self.loop(world)
        return [tried.get(improve.Loop._id(then["cures"][0])) for tried in self.values_tried(doc)[2:]], self.words(doc)

    def test_a_value_that_won_is_offered_again_whatever_another_ladder_says_of_it(self):
        """A series called it faster and the base lacks it. The ladder of the new start stops before the value there, or had stopped before it once, or had tried it and stayed with one that gave as much."""
        for says, first, gains, then, tried in (("stops before it", [self.DOWN], {"--a 5": 1.10, "--a 6": 1.05}, self.UP, [["4"], ["5"], None]), ("stopped before it", [self.UP, self.DOWN], {"--a 5": 1.10, "--a 6": 1.05}, self.UP, [["5"], None]),
                                                ("another one gave as much", [self.UP, self.DOWN], {"--a 4": 1.03, "--a 5": {"u2": 1.05, "ccn": 1.10}, "--a 6": {"u2": 1.10, "ccn": 1.05}}, self.DOWN, [["5"], None])):
            with self.subTest(says), tempfile.TemporaryDirectory() as self.dir:
                self.assertEqual(self.met(first, gains, then), (tried, ["--a", "5", "spec=2"]))

    def test_a_value_that_won_is_asked_for_once_beside_a_start_that_has_nothing_of_it(self):
        """It gives nothing there, or the engine cannot take it: that is the last word on it, and the round after does not ask again."""
        for says, more, tried in (("nothing", {"rules": (lambda pairs: 1 / 1.1 if {"--a 5", "spec=2"} <= pairs else 1.0,)}, ["5"]), ("refused", {"unknown": {"--a"}}, [])):
            with self.subTest(says), tempfile.TemporaryDirectory() as self.dir:
                self.assertEqual(self.met([self.UP, self.DOWN], {"--a 5": 1.10, "--a 6": 1.05}, self.UP, **more), ([tried, None], ["spec=2"]))

    def test_what_a_ladder_did_not_reach_is_tried_by_one_that_comes_to_it_from_the_other_side(self):
        """`--a 4` gave nothing, so 5 was not asked for. A start with 7 has a ladder that comes down: 6 and then 5 are both better there, and 4 has its word."""
        up, down = settled([self.UP]), settled([finding("down", cure_arm("--a", "6", ladder={"flag": "--a", "values": ["6", "5", "4"]}))])
        world = World(lambda words: down([]) if words[:2] == ["--a", "7"] else up(words), {"--a 7": 1.10, "--a 6": 1.20, "--a 5": 1.30})
        self.assertEqual(self.values_tried(self.loop(world)), [{"arm --a 4/5": ["4"]}, {}])
        self.begin_at(arm(**self.OTHER, config_patch={SECTION: {"extra_args": ["--a", "7"]}}))
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[2], self.words(doc)), ({"arm --a 6/5/4": ["6", "5"]}, ["--a", "5", "spec=2"]))

    def test_two_cures_that_are_left_the_same_arm_are_one(self):
        """Two ladders that meet at the value that the new start lacks, or a ladder and a cure of that value alone: the arm runs once, for the findings of both, and no series judges it twice."""
        for other in (self.DOWN, finding("one", cure_arm("--a", "5"))):
            with self.subTest(other["id"]), tempfile.TemporaryDirectory() as self.dir:
                world = World(settled([self.UP, other]), {"--a 5": 1.10, "--a 6": 1.05})
                self.loop(world)
                self.begin_at(arm(**self.OTHER))
                world.series_gains = {"--a 5": 1.0}
                round_ = self.loop(world)["rounds"][2]
                self.assertEqual([(entry["id"], entry["findings"], [each["value"] for each in entry["tries"]]) for entry in round_["plan"]], [("arm --a 4/5", ["up", other["id"]], ["5"])])
                self.assertEqual([(judged["sid"], judged["outcome"]) for judged in round_["series"]], [("improve-r3-best", "none")])

    def test_two_cures_that_add_the_same_to_the_base_are_one_and_two_that_add_nothing_are_two(self):
        """The base has `--depth 5`: beside it, a cutoff asked for with those drafts and one asked for alone are one arm. Two cures of which the base has everything are known by what they set."""
        for asked, planned in (((cure_arm("--depth", "5", "--min-p", "0.5"), cure_arm("--min-p", "0.5")), [("arm --depth 5 --min-p 0.5", ["f0", "f1"])]),
                               ((cure_arm("--depth", "5"), cure_arm("--x", "1")), [("arm --depth 5", ["f0"]), ("arm --x 1", ["f1"])])):
            with self.subTest(planned), tempfile.TemporaryDirectory() as self.dir:
                world = World([finding("f%d" % number, cure) for number, cure in enumerate(asked)], {})
                doc = self.loop(world, base=arm(config_patch={SECTION: {"extra_args": ["--depth", "5", "--x", "1"]}}))
                self.assertEqual([(entry["id"], entry["findings"]) for entry in doc["rounds"][0]["plan"]], planned)

    def test_a_value_that_won_after_a_series_had_seen_nothing_in_it_is_offered_again(self):
        """The first series found no difference, and one with a workload more called it faster: without that workload both have a word, and the later one is what the loop knows."""
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.10}, series_gains={"--a": 1.0})
        self.assertEqual(self.words(self.loop(world, workloads=["u2", "ccn"])), [])
        world.series_gains = {}
        self.give("u2", "u5", "ccn")
        self.assertEqual(self.loop(world)["base"]["from"], "series improve-r3-best")
        self.begin_at(arm(**self.OTHER))
        self.give("u2", "ccn")
        self.assertEqual(self.words(self.loop(world)), ["--a", "1", "spec=2"])

    def test_a_value_that_gives_most_on_the_workloads_that_stay_is_tried_whatever_another_start_said_of_it(self):
        """Beside the first start `--a 2` gave nothing; beside this one it is the faster one without the coding session, and a series judged the other value."""
        world = World(settled([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2"]}))]), {"--a 1": {"u2": 1.05, "ccn": 1.10}, "--a 2": {"u2": 1.20, "ccn": 0.90}}, series_gains={"--a 1": 1.0},
                      rules=(lambda words: 1 / 1.2 if "--a 2" in words and "spec=2" not in words else 1.0,))
        self.loop(world, workloads=["u2"])
        self.begin_at(arm(**self.OTHER))
        for workloads, tried in ((("u2", "ccn"), ["1", "2"]), (("u2",), ["2"])):
            self.give(*workloads)
            rounds = len(self.doc()["rounds"])
            doc = self.loop(world)
            self.assertEqual(self.values_tried(doc)[rounds], {"arm --a 1/2": tried})
        self.assertEqual(self.words(doc), ["--a", "2", "spec=2"])

    def test_what_was_tried_beside_a_winner_that_a_check_let_stay_is_tried(self):
        """`--b` gave nothing beside `--a`, which was then found to hold with the long prompt too. A start that lacks `--a` is offered `--a`, and `--b` has its word, as without that check."""
        world, every = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), {"--a": 1.06}), ["u2", "u5", "ccn", "w4"]
        world.loud = {"improve-r1-e2"}
        self.loop(world, workloads=every[:3])
        self.give(*every)
        self.assertEqual(BaseCheckTest.checks(self.loop(world)), [(4, "improve-r4-check1", "faster", [])])
        self.begin_at(arm(**self.OTHER))
        self.assertEqual(self.values_tried(self.loop(world))[4], {"arm --a 1": [None]})

    def test_every_winner_that_the_new_start_lacks_is_offered_and_no_other(self):
        world = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1")), finding("c", cure_arm("--c", "1"))]), {"--a": 1.10, "--b": 1.06})
        world.loud = {"improve-r1-e2"}
        self.assertEqual(self.words(self.loop(world)), ["--a", "1", "--b", "1"])
        self.begin_at(arm(**self.OTHER, config_patch={SECTION: {"extra_args": ["--a", "1"]}}))
        world.findings = lambda words: [finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1")), finding("c", cure_arm("--c", "1"))]
        doc = self.loop(world)
        self.assertEqual((self.values_tried(doc)[3], self.words(doc)), ({"arm --b 1": [None]}, ["--a", "1", "--b", "1", "spec=2"]))

    def test_a_start_with_what_a_check_took_back_is_offered_what_it_was_slower_than(self):
        """`--a 2` took the place of `--a 1` on the coding sessions, and gave it back on all the workloads. A start with `--a 2` has not what is faster than it."""
        world, every = World([finding("a", cure_arm("--a", "1", ladder={"flag": "--a", "values": ["1", "2"]}))], {"--a 1": {"ccn": 1.05}, "--a 2": {"u2": 0.9, "u5": 0.9, "ccn": 1.1}}), ("u2", "u5", "ccn", "w4")
        self.loop(world, workloads=list(every))
        for workloads, value in ((["ccn"], "2"), (every, "1")):
            self.give(*workloads)
            self.assertEqual(self.words(self.loop(world)), ["--a", value])
        self.begin_at(arm(**self.OTHER, config_patch={SECTION: {"extra_args": ["--a", "2"]}}))
        self.assertEqual(self.values_tried(self.loop(world))[5], {"arm --a 1/2": ["1"]})

    def test_a_value_that_a_winner_took_the_place_of_is_settled_only_beside_that_winner(self):
        """`--a 1` was faster than none and `--a 2` faster than it. A start with `--a 3` was compared with neither; one with `--a 2` has the end of that road."""
        def ask(words: list) -> list:
            return [finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--a", "2"))]
        for start, tried in (("3", {"arm --a 1": [None], "arm --a 2": [None]}), ("2", {})):
            with self.subTest(start=start), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, World(ask, {"--a 1": 1.05, "--a 2": 1.12, "--a 3": 1.20})
                world.loud = {"improve-r1-e2"}
                doc = self.loop(world)
                self.assertEqual((self.words(doc), [round_["winner"] and round_["winner"]["cures"] for round_ in doc["rounds"]]), (["--a", "2"], [["arm --a 1"], ["arm --a 2"], None]))
                self.begin_at(arm(**self.OTHER, config_patch={SECTION: {"extra_args": ["--a", start]}}))
                self.assertEqual(self.values_tried(self.loop(world))[3], tried)


class SeriesTest(LoopBase):
    """What the A-B-B-A says of the bundle, and what the loop does with it."""

    def both(self, rules: tuple = (), series_gains: dict | None = None, gains: dict | None = None) -> tuple:
        world = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), gains or {"--a": 1.05, "--b": 1.09}, rules, series_gains)
        return self.loop(world), world

    def test_a_bundle_whose_cures_cancel_each_other_gives_way_to_the_single_best(self):
        doc, world = self.both(rules=(lambda words: 1 / (1.05 * 1.09) if {"--a", "--b"} <= words else 1.0,))
        judged = doc["rounds"][0]["series"]
        self.assertEqual([(each["sid"], each["cures"], each["outcome"]) for each in judged], [("improve-r1-bundle", ["arm --a 1", "arm --b 1"], "none"), ("improve-r1-best", ["arm --b 1"], "faster")])
        self.assertEqual(self.words(doc), ["--b", "1"])

    def test_a_bundle_that_is_slower_on_one_workload_gives_way_too(self):
        doc, _ = self.both(gains={"--a": {"u2": 1.10}, "--b": {"u5": 1.06}}, series_gains={"--a": {"u2": 1.10, "ccn": 0.9}})
        self.assertEqual([each["outcome"] for each in doc["rounds"][0]["series"]], ["mixed", "mixed"])
        self.assertEqual((doc["rounds"][0]["winner"], self.words(doc)), (None, []))

    def test_a_cure_that_is_better_alone_and_slower_in_the_series_changes_nothing(self):
        world = World([finding("a", cure_arm("--a", "1"))], {"--a": 1.06}, series_gains={"--a": 0.95})
        doc = self.loop(world)
        self.assertEqual([(each["sid"], each["outcome"]) for each in doc["rounds"][0]["series"]], [("improve-r1-best", "slower")])  # one cure: one series
        self.assertEqual((self.words(doc), doc["rounds"][0]["winner"]), ([], None))
        self.assertTrue(doc["runs"][0]["finished"])
        self.assertIn("slower", self.text())

    def test_no_better_exploration_makes_no_series(self):
        world = World([finding("a", cure_arm("--a", "1"))], {"--a": 0.9})
        self.assertEqual(self.loop(world)["rounds"][0]["series"], [])
        self.assertFalse([name for name in world.ran if "bundle" in name or "best" in name])

    def test_two_cures_of_one_flag_are_not_bundled_the_better_stays(self):
        world = World(settled([finding("a", cure_arm("--depth", "4")), finding("b", cure_arm("--depth", "6", "--b", "1"))]), {"--depth 4": 1.05, "--depth 6": 1.09})
        doc = self.loop(world)
        self.assertEqual([(each["sid"], each["cures"]) for each in doc["rounds"][0]["series"]], [("improve-r1-best", ["arm --depth 6 --b 1"])])
        self.assertIn("--depth", " ".join(doc["rounds"][0]["notes"]))

    def test_two_ports_are_bundled_in_one_engine_with_both_patches(self):
        other = {**PORT, "patch": "scripts/strata-nemochonk-patches/0003-draft-vocab.patch"}
        world = World(settled([finding("isa", PORT), finding("more", other)]), {PORT["patch"]: 1.05, other["patch"]: 1.05})
        doc = self.loop(world)
        self.assertIn("build v-0002-0003", world.ran)
        self.assertEqual(doc["base"]["arm"]["variant"], "v-0002-0003")

    def test_a_bundle_without_a_verdict_leaves_the_cures_that_the_single_best_does_not_judge_untried(self):
        world = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), {"--a": 1.05, "--b": 1.09})
        world.unjudged = 1
        doc = self.loop(world)
        self.assertEqual([[(each["cures"], each["outcome"]) for each in round_["series"]] for round_ in doc["rounds"][:2]],
                         [[(["arm --a 1", "arm --b 1"], None), (["arm --b 1"], "faster")], [(["arm --a 1"], "faster")]])
        self.assertEqual(self.words(doc), ["--b", "1", "--a", "1"])

    def test_a_series_without_a_verdict_leaves_its_cures_untried(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        world.unjudged = 1
        doc = self.loop(world)
        self.assertEqual([each["outcome"] for round_ in doc["rounds"] for each in round_["series"]], [None, "faster"])
        self.assertEqual(self.words(doc), ["--a", "1"])


class EndTest(LoopBase):
    def test_two_rounds_in_a_row_without_a_faster_series_end_it_with_cures_left(self):
        world = World([finding("f%d" % number, cure_arm("--x%d" % number, "1")) for number in range(20)], {})
        doc = self.loop(world)
        self.assertEqual((len(doc["rounds"]), doc["runs"][0]["finished"]), (2, True))
        self.assertIn("two rounds in a row", doc["runs"][0]["why"])
        self.assertIn("8 cures", self.text())  # what was never tried is said

    def test_a_faster_round_starts_the_count_again(self):
        world = World(settled([finding("f%d" % number, cure_arm("--x%d" % number, "1")) for number in range(30)]), {"--x7": 1.10})  # the second round finds it
        self.assertEqual([bool(round_["winner"]) for round_ in self.loop(world)["rounds"]], [False, True, False, False])

    def test_the_budget_ends_it_between_two_steps_and_another_call_goes_on(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        doc = self.loop(world, budget=4.5, clock=Clock(60))  # a minute between two looks at the clock: a step is a minute long (the engine, the profile, the findings, the last series, the pair)
        self.assertIn("budget", doc["runs"][0]["why"])
        self.assertEqual((doc["runs"][0]["finished"], doc["runs"][0]["stopped"]), (False, False))
        self.assertEqual(world.ran, ["improve-r1-profile", "improve-r1-pair"])  # five steps were made, and none begins after the budget
        self.assertIsNone(doc["rounds"][0]["ended"])
        doc = self.loop(world)
        self.assertEqual((len(doc["runs"]), self.words(doc)), (2, ["--a", "1"]))
        self.assertEqual(len(world.ran), len(set(world.ran)))

    def test_a_stop_is_honoured_between_steps_and_another_call_goes_on(self):
        world = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), {"--a": 1.06, "--b": 1.06})
        doc = self.loop(world, FakeHands(world, stop_at="improve-r1-e1", root=self.dir))
        self.assertEqual(world.ran[-1], "improve-r1-e1")
        self.assertEqual((doc["runs"][0]["finished"], doc["rounds"][0]["plan"][0]["state"]), (False, "tried"))  # what the step gave is kept
        self.assertTrue(doc["runs"][0]["stopped"])
        self.assertIn("stop", doc["runs"][0]["why"])
        doc = self.loop(world)
        self.assertEqual(self.words(doc), ["--a", "1", "--b", "1"])
        self.assertFalse(os.path.exists(os.path.join(self.dir, improve.STOP_FILE)))

    def test_a_stop_that_was_asked_of_a_process_that_died_does_not_stop_the_next_one(self):
        """The user asks for a stop during a long arm and the job dies with it: the file stayed, and the next `improve` did nothing and counted as stopped by a person."""
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        with self.assertRaises(Killed):
            self.loop(world, FakeHands(world, die=3, stop_at="improve-r1-e1", root=self.dir))
        self.assertTrue(os.path.exists(os.path.join(self.dir, improve.STOP_FILE)))
        self.assertIsNone(self.doc()["runs"][0]["ended"])
        doc = self.loop(world)
        self.assertEqual((len(doc["runs"]), doc["runs"][0]["stopped"], doc["runs"][0]["finished"], self.words(doc)), (1, False, True, ["--a", "1"]))
        self.assertFalse(os.path.exists(os.path.join(self.dir, improve.STOP_FILE)))

    def test_a_base_that_only_stood_in_for_the_launchers_build_is_nothing_to_adopt(self):
        """A build that is behind the repository's patches is measured as a variant of itself (`runnable`): with no winner the report said that nothing was kept, and then how to adopt it."""
        world = World([finding("a", cure_arm("--a", "1"))], {})
        world.behind = True
        doc = self.loop(world)
        self.assertEqual((doc["base"]["arm"]["variant"], doc["rounds"][0]["winner"], doc["next"]), ("v-base", None, []))
        self.assertIn("Nothing was kept so far: the start is as it was", self.text())
        self.assertNotIn("What to do now", self.text())

    def test_a_winner_of_another_start_is_nothing_to_adopt(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        self.assertTrue(self.loop(world)["next"])
        world.findings = lambda words: []  # nothing is slow with the new start
        self.begin_at(arm(options={"max_context": 4096, "spec": 2}))
        self.assertEqual(self.loop(world)["next"], [])
        self.assertIn("Nothing was kept so far: the start is as it was (the arm file other.json).", self.text())

    def test_nothing_to_try_ends_it_after_the_profile(self):
        world = World([finding("ram", WORDS)], {})
        doc = self.loop(world)
        self.assertEqual(world.ran, ["improve-r1-profile"])
        self.assertEqual((len(doc["rounds"]), doc["runs"][0]["finished"]), (1, True))

    def test_a_finished_loop_that_is_called_again_tries_no_cure_twice_on_the_same_engine(self):
        world = World([finding("a", cure_arm("--a", "1"))], {})
        self.loop(world)
        ran = list(world.ran)
        doc = self.loop(world)
        self.assertEqual(world.ran, ran)
        self.assertEqual((len(doc["runs"]), doc["runs"][1]["finished"]), (2, True))
        world.binary = "b2"  # the engine was built again: what was tried was tried on another one
        self.loop(world)
        self.assertEqual(len([name for name in world.ran if "-e1" in name]), 2)


class ProofTest(LoopBase):
    """The arm that a series called faster is proved before it is the next base, for strata-nemochonk: its numerics, as a trial of its own, through the hands."""

    def two(self, **proofs) -> World:
        world = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), {"--a": 1.05, "--b": 1.09})
        world.proofs = proofs
        return world

    def whole(self) -> World:
        """A world that ran to its end once, in a directory of its own, for the steps that a test compares another run with."""
        held, here, world = tempfile.TemporaryDirectory(), self.dir, self.two()
        self.addCleanup(held.cleanup)
        self.dir = held.name
        self.loop(world)
        self.dir = here
        return world

    def test_a_winner_is_proved_after_its_series_and_before_it_is_the_next_base(self):
        world = self.two()
        doc = self.loop(world)
        self.assertEqual(world.ran[4:7], ["improve-r1-bundle", "prove improve-r1-bundle", "improve-r2-profile"])  # the proof is the step after the series, and the next round is of the winner
        self.assertEqual(world.proved, [("improve-r1-bundle", "improve-r1-bundle", ["--a", "1", "--b", "1"])])  # the arm of the series, under the name of the series
        judged = doc["rounds"][0]["series"][0]
        self.assertEqual((judged["outcome"], judged["proof"]["says"], judged["proof"]["name"]), ("faster", "passed", "improve-r1-bundle"))
        self.assertEqual(sorted(judged["proof"]), ["directory", "file", "name", "says", "sentence"])
        self.assertEqual((doc["rounds"][0]["winner"]["sid"], doc["base"]["from"]), ("improve-r1-bundle", "series improve-r1-bundle"))
        self.assertIn("the next base, its numbers passed", doc["rounds"][0]["why"])
        self.assertEqual(doc["next"], ["adopt --a 1 --b 1", "numerics passed"])  # how_to_adopt is given the proof of the arm that the loop ends with
        text = self.text()
        self.assertIn("The numerics of its arm, the trial `improve-r1-bundle` (`/dossier/engine-numerics-improve-r1-bundle/ENGINE-NUMERICS.json`), passed: figures of improve-r1-bundle.", text)
        self.assertIn("its numbers passed)", text)  # in the list of what was kept

    def test_a_bundle_whose_numbers_do_not_pass_is_not_the_base_and_the_single_best_has_its_series(self):
        world = self.two(**{"improve-r1-bundle": improve.NOT_PASSED})
        doc = self.loop(world)
        first = doc["rounds"][0]
        self.assertEqual([(each["sid"], each["outcome"], each["proof"]["says"]) for each in first["series"]], [("improve-r1-bundle", "faster", "not passed"), ("improve-r1-best", "faster", "passed")])
        self.assertEqual((first["winner"]["sid"], self.words(doc)), ("improve-r1-best", ["--b", "1"]))
        entries = {entry["id"]: entry for entry in first["plan"]}
        self.assertEqual((entries["arm --b 1"]["state"], entries["arm --a 1"]["state"]), ("tried", "refused"))  # the winner's own numbers passed alone; the other cure of the bundle is refused
        self.assertEqual(entries["arm --a 1"]["why"], "the numerics of series improve-r1-bundle did not pass: the decode path is degraded")
        self.assertIn("refused", self.text())
        self.assertIn("Its arm is not the next base and its cures are refused on this engine (the single best of them only once its own series had a verdict: without one the next round asks for it again). The loop changes no "
                      "limit", self.text())
        self.assertNotIn("improve-r2-e1", world.ran)  # not offered again on this binary: nothing is left for round 2
        self.assertEqual(world.proved[-1][2], ["--b", "1"])

    def test_a_single_cure_whose_numbers_do_not_pass_ends_the_round_without_a_winner(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        world.proofs = {"improve-r1-best": improve.NOT_PASSED}
        doc = self.loop(world)
        first = doc["rounds"][0]
        self.assertEqual((first["winner"], self.words(doc), [each["sid"] for each in first["series"]]), (None, [], ["improve-r1-best"]))
        self.assertEqual([(entry["state"], entry["best"]) for entry in first["plan"]], [("refused", 0)])
        self.assertEqual(first["why"], "no cure was faster in a series whose numbers passed (series improve-r1-best did not): the base stays")
        self.assertEqual(doc["next"], [])
        self.assertTrue(doc["runs"][0]["finished"])
        text = self.text()
        self.assertIn("did not pass: the decode path is degraded. Its arm is not the next base and its cures are refused on this engine. The loop changes no limit", text)
        self.assertIn("The loop changes no limit and accepts nothing for the user, who may look at the figures in `/dossier/engine-numerics-improve-r1-best/ENGINE-NUMERICS.md`", text)
        self.assertIn("| refused |", text)  # the cure was tried and is refused: it is not said not to have been tried
        self.assertNotIn("| not tried |", text)

    def test_a_ladder_that_the_limit_cut_is_not_gone_on_with_once_its_numbers_did_not_pass(self):
        world = World([finding("f%d" % number, cure_arm("--x%d" % number, "1")) for number in range(4)]
                      + [finding("few", cure_arm("--depth", "5", "--min-p", "0.3", ladder={"flag": "--min-p", "values": ["0.3", "0.5", "0.7"]}))], {"--min-p 0.3": 1.04, "--min-p 0.5": 1.07, "--min-p 0.7": 1.13})
        world.proofs = {"improve-r1-best": improve.NOT_PASSED}
        doc = self.loop(world)
        entry = next(each for each in doc["rounds"][0]["plan"] if "--depth" in each["id"])
        self.assertEqual((entry["state"], entry["values_left"], [each["value"] for each in entry["tries"]]), ("refused", None, ["0.3", "0.5"]))  # the value that was left is not the next round's
        self.assertFalse([each for round_ in doc["rounds"][1:] for each in round_["plan"] if "--depth" in each["id"]])

    def test_a_refused_cure_is_offered_again_on_another_engine_binary(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        world.proofs = {"improve-r1-best": improve.NOT_PASSED, "improve-r3-best": improve.NOT_PASSED}  # round 2 has nothing left on the binary that refused it
        self.loop(world)
        world.binary = "b2"
        doc = self.loop(world)
        self.assertEqual([(round_["binary"], [entry["state"] for entry in round_["plan"]]) for round_ in doc["rounds"] if round_["plan"]], [("b1", ["refused"]), ("b2", ["refused"])])

    def test_numerics_that_cannot_be_made_leave_the_winner_the_base_and_say_that_they_are_not_proved(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        world.proofs = {"improve-r1-best": improve.NOT_MADE}
        doc = self.loop(world)
        self.assertEqual((doc["rounds"][0]["winner"]["sid"], self.words(doc)), ("improve-r1-best", ["--a", "1"]))
        self.assertEqual(doc["rounds"][0]["plan"][0]["state"], "tried")  # no cure is refused for what could not be seen
        self.assertIn("the next base, its numbers are not proved", doc["rounds"][0]["why"])
        self.assertEqual(doc["next"], ["adopt --a 1", "numerics not made"])
        text = self.text()
        self.assertIn("could not be made: the engine has no --dump-list. Its numbers are **not proved**", text)
        self.assertIn("its numbers are not proved)", text)

    def test_a_loop_killed_between_the_series_and_its_proof_makes_the_proof_and_not_the_series_again(self):
        whole = self.whole()
        at = whole.ran.index("prove improve-r1-bundle") + 1
        for before in (True, False):
            with self.subTest(before=before), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, self.two()
                with self.assertRaises(Killed):
                    self.loop(world, FakeHands(world, die=at, before=before))
                self.assertEqual(("improve-r1-bundle" in world.ran, "prove improve-r1-bundle" in world.ran), (True, not before))
                self.assertIsNone(self.doc()["rounds"][0]["series"][0]["proof"])  # the loop did not hear of it: a proof that was made is found made
                doc = self.loop(world)
                self.assertEqual(world.ran, whole.ran)  # each of them once
                self.assertEqual((doc["rounds"][0]["series"][0]["proof"]["says"], doc["rounds"][0]["winner"]["sid"]), ("passed", "improve-r1-bundle"))

    def test_a_stop_before_the_proof_leaves_the_series_without_a_winner_and_the_next_call_proves_it(self):
        world = self.two()
        doc = self.loop(world, FakeHands(world, stop_at="improve-r1-bundle", root=self.dir))
        self.assertEqual((world.ran[-1], doc["runs"][0]["stopped"]), ("improve-r1-bundle", True))
        self.assertEqual((doc["rounds"][0]["series"][0]["outcome"], doc["rounds"][0]["series"][0]["proof"], doc["rounds"][0]["winner"]), ("faster", None, None))
        self.assertEqual(doc["base"]["from"], "the arm of the test")  # a series without its proof is no base
        doc = self.loop(world)
        self.assertEqual((world.ran.count("improve-r1-bundle"), world.ran.count("prove improve-r1-bundle")), (1, 1))
        self.assertEqual(doc["rounds"][0]["winner"]["sid"], "improve-r1-bundle")

    def test_the_budget_is_looked_at_before_the_proof_and_its_minutes_count(self):
        whole = self.whole()
        before = whole.ran.index("prove improve-r1-bundle") + 3  # the steps before it, a minute each: those that ran, the engine of the base, the findings and the series that ran the base last
        world = self.two()
        doc = self.loop(world, budget=float(before), clock=Clock(60))
        self.assertEqual((world.ran[-1], doc["runs"][0]["finished"]), ("improve-r1-bundle", False))
        self.assertIn("budget", doc["runs"][0]["why"])
        self.assertIn("the numerics of the arm of series improve-r1-bundle", doc["runs"][0]["why"])
        self.assertIsNone(doc["rounds"][0]["winner"])
        doc = self.loop(world, budget=480, clock=Clock(60))
        self.assertEqual(doc["runs"][1]["spent_s"], 60.0 * 4)  # the proof, the engine of round 2's base, its profile and its findings: the proof's own minute is in the run that made it

    def test_an_engine_that_is_built_again_while_its_numbers_are_made_closes_the_round(self):
        world = self.two()
        hands, real = FakeHands(world), FakeHands.prove

        def prove(spec, sid):
            found = real(hands, spec, sid)
            world.binary = "b2"  # built again while the proof ran: it is of the engine of the series, which is no longer the engine
            return found

        hands.prove = prove
        doc = self.loop(world, hands)
        self.assertTrue(doc["rounds"][0]["rebuilt"])
        self.assertIsNone(doc["rounds"][0]["winner"])
        self.assertEqual(doc["rounds"][0]["series"][0]["proof"], None)  # the proof is of another engine than the next round's
        self.assertEqual(doc["rounds"][1]["binary"], "b2")

    def test_a_fault_of_the_machine_during_the_proof_is_waited_for_and_the_proof_is_made_again(self):
        world = self.two()
        hands, real, waited = FakeHands(world), FakeHands.prove, []
        faults = [launcher.LauncherError(409, "reservation_lost", "the launcher was restarted")]

        def prove(spec, sid):
            if faults:
                raise faults.pop(0)
            return real(hands, spec, sid)

        hands.prove = prove
        with mock.patch.object(improve, "_sleep", waited.append):
            doc = self.loop(world, hands)
        self.assertEqual((waited, world.ran.count("prove improve-r1-bundle")), ([improve.RETRY_WAIT_S], 1))
        self.assertEqual(doc["rounds"][0]["winner"]["sid"], "improve-r1-bundle")

    def test_an_engine_with_no_check_of_its_numbers_is_not_proved(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        world.engine = "strata-q4"
        doc = self.loop(world, base=arm(engine="strata-q4"))
        self.assertEqual(self.words(doc), ["--a", "1"])
        self.assertEqual((world.proved, [name for name in world.ran if name.startswith("prove")]), ([], []))
        self.assertIsNone(doc["rounds"][0]["series"][0]["proof"])
        self.assertEqual(doc["next"], ["adopt --a 1"])
        self.assertNotIn("numerics", self.text())
        self.assertTrue(doc["rounds"][0]["why"].endswith("series improve-r1-best: the next base"), doc["rounds"][0]["why"])


DRAFTS = "KL does not apply: the target verifies every draft, so the knob changes which tokens are tried"


class LlamaProofTest(LoopBase):
    """The winner of a llama.cpp loop: its numbers are compared with the base's, by what its cures are. A cure that only chooses drafts needs no comparison, and is laid over the base of it; what is left is of
    the class `bitwise` (the answers must be the base's) or of `rounding` (the numerics)."""

    ENGINE = "llama-vulkan"

    def proved(self, *cures: dict, **proofs) -> tuple:
        found = [finding("f%d" % number, cure) for number, cure in enumerate(cures)]
        world = World(settled(found), {changes.words(cure)[0] if cure.get("options") or cure.get("env") else cure["extra_args"][0]: 1.05 for cure in cures})
        world.engine, world.proofs = self.ENGINE, proofs
        doc = self.loop(world, base=arm(engine=self.ENGINE), workloads=["u2", "u5"])
        return world, doc

    def test_a_cure_that_changes_the_arithmetic_is_proved_against_the_base(self):
        world, doc = self.proved(cure_option(1024, exact="rounding", numerics="kl"))
        self.assertEqual(world.proved, [("improve-r1-best", "improve-r1-best", ["ubatch=1024"], [], [], ["rounding"])])
        self.assertEqual((doc["rounds"][0]["series"][0]["proof"]["says"], doc["rounds"][0]["winner"]["sid"]), ("passed", "improve-r1-best"))
        self.assertIn("its numbers passed", doc["rounds"][0]["why"])
        self.assertIn("against the base of its round", self.text())  # what the proof of this engine is

    def test_cures_that_promise_the_same_bits_are_proved_by_the_answers(self):
        world, _ = self.proved(cure_option(14, "threads", exact="bitwise", numerics="not asked"), {"kind": "arm", "what": "nodes", "env": {"NODES": "200"}, "exact": "bitwise", "numerics": "not asked"})
        self.assertEqual(world.proved[0][3:], ([], ["threads=14", "NODES=200"], ["bitwise"]))  # the whole arm

    def test_a_cure_that_only_chooses_drafts_is_on_both_sides_of_the_comparison(self):
        """And one that promises the same bits is compared by itself: the reference tool cannot express a thread count, so the numerics are of what is left."""
        world, _ = self.proved(cure_option(3, "spec", exact="rounding", numerics=DRAFTS), cure_option(1024, exact="rounding", numerics="kl"), cure_option(14, "threads", exact="bitwise", numerics="not asked"))
        self.assertEqual(world.proved, [("improve-r1-bundle", "improve-r1-bundle", ["spec=3", "ubatch=1024", "threads=14"], ["spec=3"], ["spec=3", "threads=14"], ["bitwise", "rounding"])])

    def test_with_drafts_alone_nothing_is_left_to_compare(self):
        world, _ = self.proved(cure_option(3, "spec", exact="rounding", numerics=DRAFTS))
        self.assertEqual(world.proved[0][3:], (["spec=3"], ["spec=3"], []))

    def test_a_cure_that_does_not_say_its_class_is_taken_to_change_the_arithmetic(self):
        self.assertEqual(self.proved(cure_arm("--a", "1"))[0].proved[0][5], ["rounding"])

    def test_a_patch_is_taken_to_change_the_arithmetic(self):
        port = {"kind": "port", "what": "a patch of the engine", "patch": "scripts/llama-patches/0004-fuse.patch"}
        world = World(settled([finding("a", port)]), {port["patch"]: 1.08})
        world.engine = self.ENGINE
        self.loop(world, base=arm(engine=self.ENGINE), workloads=["u2", "u5"])
        self.assertEqual(world.proved, [("improve-r1-best", "improve-r1-best", [], [], [], ["rounding"])])

    def two_rounds(self, first: dict, then: list, **proofs) -> tuple:
        """Two winners in a row: `first`, and then the bundle of `then`, which the profile asks for once the first is in the base."""
        named = changes.words(first)[0]
        world = World(lambda words: [finding("a", first)] if named not in words else [finding("f%d" % number, cure) for number, cure in enumerate(then) if changes.words(cure)[0] not in words],
                      {changes.words(cure)[0]: 1.05 for cure in (first, *then)})
        world.proofs = proofs
        return world, self.loop(world, base=arm(engine=self.ENGINE), workloads=["u2", "u5"])

    def test_the_last_steps_are_given_every_proof_since_the_start_and_the_start_to_compare_the_whole_change_with(self):
        """A proof of llama.cpp is against the base of its own round: the last one says nothing of what the rounds before it left unproved."""
        world, doc = self.two_rounds(cure_option(1024, exact="rounding", numerics="kl"), [cure_option(3, "spec", exact="rounding", numerics=DRAFTS), cure_option(14, "threads", exact="bitwise", numerics="not asked")],
                                     **{"improve-r1-best": improve.NOT_MADE})
        self.assertEqual(doc["base"]["from"], "series improve-r2-bundle")
        self.assertEqual([(proof["name"], proof["says"], proof["classes"]) for proof in world.whole["proofs"]], [("improve-r1-best", "not made", ["rounding"]), ("improve-r2-bundle", "passed", ["bitwise"])])
        self.assertEqual((args_of(world.whole["plain"]), args_of(world.whole["base"])), (["spec=3"], ["spec=3", "threads=14"]))  # the start with what chooses drafts, and with what promises the same bits too
        self.assertEqual(doc["next"][-1], "numerics not made, passed")

    def test_the_winners_before_another_start_are_not_counted(self):
        self.two_rounds(cure_option(1024, exact="rounding", numerics="kl"), [cure_option(14, "threads", exact="bitwise", numerics="not asked")], **{"improve-r1-best": improve.NOT_MADE})
        doc = self.doc()
        doc.update(start={"arm": doc["base"]["arm"], "from": "another arm file"}, base={"arm": doc["base"]["arm"], "from": "another arm file"}, start_rounds=len(doc["rounds"]))  # `improve --base`
        fsio.write_json(os.path.join(self.dir, improve.IMPROVE_JSON), doc)
        world = World(settled([finding("b", cure_option(2, "polls", exact="bitwise", numerics="not asked"))]), {"polls=2": 1.05})
        doc = self.loop(world)
        self.assertEqual([proof["name"] for proof in world.whole["proofs"]], ["improve-r4-best"], [round_["why"] for round_ in doc["rounds"]])
        self.assertEqual(args_of(world.whole["plain"]), ["ubatch=1024", "threads=14"])

    def test_numbers_that_do_not_pass_refuse_the_cure(self):
        world, doc = self.proved(cure_option(1024, exact="rounding", numerics="kl"), **{"improve-r1-best": improve.NOT_PASSED})
        self.assertEqual((doc["rounds"][0]["winner"], doc["rounds"][0]["plan"][0]["state"], doc["next"]), (None, "refused", []))


class FamilyJobTest(LoopBase):
    """A `patch` cure of a llama.cpp table is the job of a family of `overgear.families`, whose goal and checks are the family's: the loop makes no goal of its own."""

    def test_the_job_is_the_familys_with_what_was_found(self):
        cure = {"kind": "patch", "family": "vk-matvec", "what": "a faster product"}
        world = World([finding("matrix-products", cure_arm("--x", "1"), cure, part="matrix products", says="They read 458 GB/s.")], {})
        world.engine = "llama-vulkan"
        doc = self.loop(world, base=arm(engine="llama-vulkan"), workloads=["u2", "u5"])
        self.assertEqual(world.jobs, [("improve-slug-matrix-products-r1", "vk-matvec", "improve-r1-profile", "What the loop found on this engine: They read 458 GB/s.")])
        self.assertEqual((doc["rounds"][0]["plan"][1]["state"], doc["rounds"][0]["plan"][1]["job"]), ("job", "c1"))
        self.assertIn("code job c1", self.text())

    def test_a_call_without_the_recipes_makes_the_job_of_a_family_that_a_recipe_would_skip(self):
        world = World([finding("matrix-products", {"kind": "patch", "family": "vk-matvec", "what": "a faster product"}, part="matrix products", says="They read 458 GB/s.")], {})
        world.engine = "llama-vulkan"
        self.loop(world, base=arm(engine="llama-vulkan"), workloads=["u2", "u5"], recipe=False)
        self.assertEqual(world.jobs, [("improve-slug-matrix-products-r1", "vk-matvec", "improve-r1-profile", "What the loop found on this engine: They read 458 GB/s.", "whatever the recipe says")])


class CarriedPatchTest(LoopBase):
    """A patch of the launcher's llama.cpp is a port of its own on the second llama.cpp, which has none of them: a code job that carries it onto that pin, made once the finding's other cures were tried and none helped."""

    PATCHES = ("scripts/llama-patches/0006-vulkan-RMS_NORM-MUL.patch", "scripts/llama-patches/0015-vulkan-SCALE.patch")

    def loop_of(self, engine: str) -> tuple:
        cures = [cure_arm("--nodes", "200"), *({"kind": "port", "what": "a fusion of the launcher's llama.cpp", "patch": patch} for patch in self.PATCHES), {"kind": "patch", "family": "vk-fuse-small-ops", "what": "a fusion"}]
        world = World([finding("small-operations", *cures, part="small operations", says="Small nodes take 40 %.")], {})
        world.engine = engine
        return world, self.loop(world, base=arm(engine=engine), workloads=["u2", "u5"])

    def test_on_the_second_llama_cpp_each_is_a_job_that_carries_it(self):
        world, doc = self.loop_of("llama-next-vulkan")
        self.assertEqual([(label, patch) for label, _, patch, _ in world.jobs[:2]], [("improve-slug-small-operations-0006-r1", self.PATCHES[0]), ("improve-slug-small-operations-0015-r1", self.PATCHES[1])])
        self.assertEqual(world.jobs[0][1], "llama-next-vulkan")
        self.assertEqual(world.jobs[0][3], "What the loop found on this engine: Small nodes take 40 %.")
        self.assertEqual(world.jobs[2][1], "vk-fuse-small-ops")  # and the family's own job beside them
        plan = doc["rounds"][0]["plan"]
        self.assertEqual([(entry["id"], entry["state"]) for entry in plan], [("arm --nodes 200", "tried"), ("port 0006-vulkan-RMS_NORM-MUL.patch", "job"), ("port 0015-vulkan-SCALE.patch", "job"), ("patch small-operations", "job")])

    def test_on_the_launchers_own_it_is_a_variant_of_its_build(self):
        world, doc = self.loop_of("llama-vulkan")
        self.assertEqual([entry["kind"] for entry in doc["rounds"][0]["plan"]], ["arm", "port", "port", "patch"])
        self.assertEqual([each[1] for each in world.jobs], ["vk-fuse-small-ops"])


def every_kind() -> World:
    """A world with a cure of every kind, whose bundle is slower than its parts, so that the single best is judged too."""
    return World(settled([finding("isa", PORT), finding("experts", SIMULATE), finding("head", MAKE, USE, part="drafts"), finding("idle", cure_arm("--elastic", "1"), part="memory"),
                          finding("few", cure_arm("--min-p", "0.3", ladder={"flag": "--min-p", "values": ["0.3", "0.5"]}), part="drafts"), finding("kernels", PATCH, part="card kernels")]),
                 {"--elastic": 1.05, "--draft-vocab": 1.05, "--expert-heat 128": 1.05, "--min-p 0.3": 1.04, "--min-p 0.5": 1.06, PORT["patch"]: 1.10},
                 rules=(lambda words: 0.5 if "--elastic" in words and "--draft-vocab" in words else 1.0,))


class PlainLoopTest(LoopBase):
    def test_the_loop_of_an_engine_with_the_plain_table_goes_past_the_catalog_and_ends(self):
        """The real findings of the plain table over made-up hands: the numbers of the catalog and those beyond them, and then nothing is left."""
        def ask(words: list) -> list:
            options = {"max_context": 4096, "spec": 3, "ubatch": 512, **{name: int(value) for name, value in (word.split("=") for word in words if "=" in word)}}
            doc = {"engine": "llama-hip", "plain": {"start": {"options": options, "flags": {}, "env": {}}, "from": "s/base1", "warnings": []}}
            return findings.ask(doc, {}, {"model": {"moe": False, "mtp": True}}, {"g": 1}, steps=measured)

        measured = None
        world = World(ask, {"spec=4": 1.05, "spec=5": 1.12, "ubatch=1024": 1.01})
        world.engine = "llama-hip"
        doc = self.loop(world)
        self.assertEqual(doc["base"]["arm"]["options"]["spec"], 5)
        self.assertTrue(doc["runs"][-1]["finished"])
        self.assertEqual({entry["state"] for round_ in doc["rounds"] for entry in round_["plan"]} & {improve.WAITING}, set())

    def test_the_larger_steps_of_a_prompt_are_tried_and_kept(self):
        """What was measured of the start is the value of the arm, and the base that has them is not offered them again."""
        measured = "1024:3072,2048:1024"

        def ask(words: list) -> list:
            options = {"max_context": 4096, "spec": 5, "ubatch": 2048, **dict(word.split("=") for word in words if word.startswith("short_ubatch="))}
            return findings.ask({"engine": "llama-hip", "plain": {"start": {"options": options, "flags": {}, "env": {}}, "from": "s/base1", "warnings": []}}, {}, {"model": {"moe": False, "mtp": True}}, {"g": 1}, steps=measured)

        world = World(ask, {"short_ubatch=" + measured: 1.06})
        world.engine = "llama-hip"
        doc = self.loop(world)
        self.assertEqual(doc["base"]["arm"]["options"], {**arm().options, "short_ubatch": measured})
        self.assertEqual([[entry["key"] for entry in round_["plan"]] for round_ in doc["rounds"]], [["arm short_ubatch"], []])
        self.assertTrue(doc["runs"][-1]["finished"])


class KilledTest(LoopBase):
    """A loop that is killed after any step goes on at the next one that is not done, with the same end and no arm run twice."""

    def shape(self, doc: dict) -> dict:
        """The document without its times and its runs."""
        rounds = [{key: value for key, value in round_.items() if key not in ("started", "ended", "run")} for round_ in doc["rounds"]]
        return json.loads(json.dumps({"base": doc["base"], "rounds": rounds}))

    def test_at_every_step_before_and_after_its_work(self):
        whole = every_kind()
        hands = FakeHands(whole)
        wanted = self.shape(self.loop(whole, hands))
        self.assertGreater(len(whole.ran), 15)
        self.assertEqual([each["sid"] for each in wanted["rounds"][0]["series"]], ["improve-r1-bundle", "improve-r1-best"])
        for before in (True, False):
            for die in range(1, hands.calls + 1):
                with self.subTest(call=die, before=before), tempfile.TemporaryDirectory() as directory:
                    self.dir = directory
                    world = every_kind()
                    with self.assertRaises(Killed):
                        self.loop(world, FakeHands(world, die=die, before=before))
                    doc = self.loop(world)
                    self.assertEqual(self.shape(doc), wanted)
                    self.assertEqual(world.ran, whole.ran)
                    self.assertEqual(len(doc["runs"]), 1)  # the killed run is the one that goes on, with the budget that it had left

    def test_at_every_step_of_a_ladder_that_begins_at_the_value_that_won(self):
        """The machine withheld the word on 0.9. Or the limit cut the ladder, and the next round tries a value that the base has gone past."""
        def ladder() -> World:
            world = World([finding("few", cure_arm("--min-p", "0.3", ladder={"flag": "--min-p", "values": ["0.3", "0.5", "0.7", "0.9"]})), finding("a", cure_arm("--a", "1"))],
                          {"--min-p 0.3": 1.03, "--min-p 0.5": 1.08, "--min-p 0.7": 1.05, "--a": 1.04})
            world.seeds, world.loud = [seed({"extra_args": ["--min-p", "0.7"]})], {"improve-r1-e2"}
            return world

        def cut() -> World:
            return LeftBehindTest.full(4, LeftBehindTest.FEW, {"--min-p 0.3": 1.03, "--min-p 0.5": 1.09, "--min-p 0.7": 1.05}, LeftBehindTest.WON)

        others = {"arm --x%d 1" % number: [None] for number in range(4)}
        for made, tried in ((ladder, [{"arm --min-p 0.3/0.5/0.7/0.9": ["0.7", "0.9", "0.3", "0.5"], "arm --a 1": [None]}, {"arm --min-p 0.3/0.5/0.7/0.9": ["0.9"]}]),
                            (cut, [{**others, LeftBehindTest.WHOLE: ["0.7", "0.3"]}, {LeftBehindTest.ONE % "0.5": [None]}])):
            with tempfile.TemporaryDirectory() as directory:
                self.dir, whole = directory, made()
                hands = FakeHands(whole)
                doc = self.loop(whole, hands)
            wanted = self.shape(doc)
            self.assertEqual(self.values_tried(doc)[:2], tried)
            for before in (True, False):
                for die in range(1, hands.calls + 1):
                    with self.subTest(world=made.__name__, call=die, before=before), tempfile.TemporaryDirectory() as directory:
                        self.dir, world = directory, made()
                        with self.assertRaises(Killed):
                            self.loop(world, FakeHands(world, die=die, before=before))
                        self.assertEqual((self.shape(self.loop(world)), world.ran), (wanted, whole.ran))

    def test_a_record_that_a_killed_loop_left_is_of_the_cure_that_it_was_made_for_and_of_no_other(self):
        """The engine was asked for `--a`, the loop died before it wrote what it saw, and at the next call the matrix refuses `--a`: `--b` has an exploration of its own, not the figures of `--a`."""
        world = World(settled([finding("a", cure_arm("--a", "1"), cure_arm("--b", "1"))]), {"--a": 1.20})
        hands = FakeHands(world)

        def dies(*args):
            FakeHands.explore(hands, *args)
            raise Killed
        hands.explore = dies
        with self.assertRaises(Killed):
            self.loop(world, hands)
        self.assertEqual(world.ran[-1], "improve-r1-e1")
        world.unknown.add("--a")
        doc = self.loop(world)
        first, second = doc["rounds"][0]["plan"]
        self.assertEqual((first["state"], second["state"], [(each["name"], each["says"]) for each in second["tries"]]), ("refused", "tried", [("improve-r1-e2", "unclear")]))
        self.assertIsNone(doc["rounds"][0]["winner"])

    def test_a_loop_killed_at_every_step_ends_too(self):
        whole = every_kind()
        wanted = self.shape(self.loop(whole))
        with tempfile.TemporaryDirectory() as directory:
            self.dir, world, deaths = directory, every_kind(), 0
            while True:
                try:
                    doc = self.loop(world, FakeHands(world, one_step=True))
                    break
                except Killed:
                    deaths += 1
            self.assertEqual(self.shape(doc), wanted)
            self.assertEqual((world.ran, deaths), (whole.ran, len(whole.ran)))

    def test_a_loop_killed_before_it_wrote_the_arm_that_it_kept_has_not_ended(self):
        """`next` takes a run that ended for one whose ARM.json is of the arm that the loop stands at: with that of an earlier winner, or with none, the adoption of what it kept would be of another arm, or be lost."""
        world = every_kind()
        wanted = self.shape(self.loop(world))
        with tempfile.TemporaryDirectory() as directory:
            self.dir, world = directory, every_kind()
            with mock.patch.object(FakeHands, "next_steps", side_effect=Killed("ARM.json")), self.assertRaises(Killed):
                self.loop(world)
            self.assertIsNone(self.doc()["runs"][-1]["ended"])  # so `next` says `improve`
            self.assertFalse(self.doc()["runs"][-1]["finished"])
            doc = self.loop(world)  # one more look at the arm, as after any kill between a round and the end of its run
            self.assertEqual((doc["base"], doc["runs"][-1]["finished"], len(doc["runs"])), (wanted["base"], True, 1))
            self.assertTrue(doc["next"])


class EngineTest(LoopBase):
    """The engine under the loop: one that is built again, options it does not have, arms that fail."""

    def test_a_build_that_is_behind_the_repositorys_patches_is_built_as_a_variant_and_the_patches_are_tried_on_it(self):
        """An arm of a build that the repository cannot prove is refused: the base is then a variant with the patches that the build has, which is what a `port` adds one to."""
        world = World(settled([finding("isa", PORT)]), {PORT["patch"]: 1.10})
        world.behind = True
        doc = self.loop(world)
        self.assertEqual(world.ran[:5], ["build the base", "improve-r1-profile", "improve-r1-pair", "build v-0002", "improve-r1-e1"])
        self.assertEqual((doc["rounds"][0]["base"]["arm"]["variant"], doc["base"]["arm"]["variant"]), ("v-base", "v-0002"))
        self.assertIsNone(doc["start"]["arm"]["variant"])

    def test_a_base_that_never_changed_is_the_launchers_build_again_at_the_next_call(self):
        world = World([finding("a", cure_arm("--a", "1"))], {})
        world.behind = True
        self.loop(world)
        world.behind, world.binary = False, "b2"  # the build script was run meanwhile
        self.assertIsNone(self.loop(world)["base"]["arm"]["variant"])

    def test_an_engine_that_is_built_again_while_a_round_is_open_closes_it_and_starts_another(self):
        world = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), {"--a": 1.06, "--b": 1.06})
        with self.assertRaises(Killed):
            self.loop(world, FakeHands(world, die=3))  # after the first exploration
        world.binary = "b2"
        doc = self.loop(world)
        self.assertIn("built again", doc["rounds"][0]["why"])
        self.assertIsNone(doc["rounds"][0]["winner"])
        self.assertEqual([round_["binary"] for round_ in doc["rounds"][:2]], ["b1", "b2"])
        self.assertIn("improve-r2-pair", world.ran)  # the base is measured on the new engine before anything is compared with it
        self.assertEqual(len(doc["rounds"][1]["plan"]), 2)  # both cures: none was tried on this engine
        self.assertEqual(self.words(doc), ["--a", "1", "--b", "1"])

    def test_a_configuration_that_changes_under_an_open_round_closes_it_too(self):
        """What the configuration gives the engine is part of every arm of it: the explorations before the change are of another start."""
        world = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), {"--a": 1.06, "--b": 1.06})
        with self.assertRaises(Killed):
            self.loop(world, FakeHands(world, die=3))
        world.configured = "config 2"
        doc = self.loop(world)
        self.assertTrue(doc["rounds"][0]["rebuilt"])
        self.assertIn("its configuration changed", doc["rounds"][0]["why"])

    def test_a_cure_that_the_machine_could_not_do_now_is_offered_again(self):
        world = World([finding("head", MAKE, USE, part="drafts")], {})
        hands = FakeHands(world)
        hands.make = mock.Mock(side_effect=[improve.Refused("the launcher does not answer", again=True), {"draft_vocab": "/made/list.txt"}])
        doc = self.loop(world, hands)
        self.assertEqual([round_["plan"][0]["state"] for round_ in doc["rounds"]], ["refused", "tried"])

    def test_a_round_looks_for_its_base_again_once_in_a_process(self):
        """A base that refuses every cure for the word of its effort is forgotten when an earlier process chose it. One that this process has just chosen is not: the round would measure pairs of it without end."""
        world = World(settled([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))]), {"--a": 1.06, "--b": 1.06})
        with self.assertRaises(Killed):
            self.loop(world, FakeHands(world, die=3))  # after the first exploration, whose word the loop did not hear
        hands, real = FakeHands(world), FakeHands.explore
        refused = improve.Refused("the arm cannot be compared with improve-r1-pair/base1: effort: ...", again=True, base=True)
        hands.explore = mock.Mock(side_effect=lambda spec, against, workloads, name: real(hands, spec, against, workloads, name) if name.startswith("improve-r2") else (_ for _ in ()).throw(refused))
        doc = self.loop(world, hands)
        self.assertEqual([entry["state"] for entry in doc["rounds"][0]["plan"]], ["refused", "refused"])
        self.assertEqual([entry["unjudged"] for entry in doc["rounds"][0]["plan"]], [True, True])
        self.assertEqual([call.args[3] for call in hands.explore.call_args_list][:3], ["improve-r1-e1", "improve-r1-e1", "improve-r1-e2"])
        self.assertEqual(len([text for text in self.said if "the round looks for a base again" in text]), 1)
        self.assertEqual(self.words(doc), ["--a", "1", "--b", "1"])  # the next round tries both

    def test_an_engine_that_changes_under_an_exploration_is_noticed_from_its_record(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        hands = FakeHands(world)
        real = hands.explore

        def rebuilt(spec, against, workloads, name):
            if name == "improve-r1-e1":
                world.binary = "b2"
            return real(spec, against, workloads, name)

        hands.explore = rebuilt
        doc = self.loop(world, hands)
        self.assertIn("built again", doc["rounds"][0]["why"])
        self.assertEqual(self.words(doc), ["--a", "1"])

    def test_a_cure_that_the_engine_does_not_have_is_refused_and_the_loop_goes_on(self):
        world = World([finding("a", cure_arm("--nope", "1")), finding("b", cure_arm("--b", "1"))], {})
        world.unknown = {"--nope"}
        plan = self.loop(world)["rounds"][0]["plan"]
        self.assertEqual([(entry["state"], entry["why"]) for entry in plan], [("refused", "the engine's help has no --nope"), ("tried", None)])
        self.assertIn("the engine's help has no --nope", self.text())

    def test_an_arm_that_fails_is_a_cure_that_was_tried(self):
        world = World([finding("a", cure_arm("--bad", "1"))], {})
        world.fails = {"--bad"}
        doc = self.loop(world)
        self.assertEqual((doc["rounds"][0]["plan"][0]["state"], doc["rounds"][0]["plan"][0]["tries"][0]["failed"]), ("tried", "engine exited 1 before it was ready"))
        self.assertIn("engine exited 1", self.text())

    def test_two_engines_in_a_row_that_do_not_start_are_told_from_a_card_that_hangs_by_the_base(self):
        """Two bad options in a row look like a hung GPU: the base is started once, and while it runs the options are what is bad."""
        found = [finding(name, cure_arm("--" + name, "1")) for name in ("bad", "worse", "good")]
        world = World(settled(found), {"--good": 1.06})
        world.fails = {"--bad", "--worse"}
        doc = self.loop(world)
        self.assertEqual([(entry["tries"][0]["name"], entry["tries"][0]["failed"]) for entry in doc["rounds"][0]["plan"][:2]],
                         [("improve-r1-e%d" % number, "engine exited 1 before it was ready") for number in (1, 2)])  # what was put back before the base was started is taken again
        self.assertEqual(world.ran[2:6], ["improve-r1-e1", "improve-r1-e2", "improve-r1-alive2", "improve-r1-e3"])
        self.assertEqual([entry["state"] for entry in doc["rounds"][0]["plan"]], ["tried", "tried", "tried"])
        self.assertEqual([note for note in doc["rounds"][0]["notes"] if "alive" in note], [])
        self.assertEqual(self.words(doc), ["--good", "1"])

    def test_a_base_that_does_not_start_any_more_stops_the_loop_and_the_cures_are_tried_again(self):
        found = [finding(name, cure_arm("--" + name, "1")) for name in ("bad", "worse", "good")]
        world = World(settled(found), {"--bad": 1.06, "--worse": 1.06})
        world.hung = True
        with self.assertRaises(improve.ImproveError) as raised:
            self.loop(world)
        self.assertEqual(str(raised.exception), "Forse la scheda video non risponde: riavvia il PC. 2 explorations in a row failed (improve-r1-e1: engine exited 1 before it was ready; improve-r1-e2: engine exited 1 before "
                         "it was ready), and the base does not run either (engine exited 1 before it was ready). `improve` then goes on, and tries those cures again")
        self.assertEqual([(entry["state"], entry["tries"]) for entry in self.doc()["rounds"][0]["plan"]], [("waiting", [])] * 3)
        world.hung = False
        doc = self.loop(world)
        self.assertEqual([name for name in world.ran if "-e" in name], ["improve-r1-e%d" % number for number in range(1, 6)])  # under new names: the records of the hung card stay where they are
        self.assertEqual(self.words(doc), ["--bad", "1", "--worse", "1"])

    TURNS = "the model repeats itself without end: 6 of 11 long answers turn in a circle (u2), so its speed is no speed"

    def two_do_not_start(self, *others: str) -> World:
        """A world of cures of which the first two keep their engine from starting, and each of `others` gives 6 %."""
        world = World(settled([finding(name, cure_arm("--" + name, "1")) for name in ("bad", "worse", *others)]), {"--" + name: 1.06 for name in others})
        world.fails = {"--bad", "--worse"}
        return world

    def turning(self, hands: FakeHands, turns) -> list:
        """The answers of every exploration that starts and whose name `turns` says yes to turn in a circle. Returns the list that gets `(name, workloads)` of each start of the base."""
        real, looks = hands.explore, []

        def explore(spec, against, workloads, name, whole=False):
            record = real(spec, against, workloads, name, whole)
            self.assertEqual(whole, "-alive" in name)  # the speed of a start of the base is not what is asked
            if "-alive" in name:
                looks.append((name, workloads))
            return {**record, "says": "unclear", "cells": {}, "failed": self.TURNS} if turns(name) and not record["failed"] else record

        hands.explore = explore
        return looks

    def assertAllWait(self) -> None:
        self.assertEqual({(entry["state"], len(entry["tries"])) for entry in self.doc()["rounds"][0]["plan"]}, {("waiting", 0)})

    def test_a_base_that_repeats_itself_on_one_workload_alone_is_started_again_on_all_of_them(self):
        """One workload is enough to see an engine start, and there half of eleven answers is enough to fail, where the arms that the base is known by had three workloads. With the three it is sound: the options of
        the two were bad, the loop goes on, and the round says what was seen, which clears no card. The one is the first whose answers can show a letter without end: those of `u2` end after 256 tokens."""
        world = self.two_do_not_start("good")
        hands = FakeHands(world)
        looks = self.turning(hands, lambda name: name == "improve-r1-alive2")
        doc = self.loop(world, hands)
        self.assertEqual(world.ran[2:7], ["improve-r1-e1", "improve-r1-e2", "improve-r1-alive2", "improve-r1-alive2-all", "improve-r1-e3"])
        self.assertEqual(looks, [("improve-r1-alive2", ["u5"]), ("improve-r1-alive2-all", ["u2", "u5", "ccn"])])
        self.assertIn("improve: the base repeats itself on u5 alone: once more on u2, u5, ccn", self.said)
        self.assertEqual([entry["state"] for entry in doc["rounds"][0]["plan"]], ["tried", "tried", "tried"])
        self.assertEqual(self.words(doc), ["--good", "1"])
        self.assertEqual([note for note in doc["rounds"][0]["notes"] if "alive" in note],
                         ["improve-r1-alive2: 2 explorations in a row failed, and the base is sound. On u5 alone %s; on u2, u5, ccn it does not" % self.TURNS])
        self.assertIn(self.TURNS, self.text())

    def test_a_base_that_was_sound_and_repeats_itself_stops_the_loop_and_every_cure_is_tried_again(self):
        """The card, or its driver, went bad: every arm from then on turns in a circle, the base too, whose own arms did not. An exploration on it would close a good cure as tried on this build, for ever."""
        world = self.two_do_not_start("good", "fine", "deep")
        hands = FakeHands(world)
        looks = self.turning(hands, lambda name: True)
        with self.assertRaises(improve.ImproveError) as raised:
            self.loop(world, hands)
        self.assertEqual(str(raised.exception), "Forse la scheda video sbaglia i calcoli: riavvia il PC. 2 explorations in a row failed (improve-r1-e1: engine exited 1 before it was ready; improve-r1-e2: engine exited 1 "
                         "before it was ready), and the base, sound in improve-r1-pair/base1, now repeats itself (%s). `improve` then goes on, and tries those cures again" % self.TURNS)
        self.assertEqual([name for name, _ in looks], ["improve-r1-alive2", "improve-r1-alive2-all"])
        self.assertEqual(world.ran[2:], ["improve-r1-e1", "improve-r1-e2", "improve-r1-alive2", "improve-r1-alive2-all"])
        self.assertAllWait()
        doc = self.loop(world)  # the PC was started again
        self.assertEqual([name for name in world.ran if "-e" in name], ["improve-r1-e%d" % number for number in range(1, 8)])
        self.assertEqual(self.words(doc), ["--good", "1", "--fine", "1", "--deep", "1"])

    def test_a_loop_of_one_workload_has_seen_all_of_its_base_in_one_start(self):
        world = self.two_do_not_start("good")
        hands = FakeHands(world)
        looks = self.turning(hands, lambda name: True)
        with self.assertRaisesRegex(improve.ImproveError, "sound in improve-r1-pair/base1, now repeats itself"):
            self.loop(world, hands, workloads=["u2"])
        self.assertEqual(looks, [("improve-r1-alive2", ["u2"])])
        self.assertAllWait()

    def test_a_stop_that_comes_between_the_two_starts_of_the_base_waits_for_the_second(self):
        """They are one step: a loop that ended between them would leave the question open that the first has raised, and ask it anew."""
        world = self.two_do_not_start("good")
        hands = FakeHands(world, stop_at="improve-r1-alive2", root=self.dir)
        self.turning(hands, lambda name: True)
        with self.assertRaisesRegex(improve.ImproveError, "now repeats itself"):
            self.loop(world, hands)
        self.assertAllWait()

    def test_a_base_that_starts_and_dies_in_a_request_still_stops_the_loop(self):
        """The card may be what killed it, so the cures wait for a later call; also when it dies in its second start."""
        dies = {"failed": "engine exited on signal 6 during request 3 of 11 (u2)"}
        for dying in ("improve-r1-alive2", "improve-r1-alive2-all"):
            with self.subTest(dying=dying), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, self.two_do_not_start("good")
                hands = FakeHands(world)
                self.turning(hands, lambda name: name != dying)
                turning = hands.explore
                hands.explore = lambda spec, against, workloads, name, **more: {**turning(spec, against, workloads, name, **more), **(dies if name == dying else {})}
                with self.assertRaisesRegex(improve.ImproveError, r"^Forse la scheda video non risponde: .*the base does not run either \(engine exited on signal 6 during request 3 of 11 \(u2\)\)"):
                    self.loop(world, hands)
                self.assertEqual(world.ran[-1], dying)
                self.assertAllWait()

    def failing(self, hands: FakeHands, why) -> None:
        """Every exploration whose name `why` has words for fails with them."""
        real = hands.explore
        hands.explore = lambda spec, against, workloads, name, **more: {**real(spec, against, workloads, name, **more), **({"says": "unclear", "cells": {}, "failed": why(name)} if why(name) else {})}

    def cures(self, *names: str, **gains: float) -> World:
        """A world of cures `--<name> 1`, with the gain of each that has one."""
        return World(settled([finding(name, cure_arm("--" + name, "1")) for name in names]), {"--" + name: gain for name, gain in gains.items()})

    def tried(self, doc: dict | None = None) -> list:
        """The state of each cure of the first round, and the explorations that it has."""
        return [(entry["state"], [each["name"].rpartition("-")[2] for each in entry["tries"]]) for entry in (doc or self.doc())["rounds"][0]["plan"]]

    def test_a_card_on_which_every_engine_starts_and_every_answer_turns_loses_no_cure(self):
        """No start fails there: asked only after engines that do not start, the base was never asked, and each cure in its turn was closed as tried."""
        world = self.cures("a", "b", "c", a=1.06, b=1.06, c=1.06)
        hands = FakeHands(world)
        looks = self.turning(hands, lambda name: True)
        with self.assertRaisesRegex(improve.ImproveError, r"^Forse la scheda video sbaglia i calcoli: riavvia il PC\. 2 explorations in a row failed \(improve-r1-e1: the model repeats itself"):
            self.loop(world, hands)
        self.assertEqual([name for name, _ in looks], ["improve-r1-alive2", "improve-r1-alive2-all"])
        self.assertAllWait()
        self.assertEqual(self.words(self.loop(world)), ["--a", "1", "--b", "1", "--c", "1"])

    def test_two_explorations_that_fail_in_any_way_ask_the_base(self):
        """An engine that dies in a request, one that the memory guard ends: a bad option does that, and so do a card in trouble and a machine whose memory went to another program. The base tells them apart."""
        guard = "memory guard stopped the engine (mem_available) after request 3 of 20"
        for why, sound in (("engine exited on signal 6 during request 3 of 20 (u2)", True), (guard, True), (guard, False)):
            with self.subTest(why=why, sound=sound), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, self.cures("a", "b", "c", a=1.06, b=1.06, c=1.06)
                hands = FakeHands(world)
                self.failing(hands, lambda name: why if name in ("improve-r1-e1", "improve-r1-e2") or ("-alive" in name and not sound) else None)
                if sound:
                    self.assertEqual(self.words(self.loop(world, hands)), ["--c", "1"])
                    continue
                with self.assertRaises(improve.ImproveError) as raised:
                    self.loop(world, hands)
                self.assertEqual(str(raised.exception), "2 explorations in a row failed (improve-r1-e1: %s; improve-r1-e2: %s), and the base does not run either (%s). `improve` then goes on, and tries those cures again"
                                 % (guard, guard, guard))  # the memory is no fault of the card, and no restart of the PC is asked for
                self.assertAllWait()

    def test_a_cure_that_failed_before_the_two_waits_with_them_when_the_base_fails(self):
        """The card went bad during the first one, whose answers turned; the second one ran, and the two after it did not start. All three were read on that card."""
        world = self.cures("good", "fine", "one", "two", "deep", good=1.08, deep=1.04)
        hands = FakeHands(world)
        self.failing(hands, lambda name: {"improve-r1-e1": self.TURNS, "improve-r1-e2": None}.get(name, "not ready after 900 s"))
        with self.assertRaisesRegex(improve.ImproveError, r"^Forse la scheda video non risponde: riavvia il PC\. 2 explorations in a row failed \(improve-r1-e3: .*; improve-r1-e4: "):
            self.loop(world, hands)
        self.assertEqual(self.tried(), [("waiting", []), ("tried", ["e2"]), ("waiting", []), ("waiting", []), ("waiting", [])])
        self.assertEqual(self.words(self.loop(world)), ["--good", "1", "--deep", "1"])

    def test_a_base_that_was_sound_clears_what_failed_before_it(self):
        """The base ran after the first two: their options were bad, whatever the card does later. It is asked again after two more, not after each one, and when it fails then, those two alone wait."""
        world = self.cures("a", "b", "c", "d", "e", c=1.06, d=1.06, e=1.06)
        hands = FakeHands(world)
        self.failing(hands, lambda name: None if name == "improve-r1-alive2" else "not ready after 900 s" if "-e" in name or "-alive" in name else None)
        with self.assertRaisesRegex(improve.ImproveError, r"\(improve-r1-e3: .*; improve-r1-e4: "):
            self.loop(world, hands)
        self.assertEqual([name for name in world.ran if "-alive" in name], ["improve-r1-alive2", "improve-r1-alive4"])
        self.assertEqual(self.tried(), [("tried", ["e1"]), ("tried", ["e2"]), ("waiting", []), ("waiting", []), ("waiting", [])])
        self.assertEqual(self.words(self.loop(world)), ["--c", "1", "--d", "1", "--e", "1"])

    def test_a_loop_that_ends_before_the_base_has_answered_leaves_no_cure_as_tried(self):
        """Killed in the start of the base, stopped or out of its time before it: the cures were read on a card that nobody cleared, and they wait. The next call tries them again, on the card as it is then."""
        for ends in ("killed", "stopped", "out of time"):
            with self.subTest(ends), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, self.cures("a", "b", "c", a=1.06, b=1.06, c=1.06)
                hands = FakeHands(world, root=directory, **({"stop_at": "improve-r1-e2"} if ends == "stopped" else {}))
                clock, real = Clock(), hands.explore

                def explore(spec, against, workloads, name, whole=False):
                    record = {**real(spec, against, workloads, name, whole), "says": "unclear", "cells": {}, "failed": "not ready after 900 s"}
                    if ends == "killed" and "-alive" in name:
                        self.assertAllWait()  # in the file already: a power-off writes nothing on its way out
                        raise Killed(name)
                    if ends == "out of time" and name == "improve-r1-e2":
                        clock.now += 481 * 60
                    return record

                hands.explore = explore
                if ends == "killed":
                    with self.assertRaises(Killed):
                        self.loop(world, hands, clock=clock)
                else:
                    self.assertIn("seen before this step: the base once more: 2 explorations in a row failed", self.loop(world, hands, clock=clock)["runs"][0]["why"])
                self.assertAllWait()
                self.assertEqual(self.words(self.loop(world)), ["--a", "1", "--b", "1", "--c", "1"])

    def test_the_best_value_of_a_ladder_stays_its_best_when_one_that_failed_is_put_back(self):
        """The ladder begins at the value that won on a model like this one, which did not start here; the value before it was better. Put back, the first is no longer in front of the second."""
        world = World([finding("read", cure_option(1024, ladder=[1024, 2048, 4096])), finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))], {"ubatch=1024": 1.05, "ubatch=2048": 1.12})
        world.seeds = [seed({"options": {"ubatch": 2048}})]
        hands = FakeHands(world)
        self.failing(hands, lambda name: None if name in ("improve-r1-e2", "improve-r1-pair") else "not ready after 900 s")
        with self.assertRaisesRegex(improve.ImproveError, "^Forse la scheda video non risponde"):
            self.loop(world, hands)
        entry = self.doc()["rounds"][0]["plan"][0]
        self.assertEqual((entry["state"], [each["value"] for each in entry["tries"]], entry["best"]), ("waiting", [1024], 0))
        self.assertEqual(self.loop(world)["base"]["arm"]["options"].get("ubatch"), 2048)

    def test_the_first_look_at_the_base_is_on_a_workload_that_shows_a_letter_without_end(self):
        """A token for ever is a common form of a wrong computation. When it is a letter, an answer of 256 tokens is one run of pieces, in which nothing repeats: `u2` would clear such a card."""
        self.assertEqual(answers.repeated_share("a" * improve.LETTER_TOKENS), 0.0)
        for workloads, first in ((["u2", "u5"], "u5"), (["u2", "ccn"], "ccn"), (["w1", "u2"], "w1")):
            with self.subTest(workloads), tempfile.TemporaryDirectory() as directory:
                self.dir, world = directory, self.cures("a", "b")
                hands = FakeHands(world)
                looks: list = []
                hands.explore = lambda spec, against, asked, name, whole=False: looks.append((name, asked)) or {
                    "says": "unclear", "cells": {}, "stopped": None, "incomparable": [], "withheld": None, "notes": [], "failed": None if "-alive" in name else "not ready after 900 s"}
                self.loop(world, hands, workloads=workloads)
                self.assertEqual(looks[2], ("improve-r1-alive2", [first]))
                self.assertGreaterEqual(answers.repeated_share("a" * catalog.WORKLOADS[first].max_tokens), 0.0 if first == "w1" else answers.REPEAT_SHARE)

    def test_a_fault_of_the_machine_is_waited_for_and_the_step_is_made_again(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        hands, waited, real = FakeHands(world), [], None
        real = hands.explore
        faults = [launcher.LauncherError(409, "reservation_lost", "the launcher was restarted"), series.SeriesError("the card is not free")]

        def faulty(*args):
            if faults:
                raise faults.pop(0)
            return real(*args)

        hands.explore = faulty
        with mock.patch.object(improve, "_sleep", waited.append):
            doc = self.loop(world, hands)
        self.assertEqual(waited, [improve.RETRY_WAIT_S] * 2)
        self.assertEqual(self.words(doc), ["--a", "1"])
        self.assertTrue(any("reservation_lost" in text for text in self.said), self.said)

    def test_a_step_that_the_machine_went_off_with_ends_the_loop_with_the_sentence_and_is_not_made_again_or_waited_for(self):
        """A power-off is no fault of the machine that a wait mends (`MACHINE_FAULTS`): the loop does not retry the step, does not mark its cure `refused` or `tried`, and ends as a loop that a person
        stopped (`next` does not print `improve` again), with the sentence of `powerlog` in its `why`. A person who passes the flag calls `improve` again and the cure is tried."""
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        hands, waited, real = FakeHands(world), [], None
        real = hands.explore
        off = powerlog.PowerOffError("the machine went off at 2026-12-20T01:05:35+01:00 with this step under way: overgear explore improve-r1-e1 of x. Pass --after-power-off")
        faults = [off]

        def faulty(*args):
            if faults:
                raise faults.pop(0)
            return real(*args)

        hands.explore = faulty
        with mock.patch.object(improve, "_sleep", waited.append):
            doc = self.loop(world, hands)
            self.assertEqual(waited, [])
            run = doc["runs"][0]
            self.assertEqual((run["stopped"], run["finished"]), (True, False))
            self.assertIn("the machine went off at 2026-12-20T01:05:35", run["why"])
            self.assertEqual([(entry["state"], entry["tries"]) for entry in doc["rounds"][0]["plan"]], [("waiting", [])])
            self.assertTrue(any("improve ended: the machine went off" in text for text in self.said), self.said)
            doc = self.loop(world, hands)  # a person let the step go
        self.assertEqual(self.words(doc), ["--a", "1"])

    def test_what_only_a_restart_of_the_pc_mends_ends_the_loop_at_once_and_is_no_stop(self):
        """A clock limit that is missing, and a card that does not answer: no wait and no flag of a person helps, and the user's restart is the whole cure, so the run ends as one that its budget ended (`next` prints
        `improve` again) with the sentence that asks him for it. As `stopped` it left the campaign complete after he had done it."""
        lacking = "Il limite di 2500 MHz della scheda video, messo contro gli spegnimenti, non è attivo (adesso: nessun limite). Riavvia il PC."
        for fault, sentence in ((powerlog.LimitsError(lacking), lacking), (launcher.LauncherError(503, "card_stuck", CARD_STUCK), CARD_STUCK)):
            with self.subTest(fault=type(fault).__name__), tempfile.TemporaryDirectory() as self.dir:
                world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
                hands, faults = FakeHands(world), [fault]
                real = hands.explore

                def faulty(*args):
                    if faults:
                        raise faults.pop()
                    return real(*args)

                hands.explore = faulty
                with mock.patch.object(improve, "_sleep", side_effect=AssertionError("it was waited for")):
                    doc = self.loop(world, hands)
                run = doc["runs"][0]
                self.assertEqual((run["finished"], run["stopped"], run["why"]), (False, False, sentence))
                self.assertEqual([(entry["state"], entry["tries"]) for entry in doc["rounds"][0]["plan"]], [("waiting", [])])
                self.assertIn("## Why it stopped\n\n%s\n" % sentence, self.text())
                self.assertEqual(self.words(self.loop(world, hands)), ["--a", "1"])  # after the restart

    def test_a_fault_that_stays_stops_the_loop_at_the_step(self):
        world = World([finding("a", cure_arm("--a", "1"))], {})
        hands = FakeHands(world)
        hands.explore = mock.Mock(side_effect=launcher.LauncherError(503, "gpu_stuck", "stuck"))
        with mock.patch.object(improve, "_sleep"), self.assertRaisesRegex(launcher.LauncherError, "gpu_stuck"):
            self.loop(world, hands)
        self.assertEqual(hands.explore.call_count, 1 + improve.RETRIES)
        self.assertIsNone(self.doc()["runs"][0]["ended"])

    def test_an_engine_that_an_update_broke_ends_the_run_at_any_step_and_the_next_call_goes_on(self):
        """The fault is no cure's: none is refused, the loop is not finished, and what the run had done stays."""
        sentence = "Il motore di x non parte dopo l'aggiornamento: manca la libreria libvulkan.so.1."
        opening = ("lacks_steps", "measure_steps")  # of an adopted start with experts in the RAM, before its round is there
        for step in (*opening, "profile", "against", "pair", "check", "explore", "judge", "prove"):
            with self.subTest(step), tempfile.TemporaryDirectory() as self.dir:
                world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
                world.steps = STEPS
                hands = FakeHands(world)
                setattr(hands, step, mock.Mock(side_effect=arms.EngineBroken(sentence)))
                with mock.patch.object(improve, "_sleep"):
                    doc = self.loop(world, hands, origin=ADOPTED)
                run, rounds = doc["runs"][0], doc["rounds"]
                self.assertEqual((run["why"], run["finished"], run["stopped"], [round_["ended"] for round_ in rounds]), (sentence, False, False, [] if step in opening else [None]))
                self.assertTrue(all(entry["state"] != "refused" for round_ in rounds for entry in round_["plan"] or []), rounds)
                doc = self.loop(world)  # the engine is mended
                self.assertEqual((self.words(doc), len(doc["runs"])), (["--a", "1"], 2))

    def test_an_engine_that_never_stays_the_same_stops_the_loop(self):
        world = World([finding("a", cure_arm("--a", "1"))], {})
        hands, count = FakeHands(world), iter(range(1000))
        hands.identity = lambda spec: {"binary": "b%d" % next(count), "launch": "l"}
        doc = self.loop(world, hands)
        self.assertEqual((len(doc["rounds"]), doc["runs"][0]["finished"]), (3, False))
        self.assertIn("changed in 3 rounds in a row", doc["runs"][0]["why"])

    def test_an_exploration_whose_word_was_withheld_is_not_a_cure_that_was_tried(self):
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        world.withheld = 1
        doc = self.loop(world)
        self.assertEqual([entry["tries"][0]["says"] for round_ in doc["rounds"][:2] for entry in round_["plan"]], ["unclear", "better"])
        self.assertEqual(self.words(doc), ["--a", "1"])


    def test_an_exploration_that_found_the_engine_far_from_its_bases_is_a_cure_that_was_tried(self):
        """Unlike a word that the machine withheld, which the next round asks for again: the same binary would be far again (`overgear.same`)."""
        world = World(settled([finding("a", cure_arm("--a", "1"))]), {"--a": 1.06})
        world.far = 1
        doc = self.loop(world)
        self.assertEqual([(entry["tries"][0]["says"], entry["state"], entry["unjudged"]) for round_ in doc["rounds"] for entry in round_["plan"]], [("unclear", "tried", False)])
        self.assertEqual(self.words(doc), [])


CHUNK = cure_arm("--chunk", "2048", ladder={"flag": "--chunk", "values": ["2048", "4096"]}, what="read the prompt in larger chunks")
READ_PART = {"part": "read launches", "view": "read", "ms": 80.0, "floor_ms": None, "room_ms": None, "room_share": None, "bound": False, "error": None}


class ReadingHands(FakeHands):
    """Hands whose series and explorations say what the test says: `says` for the series (`{cell: word}`, a reading's cell `<workload>.read` among them) and `cells` for the explorations."""

    def __init__(self, world: World, verdicts: dict | None = None, cells: dict | None = None, **kwargs):
        super().__init__(world, **kwargs)
        self.verdicts, self.cells, self.explored = verdicts or {}, cells or {}, []

    def explore(self, spec, against, workloads, name):
        self.explored.append(list(workloads))
        record = {"says": "unclear", "cells": {key: {"says": says, "median": 100.0 * (1 + change), "base_median": 100.0, "vs_base": change} for key, (says, change) in self.cells.items()},
                  "failed": None, "incomparable": [], "withheld": None, "notes": []}
        said = {cell["says"] for cell in record["cells"].values()}
        record["says"] = "better" if "better" in said and "worse" not in said else "worse" if "worse" in said and "better" not in said else "unclear"
        return self._once(name, lambda: record)

    def judge(self, base, new, sid, workloads):
        return self._once(sid, lambda: {"verdicts": dict(self.verdicts), "change_pct": {key: {"faster": 12.0, "slower": -8.0}.get(word, 0.0) for key, word in self.verdicts.items()}})


class ReadingTest(LoopBase):
    """The reading of a prompt in the loop: what was there already for a cure of the reading, and what it needed."""

    def parts(self, *more: dict) -> tuple:
        return (READ_PART, *more)

    def test_an_exploration_of_a_cure_of_the_reading_has_the_cold_reads_of_the_workloads_that_read_them(self):
        world = World([finding("read-chunk", CHUNK, part="read launches")], {}, parts=self.parts())
        hands = ReadingHands(world, cells={"u2": ("unclear", 0.0), "ccn": ("unclear", 0.0), "ccn.read": ("better", 0.30)})
        doc = self.loop(world, hands, workloads=["u2", "u5", "ccn", "w4"])
        self.assertEqual(hands.explored[0], ["u2", "u5", "ccn"])  # the long prompt is the series': ccn reads cold too
        self.assertEqual(doc["rounds"][0]["plan"][0]["tries"][0]["says"], "better")
        self.assertIn("ccn.read +30.0 % (better)", self.text())  # the cell of the reading is in the table of what was tried
        hands = ReadingHands(World([finding("read-chunk", CHUNK, part="read launches")], {}, parts=self.parts()))
        with tempfile.TemporaryDirectory() as directory:
            self.dir = directory
            self.loop(hands.world, hands, workloads=["u2", "u5", "w4"])
        self.assertEqual(hands.explored[0], ["u2", "u5", "w4"])  # no other workload reads a prompt that is long enough to be timed: the long prompt is explored

    def test_a_cure_of_the_reading_is_refused_when_no_workload_of_the_loop_reads_a_prompt_cold(self):
        world = World([finding("read-chunk", CHUNK, part="read launches")], {}, parts=self.parts())
        hands = ReadingHands(world)
        doc = self.loop(world, hands, workloads=["u2", "u5"])
        entry = doc["rounds"][0]["plan"][0]
        self.assertEqual((entry["state"], entry["tries"], hands.explored), ("refused", [], []))
        self.assertEqual(entry["reading"], True)
        self.assertIn("no workload of the loop reads a prompt cold", entry["why"])
        self.assertIn("`cc` or `ccn`", entry["why"])
        self.assertIn("no workload of the loop reads a prompt cold", self.text())

    def test_a_cure_that_a_part_of_a_step_asks_for_too_is_tried_whatever_the_workloads(self):
        decode = {"part": "trunk", "view": "timers", "ms": 18.0, "floor_ms": 8.0, "room_ms": 10.0, "room_share": 0.5, "bound": False, "error": None}
        world = World([finding("read-chunk", CHUNK, part="read launches"), finding("trunk-wait", CHUNK, part="trunk")], {}, parts=self.parts(decode))
        hands = ReadingHands(world, cells={"u2": ("better", 0.05)})
        doc = self.loop(world, hands, workloads=["u2", "u5"])
        entry = doc["rounds"][0]["plan"][0]
        self.assertEqual((entry["findings"], entry["reading"], entry["state"]), (["trunk-wait", "read-chunk"], False, "tried"))  # the step's part has more of its own time as room: it comes first
        self.assertTrue(entry["tries"] and hands.explored)

    def test_a_ladder_of_the_reading_that_is_left_the_arm_of_a_cure_of_a_step_is_tried_whatever_the_workloads(self):
        """A recipe calls the first value slower, and what is left of the ladder is what a part of a step asks for by itself: the one entry of both is no cure of the reading alone."""
        reading = {**READ_PART, "floor_ms": 20.0, "room_ms": 60.0, "room_share": 0.75}
        decode = {"part": "trunk", "view": "timers", "ms": 18.0, "floor_ms": 9.0, "room_ms": 9.0, "room_share": 0.5, "bound": False, "error": None}
        world = World([finding("read-chunk", CHUNK, part="read launches"), finding("trunk-wait", cure_arm("--chunk", "4096"), part="trunk")], {}, parts=(reading, decode))
        world.lost = [loss({"extra_args": ["--chunk", "2048"]})]
        hands = ReadingHands(world, cells={"u2": ("better", 0.05)})
        doc = self.loop(world, hands, workloads=["u2", "u5"])
        self.assertEqual([(entry["id"], entry["findings"], entry["reading"], entry["state"], [each["value"] for each in entry["tries"]]) for entry in doc["rounds"][0]["plan"]],
                         [("arm --chunk 2048/4096", ["read-chunk", "trunk-wait"], False, "tried", ["4096"])])

    def test_a_part_of_the_reading_and_a_part_of_a_step_are_ranked_by_the_share_of_their_own_time(self):
        decode = {"part": "trunk", "view": "timers", "ms": 20.0, "floor_ms": 10.0, "room_ms": 10.0, "room_share": 0.5, "bound": False, "error": None}
        reading = {"part": "read experts", "view": "read", "ms": 800.0, "floor_ms": 500.0, "room_ms": 300.0, "room_share": 0.375, "bound": False, "error": None}
        world = World([finding("read-experts", cure_arm("--a", "1"), part="read experts"), finding("trunk", cure_arm("--b", "1"), part="trunk")], {}, parts=(reading, decode))
        doc = self.loop(world, ReadingHands(world), workloads=["u2", "u5", "ccn"])
        self.assertEqual([entry["id"] for entry in doc["rounds"][0]["plan"]], ["arm --b 1", "arm --a 1"])  # 300 ms of a chunk are more than 10 of a step, and less of the time that they are of

    def test_a_reading_that_is_faster_and_a_decode_that_is_slower_is_no_winner_and_so_is_the_other_way_round(self):
        for verdicts, outcome in (({"u2": "slower", "u5": "none", "ccn": "none", "ccn.read": "faster"}, "mixed"), ({"u2": "faster", "u5": "none", "ccn": "none", "ccn.read": "slower"}, "mixed"),
                                  ({"u2": "none", "u5": "none", "ccn": "none", "ccn.read": "slower"}, "slower")):
            with tempfile.TemporaryDirectory() as directory:
                self.dir = directory
                world = World([finding("read-chunk", CHUNK, part="read launches")], {}, parts=self.parts())
                doc = self.loop(world, ReadingHands(world, verdicts=verdicts, cells={"ccn.read": ("better", 0.3)}))
            judged = doc["rounds"][0]["series"][0]
            self.assertEqual((judged["outcome"], doc["rounds"][0]["winner"], doc["base"]["from"]), (outcome, None, "the arm of the test"), verdicts)

    def test_a_reading_that_is_faster_and_nothing_slower_is_the_next_base(self):
        verdicts = {"u2": "none", "u5": "none", "ccn": "none", "ccn.read": "faster", "w4.read": "not evaluated (the driver paused the read)"}
        world = World([finding("read-chunk", CHUNK, part="read launches")], {}, parts=self.parts())
        doc = self.loop(world, ReadingHands(world, verdicts=verdicts, cells={"ccn.read": ("better", 0.3)}))
        judged = doc["rounds"][0]["series"][0]
        self.assertEqual((judged["outcome"], doc["rounds"][0]["winner"]["sid"]), ("faster", "improve-r1-best"))  # a read cell that was not evaluated decides nothing
        self.assertIn("ccn.read faster", self.text())

    def test_an_exploration_that_reads_faster_and_decodes_slower_is_not_better(self):
        world = World([finding("read-chunk", CHUNK, part="read launches")], {}, parts=self.parts())
        hands = ReadingHands(world, cells={"u2": ("worse", -0.06), "ccn.read": ("better", 0.30)})
        doc = self.loop(world, hands)
        self.assertEqual((doc["rounds"][0]["plan"][0]["tries"][0]["says"], doc["rounds"][0]["plan"][0]["best"], doc["rounds"][0]["series"]), ("unclear", None, []))  # a mixed exploration is not a gain

    def test_what_a_try_gave_counts_the_cell_of_the_reading_as_one_of_the_workloads(self):
        record = {"cells": {"u2": {"vs_base": 0.0}, "ccn": {"vs_base": 0.02}, "ccn.read": {"vs_base": 0.34}}}
        self.assertAlmostEqual(improve._gain(record), 0.12, places=6)
        self.assertEqual(improve._gain({"cells": {"ccn.read": {"vs_base": None}}}), 0.0)

    def test_the_goal_of_a_code_job_for_a_part_of_the_reading_speaks_of_a_chunk_and_its_floor(self):
        part = {"part": "read experts", "view": "read", "ms": 335.8, "floor_ms": 17.5, "room_ms": 318.3, "room_share": 0.4, "bound": False, "error": None}
        world = World([finding("read-card-arithmetic", PATCH, part="read experts", says="The experts do 10.7 TFLOP/s at most.")], {}, parts=(part,))
        self.loop(world, ReadingHands(world))
        goal = world.jobs[0][1]
        self.assertIn("The part `read experts` takes 335.8 ms of a prompt chunk", goal)
        self.assertNotIn("decode step", goal)
        self.assertIn("318.3 ms", goal)


class CodeJobTest(LoopBase):
    """A cure that needs new code is a code job with the finding's figures in its goal; the loop says it and goes on."""

    def test_a_finding_whose_cures_are_all_patch_makes_a_job_with_its_figures(self):
        world = World([finding("card-kernels", PATCH, part="card kernels", says="The kernels read 573 GB/s of 770: 1.2 ms a step are over their floor.")], {},
                      parts=({"part": "card kernels", "ms": 8.0, "floor_ms": 5.0, "room_ms": 3.0, "bound": False, "error": None},))
        doc = self.loop(world)
        self.assertEqual(len(world.jobs), 1)
        label, goal = world.jobs[0]
        self.assertEqual(label, "improve-slug-card-kernels-r1")
        for words in ("573 GB/s of 770", "8 ms", "5 ms", "Write a faster kernel", "improve_card_kernels"):
            self.assertIn(words, goal)
        self.assertEqual(doc["rounds"][0]["plan"][0]["job"], "c1")
        self.assertIn("c1", self.text())
        self.assertTrue(any("c1" in text for text in self.said), self.said)
        self.assertNotIn("improve-r1-pair", world.ran)  # no arm: no base is measured for it
        self.assertTrue(doc["runs"][0]["finished"])

    def test_a_kernels_cure_asks_for_a_faster_kernel(self):
        words = "the check fails when no shape takes 3 % less time"
        for cure, asked in (({**PATCH, "faster": True}, True), (PATCH, False)):
            with self.subTest(asked=asked), tempfile.TemporaryDirectory() as self.dir:
                world = World([finding("card-kernels", cure, part="card kernels")], {})
                hands = FakeHands(world)
                hands.code_job = mock.Mock(side_effect=hands.code_job)
                self.loop(world, hands)
                self.assertIs(hands.code_job.call_args.args[4], asked)
                self.assertEqual(words in world.jobs[0][1], asked)
        table = {each["id"]: each["cures"] for each in findings.load_table(ENGINE)["findings"]}
        asking = {name for name, cures in table.items() if any(cure.get("faster") for cure in cures)}
        self.assertEqual(asking, {"card-kernels", "card-other-kernels", "read-card-arithmetic", "read-other-kernels"})  # a launch that is saved is no faster kernel

    def test_the_patch_waits_until_the_findings_other_cures_were_tried_and_did_not_help(self):
        launches = finding("launches", cure_arm("--graph", "1"), PATCH, part="card launches")
        self.assertEqual(len(self.run_jobs(World([launches], {}))), 1)
        with tempfile.TemporaryDirectory() as directory:
            self.dir = directory
            self.assertEqual(self.run_jobs(World(lambda words: [] if "--graph" in words else [launches], {"--graph": 1.08})), [])  # the switch did it: the finding is gone

    def test_the_patch_waits_for_a_cure_that_the_limit_of_the_round_left(self):
        world = World([finding("launches", *(cure_arm("--x%d" % number, "1") for number in range(7)), PATCH, part="card launches")], {})
        self.loop(world)
        self.assertEqual([label for label, _ in world.jobs], ["improve-slug-launches-r2"])

    def test_the_patch_waits_for_a_cure_that_the_machine_kept_from_a_word(self):
        """The repository has a patch for the finding, and its exploration had no word: the job to write those kernels was made in the same round, and the patch was tried again in the next one."""
        world = World([finding("isa", PORT, PATCH)], {})
        world.loud = {"improve-r1-e1"}
        self.loop(world)
        self.assertEqual([label for label, _ in world.jobs], ["improve-slug-isa-r2"])

    def test_the_patch_waits_for_a_cure_that_the_machine_could_not_try_now(self):
        world = World([finding("head", MAKE, USE, PATCH, part="drafts")], {})
        hands = FakeHands(world)
        hands.make = mock.Mock(side_effect=[improve.Refused("the launcher does not answer", again=True), {"draft_vocab": "/made/list.txt"}])
        self.loop(world, hands)
        self.assertEqual([label for label, _ in world.jobs], ["improve-slug-head-r2"])

    def test_the_last_round_of_a_run_leaves_no_job_to_a_round_that_does_not_come(self):
        """Two rounds without a winner end the run as finished and nothing offers the loop again: a cure that the machine kept from a word in both of them, or that was better in the second and that its series found no
        difference in, took the job of its finding with it."""
        def loud() -> tuple:
            world = World([finding("isa", PORT, PATCH)], {})
            world.loud = {"improve-r1-e1", "improve-r2-e1"}
            return world, FakeHands(world)

        def refused() -> tuple:
            world = World([finding("head", MAKE, USE, PATCH, part="drafts")], {})
            hands = FakeHands(world)
            hands.make = mock.Mock(side_effect=improve.Refused("the launcher does not answer", again=True))
            return world, hands

        def no_room() -> tuple:
            world = World([finding("read", cure_option(1024, ladder=[1024, 2048]), PATCH)], {"ubatch=1024": 1.05}, series_gains={"ubatch=1024": 1.0})
            hands = FakeHands(world)

            def explore_(spec, *args):
                if spec.options.get("ubatch") == 2048:
                    raise improve.Refused("the memory left cannot hold it", again=True)
                return FakeHands.explore(hands, spec, *args)

            hands.explore = explore_
            return world, hands

        def better() -> tuple:
            world = World([finding("f%d" % number, cure_arm("--x%d" % number, "1")) for number in range(6)] + [finding("launches", cure_arm("--graph", "1"), PATCH, part="card launches")], {"--graph": 1.05},
                          series_gains={"--graph": 1.0})
            return world, FakeHands(world)

        for made, job in ((loud, "isa"), (refused, "head"), (no_room, "read"), (better, "launches")):
            with self.subTest(made.__name__), tempfile.TemporaryDirectory() as directory:
                self.dir, (world, hands) = directory, made()
                doc = self.loop(world, hands)
                self.assertEqual((len(doc["rounds"]), doc["runs"][0]["finished"], [label for label, _ in world.jobs]), (2, True, ["improve-slug-%s-r2" % job]))
                self.loop(world, hands)
                self.assertEqual(len(world.jobs), 1)  # the next call tries the cure again, and the job is there

    def test_a_cure_that_was_never_tried_holds_the_job_back_in_the_last_round_too(self):
        """The limit of six in both rounds leaves the finding a cure that costs an arm, and IMPROVE.md names it with the patch among those that were never tried."""
        world = World([finding("launches", *(cure_arm("--x%d" % number, "1") for number in range(13)), PATCH, part="card launches")], {})
        doc = self.loop(world)
        self.assertEqual((world.jobs, doc["runs"][0]["finished"]), ([], True))
        self.assertIn("2 cures were never tried: `arm --x12 1`, `patch launches`", self.text())

    def run_jobs(self, world: World) -> list:
        self.loop(world)
        return world.jobs

    def test_a_patch_for_another_engine_is_named_in_the_goal_of_the_one_job(self):
        world = World([finding("launches", FOREIGN, PATCH, part="card launches")], {})
        self.loop(world)
        self.assertEqual(len(world.jobs), 1)
        self.assertIn(FOREIGN["patch"], world.jobs[0][1])
        self.assertIn("another engine", world.jobs[0][1])

    def test_the_goal_of_a_kernel_job_names_the_bench_when_the_engine_has_a_recipe_for_it(self):
        world = World([finding("launches", PATCH, part="card launches")], {})
        self.loop(world)
        goal = world.jobs[0][1]
        for words in ("A kernel can be timed alone", "The kernel bench", "double precision", "no speed of the engine", "shapes of this part"):
            self.assertIn(words, " ".join(goal.split()))
        self.assertLess(goal.index("improve_launches"), goal.index("A kernel can be timed alone"))

    def test_the_goal_of_an_engine_with_no_recipe_says_nothing_of_a_bench(self):
        world = World([finding("launches", PATCH, part="card launches")], {})
        self.loop(world, base=arm(engine="strata-q4"))
        self.assertEqual(len(world.jobs), 1)
        self.assertNotIn("bench", world.jobs[0][1].lower())

    def test_a_part_at_its_floor_gets_no_kernel_job(self):
        world = World([finding("card-kernels", PATCH, part="card kernels")], {}, parts=({"part": "card kernels", "ms": 5.2, "floor_ms": 5.0, "room_ms": 0.2, "bound": True, "error": None},))
        self.loop(world)
        self.assertEqual(world.jobs, [])
        self.assertIn("within 15 % of its floor", self.text())

    def test_an_entry_that_was_compared_with_its_own_floor_gets_its_job_in_a_part_at_its_floor(self):
        """One slow product among many that keep the bound: the sum is near its floor, and the entry is not."""
        world = World([{**finding("product-entry", PATCH, part="card kernels"), "own_floor": True}], {},
                      parts=({"part": "card kernels", "ms": 5.2, "floor_ms": 5.0, "room_ms": 0.2, "bound": True, "error": None},))
        self.loop(world)
        self.assertEqual(len(world.jobs), 1)

    def test_two_findings_of_one_rule_are_one_job_with_the_figures_of_both(self):
        world = World([finding("card-kernels", PATCH, part="card kernels", says="The first kernels read 462 GB/s."), finding("card-kernels", {**PATCH, "what": "write the other kernel"}, part="card kernels", says="The others read 500 GB/s.")], {})
        self.loop(world)
        self.assertEqual(len(world.jobs), 1)
        for words in ("462 GB/s", "500 GB/s", "Write a faster kernel", "write the other kernel"):
            self.assertIn(words, world.jobs[0][1])

    def test_a_job_is_made_once_whatever_the_engine_under_the_loop(self):
        """Its tree is the pin and the patches of the repository, not the engine that the loop happens to run: a second one would be the same job."""
        world = World([finding("card-kernels", PATCH, part="card kernels")], {})
        self.loop(world)
        world.binary = "b2"
        self.loop(world)
        self.assertEqual(len(world.jobs), 1)


class UpstreamTest(LoopBase):
    """What the engine's upstream merged after the pin is asked once a finding's own cures gave nothing."""

    ASK = {"kind": "upstream", "about": "MUL_MAT", "what": "measure the merged changes of the engine's source that name MUL_MAT"}
    LABEL = "improve-slug-read-trial-upstream-11111111"

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(trees, "pin", side_effect=lambda family: self.pin * 40)
        patch.start()
        self.addCleanup(patch.stop)
        self.pin = "1"

    def found(self) -> dict:
        return finding("read-trial", cure_option(1024, ladder=[1024, 2048]), self.ASK, part="read prompt")

    def test_the_upstream_is_asked_once_the_other_cures_gave_nothing(self):
        world = World([self.found()], {})
        doc = self.loop(world)
        self.assertEqual(world.jobs, [(self.LABEL, "MUL_MAT")])
        entry = doc["rounds"][0]["plan"][-1]
        self.assertEqual((entry["id"], entry["key"], entry["state"], entry["job"]), ("upstream MUL_MAT at 11111111", "upstream MUL_MAT", "job", "b1"))
        self.assertTrue(doc["runs"][0]["finished"])
        self.assertEqual({round_["table"] for round_ in doc["rounds"]}, {findings.digest(ENGINE)})
        self.assertIn("| batch b1 | - | `scripts/overgear batch show b1` |", self.text())
        self.loop(world)  # on the same pin it is not asked again
        self.assertEqual(len(world.jobs), 1)
        self.pin = "2"
        self.loop(world)
        self.assertEqual(world.jobs[1:], [(self.LABEL.replace("1", "2"), "MUL_MAT")])

    def test_it_waits_for_a_value_that_waits_and_for_one_that_was_better(self):
        world = World([self.found()], {})
        world.loud = {"improve-r1-e1"}  # the machine kept that value from a word: a later round tries it again
        self.assertEqual([entry["state"] for entry in self.loop(world)["rounds"][0]["plan"]], ["tried", "waiting"])
        self.assertEqual([name for name in world.ran if name.startswith(("job", "improve-r2-e"))][-1], "job " + self.LABEL)
        with tempfile.TemporaryDirectory() as self.dir:
            world = World(lambda words: [] if "ubatch=1024" in words else [self.found()], {"ubatch=1024": 1.08})
            self.loop(world)
            self.assertEqual(world.jobs, [])

    def test_no_merged_change_is_a_refused_cure(self):
        world = World([self.found()], {})
        hands = FakeHands(world)
        hands.upstream_jobs = mock.Mock(side_effect=improve.Refused("no merged change of llama after 11111111 names MUL_MAT"))
        doc = self.loop(world, hands)
        entry = doc["rounds"][0]["plan"][-1]
        self.assertEqual((entry["state"], entry["why"]), ("refused", "no merged change of llama after 11111111 names MUL_MAT"))
        self.assertEqual(hands.upstream_jobs.call_count, 1)

    def test_a_mirror_that_cannot_be_fetched_leaves_the_cure_waiting(self):
        world = World([self.found()], {})
        hands = FakeHands(world)
        hands.upstream_jobs = mock.Mock(side_effect=improve.Refused("the upstream cannot be read now: no network", again=True))
        doc = self.loop(world, hands)
        self.assertEqual({round_["plan"][-1]["state"] for round_ in doc["rounds"]}, {"waiting"})
        self.assertIn("no network", " ".join(doc["rounds"][-1]["notes"]))
        self.loop(world)
        self.assertEqual(world.jobs, [(self.LABEL, "MUL_MAT")])


class TextTest(LoopBase):
    """IMPROVE.md tells the user what was slow, its floor, what was tried, what it gave and why it stopped."""

    def test_every_round_is_told(self):
        world = World(settled([finding("experts", cure_arm("--elastic", "1", what="lend the context's memory"), says="30 % of a step is the card waiting for the CPU's experts.")]), {"--elastic": 1.10},
                      parts=({"part": "trunk", "ms": 18.0, "floor_ms": 8.0, "room_ms": 10.0, "bound": False, "error": None}, {"part": "head", "ms": 1.0, "floor_ms": 2.0, "room_ms": None, "bound": False, "error": "the figures cannot be right"}))
        self.loop(world)
        text = self.text()
        for words in ("# What was tried to make slug faster", "## Round 1", "30 % of a step is the card waiting", "| trunk | 18", "lend the context's memory", "`--elastic 1`", "better", "+10.0 %", "improve-r1-best", "faster",
                      "the figures cannot be right", "Why it stopped", "An exploration is one arm and no verdict"):
            self.assertIn(words, text)

    def test_a_ladder_is_told_by_the_value_that_was_kept(self):
        world = World(settled([finding("few", cure_arm("--min-p", "0.3", ladder={"flag": "--min-p", "values": ["0.3", "0.5"]}))]), {"--min-p 0.3": 1.04, "--min-p 0.5": 1.07})
        self.loop(world)
        self.assertIn("- `--min-p 0.5` (series `improve-r1-best`:", self.text())
        self.assertIn("judged `--min-p 0.5`:", self.text())
        self.assertNotIn("--min-p 0.3/", self.text())

    def test_the_text_is_written_after_every_step(self):
        world = World([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))], {"--a": 1.06})
        with self.assertRaises(Killed):
            self.loop(world, FakeHands(world, die=4))
        self.assertIn("`--a 1`", self.text())
        self.assertIn("It is still running", self.text())


class ArgumentsTest(unittest.TestCase):
    def test_a_flag_that_the_arm_has_takes_the_new_value_and_the_others_stay(self):
        spec = arm(config_patch={SECTION: {"extra_args": ["--promote", "8", "--min-p", "0.3", "--on"], "spec": 4}})
        found = improve.with_args(spec, ["--min-p", "0.5", "--elastic", "1"])
        self.assertEqual(found.config_patch, {SECTION: {"extra_args": ["--promote", "8", "--on", "--min-p", "0.5", "--elastic", "1"], "spec": 4}})
        self.assertEqual(args_of(spec), ["--promote", "8", "--min-p", "0.3", "--on"])  # the base is not changed

    def test_llama_engines_have_the_words_in_their_own_section(self):
        found = improve.with_args(arm(engine="llama-vulkan"), ["--flag", "-1"])
        self.assertEqual(found.config_patch, {"llama": {"llama-vulkan": {"extra_args": ["--flag", "-1"]}}})

    def test_the_words_are_read_as_flags_with_their_values(self):
        self.assertEqual(improve.flag_pairs(["--a", "-1", "--b", "--c", "x"]), [("--a", ("-1",)), ("--b", ()), ("--c", ("x",))])

    def test_the_key_of_a_cure_has_no_value_in_it(self):
        self.assertEqual(improve.cure_key(cure_arm("--elastic", "1", "--kv-init", "32768")), "arm --elastic --kv-init")
        self.assertEqual(improve.cure_key(MAKE), "make draft_vocab")
        self.assertEqual(improve.cure_key(PORT), "port 0002-avx512.patch")


# ------------------------------------------------------------------ the real hands

def record_of(made: dict, spec: arms.ArmSpec) -> dict:
    """The made-up `arm.json` with every other key that the real one has, as an arm begins it: the result of a series reads them all."""
    started = arms._new_result(spec, {}, [], {}, None, False)
    return {**started, **made, "quiet_before": {"ok": True, "why": [], "load1": 0.1}}


class HandsBase(PhasesBase):
    """The real hands on a campaign whose phases are closed up to the confirm, over a stand-in for `arms.run_arm`: the speed of an arm is `SPEEDS` times the gain of each word that its engine
    gets (`gains`), and its record says the launch that the arm would make and the machine that it ran on, so that a series of it is found again. By the order in which the arms run, from 1: those of `loud` did not
    have the machine to themselves, those of `away` were not all on a card that had room for them, and before those of `vram` ({number: MiB}) the VRAM that other programs hold changes to that."""

    SPEEDS = {"u2": 80.0, "w2": 100.0}
    RULES = {"runs": 3, "warmup": 0, "w4_runs": 1}

    def setUp(self):
        super().setUp()
        self.c.start_phase("intake")
        fsio.write_json(os.path.join(self.c.dir, "intake.json"), {"slug": "t1", "context": CONTEXT, "choice": "llama-vulkan", "model": {"id": self.model_id, "arch": "llama", "path": self.model, "layers": 2, "moe": False, "mtp": False},
                                                                  "engines": {"llama-vulkan": {"config": {"max_context": CONTEXT}}}})
        self.c.decide("intake", "ok")
        for phase in campaign.PHASES[1:-1]:
            self.c.skip(phase, "test")
        self.gains: dict = {}
        self.ran: list = []
        self.loud: tuple = ()
        self.away: tuple = ()
        self.vram: dict = {}
        self.die_at: int | None = None
        self.start(arms, "run_arm", side_effect=self.fake_run_arm)
        for name, value in fast.IMPROVE.items():
            self.start(improve, name, new=value)
        self.build_of = self.start(cookbook, "build_of", return_value=None)  # not the user's engine
        self.workloads = ["u2", "w2"]
        self.hands = self.new_hands()
        self.base = arms.ArmSpec(name="start", model_id=self.model_id, engine="llama-vulkan", options={"max_context": CONTEXT}, extra_argv=[], env={}, workloads=["u2"])

    def start(self, target, name: str, **options) -> mock.Mock:
        patch = mock.patch.object(target, name, **options)
        self.addCleanup(patch.stop)
        return patch.start()

    def new_hands(self) -> improve.Hands:
        return improve.Hands(self.c, self.cfg, self.workloads, root=self.root, note=self.notes.append, rules=self.RULES, repo=self.work)

    def fake_run_arm(self, spec, out_dir, rules_given, config, root="/", note=print, invariants=None, stop=None, **kwargs):
        self.ran.append(spec.name)
        if len(self.ran) in self.vram:
            self.others_hold(self.vram[len(self.ran)])
        if self.die_at == len(self.ran):
            raise Killed(spec.name)
        start = adopt._plan_start(spec, config, root, self.c.state["invariants"])
        words = improve.engine_args(spec)
        gain = 1.0
        for word, factor in self.gains.items():
            gain *= factor if word in words else 1.0
        planned = collections.Counter(request.workload for request in catalog.plan_requests(spec.workloads, rules_given["runs"], rules_given["warmup"], rules_given["w4_runs"]))
        arm_ = record_of(made_up(spec.name, {name: around(self.SPEEDS[name] * gain, 0.2, count) for name, count in planned.items()}, model_id=spec.model_id, options=start["options"], engine=spec.engine,
                                 config_patch=spec.config_patch, variant=spec.variant, argv=start["argv"], env_set=start["env_set"], binary_sha256=start["binary_sha256"], server_sha256=start["server_sha256"]), spec)
        arm_["requests"], arm_["stopped"] = sent(arm_["requests"], stop)
        directory = os.path.join(out_dir, spec.name)
        os.makedirs(directory, exist_ok=True)
        arm_["machine_state"], arm_["vram_before"] = arms.gate.machine_state(root), arms.gate.card(root)["vram_used"]
        if len(self.ran) in self.loud:
            arm_["quiet_before"] = {"ok": False, "why": ["CPU 7.00 cores (limit 1)"]}
        if len(self.ran) in self.away:
            arm_["engine_memory"] = OFF_CARD
        fsio.write_json(os.path.join(directory, "arm.json"), arm_)
        return arm_

    def others_hold(self, mib: int) -> None:
        """The desktop, or another program, came onto the card or left it: with no engine on it, this many MiB of its VRAM are in use."""
        self.write_vram(mib * arms.gate.MIB)

    def limit_clocks(self, card_mhz: int, cpu_mhz: float) -> None:
        """The levers `clock=` and `cpu=` of `scripts/gpu-stability.sh`, as the kernel says them."""
        self.put("sys/class/drm/card1/device/pp_od_clk_voltage", "OD_SCLK:\n0: 500Mhz\n1: %dMhz\nOD_MCLK:\n0: 97Mhz\n1: 1250MHz\n" % card_mhz)
        self.put("sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "%d\n" % (cpu_mhz * 1000))

    def change_arm(self, sid: str, name: str, change) -> None:
        """Write the record of an arm again after `change(record)`."""
        path = os.path.join(self.c.dir, "series", sid, "arms", name, "arm.json")
        with open(path, encoding="utf-8") as stream:
            record = json.load(stream)
        change(record)
        fsio.write_json(path, record)


class SeriesHandsTest(HandsBase):
    def test_a_pair_of_the_base_is_a_sweep_that_judges_nothing_and_is_found_again(self):
        self.assertIsNone(self.hands.against(self.base, ["u2"]))
        self.assertEqual(self.hands.pair(self.base, "improve-r1-pair", ["u2"]), "improve-r1-pair/base1")
        self.assertEqual(self.ran, ["base1", "base2"])
        self.assertEqual(self.hands.against(self.base, ["u2"]), "improve-r1-pair/base1")
        self.assertIsNone(self.hands.against(self.base, ["u2", "w2"]))  # its arms have no figure of w2
        self.assertIsNone(self.hands.against(improve.with_args(self.base, ["--other"]), ["u2"]))
        self.assertIsNone(self.hands.against(dataclasses.replace(self.base, sampled=True), ["u2"]))  # the same launch, other requests
        self.assertEqual(self.ran, ["base1", "base2"])

    def test_one_arm_alone_is_no_base_because_nothing_says_how_far_apart_two_runs_are(self):
        self.hands._series("alone", "sweep", [dataclasses.replace(self.base, name="only", workloads=["u2"])], [], self.RULES)
        self.assertIsNone(self.hands.against(self.base, ["u2"]))

    def test_the_newest_series_of_the_start_is_the_one(self):
        self.hands.pair(self.base, "first", ["u2"])
        self.hands.pair(self.base, "second", ["u2"])
        later = os.stat(os.path.join(self.c.dir, "series", "second", "RESULT.json")).st_mtime_ns + 10**9
        os.utime(os.path.join(self.c.dir, "series", "first", "RESULT.json"), ns=(later, later))
        self.assertEqual(self.hands.against(self.base, ["u2"]), "first/base1")

    def test_an_arm_of_another_binary_or_one_that_was_disturbed_is_no_base(self):
        self.hands.pair(self.base, "p", ["u2"])
        path = os.path.join(self.c.dir, "series", "p", "RESULT.json")
        with open(path, encoding="utf-8") as stream:
            result = json.load(stream)
        result["arms"]["base1"]["disturbed"] = result["arms"]["base2"]["disturbed"] = True
        fsio.write_json(path, result)
        self.assertIsNone(self.hands.against(self.base, ["u2"]))
        result["arms"]["base1"]["disturbed"] = result["arms"]["base2"]["disturbed"] = False
        fsio.write_json(path, result)
        for name in ("base1", "base2"):
            where = os.path.join(self.c.dir, "series", "p", "arms", name, "arm.json")
            with open(where, encoding="utf-8") as stream:
                record = json.load(stream)
            fsio.write_json(where, {**record, "binary_sha256": "another"})
        self.assertIsNone(self.hands.against(self.base, ["u2"]))

    def test_a_series_that_ran_under_other_limits_of_the_clocks_is_no_base(self):
        """The levers of `scripts/gpu-stability.sh` can change while a campaign goes on with one engine binary (2026-12-20, 23:38): beside the newest series of the start every cure would then read `better`, or `worse`, by the
        clocks alone."""
        self.limit_clocks(3200, 5998.32)
        self.hands.pair(self.base, "free", ["u2"])
        self.assertEqual(self.hands.against(self.base, ["u2"]), "free/base1")
        self.limit_clocks(2500, 4300)
        self.assertIsNone(self.hands.against(self.base, ["u2"]))
        said = [note for note in self.notes if "free/base1" in note]
        self.assertEqual(len(said), 1, self.notes)
        self.assertIn("gpu_sclk_max_mhz is 3200 in base1 and 2500 now", said[0])
        self.assertIn("cpu_max_mhz is 5998.32 in base1 and 4300.0 now", said[0])
        self.hands.pair(self.base, "limited", ["u2"])
        later = os.stat(os.path.join(self.c.dir, "series", "limited", "RESULT.json")).st_mtime_ns + 10**9
        os.utime(os.path.join(self.c.dir, "series", "free", "RESULT.json"), ns=(later, later))
        self.assertEqual(self.hands.against(self.base, ["u2"]), "limited/base1")  # an older series of this machine is the base before a newer one of another

    def test_a_twin_that_ran_on_another_machine_is_enough_and_a_new_boot_is_not(self):
        self.limit_clocks(2500, 4300)
        self.hands.pair(self.base, "p", ["u2"])
        self.change_arm("p", "base2", lambda record: record["machine_state"].update(boot_id="before the power went off"))
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p/base1")
        self.put("sys/class/drm/card1/device/pp_dpm_pcie", "0: 2.5GT/s, x1 78Mhz *\n1: 5.0GT/s, x4 156Mhz \n2: 16.0GT/s, x16 623Mhz \n")
        self.change_arm("p", "base2", lambda record: record["machine_state"].update(gpu_link="16.0 GT/s PCIe x16"))
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p/base1")  # the link sleeps now and is left out of the figures of now: only what both have is compared
        self.change_arm("p", "base2", lambda record: record["machine_state"].update(gpu_sclk_max_mhz=3200))
        self.assertIsNone(self.hands.against(self.base, ["u2"]))

    def test_arms_that_do_not_say_the_limits_of_the_clocks_they_ran_under_are_no_base(self):
        for lacking in (["gpu_sclk_max_mhz"], ["cpu_max_mhz"], None):
            with self.subTest(lacking=lacking):
                sid = "p-%s" % (lacking or ["none"])[0].replace("_", "-")
                self.hands.pair(self.base, sid, ["u2"])
                self.assertEqual(self.hands.against(self.base, ["u2"]), sid + "/base1")
                self.change_arm(sid, "base1", lambda record: [record["machine_state"].pop(field) for field in lacking] if lacking else record.update(machine_state=None))
                self.assertIsNone(self.hands.against(self.base, ["u2"]))

    def test_a_series_whose_pack_was_made_again_is_no_base(self):
        """`seriesresult._regime` gives no word to two arms with a file between them that was made again under the same command line: the arms of now are not put beside such a one either."""
        self.hands.pair(self.base, "p", ["u2"])
        pack = os.path.join(self.root, "pack.bin")  # not beside the engine: every file of its directory is part of the binary's identity
        with open(pack, "wb") as stream:
            stream.write(b"first")
        self.change_arm("p", "base1", lambda record: record.update(engine_files=[{"flag": "--pack", "path": pack, **arms._file_facts(pack)}]))
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p/base1")
        with open(pack, "wb") as stream:
            stream.write(b"again, longer")
        self.assertIsNone(self.hands.against(self.base, ["u2"]))
        self.assertTrue(any("%s was made again since base1 ran" % pack in note for note in self.notes), self.notes)

    def test_a_series_that_ran_beside_other_vram_in_use_is_no_base(self):
        """`seriesresult._regime` gives no word to two arms whose VRAM in use before the start is more than 256 MiB apart: beside such a base every exploration of every round was withheld, and the loop ended with nothing learned.
        The stored arms of the campaign qwen4-q8-1m have 788, 27, 630 and 27 MiB between 2026-12-08 and 2026-12-14."""
        for then, now, base in ((700, 27, False), (27, 700, False), (27, 283, True), (27, 284, False)):
            with self.subTest(then=then, now=now):
                sid = "p-%d-%d" % (then, now)
                self.others_hold(then)
                self.hands.pair(self.base, sid, ["u2"])
                self.assertEqual(self.hands.against(self.base, ["u2"]), sid + "/base1")
                self.others_hold(now)
                self.assertEqual(self.hands.against(self.base, ["u2"]), sid + "/base1" if base else None)
                said = [note for note in self.notes if "%s/base1 ran this start" % sid in note]
                self.assertEqual(len(said), 0 if base else 1, self.notes)
                for name in () if base else ("base1", "base2"):
                    self.assertIn("%s had %d MiB of VRAM in use before its start and the card holds %d MiB now, more than 256 MiB apart" % (name, then, now), said[0])
                shutil.rmtree(os.path.join(self.c.dir, "series"))

    def test_how_far_apart_the_vram_may_be_is_the_rule_that_the_series_froze(self):
        self.others_hold(700)
        improve.Hands(self.c, self.cfg, self.workloads, root=self.root, note=self.notes.append, rules={**self.RULES, "verdict": {"max_vram_before_gap_mib": 673}}, repo=self.work).pair(self.base, "p", ["u2"])
        self.others_hold(27)
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p/base1")
        self.others_hold(26)
        self.assertIsNone(self.hands.against(self.base, ["u2"]))

    def test_a_twin_that_ran_beside_other_vram_in_use_is_enough(self):
        self.others_hold(27)
        self.hands.pair(self.base, "p", ["u2"])
        self.change_arm("p", "base2", lambda record: record.update(vram_before=520 * arms.gate.MIB))
        self.assertIsNone(self.hands.against(self.base, ["u2"]))
        self.change_arm("p", "base2", lambda record: record.update(vram_before=None))  # an arm that did not record it says nothing of it
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p/base1")

    def test_a_series_that_an_older_overgear_froze_is_no_base_and_does_not_end_the_loop(self):
        """No exploration can run beside it (`explore.load_base`). 44 of the 106 finished series of this machine are such ones (2026-12-22): their rules have a key that the rules have no more."""
        self.hands.pair(self.base, "old", ["u2"])
        path = os.path.join(self.c.dir, "series", "old", "RULES.json")
        with open(path, encoding="utf-8") as stream:
            frozen = json.load(stream)
        frozen["guard"]["swap_growth_max_gib"] = 4
        fsio.write_json(path, frozen)
        with open(path, "rb") as stream:
            fsio.write_json(os.path.join(self.c.dir, "series", "old", "RULES.lock"), {"sha256": hashlib.sha256(stream.read()).hexdigest(), "frozen_at": "2026-12-08T22:00:00+01:00"})
        self.assertIsNone(self.hands.against(self.base, ["u2"]))
        self.assertTrue(any("old/base1 ran this start" in note and "RULES.json was frozen by an older overgear" in note for note in self.notes), self.notes)

    def test_a_pair_whose_arms_ran_on_two_machines_is_put_aside_and_run_again_once(self):
        """As c3-drafter of the campaign qwen4-q8-1m: 520 MiB before its first two arms and 27 before the others."""
        self.vram = {1: 520, 2: 27}
        self.assertEqual(self.hands.pair(self.base, "p", ["u2"]), "p/base1")
        self.assertEqual(self.ran, ["base1", "base2"] * 2)
        self.assertEqual(sorted(os.listdir(os.path.join(self.c.dir, "series"))), ["p", "p-moved-1"])
        said = [note for note in self.notes if "run again" in note]
        self.assertEqual(len(said), 1, self.notes)
        self.assertIn("the machine moved between the two arms of the base (series p-moved-1: machine regime differs: base2 had 27 MiB of VRAM in use before its start and base1 520 MiB, more than 256 MiB apart)", said[0])
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p/base1")

    def test_a_pair_that_the_machine_moves_under_twice_ends_the_run_and_the_next_call_makes_it_anew(self):
        self.vram = {1: 27, 2: 520, 3: 27, 4: 520}
        with self.assertRaises(improve._Ended) as caught:
            self.hands.pair(self.base, "p", ["u2"])
        self.assertEqual((caught.exception.finished, caught.exception.stopped), (False, False))
        self.assertIn("the machine moved between the two arms of the base (series p-moved-2: ", caught.exception.why)
        self.assertEqual(sorted(os.listdir(os.path.join(self.c.dir, "series"))), ["p-moved-1", "p-moved-2"])
        self.assertEqual(self.hands.pair(self.base, "p", ["u2"]), "p/base1")

    def test_a_pair_that_a_kill_cut_in_two_is_no_base_when_the_machine_moved_before_it_was_taken_up(self):
        self.others_hold(700)
        self.die_at = 2
        with self.assertRaises(Killed):
            self.hands.pair(self.base, "p", ["u2"])
        self.die_at = None
        self.others_hold(27)
        self.assertEqual(self.hands.pair(self.base, "p", ["u2"]), "p/base1")
        self.assertEqual(self.ran, ["base1", "base2", "base2", "base1", "base2"])  # the arm that died, and the pair again
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p/base1")

    def test_a_finished_pair_that_is_no_base_any_more_is_not_given_again_under_its_name(self):
        """The name is the round's: the loop asks for the pair when `against` found none, and was given the finished one that `against` had just passed over."""
        self.others_hold(700)
        self.hands.pair(self.base, "p", ["u2"])
        self.others_hold(27)
        self.assertIsNone(self.hands.against(self.base, ["u2"]))
        self.die_at = 4
        with self.assertRaises(Killed):
            self.hands.pair(self.base, "p", ["u2"])
        self.die_at = None
        self.assertEqual(self.hands.pair(self.base, "p", ["u2"]), "p-2/base1")
        self.assertEqual(self.ran, ["base1", "base2", "base1", "base2", "base2"])  # the arm that died runs again, the others do not
        self.assertEqual(sorted(os.listdir(os.path.join(self.c.dir, "series"))), ["p", "p-2"])  # the explorations beside the first one name it `p`
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p-2/base1")
        self.others_hold(700)
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p/base1")

    def test_a_pair_that_was_given_up_is_made_anew_under_the_next_name(self):
        """A phase is closed over a series without a result by giving that one up. The pair that a kill cut in two is such a series, and every `improve` after that stopped at it."""
        self.die_at = 2
        with self.assertRaises(Killed):
            self.hands.pair(self.base, "p", ["u2"])
        self.die_at = None
        self.c.drop_series("p", "the sweeps are decided without it")
        self.assertEqual(self.hands.pair(self.base, "p", ["u2"]), "p-2/base1")
        self.assertEqual(self.ran, ["base1", "base2", "base1", "base2"])
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p-2/base1")

    def test_a_pair_with_a_disturbed_arm_costs_that_arm_once_more_and_is_the_base(self):
        """One place runs a disturbed arm again, the series (`series.run_again`): a pair that was made again beside it ran four arms where one was wanted, and eight where the machine stayed loud."""
        self.loud = (2,)
        self.assertEqual(self.hands.pair(self.base, "p", ["u2"]), "p/base1")
        self.assertEqual(self.ran, ["base1", "base2", "base2"])
        self.assertEqual(os.listdir(os.path.join(self.c.dir, "series")), ["p"])
        self.assertTrue(any("arm base2: DISTURBED: CPU 7.00 cores (limit 1): it is run again, once" in note for note in self.notes), self.notes)
        with open(os.path.join(self.c.dir, "series", "p", "RESULT.json"), encoding="utf-8") as stream:
            found = json.load(stream)["arms"]["base2"]
        self.assertEqual((found["disturbed"], found["repeated"]["why"]), (False, ["CPU 7.00 cores (limit 1)"]))
        self.assertEqual(self.hands.against(self.base, ["u2"]), "p/base1")  # the arms that had the machine to themselves

    def test_a_pair_whose_arm_is_disturbed_twice_ends_the_run_and_the_next_call_makes_it_anew(self):
        loud = "%s: CPU 7.00 cores (limit 1)"
        for number, (times, ran, why) in enumerate((((2, 3), ["base1", "base2", "base2"], "%s), base2 twice: " % loud % "base2"),
                                                    ((1, 2, 3), ["base1", "base1", "base2"], "%s; %s), base1 twice: " % (loud % "base1", loud % "base2")),
                                                    ((1, 2), ["base1", "base1", "base2"], "%s), base1 twice: " % loud % "base1")), 1):
            with self.subTest(loud=times):
                self.ran, self.loud = [], times
                with self.assertRaises(improve._Ended) as caught:
                    self.hands.pair(self.base, "p", ["u2"])
                self.assertEqual((caught.exception.finished, caught.exception.stopped), (False, False))
                self.assertIn("the two arms of the base did not have the machine to themselves (series p-disturbed-%d: %sno cure can be read beside them" % (number, why), caught.exception.why)
                self.assertEqual(self.ran, ran)  # and not the pair again in the same call
                self.assertEqual(sorted(os.listdir(os.path.join(self.c.dir, "series"))), ["p-disturbed-%d" % each for each in range(1, number + 1)])
                self.assertIsNone(self.hands.against(self.base, ["u2"]))
        self.ran, self.loud = [], ()
        self.assertEqual(self.hands.pair(self.base, "p", ["u2"]), "p/base1")
        self.assertEqual(self.ran, ["base1", "base2"])

    def test_a_pair_that_the_rules_give_no_second_run_ends_the_run_after_one(self):
        self.loud = (1,)
        hands = improve.Hands(self.c, self.cfg, self.workloads, root=self.root, note=self.notes.append, rules={**self.RULES, "repeat_disturbed": 0}, repo=self.work)
        with self.assertRaises(improve._Ended) as caught:
            hands.pair(self.base, "p", ["u2"])
        self.assertIn("(series p-disturbed-1: base1: CPU 7.00 cores (limit 1)): no cure can be read beside them", caught.exception.why)
        self.assertEqual(self.ran, ["base1", "base2"])

    def test_a_pair_that_is_made_again_because_the_machine_moved_ends_the_run_at_an_arm_that_is_disturbed_twice(self):
        self.vram, self.loud = {1: 520, 2: 27}, (4, 5)
        with self.assertRaises(improve._Ended) as caught:
            self.hands.pair(self.base, "p", ["u2"])
        self.assertEqual(self.ran, ["base1", "base2", "base1", "base2", "base2"])
        self.assertIn("(series p-disturbed-1: base2: CPU 7.00 cores (limit 1)), base2 twice: ", caught.exception.why)
        self.assertEqual(sorted(os.listdir(os.path.join(self.c.dir, "series"))), ["p-disturbed-1", "p-moved-1"])

    def test_a_pair_with_an_arm_off_a_card_with_room_stops_the_loop_as_a_base_that_does_not_run_does(self):
        """The same start does the same until a person corrects the engine: a run that ended as if it could go on was made again at once, for all the minutes of an installation."""
        for number, (away, says) in enumerate((((2,), "base2: " + OFF_CARD_SAYS), ((1, 2), "base1: %s; base2: %s" % (OFF_CARD_SAYS, OFF_CARD_SAYS))), 1):
            with self.subTest(away=away):
                self.ran, self.away = [], away
                with self.assertRaisesRegex(improve.ImproveError, "^%s$" % re.escape("the base was not all on the card, so no cure can be compared with it (series p-off-card-%d: %s)" % (number, says))):
                    self.hands.pair(self.base, "p", ["u2"])
                self.assertEqual(self.ran, ["base1", "base2"])
                self.assertIsNone(self.hands.against(self.base, ["u2"]))
        self.ran, self.away = [], ()
        self.assertEqual(self.hands.pair(self.base, "p", ["u2"]), "p/base1")

    def test_an_arm_of_a_pair_that_was_disturbed_twice_is_the_machines_fault_wherever_its_memory_was(self):
        """What was on the card beside it may be why the buffer found no place: the next `improve` makes the pair anew."""
        self.loud, self.away = (2, 3), (2, 3)
        with self.assertRaises(improve._Ended) as caught:
            self.hands.pair(self.base, "p", ["u2"])
        self.assertIn("(series p-disturbed-1: base2: CPU 7.00 cores (limit 1)), base2 twice: ", caught.exception.why)
        self.assertEqual((caught.exception.finished, self.ran), (False, ["base1", "base2", "base2"]))

    def test_a_series_with_an_arm_off_a_card_with_room_is_no_base(self):
        """One arm on the card is not two: nothing says how far apart two runs of the start are."""
        self.away, other = (4,), improve.with_args(self.base, ["--fast"])
        self.hands.judge(self.base, other, "s", ["u2"])
        self.assertEqual(self.ran, ["base1", "s1", "s2", "base2"])
        self.assertIsNone(self.hands.against(self.base, ["u2"]))
        self.assertEqual(self.hands.against(other, ["u2"]), "s/s1")

    def test_an_arm_that_was_slow_off_a_card_with_room_is_not_called_slower(self):
        """The larger prompt steps of Muse at 1,048,576 tokens: 41.6 % slower in a series whose new arms had 1 GiB in the PC's memory, 6.7 % faster in the next, on an engine that puts it on the card (2026-12-29)."""
        self.gains, self.away = {"--steps": 0.584}, (2, 3)
        judged = self.hands.judge(self.base, improve.with_args(self.base, ["--steps"]), "best", ["u2"])
        self.assertEqual(judged["verdicts"], {"u2": "not evaluated (arm base2 not run, arm best1 %s, arm best2 not run)" % OFF_CARD_SAYS})
        self.assertIsNone(improve._outcome(judged, ["u2"]))
        self.assertEqual(self.ran, ["base1", "best1"])

    def test_a_base_that_does_not_run_stops_the_loop_and_is_measured_anew_at_the_next_call(self):
        for number in (1, 2):
            with mock.patch.object(arms, "run_arm", side_effect=lambda spec, out, *args, **kwargs: self.failed(spec, out)):
                with self.assertRaisesRegex(improve.ImproveError, "the base itself did not run.*series p-failed-%d.*engine exited" % number):
                    self.hands.pair(self.base, "p", ["u2"])
        self.assertEqual(self.hands.pair(self.base, "p", ["u2"]), "p/base1")
        self.assertEqual(sorted(os.listdir(os.path.join(self.c.dir, "series"))), ["p", "p-failed-1", "p-failed-2"])

    def test_a_profile_whose_arms_all_failed_is_made_anew_too(self):
        with mock.patch.object(profile, "companions", side_effect=lambda c, config, spec, names, sid: [dataclasses.replace(spec, name="base-timing", workloads=names)]), mock.patch.object(profile, "report") as report:
            with mock.patch.object(arms, "run_arm", side_effect=lambda spec, out, *args, **kwargs: self.failed(spec, out)), self.assertRaisesRegex(improve.ImproveError, "the profile did not run.*q-failed-1"):
                self.hands.profile(self.base, "q")
            report.assert_not_called()
            self.hands.profile(self.base, "q")

    def test_a_base_that_repeats_itself_is_told_from_one_that_does_not_run(self):
        """Its engine starts and answers: who reads `did not run` looks for a start that failed, in a log that has none."""
        with mock.patch.object(arms, "run_arm", side_effect=lambda spec, out, *args, **kwargs: self.failed(spec, out, self.TURNS)):
            with self.assertRaisesRegex(improve.ImproveError, r"^the base repeats itself without end, so no cure can be compared with it \(series p-failed-1: base1: %s; base2: %s\)$" % ((re.escape(self.TURNS),) * 2)):
                self.hands.pair(self.base, "p", ["u2"])
        with mock.patch.object(arms, "run_arm", side_effect=lambda spec, out, *args, **kwargs: self.failed(spec, out, self.TURNS if spec.name == "base1" else "engine exited 1 in a request")):
            with self.assertRaisesRegex(improve.ImproveError, "^the base itself did not run, .*base2: engine exited 1 in a request"):  # one of the two did not
                self.hands.pair(self.base, "p", ["u2"])

    def test_a_profile_of_a_base_that_repeats_itself_says_so(self):
        with mock.patch.object(profile, "companions", side_effect=lambda c, config, spec, names, sid: [dataclasses.replace(spec, name="base-timing", workloads=names)]), mock.patch.object(profile, "report") as report:
            with mock.patch.object(arms, "run_arm", side_effect=lambda spec, out, *args, **kwargs: self.failed(spec, out, self.TURNS)):
                with self.assertRaisesRegex(improve.ImproveError, r"^the base repeats itself without end, so there is nothing to profile \(series q-failed-1: base-timing: %s\)$" % re.escape(self.TURNS)):
                    self.hands.profile(self.base, "q")
            report.assert_not_called()

    TURNS = "the model repeats itself without end: 6 of 11 long answers turn in a circle (u2), so its speed is no speed"

    def failed(self, spec, out_dir, why="engine exited 1 in a request"):
        arm_ = record_of(made_up(spec.name, {}, failed=why, model_id=spec.model_id), spec)
        os.makedirs(os.path.join(out_dir, spec.name), exist_ok=True)
        fsio.write_json(os.path.join(out_dir, spec.name, "arm.json"), arm_)
        return arm_

    def test_an_a_b_b_a_gives_the_words_and_the_changes_and_goes_on_after_a_kill(self):
        self.gains = {"--fast": 1.10}
        new = improve.with_args(self.base, ["--fast"])
        self.die_at = 3
        with self.assertRaises(Killed):
            self.hands.judge(self.base, new, "improve-r1-best", ["u2", "w2"])
        self.die_at = None
        judged = self.hands.judge(self.base, new, "improve-r1-best", ["u2", "w2"])
        self.assertEqual(self.ran, ["base1", "improve-r1-best1", "improve-r1-best2", "improve-r1-best2", "base2"])  # the arm that died runs again, the others do not
        self.assertEqual(judged["verdicts"], {"u2": "faster", "w2": "faster"})
        self.assertAlmostEqual(judged["change_pct"]["u2"], 10.0, places=1)
        self.assertEqual(self.hands.judge(self.base, new, "improve-r1-best", ["u2", "w2"]), judged)
        self.assertEqual(len(self.ran), 5)

    def test_what_an_arm_sets_is_what_the_engine_gets_whoever_says_it(self):
        """The arm's words, the configuration's under them, and the options but for the context: an arm whose words the launcher's configuration took in since sets what it set."""
        spec = improve.with_args(self.base, ["--elastic", "1"])
        with_it = {**self.hands.settings(self.base), "--elastic": ("1",)}
        self.assertEqual(self.hands.settings(spec), with_it)
        self.assertNotIn("max_context", with_it)
        self.assertEqual(self.hands.settings(changes.with_change(self.base, {"options": {"spec": 4}, "env": {"GGML_VK_FORCE_MMVQ": "1"}})),
                         {**self.hands.settings(self.base), "spec": 4, **changes.choices({"env": {"GGML_VK_FORCE_MMVQ": "1"}})})
        self.assertEqual(self.hands.settings(dataclasses.replace(spec, variant="gone")), with_it)  # a variant is another binary under the same words, and this one is not there
        section = self.cfg["llama"]["llama-vulkan"]
        with mock.patch.dict(section, extra_args=[*(section.get("extra_args") or []), "--elastic", "1"]):
            self.assertEqual((self.hands.settings(self.base), self.hands.settings(spec)), (with_it, with_it))
            self.assertEqual(self.hands.settings(improve.with_args(self.base, ["--elastic", "2"])), {**with_it, "--elastic": ("2",)})  # of a flag that is there twice the engine reads the last

    def test_an_arm_of_before_runs_without_what_the_configuration_took_in(self):
        spec = improve.with_args(self.base, ["--elastic", "1"])
        self.assertEqual(self.hands.runnable(spec).config_patch, spec.config_patch)
        with mock.patch.dict(self.cfg["llama"]["llama-vulkan"], extra_args=["--elastic", "1"]):
            self.assertIsNone(self.hands.runnable(spec).config_patch)  # laid over it again, the engine would get the words twice

    def test_a_series_that_a_person_gave_up_has_no_verdict_and_the_loop_goes_on(self):
        self.die_at = 2
        with self.assertRaises(Killed):
            self.hands.judge(self.base, improve.with_args(self.base, ["--fast"]), "improve-r1-best", ["u2"])
        self.c.drop_series("improve-r1-best", "not worth an hour")
        judged = self.hands.judge(self.base, improve.with_args(self.base, ["--fast"]), "improve-r1-best", ["u2"])
        self.assertEqual(judged, {"verdicts": {"u2": "not evaluated (series improve-r1-best was dropped: not worth an hour)"}, "change_pct": {}})

    def test_the_rules_given_to_the_loop_are_the_series(self):
        self.hands.pair(self.base, "p", ["u2"])
        self.assertEqual(rules.check(os.path.join(self.c.dir, "series", "p", "RULES.json"))["runs"], 3)

    def test_an_exploration_runs_beside_the_pair_and_is_not_run_twice(self):
        self.gains = {"--fast": 1.10}
        against = self.hands.pair(self.base, "p", ["u2"])
        record = self.hands.explore(improve.with_args(self.base, ["--fast"]), against, ["u2"], "improve-r1-e1")
        self.assertEqual((record["says"], record["twins"]), ("better", ["p/base2"]))
        self.assertEqual(self.hands.explore(improve.with_args(self.base, ["--fast"]), against, ["u2"], "improve-r1-e1")["says"], "better")
        self.assertEqual(self.ran, ["base1", "base2", "improve-r1-e1"])

    def test_a_broken_engine_is_no_cures_fault_whatever_the_hand_that_meets_it(self):
        against = self.hands.pair(self.base, "p", ["u2"])
        self.break_engine()
        with mock.patch.object(arms, "run_arm", REAL_RUN_ARM):
            for name, work in (("check", lambda: self.hands.check(self.base)), ("explore", lambda: self.hands.explore(self.base, against, ["u2"], "x")),
                               ("judge", lambda: self.hands.judge(self.base, improve.with_args(self.base, ["--fast"]), "s", ["u2"]))):
                with self.subTest(name), self.assertRaises(arms.EngineBroken):
                    work()
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "explore", "x", explore.EXPLORE_JSON)))

    def test_a_cure_is_not_refused_for_what_the_loader_says_of_a_broken_engine(self):
        """An engine that lacks a library prints that for its `--help`, which names none of its options."""
        server = os.path.join(self.work, "lacks-a-library")
        with open(server, "w", encoding="utf-8") as stream:
            stream.write("#!/bin/sh\necho \"$0: error while loading shared libraries: libvulkan.so.1: cannot open shared object file: No such file or directory\" >&2\nexit 127\n")
        os.chmod(server, 0o755)
        self.cfg["llama"]["llama-vulkan"]["server_bin"] = server
        self.break_engine()
        with self.assertRaises(arms.EngineBroken):
            self.new_hands().check(improve.with_args(self.base, ["--fast"]))

    def test_a_broken_engine_says_nothing_of_the_words_that_the_reference_tool_has(self):
        """`next` is written at every end of the loop, that of a broken engine too."""
        self.break_engine()
        self.assertIsNone(improve._inexpressible(self.c, self.cfg, self.base, dataclasses.replace(self.base, name="new"), self.root))

    def test_what_explore_and_the_arm_refuse_is_a_refused_cure_and_a_changed_model_is_not(self):
        against = self.hands.pair(self.base, "p", ["u2"])
        for error, wanted, again in ((explore.ExploreError("the arm cannot be compared"), improve.Refused, False), (arms.ArmError("the memory left cannot hold it"), improve.Refused, True),
                                     (explore.OtherEffort("the base was asked for xhigh"), improve.Refused, True), (arms.InvariantError("the file changed"), arms.InvariantError, None)):
            with self.subTest(error=error), mock.patch.object(explore, "run", side_effect=error), self.assertRaises(wanted) as caught:
                self.hands.explore(self.base, against, ["u2"], "x")
            self.assertEqual((str(caught.exception), getattr(caught.exception, "again", None)), (str(error), again))
        for asked in ({}, {"whole": True}):
            with mock.patch.object(explore, "run", return_value={}) as run:
                self.hands.explore(self.base, against, ["u2"], "x", **asked)
            self.assertIs(run.call_args.kwargs["whole"], bool(asked))
        with self.assertRaisesRegex(improve.Refused, "cannot be compared with p/base1: context: ") as caught:  # what the arm itself would change is the cure's fault, at any moment
            self.hands.explore(changes.with_change(self.base, {"options": {"max_context": CONTEXT // 2}}), against, ["u2"], "x")
        self.assertFalse(caught.exception.again)

    def test_the_identity_changes_with_the_binary_and_with_the_configuration_and_not_with_the_arms_name(self):
        first = self.hands.identity(self.base)
        self.assertEqual(self.hands.identity(dataclasses.replace(self.base, name="other", workloads=["w2"])), first)
        other = improve.Hands(self.c, arms.patch_config(self.cfg, {"llama": {"llama-vulkan": {"extra_args": ["--x"]}}}), self.workloads, root=self.root, note=self.notes.append).identity(self.base)
        self.assertEqual((other["binary"], other["launch"] == first["launch"]), (first["binary"], False))
        self.assertNotEqual(self.hands.identity(improve.with_args(self.base, ["--x"]))["launch"], first["launch"])
        self.assertNotEqual(self.hands.identity(changes.with_change(self.base, {"options": {"ubatch": 1024}}))["launch"], first["launch"])  # else a round would take the profile of a base with another micro-batch
        server = self.cfg["llama"]["llama-vulkan"]["server_bin"]
        with open(server, "a", encoding="utf-8") as stream:
            stream.write("\n# built again\n")
        self.assertNotEqual(self.hands.identity(self.base)["binary"], first["binary"])


class EffortHandsTest(HandsBase):
    """The base of a loop that is judged on Claude Code's requests: they ask for an effort, in the words of the chat template of the model."""

    MODEL_METADATA = {"tokenizer.chat_template": fixtures.chat_template("muse-glimmer")}
    SPEEDS = {"cc": 90.0}

    def setUp(self):
        super().setUp()
        directory = catalog.frozen_dir("cc")
        os.makedirs(directory)
        body = json.dumps({"model": "brain", "output_config": {"effort": "high"}, "messages": [{"role": "user", "content": "Write the function."}]})
        for name, text in (("01.json", body), ("SHA256SUMS", "%s  01.json\n" % hashlib.sha256(body.encode("utf-8")).hexdigest())):
            fsio.write_text(os.path.join(directory, name), text)

    def asked_for(self, sid: str, word: str) -> None:
        for name in ("base1", "base2"):
            self.change_arm(sid, name, lambda record: [request.update(effort=word) for request in record["requests"]])

    def test_the_loop_measures_its_base_again_when_the_word_changed(self):
        self.hands.pair(self.base, "p", ["cc"])
        self.asked_for("p", "high")
        self.assertEqual(self.hands.against(self.base, ["cc"]), "p/base1")
        self.asked_for("p", "xhigh")  # another word than the template of the model gives for `high`: the model thought twice as long
        self.assertIsNone(self.hands.against(self.base, ["cc"]))
        self.assertTrue(any("p/base1 ran this start, but it is no base now: the effort of cc is xhigh in base1 and high now; the effort of cc is xhigh in base2 and high now" in note for note in self.notes), self.notes)
        self.assertEqual(self.hands.pair(self.base, "p", ["cc"]), "p-2/base1")
        self.assertEqual(self.ran, ["base1", "base2"] * 2)
        self.asked_for("p-2", "high")
        self.assertEqual(self.hands.against(self.base, ["cc"]), "p-2/base1")

    def test_the_cures_of_a_round_that_is_open_when_the_word_changes_are_tried_beside_a_new_pair(self):
        """The job died at its first exploration, and the next one reads the words in another way. Each cure that waited was refused as if it were at fault: the loop ended as finished, and the one that is 8 % faster was never
        measured. The round itself looks for a base again: what it has made and tried stays, and a second round in a row without a winner loses no call of `improve`."""
        self.gains = {"--elastic": 1.08, "--lookup": 0.9}
        slow = settled([finding("experts", cure_arm("--elastic", "1")), finding("few", cure_arm("--lookup", "3"))])
        os.makedirs(os.path.join(self.c.dir, "improve"))
        fsio.write_json(os.path.join(self.c.dir, "improve", improve.IMPROVE_JSON), improve.fresh("t1", self.base, "the arm of the test", ["cc"], self.RULES))
        for target, name, value in ((improve.Hands, "profile", lambda hands, spec, sid: {"sid": sid, "file": "/none"}), (flags, "help_text", lambda binary: "--elastic N\n--lookup N"),
                                    (improve.Hands, "findings", lambda hands, made, spec: {"start": {"flags": changes.start_flags(["engine", *args_of(spec)]), "options": {}, "env": {}}, "parts": [], "notes": [], "findings": slow(args_of(spec))})):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.die_at = 3
        with self.assertRaises(Killed):
            improve.run(self.c, self.cfg, 480, self.root, self.notes.append)
        self.die_at = None
        self.asked_for("improve-r1-pair", "xhigh")
        doc = improve.run(self.c, self.cfg, 480, self.root, self.notes.append)
        self.assertEqual(self.ran, ["base1", "base2", "improve-r1-e1", "base1", "base2", "improve-r1-e1", "improve-r1-e2", "base1", "improve-r1-best1", "improve-r1-best2", "base2"])
        self.assertEqual(doc["rounds"][0]["against"], "improve-r1-pair-2/base1")
        self.assertIn("improve: the arm cannot be compared with improve-r1-pair/base1: effort: the base was asked for xhigh and the arm for high: the round looks for a base again", self.notes)
        self.assertEqual([(entry["state"], entry["unjudged"], [each["name"] for each in entry["tries"]]) for entry in doc["rounds"][0]["plan"]], [("tried", False, ["improve-r1-e1"]), ("tried", False, ["improve-r1-e2"])])
        self.assertEqual(doc["base"]["from"], "series improve-r1-best")

    def test_a_frozen_workload_that_changed_since_the_series_is_said(self):
        self.hands.pair(self.base, "p", ["cc"])
        with open(os.path.join(catalog.frozen_dir("cc"), "01.json"), "a", encoding="utf-8") as stream:
            stream.write(" ")
        self.assertIsNone(self.hands.against(self.base, ["cc"]))
        self.assertTrue(any("p/base1 ran this start, but it is no base now: workload cc: 01.json differs from SHA256SUMS" in note for note in self.notes), self.notes)


class RoundsTakenTest(HandsBase):
    def test_the_highest_round_named_in_the_campaign_is_taken(self):
        self.assertEqual(self.hands.rounds_taken(), 0)
        for sub, name in (("series", "improve-r3-best"), ("explore", "improve-r7-e1"), ("profile", "improve-r2-profile"), ("same", "improve-r5-e2"), ("series", "read1"), ("series", "improve-x")):
            os.makedirs(os.path.join(self.c.dir, sub, name))
        self.assertEqual(self.hands.rounds_taken(), 7)


class CheckHandsTest(HandsBase):
    def setUp(self):
        super().setUp()
        self.help = "  --known N   a switch\n  -k, --kept   another\n"
        patch = mock.patch.object(flags, "help_text", side_effect=lambda binary: self.help)
        self.read = patch.start()
        self.addCleanup(patch.stop)

    def test_an_option_that_the_engines_help_does_not_have_is_refused_before_the_gpu_is_asked_for(self):
        self.hands.check(improve.with_args(self.base, ["--known", "3", "-k"]))
        with self.assertRaisesRegex(improve.Refused, "has no --know$"):
            self.hands.check(improve.with_args(self.base, ["--know", "3"]))  # a part of a word is not the word
        self.assertEqual(self.read.call_count, 1)  # the help of one binary is read once

    def test_an_engine_that_is_built_again_at_its_path_is_asked_for_its_options_again(self):
        """The refusal tells the user to build the engine with the patch that adds the option; the loop goes on with the new build, whose help was the old one's for the life of the process."""
        with self.assertRaisesRegex(improve.Refused, "has no --new$"):
            self.hands.check(improve.with_args(self.base, ["--new", "3"]))
        self.help += "  --new N   what the patch adds\n"
        with self.assertRaisesRegex(improve.Refused, "has no --new$"):
            self.hands.check(improve.with_args(self.base, ["--new", "3"]))  # the same build: it is not asked again
        with open(self.cfg["llama"]["llama-vulkan"]["server_bin"], "a", encoding="utf-8") as stream:
            stream.write("\n# built again\n")
        self.hands.check(improve.with_args(self.base, ["--new", "3"]))
        self.assertEqual(self.read.call_count, 2)

    def test_a_help_that_cannot_be_read_refuses_nothing(self):
        self.read.side_effect = flags.FlagsError("printed nothing")
        self.hands.check(improve.with_args(self.base, ["--know", "3"]))

    def test_what_the_matrix_refuses_is_refused(self):
        with mock.patch.object(phases, "check_arms", side_effect=phases.PhaseError("it does not fit")), self.assertRaisesRegex(improve.Refused, "it does not fit"):
            self.hands.check(self.base)

    def test_a_check_right_after_a_hold_waits_for_the_card(self):
        with mock.patch.object(phases, "check_arms", side_effect=[{"start": "it does not fit"}, {"start": "it does not fit"}, phases.PhaseError("it does not fit")]) as asked, \
                mock.patch.object(improve, "CARD_BACK_S", fast.HANG_S), self.assertRaisesRegex(improve.Refused, "it does not fit"):
            self.hands.check(self.base)
        self.assertEqual(asked.call_count, 3)

    def test_a_card_that_something_else_holds_is_not_waited_for_for_ever(self):
        with mock.patch.object(phases, "check_arms", return_value={"start": "it does not fit"}) as asked:
            self.hands.check(self.base)  # as before: the arm decides when it starts
        self.assertGreater(asked.call_count, 1)

    def test_a_card_that_is_free_is_asked_once(self):
        with mock.patch.object(phases, "check_arms", return_value={}) as asked:
            self.hands.check(self.base)
        self.assertEqual(asked.call_count, 1)


class CheckedSeriesTest(LoopBase):
    """The arm of a series is held to the launcher's plan before the card is asked for: no exploration ran the arm of a bundle, and the card may have less room than it had for a cure alone."""

    SAID = "llama-vulkan cannot run m: max_context 8192 does not fit: only 4096 tokens fit"

    def setUp(self):
        super().setUp()
        self.world = World([finding("a", cure_arm("--a", "1")), finding("b", cure_arm("--b", "1"))], {"--a": 1.05, "--b": 1.08})

    def hands(self, *refused: tuple, **options) -> FakeHands:
        """Hands whose check refuses an arm that has every word of one of `refused`, once the explorations are over."""
        hands = FakeHands(self.world, **options)
        plain, self.checked = hands.check, []

        def check(spec):
            plain(spec)
            words = args_of(spec)
            self.checked.append(words)
            if {"improve-r1-e1", "improve-r1-e2"} <= set(self.world.done) and any(set(each) <= set(words) for each in refused):
                raise improve.Refused(self.SAID)

        hands.check = check
        return hands

    def notes(self, round_: dict) -> list:
        return [note for note in round_["notes"] if "was not made" in note]

    def test_a_bundle_that_does_not_fit_gives_way_to_the_best_cure(self):
        first = self.loop(self.world, self.hands(("--a", "--b")))["rounds"][0]
        self.assertNotIn("improve-r1-bundle", self.world.ran)
        self.assertEqual([(judged["sid"], judged["cures"]) for judged in first["series"]], [("improve-r1-best", ["arm --b 1"])])
        self.assertEqual(first["winner"]["sid"], "improve-r1-best")
        self.assertEqual(self.notes(first), ["series improve-r1-bundle was not made: " + self.SAID])
        self.assertIn(self.SAID, self.text())

    def test_the_note_is_written_once_when_the_round_is_taken_up_again(self):
        with self.assertRaises(Killed):
            self.loop(self.world, self.hands(("--a", "--b"), die=5))
        self.assertEqual(len(self.notes(self.doc()["rounds"][0])), 1)
        first = self.loop(self.world, self.hands())["rounds"][0]  # the bundle would fit now: it gave way already
        self.assertNotIn("improve-r1-bundle", self.world.ran)
        self.assertEqual((len(self.notes(first)), first["winner"]["sid"]), (1, "improve-r1-best"))

    def test_a_best_cure_that_no_longer_fits_stays_to_be_tried(self):
        doc = self.loop(self.world, self.hands(("--b",)))
        first = doc["rounds"][0]
        self.assertEqual((first["series"], first["winner"]), ([], None))
        self.assertEqual(self.notes(first), ["series improve-r1-%s was not made: %s" % (name, self.SAID) for name in ("bundle", "best")])
        self.assertEqual({entry["id"]: entry["unjudged"] for entry in first["plan"]}, {"arm --a 1": False, "arm --b 1": True})
        second = {entry["id"]: entry["state"] for entry in doc["rounds"][1]["plan"]}
        self.assertIn("arm --b 1", second)  # asked again
        self.assertIn("arm --a 1", second)  # no series judged it

    def test_a_series_that_a_kill_left_is_gone_on_with_and_not_checked(self):
        hands = self.hands(("--a", "--b"))
        hands.begun = lambda sid: sid == "improve-r1-bundle"
        first = self.loop(self.world, hands)["rounds"][0]
        self.assertEqual((first["winner"]["sid"], self.notes(first)), ("improve-r1-bundle", []))
        self.assertFalse([words for words in self.checked[:3] if {"--a", "--b"} <= set(words)])


class MakeHandsTest(HandsBase):
    def test_the_draft_vocabulary_is_made_in_the_loops_directory_with_the_engines_python_and_tokenizer(self):
        root = os.path.join(self.work, "engine")
        os.makedirs(os.path.join(root, "terminal", "tools"))
        self.cfg["llama"]["llama-vulkan"].update(python="/venv/python", root=root)
        with mock.patch.object(drafters, "make_list", return_value="/made/list.txt") as made:
            self.assertEqual(self.hands.make(MAKE, self.base), {"draft_vocab": "/made/list.txt"})
        self.assertEqual(made.call_args.args[:3], (self.c, self.cfg, os.path.join(self.c.dir, "improve", "make")))
        self.assertEqual(made.call_args.kwargs, {"python": "/venv/python", "engine_tools": os.path.join(root, "terminal", "tools")})

    def test_a_list_that_cannot_be_made_is_refused_and_a_launcher_that_does_not_answer_may_be_asked_again(self):
        for error, again in ((drafters.DraftersError("no MTP head"), False), (launcher.LauncherError(503, "down", "not there"), True), (drafters.GpuReservedError("reserved"), True)):
            with self.subTest(error=error), mock.patch.object(drafters, "make_list", side_effect=error), self.assertRaises(improve.Refused) as caught:
                self.hands.make(MAKE, self.base)
            self.assertEqual(caught.exception.again, again)

    def test_a_card_that_does_not_answer_is_no_refusal_of_the_list(self):
        """The launcher loads no model on it for the list: the loop, which ends there, has to hear it, and not a cure that is put off while the next one is tried."""
        with mock.patch.object(drafters, "make_list", side_effect=launcher.LauncherError(503, "card_stuck", CARD_STUCK)), self.assertRaisesRegex(launcher.LauncherError, "card_stuck"):
            self.hands.make(MAKE, self.base)

    def test_a_file_that_overgear_cannot_make_is_refused(self):
        with self.assertRaisesRegex(improve.Refused, "other_file"):
            self.hands.make({**MAKE, "file": "{other_file}"}, self.base)


class SimulateHandsTest(HandsBase):
    """The search of the expert rule: a trace of the base, the simulator, and the options of the engine that cost less than the rule it has."""

    def setUp(self):
        super().setUp()
        self.nc = dataclasses.replace(self.base, engine=ENGINE)
        self.rows = [experts.Row(rule, cost, 0.0, cost, 80.0) for rule, cost in ((experts.heat(256), 150.0), (experts.heat(64, 1.0), 152.0), (experts.heat(128), 155.0), (experts.lru(8, stamp=True), 166.0),
                                                                                (experts.heat(512), 170.0))]
        self.traced: list = []
        self.has = "--expert-trace FILE --expert-heat N"
        for target, name, value in ((experts, "run_trace", self.trace), (experts, "load", lambda path: "trace of " + path), (experts, "simulate", lambda trace, table, **kwargs: self.rows),
                                    (flags, "help_text", lambda binary: self.has), (improve.Hands, "_binary", lambda hands, spec: "/engine")):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def trace(self, campaign_, config, arm_file, name, names, variant, root="/", note=print):
        with open(arm_file, encoding="utf-8") as stream:
            self.traced.append((json.load(stream), name, names, variant))
        return "/trace/" + name

    def test_the_two_cheapest_options_of_the_engine_are_the_ladder(self):
        found = self.hands.simulate(SIMULATE, self.nc, "improve-r1-trace")
        self.assertEqual((found["extra_args"], found["ladder"]), (["--expert-heat", "256"], {"flag": "--expert-heat", "values": ["256", "128"]}))
        self.assertIn("150", found["says"])
        traced, name, names, variant = self.traced[0]
        self.assertEqual((traced["engine"], name, names, variant), (ENGINE, "improve-r1-trace", ["u2", "w2"], None))

    def test_the_rule_that_the_base_has_is_the_one_to_beat(self):
        spec = improve.with_args(self.nc, ["--expert-heat", "128"])
        self.assertEqual(self.hands.simulate(SIMULATE, spec, "t")["ladder"]["values"], ["256"])
        with self.assertRaisesRegex(improve.Refused, "no rule that the engine has an option for costs less"):
            self.hands.simulate(SIMULATE, improve.with_args(self.nc, ["--expert-heat", "256"]), "t")

    def test_a_rule_that_the_launchers_configuration_holds_is_the_one_to_beat_too(self):
        """A base whose patch the configuration took in carries none (`_plain`), and the engine gets the rule all the same: it was taken to run `lru promote 8`, and the rule that it has was an arm to try."""
        self.cfg[SECTION]["extra_args"] = ["--promote", "8", "--expert-heat", "128"]
        self.assertIsNone(self.nc.config_patch)
        found = self.hands.simulate(SIMULATE, self.nc, "t")
        self.assertEqual((found["extra_args"], found["ladder"]["values"]), (["--expert-heat", "256"], ["256"]))
        self.assertIn("against 155 of the rule that the engine runs", found["says"])
        self.cfg[SECTION]["extra_args"] = ["--expert-heat", "256"]
        with self.assertRaisesRegex(improve.Refused, "no rule that the engine has an option for costs less"):
            self.hands.simulate(SIMULATE, self.nc, "t")
        self.cfg[SECTION]["extra_args"] = ["--expert-heat", "128"]
        self.ceiling(155.0 * 0.967)  # of the rule that it runs, and not of `lru promote 8`, which costs 166 here
        with self.assertRaisesRegex(improve.Refused, r"would cost 3\.3 % less"):
            self.hands.simulate(SIMULATE, self.nc, "t")

    def test_the_arms_own_rule_comes_after_the_configured_one_and_is_the_one_that_runs(self):
        self.cfg[SECTION]["extra_args"] = ["--expert-heat", "256"]
        self.assertEqual(self.hands.simulate(SIMULATE, improve.with_args(self.nc, ["--expert-heat", "128"]), "t")["ladder"]["values"], ["256"])

    def ceiling(self, cost: float) -> None:
        """The simulator also answers the rule that knows the next uses (the ceiling), at `cost`; the table's rows are the ones above."""
        self.rows = self.rows + [experts.Row(experts.future(128, 1.0, 1.0), cost, 0.0, cost, 90.0)]

    def test_a_ceiling_under_15_percent_below_the_rule_the_base_runs_closes_the_cure_with_no_arm(self):
        spec = improve.with_args(self.nc, ["--expert-heat", "128"])  # the rule it runs costs 155: 131.905 is 14.9 % less
        self.ceiling(155.0 * 0.851)
        with self.assertRaisesRegex(improve.Refused, r"^a rule that knows the next uses would cost 14\.9 % less: no better rule is worth an arm$"):
            self.hands.simulate(SIMULATE, spec, "t")
        self.assertEqual(len(self.traced), 1)  # the trace was run (it is the search), and no arm follows: the cure is refused

    def test_a_ceiling_15_percent_or_more_below_it_leaves_the_search_as_it_was(self):
        spec = improve.with_args(self.nc, ["--expert-heat", "128"])
        self.ceiling(155.0 * 0.849)  # 15.1 % less
        self.assertEqual(self.hands.simulate(SIMULATE, spec, "t")["ladder"]["values"], ["256"])

    def test_the_sentence_of_a_closed_cure_says_how_little_room_is_left(self):
        spec = improve.with_args(self.nc, ["--expert-heat", "128"])
        self.ceiling(150.0)  # 3.2 % less than 155
        with self.assertRaisesRegex(improve.Refused, r"would cost 3\.2 % less"):
            self.hands.simulate(SIMULATE, spec, "t")
        self.rows = self.rows[:-1]
        self.ceiling(170.0)  # a ceiling over the rule that the base runs: no room, said as 0.0 %
        with self.assertRaisesRegex(improve.Refused, r"would cost 0\.0 % less"):
            self.hands.simulate(SIMULATE, spec, "t")

    def test_the_rule_to_beat_is_the_stamped_engine_rule_when_the_base_holds_no_option(self):
        self.ceiling(166.0 * 0.86)  # 14 % under the engine's own rule as its code reads (166), which is what the base runs; heat 256 (150) is not a rule it runs
        with self.assertRaisesRegex(improve.Refused, r"would cost 14\.0 % less"):
            self.hands.simulate(SIMULATE, self.nc, "t")
        self.rows = self.rows[:-1]
        self.ceiling(166.0 * 0.80)
        self.assertEqual(self.hands.simulate(SIMULATE, self.nc, "t")["ladder"]["values"], ["256", "128"])

    def test_a_ceiling_closes_the_cure_even_when_no_option_costs_less_and_the_old_sentence_stays_without_one(self):
        spec = improve.with_args(self.nc, ["--expert-heat", "256"])  # the cheapest option: nothing costs less than it
        self.ceiling(149.0)
        with self.assertRaisesRegex(improve.Refused, r"would cost 0\.7 % less"):
            self.hands.simulate(SIMULATE, spec, "t")
        self.rows = self.rows[:-1]
        with self.assertRaisesRegex(improve.Refused, "no rule that the engine has an option for costs less"):
            self.hands.simulate(SIMULATE, spec, "t")

    def test_an_engine_without_the_trace_is_refused_before_an_arm_runs(self):
        self.has = "--expert-heat N"
        with self.assertRaisesRegex(improve.Refused, "--expert-trace"):
            self.hands.simulate(SIMULATE, self.nc, "t")
        self.assertEqual(self.traced, [])

    def test_another_engine_has_no_rule_to_search(self):
        with self.assertRaisesRegex(improve.Refused, "llama-vulkan"):
            self.hands.simulate(SIMULATE, self.base, "t")

    def test_the_simulator_is_a_step_of_its_own_for_the_load_log_and_is_refused_by_it_after_a_power_off(self):
        steps = []

        @contextlib.contextmanager
        def watching(step, campaign=None, note=print, **more):
            steps.append((step, campaign))
            yield

        with mock.patch.object(powerlog, "watching", watching):
            self.hands.simulate(SIMULATE, self.nc, "improve-r1-trace")
        self.assertEqual(steps, [("overgear improve simulate improve-r1-trace of t1", "t1")])

        def refused(step, campaign=None, note=print, **more):
            raise powerlog.PowerOffError("the machine went off at 01:05 with this step under way: %s" % step)

        with mock.patch.object(powerlog, "watching", refused), self.assertRaisesRegex(powerlog.PowerOffError, "under way: overgear improve simulate improve-r1-trace of t1"):
            self.hands.simulate(SIMULATE, self.nc, "improve-r1-trace")

    def test_a_trace_that_fails_is_a_refused_cure(self):
        with mock.patch.object(experts, "run_trace", side_effect=experts.ExpertsError("the arm failed")), self.assertRaisesRegex(improve.Refused, "the arm failed"):
            self.hands.simulate(SIMULATE, self.nc, "t")


class BuildHandsTest(HandsBase):
    """A patch that the repository has and the binary lacks: the variant of the base's patches and this one."""

    def setUp(self):
        super().setUp()
        self.patches = os.path.join(self.work, "nc-patches")
        os.makedirs(self.patches)
        for name in ("0001-dump.patch", "0002-avx512.patch", "0003-vocab.patch"):
            with open(os.path.join(self.patches, name), "w", encoding="utf-8") as stream:
                stream.write("diff of %s\n" % name)
        self.nc = dataclasses.replace(self.base, engine=ENGINE)
        family = dataclasses.replace(trees.FAMILIES[ENGINE], patch_dir=self.patches)
        self.built: list = []
        self.trees: list = []
        self.stamp = {"pin": "a" * 40, "patches": self.digest("0001-dump.patch")}
        for patch in (mock.patch.dict(trees.FAMILIES, {ENGINE: family}), mock.patch.object(trees, "pin", return_value="a" * 40), mock.patch.object(trees, "make_tree", side_effect=self.make_tree),
                      mock.patch.object(variants, "build", side_effect=self.build), mock.patch.object(variants, "load", side_effect=self.load), mock.patch.object(improve.Hands, "_stamp", lambda hands, spec: self.stamp)):
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def patch_digest(directory: str, names: tuple) -> str:
        digest = hashlib.sha256()
        for name in names:
            with open(os.path.join(directory, name), "rb") as stream:
                digest.update(name.encode() + b"\0" + stream.read() + b"\0")
        return digest.hexdigest()

    def digest(self, *names: str) -> str:
        return self.patch_digest(self.patches, names)

    def make_tree(self, family, dest, patches, **kwargs):
        self.trees.append((family, dest, patches))
        return {"family": family, "dest": dest, "patches": [{"name": name} for name in patches]}

    def build(self, family, tree, variant_id, flavour, tests, note=print, out_dir=None, root="/", run=None):
        self.built.append({"id": variant_id, "family": family, "flavour": flavour, "tree": tree})
        return self.built[-1]

    def load(self, variant_id):
        for found in self.built:
            if found["id"] == variant_id:
                return found
        raise variants.VariantError("no variant %s" % variant_id)

    def patch(self, name: str) -> str:
        return "scripts/strata-nemochonk-patches/" + name

    def test_the_variant_has_the_patches_of_the_base_and_this_one_in_order(self):
        found = self.hands.build(self.nc, [self.patch("0003-vocab.patch")])
        self.assertEqual(self.trees[0][2], ["0001-dump.patch", "0003-vocab.patch"])
        self.assertRegex(found, r"^improve-strata-nemochonk-[0-9a-f]{12}$")
        self.assertEqual((self.built[0]["id"], self.built[0]["flavour"]), (found, None))
        self.assertEqual(self.hands.build(self.nc, [self.patch("0003-vocab.patch")]), found)
        self.assertEqual(len(self.built), 1)  # the variant that is built is found
        both = self.hands.build(dataclasses.replace(self.nc, variant=found), [self.patch("0002-avx512.patch")])  # on a base that runs a variant
        self.assertEqual(self.trees[-1][2], ["0001-dump.patch", "0002-avx512.patch", "0003-vocab.patch"])
        self.assertNotEqual(both, found)

    def test_the_build_is_a_step_of_its_own_for_the_load_log_and_is_refused_by_it_after_a_power_off(self):
        """Review 8, finding 4: hours of every core under the GPU lock, with no step in the load log: a power-off there left a record that no step was refused by."""
        steps = []

        @contextlib.contextmanager
        def watching(step, campaign=None, note=print, **more):
            steps.append((step, campaign))
            yield

        with mock.patch.object(powerlog, "watching", watching):
            found = self.hands.build(self.nc, [self.patch("0003-vocab.patch")])
        self.assertEqual(steps, [("overgear improve build %s of t1" % found, "t1")])

        def refused(step, campaign=None, note=print, **more):
            raise powerlog.PowerOffError("the machine went off at 01:05 with this step under way: %s" % step)

        with mock.patch.object(powerlog, "watching", refused), self.assertRaisesRegex(powerlog.PowerOffError, "under way: overgear improve build improve-strata-nemochonk-"):
            self.hands.build(self.nc, [self.patch("0002-avx512.patch")])  # not a refused cure: the loop ends with the sentence (`Loop._do`)
        self.assertEqual(len(self.built), 1)  # nothing was built

    def test_an_arm_of_a_build_that_is_behind_runs_as_a_variant_with_the_patches_of_its_stamp(self):
        self.assertEqual(self.hands.runnable(self.nc), self.nc)  # the tests' engines have no stamp to prove (`arms.REQUIRE_BUILD_STAMP` is off)
        with mock.patch.object(arms, "REQUIRE_BUILD_STAMP", True), mock.patch.object(improve.Hands, "_binary", lambda hands, spec: "/engine"):
            with mock.patch.object(variants, "pinned_stamp", return_value={}):
                self.assertEqual(self.hands.runnable(self.nc), self.nc)  # the build is the repository's
            with mock.patch.object(variants, "pinned_stamp", side_effect=variants.VariantError("built with other patches")):
                found = self.hands.runnable(self.nc)
                self.assertEqual((found.variant, self.trees[0][2]), (self.built[0]["id"], ["0001-dump.patch"]))
                self.assertEqual(self.hands.runnable(found), found)
                self.stamp = None
                with self.assertRaisesRegex(improve.ImproveError, "no arm of it can be measured.*build-strata-nemochonk.sh"):
                    self.hands.runnable(self.nc)

    def test_a_patch_that_the_base_has_is_refused(self):
        with self.assertRaisesRegex(improve.Refused, "has 0001-dump.patch already"):
            self.hands.build(self.nc, [self.patch("0001-dump.patch")])

    def test_a_build_whose_patches_are_not_a_set_of_the_repositorys_is_refused(self):
        self.stamp = {"pin": "a" * 40, "patches": "f" * 64}
        with self.assertRaisesRegex(improve.Refused, "build-strata-nemochonk.sh"):
            self.hands.build(self.nc, [self.patch("0003-vocab.patch")])
        self.stamp = {"pin": "b" * 40, "patches": self.digest("0001-dump.patch")}
        with self.assertRaisesRegex(improve.Refused, "another pin"):
            self.hands.build(self.nc, [self.patch("0003-vocab.patch")])
        self.stamp = None
        with self.assertRaisesRegex(improve.Refused, "no build stamp"):
            self.hands.build(self.nc, [self.patch("0003-vocab.patch")])

    def test_an_option_that_a_patch_of_the_repository_adds_is_refused_with_the_patch_that_has_it(self):
        with open(os.path.join(self.patches, "0003-vocab.patch"), "a", encoding="utf-8") as stream:
            stream.write('+        else if (a == "--draft-vocab") o.vocab = next();\n+  --draft-vocab-size N\n')
        with mock.patch.object(flags, "help_text", return_value="--elastic N"), mock.patch.object(improve.Hands, "_binary", lambda hands, spec: "/engine"):
            with self.assertRaisesRegex(improve.Refused, r"^the engine's help has no --draft-vocab: 0003-vocab.patch of this repository adds it, so build the engine with it first$"):
                self.hands.check(improve.with_args(self.nc, ["--draft-vocab", "/list"]))
            with self.assertRaisesRegex(improve.Refused, "^the engine's help has no --draft$"):
                self.hands.check(improve.with_args(self.nc, ["--draft", "1"]))

    def test_a_tree_that_a_killed_build_left_is_made_again(self):
        with mock.patch.object(variants, "build", side_effect=Killed):
            with self.assertRaises(Killed):
                self.hands.build(self.nc, [self.patch("0002-avx512.patch")])
        os.makedirs(self.trees[0][1])
        with mock.patch.object(trees, "remove_tree", side_effect=lambda dest: os.rmdir(dest)) as removed:
            self.hands.build(self.nc, [self.patch("0002-avx512.patch")])
        self.assertEqual(removed.call_args.args, (self.trees[0][1],))

    def test_a_patch_that_does_not_apply_and_a_build_that_fails_are_refused_cures(self):
        for target, name, error in ((trees, "make_tree", trees.TreeError("does not apply")), (variants, "build", variants.VariantError("does not compile"))):
            with self.subTest(error=error), mock.patch.object(target, name, side_effect=error), self.assertRaisesRegex(improve.Refused, str(error)):
                self.hands.build(self.nc, [self.patch("0002-avx512.patch")])


class CodeJobHandsTest(HandsBase):
    def test_a_port_job_carries_the_patch_of_the_other_llama_cpp_onto_the_engines_pin(self):
        patch = os.path.join(self.work, "scripts", "llama-patches", "0006-x.patch")
        os.makedirs(os.path.dirname(patch))
        with open(patch, "w", encoding="utf-8") as stream:
            stream.write("diff --git a/x b/x\n")
        with mock.patch.object(code, "new", return_value={"id": "c7"}) as made, mock.patch.object(improve.Hands, "_job_of", return_value=None):
            self.assertEqual(self.hands.port_job("improve-t1-small-operations-0006-r1", "llama-next-vulkan", "scripts/llama-patches/0006-x.patch", "What the loop found: small nodes."), "c7")
        kwargs = made.call_args.kwargs
        self.assertEqual((kwargs["kind"], kwargs["family"], kwargs["flavour"], kwargs["change"], kwargs["label"]), ("port", "llama-next", "vulkan", "diff --git a/x b/x\n", "improve-t1-small-operations-0006-r1"))
        self.assertIn("0006-x.patch", kwargs["goal"])
        self.assertIn("What the loop found: small nodes.", kwargs["goal"])
        self.assertTrue(any(check.get("took_effect") for check in kwargs["checks"]))
        with self.assertRaisesRegex(improve.Refused, "no code job could be made"):
            self.hands.port_job("improve-t1-x-r1", "llama-next-vulkan", "scripts/llama-patches/9999-none.patch", "why")

    def test_a_patch_job_of_the_engines_family_with_its_checks_and_one_for_the_new_test(self):
        with mock.patch.object(code, "new", return_value={"id": "c7"}) as made, mock.patch.object(improve.Hands, "_job_of", return_value=None):
            self.assertEqual(self.hands.code_job("improve-t1-card-kernels-r1", "Write it.", ENGINE, "improve_card_kernels"), "c7")
        fields = made.call_args.kwargs
        self.assertEqual((fields["kind"], fields["family"], fields["flavour"], fields["label"], fields["goal"]), ("patch", ENGINE, None, "improve-t1-card-kernels-r1", "Write it."))
        self.assertEqual(fields["patches"], sorted(name for name in os.listdir(trees.FAMILIES[ENGINE].patch_dir) if name.endswith(".patch")))
        self.assertIn("unit", [check["name"] for check in fields["checks"]])
        named = fields["checks"][-1]
        self.assertEqual((named["argv"], named["took_effect"], named["expect"]["stdout_matches"]), (["{build}/nc_unit_test"], True, "improve_card_kernels"))

    def test_the_job_of_an_engine_with_a_kernel_bench_has_its_check_before_the_one_for_the_new_test(self):
        with mock.patch.object(code, "new", return_value={"id": "c7"}) as made, mock.patch.object(improve.Hands, "_job_of", return_value=None):
            self.hands.code_job("improve-t1-card-kernels-r1", "Write it.", ENGINE, "improve_card_kernels")
        named = [check["name"] for check in made.call_args.kwargs["checks"]]
        self.assertEqual(named[-2:], ["kernel-bench", "new-test"])
        bench = made.call_args.kwargs["checks"][-2]
        self.assertEqual(bench, kernel.check_of(ENGINE, self.cfg.get("rocm_path")))
        self.assertTrue(bench["gpu"])
        self.assertFalse(bench.get("took_effect", False))

    def test_the_bench_of_a_job_that_asks_for_a_faster_kernel_judges_the_time(self):
        with mock.patch.object(code, "new", return_value={"id": "c7"}) as made, mock.patch.object(improve.Hands, "_job_of", return_value=None):
            self.hands.code_job("improve-t1-card-kernels-r1", "Write it.", ENGINE, "improve_card_kernels", True)
        self.assertEqual(made.call_args.kwargs["checks"][-2]["argv"][-1], "--faster")

    def test_the_job_of_an_engine_with_no_recipe_has_no_bench_check(self):
        with mock.patch.object(code, "new", return_value={"id": "c7"}) as made, mock.patch.object(improve.Hands, "_job_of", return_value=None), \
                mock.patch.object(kernel, "ENGINE_BENCH", {}):
            self.hands.code_job("improve-t1-card-kernels-r1", "Write it.", ENGINE, "improve_card_kernels")
        self.assertNotIn("kernel-bench", [check["name"] for check in made.call_args.kwargs["checks"]])

    def test_the_job_that_a_killed_step_made_is_found_by_its_label(self):
        root = code.code_root()
        os.makedirs(os.path.join(root, "c3"))
        with mock.patch.object(code, "load", return_value={"id": "c3", "label": "improve-t1-x-r1"}), mock.patch.object(code, "new") as made:
            self.assertEqual(self.hands.code_job("improve-t1-x-r1", "goal", ENGINE, "t"), "c3")
        made.assert_not_called()

    def test_the_job_of_a_family_hears_the_recipe_unless_the_loop_does_not(self):
        path = os.path.join(self.work, "PROFILE.json")
        fsio.write_json(path, {"engine": "llama-vulkan"})
        with mock.patch.object(improve.families, "make_one", return_value="c7") as made, mock.patch.object(machine, "facts", return_value={"key": "k"}), mock.patch.object(improve.Hands, "_job_of", return_value=None):
            for given, heard in (((), True), ((True,), True), ((False,), False)):
                with self.subTest(given=given):
                    self.assertEqual(self.hands.family_job("improve-t1-matrix-products-r1", "vk-matvec", {"sid": "s", "file": path}, "What was found.", *given), "c7")
                    reading, *asked = made.call_args.args
                    self.assertEqual((reading.campaign, reading.doc, reading.facts, asked), (self.c, {"engine": "llama-vulkan"}, {"key": "k"}, ["vk-matvec", "improve-t1-matrix-products-r1", "What was found.", heard]))

    def test_the_job_of_a_family_has_the_machines_figures_measured_when_no_file_has_them(self):
        """A round that made its findings before the PC started again with another MemTotal, or before a program that measures was changed, goes on with a machine file that is not used any more (2026-12-30)."""
        path = os.path.join(self.work, "PROFILE.json")
        fsio.write_json(path, {"engine": "llama-vulkan"})
        given = ("improve-t1-matrix-products-r1", "vk-matvec", {"sid": "s", "file": path}, "What was found.")
        with mock.patch.object(improve.families, "make_one", return_value="c7") as made, mock.patch.object(machine, "facts", return_value={"vram_read_gbps": 905.0}) as facts, mock.patch.object(improve.Hands, "_job_of", return_value=None):
            self.assertEqual(self.hands.family_job(*given), "c7")
            self.assertEqual((facts.call_args.args, facts.call_args.kwargs["config"], facts.call_args.kwargs.get("measure", True)), ((self.root,), self.cfg, True))
            made.reset_mock()
            for error in (series.SeriesError("the card is not free"), machine.MachineError("the RAM test needs at least 8 GiB")):  # of the machine and not of the job: a cure that is refused is never tried again
                with self.subTest(error=error), self.assertRaises(type(error)):
                    facts.side_effect = error
                    self.hands.family_job(*given)
            made.assert_not_called()

    def test_an_engine_whose_jobs_are_not_built_is_refused(self):
        with self.assertRaisesRegex(improve.Refused, "llama-hip"):
            self.hands.code_job("l", "goal", "llama-hip", "t")


class UpstreamHandsTest(HandsBase):
    LABEL = "improve-t1-read-trial-upstream-11111111"

    def setUp(self):
        super().setUp()
        self.scouts: list = []
        self.start(scout, "run", side_effect=self.fake_run)
        self.start(scout, "make", side_effect=self.fake_make)
        self.start(scout, "read", side_effect=lambda name: self.scouts[int(name[1:]) - 1])
        self.kept, self.left, self.die = [{"sha": "a" * 40}], [], False

    def fake_run(self, family, max_candidates=None, note=print, architectures=None, about=None, label=None):
        name = "s%d" % (len(self.scouts) + 1)
        os.makedirs(os.path.join(scout.scouts_root(), name))
        self.scouts.append({"id": name, "family": family, "pin": "1" * 40, "about": about, "label": label, "candidates": self.kept, "left_out": self.left, "max": max_candidates})
        return name

    def fake_make(self, name, model, context=None, note=print):
        self.scouts[int(name[1:]) - 1].update(batch="b4", made=(model, context))
        if self.die:
            raise Killed("after the batch")
        return "b4"

    def test_the_upstream_jobs_are_the_scouts_batch(self):
        self.die = True
        with self.assertRaises(Killed):
            self.hands.upstream_jobs(self.LABEL, "llama-vulkan", "MUL_MAT,FLASH_ATTN_EXT")
        self.assertEqual(self.hands.upstream_jobs(self.LABEL, "llama-vulkan", "MUL_MAT,FLASH_ATTN_EXT"), "b4")  # found by its label: no second scout
        self.assertEqual(len(self.scouts), 1)
        made = self.scouts[0]
        self.assertEqual((made["family"], made["about"], made["label"], made["max"], made["made"]), ("llama", ["MUL_MAT", "FLASH_ATTN_EXT"], self.LABEL, None, (self.model_id, CONTEXT)))

    def test_a_scout_that_a_kill_left_without_a_batch_is_made_again(self):
        self.fake_run("llama", label=self.LABEL)
        self.assertEqual(self.hands.upstream_jobs(self.LABEL, "llama-vulkan", "MUL_MAT"), "b4")
        self.assertEqual(len(self.scouts), 2)

    def test_what_is_refused_and_what_waits(self):
        self.kept = []
        with self.assertRaisesRegex(improve.Refused, "^no merged change of llama after 11111111 names MUL_MAT$") as refused:
            self.hands.upstream_jobs(self.LABEL, "llama-vulkan", "MUL_MAT")
        self.assertFalse(refused.exception.again)
        for error, again in ((scout.MirrorError("no network"), True), (scout.ScoutError("the table is broken"), False)):
            with self.subTest(error), mock.patch.object(scout, "run", side_effect=error), self.assertRaisesRegex(improve.Refused, str(error)) as refused:
                self.hands.upstream_jobs(self.LABEL, "llama-vulkan", "MUL_MAT")
            self.assertEqual(refused.exception.again, again)


class SpeedOfTest(HandsBase):
    """The speed series of a code job that a loop made."""

    LABEL = "improve-t1-card-kernels-r1"
    JOB = {"id": "c7", "label": LABEL, "flavour": None, "tree": {"family": ENGINE, "pin": "a" * 40, "patches": [{"name": "0001-x.patch", "sha256": "b" * 64}]}}

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(code, "load", side_effect=lambda code_id: {**self.JOB, "id": code_id})
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, directory: str = "improve", job: str | None = "c7", reading: bool = False, stands: arms.ArmSpec | None = None, workloads: tuple = ("u2", "ccn", "w4")) -> None:
        doc = improve.fresh("t1", arm(), "a test", list(workloads))
        if stands is not None:
            doc["base"] = {"arm": dataclasses.asdict(stands), "from": "series improve-r1-best"}
        doc["rounds"] = [{"plan": [{"job": None, "reading": True}, {"job": job, "reading": reading}]}]
        os.makedirs(os.path.join(self.c.dir, directory), exist_ok=True)
        fsio.write_json(os.path.join(self.c.dir, directory, improve.IMPROVE_JSON), doc)

    def test_a_code_job_of_the_loop_has_its_speed(self):
        for reading, workloads in ((False, ["u2", "ccn"]), (True, ["u2", "ccn", "w4"])):
            with self.subTest(reading=reading):
                self.write(reading=reading)
                self.assertEqual(improve.speed_of("c7"), {
                    "code": "c7", "exam": None, "campaign": "t1", "sid": "speed-c7", "old_variant": code.base_variant_id(self.JOB["tree"], None),
                    "spec": {"model_id": "m", "engine": ENGINE, "options": {"max_context": self.c.state["invariants"]["context"]}, "config_patch": None, "workloads": workloads}, "numerics": True})

    def test_the_speed_is_of_the_arm_the_loop_stands_at(self):
        patch = {SECTION: {"extra_args": ["--chunk", "512"]}}
        self.write(stands=arm(options={"max_context": 1, "spec": 3}, config_patch=patch, variant="other-x-1"))
        found = improve.speed_of("c7")
        self.assertEqual((found["spec"]["options"], found["spec"]["config_patch"]), ({"max_context": self.c.state["invariants"]["context"], "spec": 3}, patch))
        self.assertNotIn("other-x-1", json.dumps(found))  # both sides are the pin with firemine's patches: the job was built on that

    def test_a_job_that_no_loop_made_has_none(self):
        self.write(job="c8")
        self.assertIsNone(improve.speed_of("c7"))  # the label is no proof
        self.assertIsNotNone(improve.speed_of("c8"))
        for label in (None, "family-x", "improve-t2-card-kernels-r1"):
            with self.subTest(label=label), mock.patch.object(code, "load", return_value={**self.JOB, "id": "c8", "label": label}):
                self.assertIsNone(improve.speed_of("c8"))

    def test_a_job_of_a_loop_that_was_put_aside_has_its_speed(self):
        self.write(job=None, stands=arm(options={"spec": 3}))
        self.write("improve-night", reading=True, workloads=("u5",))
        found = improve.speed_of("c7")["spec"]
        self.assertEqual((found["options"]["spec"], found["workloads"]), (3, ["u2", "ccn", "w4"]))
        os.unlink(os.path.join(self.c.dir, "improve", improve.IMPROVE_JSON))
        self.assertIsNone(improve.speed_of("c7"))


class FindingsHandsTest(HandsBase):
    def setUp(self):
        super().setUp()
        self.start(improve.Hands, "_larger_steps", return_value="1024:2048")  # LargerStepsHandsTest: they are measured with starts of the engine

    def test_the_profile_is_one_of_its_own_series_on_the_loops_workloads_without_the_long_prompt(self):
        self.hands = improve.Hands(self.c, self.cfg, ["u2", "w2", "w4"], root=self.root, note=self.notes.append, rules=self.RULES)
        made = []
        with mock.patch.object(profile, "companions", side_effect=lambda c, config, spec, names, sid: made.append((spec.name, names, sid)) or [dataclasses.replace(spec, name="base-timing", workloads=names)]), \
                mock.patch.object(profile, "report", side_effect=lambda c, sid: {"arm": "base"}) as report:
            found = self.hands.profile(self.base, "improve-r1-profile")
        self.assertEqual(made, [("base", ["u2", "w2"], "improve-r1-profile")])
        self.assertEqual((self.ran, report.call_args.args), (["base-timing"], (self.c, "improve-r1-profile")))
        self.assertEqual(found, {"sid": "improve-r1-profile", "file": os.path.join(self.c.dir, "profile", "improve-r1-profile", "PROFILE.json")})

    def test_an_engine_without_the_options_that_its_profile_reads_is_said_before_an_arm_runs(self):
        """The profile of strata-nemochonk is two runs with the engine's step timers on: a build without them would fail twice and say nothing of why."""
        timed = improve.with_args(dataclasses.replace(self.base, name="base-timing", workloads=["u2"]), ["--step-times", "64"])
        with mock.patch.object(profile, "companions", return_value=[timed]), mock.patch.object(flags, "help_text", return_value="--elastic N"), \
                mock.patch.object(improve.Hands, "_patch_with", lambda hands, flag, engine: "0003-decode.patch"):
            with self.assertRaisesRegex(improve.ImproveError, "cannot be profiled: the engine's help has no --step-times: 0003-decode.patch of this repository adds it"):
                self.hands.profile(self.base, "improve-r1-profile")
        self.assertEqual(self.ran, [])

    def hip(self) -> arms.ArmSpec:
        self.cfg["llama"]["llama-hip"] = {**self.cfg["llama"].get("llama-hip", {}), "server_bin": self.cfg["llama"]["llama-vulkan"]["server_bin"]}
        return dataclasses.replace(self.base, engine="llama-hip")

    def test_an_engine_with_no_logger_is_profiled_by_the_arms_of_its_base(self):
        """Nothing is started for the profile alone: the pair is the one that the explorations of the round are read beside."""
        spec = dataclasses.replace(self.hip(), config_patch={"llama": {"llama-hip": {"extra_args": ["--prio", "2"]}}})
        with mock.patch.object(profile, "companions", side_effect=AssertionError("a logger was started")):
            made = self.hands.profile(spec, "improve-r1-profile")
            self.assertEqual(self.ran, ["base1", "base2"])
            with open(made["file"], encoding="utf-8") as stream:
                doc = json.load(stream)
            self.assertEqual((made["sid"], doc["engine"], doc["plain"]["from"], doc["plain"]["warnings"]), ("improve-r1-profile", "llama-hip", "improve-r1-pair/base1", []))
            start = doc["plain"]["start"]
            self.assertEqual((sorted(start), start["options"]["max_context"], start["flags"]["--prio"], "--port" in start["flags"]), (["env", "flags", "options"], CONTEXT, "2", False))
            with open(os.path.join(os.path.dirname(made["file"]), "PROFILE.md"), encoding="utf-8") as stream:
                self.assertIn("improve-r1-pair/base1", stream.read())
            self.assertEqual(self.hands.against(spec, ["u2", "w2"]), "improve-r1-pair/base1")  # what the explorations ask for
            self.hands.profile(spec, "improve-r2-profile")
        self.assertEqual(self.ran, ["base1", "base2"])
        with mock.patch.object(machine, "facts", side_effect=AssertionError("the card was measured for no floor")), mock.patch.object(findings, "tensor_groups", return_value={}), \
                mock.patch.object(flags, "unused", return_value={"unused": []}):
            found = self.hands.findings(made, spec)
        self.assertEqual((found["parts"], found["start"]), ([], start))
        self.assertIn("ladder-trial", [each["id"] for each in found["findings"]])

    def test_the_start_of_a_strata_engine_has_the_words_of_its_file(self):
        """Its command line is the Python server's: the words of the engine and its variables are in a file that the launch writes."""
        spec = changes.with_change(dataclasses.replace(self.base, engine="strata-q4"), {"extra_args": ["--spec-depth", "4"], "env": {"STRATA_X": "1"}})
        os.makedirs(os.path.join(self.c.dir, "series", "s", "arms", "base1"))
        fsio.write_json(os.path.join(self.c.dir, "series", "s", "arms", "base1", "arm.json"),
                        {"argv": ["python3", "server.py", "--config", "run.json", "--port", "9"], "options": {"max_context": CONTEXT}, "env_set": {"HSA": "1", "STRATA_X": "0"}})
        doc = profile.plain(self.c, "improve-r1-profile", "s/base1", spec)
        self.assertEqual(doc["plain"], {"start": {"options": {"max_context": CONTEXT}, "flags": {"--config": "run.json", "--spec-depth": "4"}, "env": {"HSA": "1", "STRATA_X": "1"}}, "from": "s/base1", "warnings": []})
        with self.assertRaisesRegex(phases.PhaseError, "the arm s/base9 left no record"):
            profile.plain(self.c, "improve-r1-profile", "s/base9", spec)

    def test_the_findings_are_asked_with_the_machine_the_intake_the_bytes_and_the_engines_switches(self):
        path = os.path.join(self.work, "PROFILE.json")
        fsio.write_json(path, {"engine": ENGINE, "nemochonk": {"warnings": ["one window left out"]}})
        asked = {}

        def ask(doc, facts, intake, groups, flags_doc, table=None, notes=None, drafting=None, steps=None, cache_room=None):
            asked.update(doc=doc, facts=facts, intake=intake, groups=groups, flags=flags_doc, drafting=drafting, steps=steps, cache_room=cache_room)
            notes.append("a note of the rules")
            return [finding("a", WORDS)]

        with mock.patch.object(machine, "facts", return_value={"key": "k"}) as facts, mock.patch.object(findings, "tensor_groups", return_value={"g": 1}), mock.patch.object(findings, "ask", side_effect=ask), \
                mock.patch.object(findings, "parts", return_value=[{"part": "trunk"}]), mock.patch.object(flags, "unused", return_value={"unused": []}) as unused, \
                mock.patch.object(findings, "reader", return_value=mock.Mock(start={"flags": {"-c": "4096"}, "options": {"spec": 3}, "env": {}})) as reader:
            found = self.hands.findings({"sid": "s", "file": path}, self.base)
        self.assertEqual((found["parts"], [each["id"] for each in found["findings"]], found["notes"]), ([{"part": "trunk"}], ["a"], ["a note of the rules", "the profile: one window left out"]))
        self.assertEqual(found["start"], {"flags": {"-c": "4096"}, "options": {"spec": 3}, "env": {}})  # what the engine that was profiled ran with, the launcher's own choices among them
        self.assertEqual((reader.call_args.args[0]["engine"], reader.call_args.args[1], reader.call_args.args[3]), (ENGINE, {"key": "k"}, {"g": 1}))
        self.assertEqual((asked["facts"], asked["intake"]["slug"], asked["groups"], asked["flags"], asked["drafting"], asked["steps"], asked["cache_room"]), ({"key": "k"}, "t1", {"g": 1}, {"unused": []}, None, "1024:2048", None))
        self.assertEqual(facts.call_args.kwargs["config"], self.cfg)
        self.assertEqual(unused.call_args.args[0], "llama-vulkan")

    def test_the_findings_of_llama_cpp_are_asked_with_what_a_draft_costs_on_the_arms_of_the_campaign(self):
        shutil.copytree(MEASURED, self.c.dir, dirs_exist_ok=True)
        path = os.path.join(self.work, "PROFILE.json")
        fsio.write_json(path, {"engine": "llama-vulkan", "llama": {"warnings": [], "start": start_of(measured(THREE)[0][1])}})
        with mock.patch.object(machine, "facts", return_value={}), mock.patch.object(findings, "tensor_groups", return_value={}), mock.patch.object(findings, "ask", return_value=[]) as ask, \
                mock.patch.object(findings, "parts", return_value=[]), mock.patch.object(findings, "reader", return_value=mock.Mock(start={})), mock.patch.object(flags, "unused", return_value={"unused": []}):
            self.hands.findings({"sid": "s", "file": path}, self.base)
        cost = ask.call_args.kwargs["drafting"]
        self.assertEqual((round(cost["cutoff"], 2), cost["workload"], len(cost["arms"])), (0.14, "u2", 4))

    def test_the_findings_of_llama_cpp_are_asked_with_the_room_for_an_expert_cache(self):
        path = os.path.join(self.work, "PROFILE.json")
        fsio.write_json(path, {"engine": "llama-vulkan", "llama": {"warnings": []}})
        with mock.patch.object(machine, "facts", return_value={}), mock.patch.object(findings, "tensor_groups", return_value={}), mock.patch.object(findings, "ask", return_value=[]) as ask, \
                mock.patch.object(findings, "parts", return_value=[]), mock.patch.object(findings, "reader", return_value=mock.Mock(start={})), mock.patch.object(flags, "unused", return_value={"unused": []}), \
                mock.patch.object(findings, "drafting_of", return_value=None), mock.patch.object(improve.screen, "base_row", return_value={"cpu_moe_layers": 4, "cache_room_mib": 6464}):
            self.hands.findings({"sid": "s", "file": path}, self.base)
        self.assertEqual(ask.call_args.kwargs["cache_room"], 6464)

    def test_an_old_profile_is_read_again_from_its_logs(self):
        """A loop that finished before the profile said where the time of a reading goes looks again with no arm on the card."""
        path, old = os.path.join(self.work, "PROFILE.json"), {"arm": "base", "engine": "llama-vulkan", "llama": {"warnings": [], "read_graph": {"nodes": 1196}}}
        fsio.write_json(path, old)
        new = {**old, "llama": {"warnings": [], "read_graph": None}}
        log = os.path.join(self.c.dir, "series", "s", "arms", "base-perf", "engine.log")
        with mock.patch.object(profile, "report", return_value=new) as report, mock.patch.object(machine, "facts", return_value={}), mock.patch.object(findings, "tensor_groups", return_value={}), \
                mock.patch.object(findings, "ask", return_value=[]) as ask, mock.patch.object(findings, "parts", return_value=[]), mock.patch.object(findings, "reader", return_value=mock.Mock(start={})), \
                mock.patch.object(findings, "drafting_of", return_value=None), mock.patch.object(flags, "unused", return_value={"unused": []}):
            self.hands.findings({"sid": "s", "file": path}, self.base)
            self.assertEqual((report.call_count, ask.call_args.args[0]), (0, old))  # the logs are gone: as it is
            os.makedirs(os.path.dirname(log))
            open(log, "w", encoding="utf-8").close()
            self.hands.findings({"sid": "s", "file": path}, self.base)
            self.assertEqual((report.call_args.args, ask.call_args.args[0]), ((self.c, "s"), new))
            fsio.write_json(path, new)
            self.hands.findings({"sid": "s", "file": path}, self.base)
            self.assertEqual(report.call_count, 1)  # once
        self.assertEqual(self.ran, [])

    def test_switches_that_cannot_be_listed_are_a_note(self):
        path = os.path.join(self.work, "PROFILE.json")
        fsio.write_json(path, {"engine": ENGINE, "nemochonk": {"warnings": []}})
        with mock.patch.object(machine, "facts", return_value={}), mock.patch.object(findings, "tensor_groups", return_value={}), mock.patch.object(findings, "ask", return_value=[]), \
                mock.patch.object(findings, "parts", return_value=[]), mock.patch.object(findings, "reader", return_value=mock.Mock(start={})), mock.patch.object(flags, "unused", side_effect=flags.FlagsError("no help")):
            self.assertIn("no help", self.hands.findings({"sid": "s", "file": path}, self.base)["notes"][0])


class AdviceHandsTest(HandsBase):
    """What the hands ask of the recipes: with the campaign's intake, the traits of its model, and the build of the engine for what lost."""

    TRAITS = {"moe": False, "drafter": "dflash2", "swa": True}
    MOMENT = "2026-12-19T10:00:00+01:00"

    def setUp(self):
        super().setUp()
        with open(os.path.join(self.c.dir, "intake.json"), encoding="utf-8") as stream:
            self.intake = json.load(stream)
        self.intake.update(hardware_key="card", sizes={"weights_bytes": 1000})
        self.intake["model"]["quant"] = {"formats": {"Q8_0": 900}}
        fsio.write_json(os.path.join(self.c.dir, "intake.json"), self.intake)
        self.traits = self.start(cookbook, "traits_of", return_value=self.TRAITS)
        self.build = {"family": "llama", "pin": "a" * 40, "patches": "b" * 64}
        self.build_of.return_value = self.build

    def recipe(self, *cures: tuple, arch: str = "gemma", tried: tuple = (), **facts) -> None:
        """An entry of another campaign with the traits of this one's model: `cures` are (the change, its percent on u2)."""
        found = [{"cure": " ".join(changes.words(change)), "key": cookbook.cure_key({"kind": "arm", **change}), "change": change, "class": {"exact": None, "numerics": None}, "findings": [], "with": [], "series": "s1",
                  "verdicts": {"u2": stats.FASTER if pct > 0 else stats.SLOWER}, "change_pct": {"u2": pct}, "outcome": "faster" if pct > 0 else "slower"} for change, pct in cures]
        seen = [{"cure": key.split(" ", 1)[1], "key": key, "with": [], "says": "worse", "change_pct": {"u2": -2.0}, "source": "improve-r1-e1", "at": self.MOMENT} for key in tried]
        cookbook.put({"arch": arch, "engine": "llama-vulkan", "memory": "vram"}, {
            "campaign": "cousin", "measured": self.MOMENT, "values_measured": None, "patches_measured": None, "cures_measured": self.MOMENT, "model": "m", "traits": self.TRAITS, "weights_bytes": 1000, "format": "Q8_0",
            "context": CONTEXT, "card": "card", "build": self.build, "base": None, "base_gap_pct": {}, "values": [], "patches": [], "cures": found, "tried": seen, "closed_under": [], "singles": [], "baseline": {}, "adopted": None, "phase_minutes": {}, **facts}, self.work)

    def test_the_words_the_winners_and_the_losers_are_those_of_the_traits_of_the_model(self):
        self.recipe(({"options": {"spec": 5}}, 14.5), ({"env": {"NAME": "1"}}, -4.0), tried=("arm --x",))
        self.assertEqual(self.hands.worked("llama-vulkan"), {"arm spec": "`spec=5` was faster in cousin (2026-12-19, u2 +14.5 %)"})
        self.assertEqual(list(self.hands.seen("llama-vulkan")), ["arm --x"])
        self.assertEqual([(seed["key"], seed["change"]) for seed in self.hands.seeds("llama-vulkan")], [("arm spec", {"options": {"spec": 5}})])
        self.assertEqual(self.hands.lost("llama-vulkan"), [{"settings": {"NAME": "1"}, "why": "`NAME=1` was slower in cousin (2026-12-19, u2 -4.0 %)", "skips": True}])
        for call in self.traits.call_args_list:
            self.assertEqual((call.args[0].dir, call.args[1]), (self.c.dir, self.cfg["data_dir"]))
        self.workloads = ["w2"]  # none of those that were slower
        self.assertEqual(self.new_hands().lost("llama-vulkan"), [])
        self.build_of.return_value = None  # which build the engine is, is not known: nothing is left out
        self.assertEqual(self.hands.lost("llama-vulkan"), [])

    def test_a_model_whose_traits_are_not_known_has_the_words_of_every_architecture_and_no_winner_of_its_own(self):
        """The drafters phase was skipped, or the model is not registered any more: the advice is what it was before a recipe had traits."""
        self.recipe(({"options": {"spec": 5}}, 14.5), ({"env": {"NAME": "1"}}, -4.0), tried=("arm --x",), traits=None)
        self.traits.return_value = None
        self.assertEqual((list(self.hands.worked("llama-vulkan")), list(self.hands.seen("llama-vulkan"))), (["arm spec"], ["arm --x"]))
        self.assertEqual(self.hands.seeds("llama-vulkan"), [])
        self.assertEqual([loss["skips"] for loss in self.hands.lost("llama-vulkan")], [False])  # it shares the build and the card alone

    def test_what_lost_under_other_conditions_is_not_left_out_and_what_the_campaign_closed_so_is_tried_again(self):
        """The disk was another one and the card's queue the slow one (2026-12-28): the word of then holds for then."""
        then = [{"levers": ["arm NAME", "arm --min-p", "arm --x"], "copy_queue": "compute"}]
        self.recipe(({"env": {"NAME": "1"}}, -4.0), ({"extra_args": ["--min-p", "0.1"]}, -3.0), tried=("arm --x",), closed_under=then)
        self.assertEqual(len(self.hands.lost("llama-vulkan")), 2)  # the configuration of the launcher has no variable of the queue: as then
        self.assertEqual(self.hands.reopened("llama-vulkan"), [])
        self.cfg["llama"]["llama-vulkan"]["env"] = {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}
        self.assertEqual(self.hands.lost("llama-vulkan"), [])
        self.assertEqual(self.hands.reopened("llama-vulkan"), [])  # another campaign closed it: its own loop looks at it again
        os.remove(os.path.join(self.work, cookbook.path_of({"arch": "gemma", "engine": "llama-vulkan", "memory": "vram"})))
        self.recipe(({"env": {"NAME": "1"}}, -4.0), ({"extra_args": ["--min-p", "0.1"]}, -3.0), tried=("arm --x",), closed_under=then, campaign=self.intake["slug"], arch=self.intake["model"]["arch"])
        again = self.hands.reopened("llama-vulkan")
        self.assertEqual([(item["lever"], item["key"], item["change"]) for item in again], [("arm NAME", "arm NAME", {"env": {"NAME": "1"}}), ("arm --x", "arm --x", None)])  # the sampling is not a loop's to change
        self.assertEqual(again[0]["why"], "arm NAME was slower in %s (2026-12-19), but under other conditions: compute queue then, universal queue now" % self.intake["slug"])

    def test_a_finished_loop_is_offered_again_until_a_round_heard_of_what_was_closed_under_other_conditions(self):
        self.cfg["llama"]["llama-vulkan"]["env"] = {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}
        self.recipe(({"env": {"NAME": "1"}}, -4.0), ({"env": {"OTHER": "1"}}, -4.0), closed_under=[{"levers": ["arm NAME", "arm OTHER"], "copy_queue": "compute"}], campaign=self.intake["slug"],
                    arch=self.intake["model"]["arch"])

        def levers() -> list:
            return [item["lever"] for item in improve.reopened(self.c, "llama-vulkan", self.cfg, self.work)]

        self.assertEqual(levers(), ["arm NAME", "arm OTHER"])  # there is no loop yet
        doc = improve.fresh(self.c.state["slug"], self.base, "the baseline", ["u2"])
        round_ = {"n": 1, "rebuilt": False, "plan": [{"state": "waiting", "lever": "arm OTHER"}, {"state": "tried", "lever": "arm NAME"}]}
        record = {"started": self.MOMENT, "engine": "llama-vulkan", "env_set": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}}
        arm = os.path.join(self.c.dir, "explore", "improve-r1-e1", "arm.json")
        os.makedirs(os.path.dirname(arm))
        for heard, ran, left in (([], record, ["arm NAME", "arm OTHER"]), (["arm NAME", "arm OTHER"], record, ["arm OTHER"]), (["arm NAME", "arm OTHER"], {**record, "env_set": {}}, ["arm NAME", "arm OTHER"])):
            with self.subTest(heard=heard, queue=ran["env_set"]), mock.patch.object(improve, "load", return_value={**doc, "rounds": [{**round_, "again": heard}]}):
                fsio.write_json(arm, ran)
                self.assertEqual(levers(), left)  # one that the round left waiting is still to be tried, and so is what it heard of under the conditions of before

    def test_a_round_is_elsewhere_when_its_arms_ran_under_other_conditions_and_its_build_is_the_binarys_matter(self):
        self.intake["engines"]["llama-vulkan"]["config"] = {"cpu_moe_layers": 3}
        fsio.write_json(os.path.join(self.c.dir, "intake.json"), self.intake)
        round_ = {"n": 2, "base": {"arm": dataclasses.asdict(self.base)}}
        self.assertEqual(self.hands.elsewhere(round_), {})  # it ran nothing
        old, new = ({"started": self.MOMENT, "engine": "llama-vulkan", "memory_start": {"mem_available": free * 2**30}, "build_stamp": {"pin": pin * 40, "patches": "b" * 64}} for free, pin in ((40, "c"), (54, "a")))
        for name, record in (("improve-r2-pair/arms/base1", old), ("improve-r20-pair/arms/base1", new)):
            path = os.path.join(self.c.dir, "series", name, "arm.json")
            os.makedirs(os.path.dirname(path))
            fsio.write_json(path, record)
        self.assertEqual(self.hands.elsewhere(round_), {})  # 7 GiB between 40 and the middle of the newest arms, 47
        for number in range(3):
            path = os.path.join(self.c.dir, "explore", "e%d" % number, "arm.json")
            os.makedirs(os.path.dirname(path))
            fsio.write_json(path, new)
        self.assertEqual(self.hands.elsewhere(round_), {"ram_free_gib": (40, 54)})

    def test_a_change_that_is_not_a_loops_to_make_is_no_winner_to_try(self):
        """A series that a person made can judge anything: the K/V type, the context and the sampling of a model are the user's."""
        self.recipe(({"options": {"spec": 5}}, 4.0), ({"extra_args": ["--min-p", "0.1"]}, 30.0), ({"extra_args": ["--cache-type-k", "f16"]}, 20.0), ({"options": {"kv": "f16"}}, 10.0))
        self.assertEqual([seed["key"] for seed in self.hands.seeds("llama-vulkan")], ["arm spec"])


class BaseArmTest(HandsBase):
    """The arm that the loop begins with: the one given, else the adopted one, else what the confirm judged, else the baseline's."""

    def base_arm(self, base_file: str | None = None) -> tuple:
        return improve.base_arm(self.c, self.cfg, base_file)

    def test_the_arm_file_that_is_given(self):
        spec, origin = self.base_arm(self.spec_file("mine", config_patch={"llama": {"llama-vulkan": {"extra_args": ["--x"]}}}))
        self.assertEqual((improve.engine_args(spec), origin), (["--x"], "the arm file %s" % os.path.join(self.work, "mine.json")))

    def test_the_adopted_arm_without_the_part_of_its_patch_that_the_configuration_holds(self):
        patch = {"llama": {"llama-vulkan": {"extra_args": ["--promote", "8"], "env": {"A": "1"}}}}
        os.makedirs(os.path.join(self.c.dir, "adopt"))
        fsio.write_json(os.path.join(self.c.dir, "adopt", "ADOPT.json"), {"arm": {"name": "promote8", "model_id": self.model_id, "engine": "llama-vulkan", "options": {"max_context": CONTEXT}, "sampled": False,
                                                                               "config_patch": patch}, "start": {"engine": "llama-vulkan", "options": {"max_context": CONTEXT}}})
        spec, origin = self.base_arm()
        self.assertEqual((spec.config_patch, origin), (patch, "the arm that the campaign adopted (promote8)"))  # not in the configuration: the arm carries it
        self.cfg["llama"]["llama-vulkan"]["extra_args"] = ["--promote", "8"]
        self.assertEqual(self.base_arm()[0].config_patch, {"llama": {"llama-vulkan": {"env": {"A": "1"}}}})  # the words are in it: laid over it again, the engine would be told twice
        self.cfg["llama"]["llama-vulkan"]["env"] = {"A": "1"}
        self.assertIsNone(self.base_arm()[0].config_patch)

    def test_an_adoption_recorded_before_sampled_and_config_patch_were_kept_is_read(self):
        # huihui-qwen3-5-4b's ADOPT.json of 2026-12-10: its arm names only file, name, model_id, engine and options
        os.makedirs(os.path.join(self.c.dir, "adopt"))
        fsio.write_json(os.path.join(self.c.dir, "adopt", "ADOPT.json"), {"arm": {"file": "winner.json", "name": "llama-vulkan", "model_id": self.model_id, "engine": "llama-vulkan",
                                                                               "options": {"max_context": CONTEXT}}, "start": {"engine": "llama-vulkan", "options": {"max_context": CONTEXT}}})
        spec, origin = self.base_arm()
        self.assertEqual((spec.engine, spec.options, spec.config_patch, spec.sampled), ("llama-vulkan", {"max_context": CONTEXT}, None, False))
        self.assertEqual(origin, "the arm that the campaign adopted (llama-vulkan)")

    def confirmed(self, words: dict) -> None:
        self.c.state["phases"]["confirm"].update(status="done", series_before=["old"], decision="kept")
        self.c.save()
        planned = {"kind": "abba", "arms": [{"name": name, "model_id": self.model_id, "engine": "llama-vulkan", "options": {"max_context": CONTEXT}, "extra_argv": extra, "env": {}, "workloads": ["u2"]}
                                            for name, extra in (("A1", []), ("B1", ["--new"]), ("B2", ["--new"]), ("A2", []))], "compare": [{"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": ["u2"], "targets": {}}]}
        for sid in ("old", "c1", "improve-r1-best"):  # a series of a phase before, the confirm's and one of the loop
            os.makedirs(os.path.join(self.c.dir, "series", sid))
            fsio.write_json(os.path.join(self.c.dir, "series", sid, "SERIES.json"), {"sid": sid, **planned, "order": ["A1", "B1", "B2", "A2"]})
            fsio.write_json(os.path.join(self.c.dir, "series", sid, "RESULT.json"), {"compare": [{workload: {"word": word} for workload, word in words.items()}]})

    def test_the_new_arm_of_the_confirm_that_called_it_faster(self):
        self.confirmed({"u2": "faster", "w2": "no difference measured"})
        spec, origin = self.base_arm()
        self.assertEqual((spec.extra_argv, origin), (["--new"], "the new arm of series c1"))

    def test_the_old_arm_of_a_confirm_that_did_not(self):
        self.confirmed({"u2": "faster", "w2": "slower"})
        self.assertEqual((self.base_arm()[0].extra_argv, self.base_arm()[1]), ([], "the old arm of series c1, whose new one was not kept"))

    def test_the_baselines_arm_of_the_engine_that_the_intake_chose(self):
        with self.assertRaisesRegex(improve.ImproveError, "--base"):
            self.base_arm()
        os.makedirs(os.path.join(self.c.dir, "series", "baseline"))
        fsio.write_json(os.path.join(self.c.dir, "series", "baseline", "SERIES.json"), {"sid": "baseline", "arms": [{"name": engine, "model_id": self.model_id, "engine": engine, "options": {}, "workloads": ["u2"]}
                                                                                                                for engine in ("llama-hip", "llama-vulkan")]})
        self.assertEqual((self.base_arm()[0].engine, self.base_arm()[1]), ("llama-vulkan", "the baseline's arm of llama-vulkan"))


class CommandBase(HandsBase):
    def setUp(self):
        super().setUp()
        self.submitted: list = []
        for target, name, value in ((jobs, "submit", lambda c, argv: self.submitted.append(list(argv)) or "j1"), (jobs, "announce", lambda c, job: print("announced %s" % job)),
                                    (findings, "load_table", lambda engine: {"engine": engine, "not_a_speed_switch": []})):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.arm_file = self.spec_file("mine")

    def improve_dir(self, *names: str) -> str:
        return os.path.join(self.c.dir, "improve", *names)

    def submit(self, *argv: str) -> tuple:
        return self.cli("improve", "t1", *argv)


REAL_LOAD_TABLE = findings.load_table  # `CommandBase` puts a stand-in in its place
REAL_RUN_ARM = arms.run_arm  # and `HandsBase` one in this one's


class SubmitTest(CommandBase):
    def test_every_engine_is_taken_and_a_name_that_is_none_is_not(self):
        with mock.patch.object(findings, "load_table", REAL_LOAD_TABLE):
            for engine in ("llama-vulkan", "llama-hip", "strata-q4", "strata"):
                with self.subTest(engine):
                    shutil.rmtree(self.improve_dir(), ignore_errors=True)
                    self.assertEqual(self.submit("--base", self.spec_file("of-" + engine, engine=engine))[0], 0)
                    self.assertEqual(improve.load(self.improve_dir())["engine"], engine)
            made = len(self.submitted)
            code_, _, err = self.submit("--base", self.spec_file("tomorrow", engine="llama-of-tomorrow"))
        self.assertEqual((code_, made, len(self.submitted)), (1, 4, 4))
        self.assertIn("llama-of-tomorrow", err)

    def test_the_commands_are_registered(self):
        self.assertIn("improve", cli.MODULES)
        cli.build_parser()
        for name in ("improve", "improve-run"):
            self.assertIn(name, cli.COMMANDS)

    def test_the_loop_is_one_detached_job_with_what_was_asked_for(self):
        code_, out, err = self.submit("--base", self.arm_file, "--workloads", "u2,w2", "--budget-minutes", "90", "--rule", "runs=3")
        self.assertEqual((code_, err), (0, ""))
        self.assertEqual(self.submitted, [["improve-run", "t1", "--budget-minutes", "90"]])
        self.assertIn("announced j1", out)
        doc = improve.load(self.improve_dir())
        self.assertEqual((doc["workloads"], doc["rules"], doc["base"]["from"]), (["u2", "w2"], {"runs": 3}, "the arm file %s" % self.arm_file))
        self.assertTrue(os.path.exists(self.improve_dir(improve.IMPROVE_MD)))

    def test_without_workloads_they_are_the_owners_and_the_long_prompt_when_the_context_holds_it(self):
        self.assertEqual(improve.loop_workloads(self.c, None), ["u2", "u5"] + (["w4"] if CONTEXT >= improve.catalog.W4_MIN_CONTEXT else []))
        self.c.state["invariants"]["context"] = improve.catalog.W4_MIN_CONTEXT
        with mock.patch.object(improve.catalog, "frozen_exists", return_value=True):
            self.assertEqual(improve.loop_workloads(self.c, None), ["u2", "u5", "cc", "w4"])
        with self.assertRaisesRegex(phases.PhaseError, "unknown workload"):
            improve.loop_workloads(self.c, ["nope"])

    def test_what_stops_it_before_a_job_is_made(self):
        cases = []
        cases.append(("a job of the campaign", mock.patch.object(campaign.Campaign, "running_job", return_value="j7"), "job j7"))
        cases.append(("no table", mock.patch.object(findings, "load_table", side_effect=findings.FindingsError("no table of findings for llama-vulkan")), "no table of findings"))
        cases.append(("its own driver", mock.patch.object(handoff, "refuse_own_driver", side_effect=handoff.HandoffError("is this campaign's own model")), "own model"))
        for name, patch, words in cases:
            with self.subTest(name), patch:
                code_, _, err = self.submit("--base", self.arm_file)
                self.assertEqual(code_, 1)
                self.assertIn(words, err)
        self.c.state["phases"]["confirm"].update(status="running", series_before=[])
        self.c.save()
        self.assertIn("confirm is running", self.submit("--base", self.arm_file)[2])  # its series would be counted among the phase's
        self.c.state["phases"]["confirm"]["status"] = "skipped"
        self.c.state["phases"]["intake"]["status"] = "pending"
        self.c.save()
        self.assertIn("intake is pending", self.submit("--base", self.arm_file)[2])
        self.assertIn("budget", self.submit("--base", self.arm_file, "--budget-minutes", "0")[2])
        self.assertEqual(self.submitted, [])
        self.assertFalse(os.path.exists(self.improve_dir()))

    def test_every_call_says_whether_the_recipes_are_heard_and_leaves_the_open_round_open(self):
        self.submit("--base", self.arm_file, "--workloads", "u2,w2", "--no-recipe")
        doc = improve.load(self.improve_dir())
        self.assertIs(doc["recipe"], False)
        doc["rounds"] = [{"n": 1, "run": 1, "ended": None, "why": None, "rebuilt": False, "winner": None, "base": doc["base"], "binary": "b", "launch": "l", "profile": None, "parts": None, "findings": None, "notes": [], "plan": None,
                          "against": None, "bundle": None, "series": []}]
        fsio.write_json(self.improve_dir(improve.IMPROVE_JSON), doc)
        self.submit()
        self.assertIs(improve.load(self.improve_dir())["recipe"], True)  # the call before said no: it is asked for each time
        self.submit("--no-recipe")
        found = improve.load(self.improve_dir())
        self.assertEqual((found["recipe"], found["rounds"][0]["ended"]), (False, None))

    def test_another_call_keeps_the_document_and_another_base_closes_the_open_round(self):
        self.submit("--base", self.arm_file, "--workloads", "u2,w2")
        doc = improve.load(self.improve_dir())
        doc["rounds"] = [{"n": 1, "run": 1, "ended": None, "why": None, "rebuilt": False, "winner": None, "base": doc["base"], "binary": "b", "launch": "l", "profile": None, "parts": None, "findings": None, "notes": [], "plan": None,
                          "against": None, "bundle": None, "series": []}]
        fsio.write_json(self.improve_dir(improve.IMPROVE_JSON), doc)
        for again in ((), ("--base", self.arm_file)):  # the arm that the loop stands at is no other base: the open round goes on, and what it keeps is this start's
            self.submit(*again)
            found = improve.load(self.improve_dir())
            self.assertEqual((found["rounds"][0]["ended"], found["start_rounds"], found["workloads"]), (None, 0, ["u2", "w2"]))
        self.submit("--base", self.spec_file("other", config_patch={"llama": {"llama-vulkan": {"extra_args": ["--y"]}}}))
        found = improve.load(self.improve_dir())
        self.assertIn("another base", found["rounds"][0]["why"])
        self.assertEqual((doc["start_rounds"], found["start_rounds"]), (0, 1))  # what was proved before is not of this start
        self.assertEqual((improve.engine_args(arms.ArmSpec(**found["base"]["arm"])), found["workloads"]), (["--y"], ["u2", "w2"]))

    def test_other_workloads_are_the_loops_and_leave_each_round_its_own(self):
        self.submit("--base", self.arm_file, "--workloads", "u2,w2")
        doc = improve.load(self.improve_dir())
        doc["rounds"] = [{"n": 1, "run": 1, "ended": "2026-12-21T12:00:00+01:00", "why": "no cure was faster in a series", "rebuilt": False, "winner": None, "workloads": ["u2", "w2"], "base": doc["base"], "binary": "b",
                          "launch": "l", "profile": None, "parts": None, "findings": None, "notes": [], "plan": None, "against": None, "bundle": None, "series": []}]
        fsio.write_json(self.improve_dir(improve.IMPROVE_JSON), doc)
        self.submit("--workloads", "u2")
        found = improve.load(self.improve_dir())
        self.assertEqual((found["workloads"], found["rounds"][0]["workloads"]), (["u2"], ["u2", "w2"]))

    def test_a_stop_is_a_file_that_the_job_finds_between_two_steps(self):
        self.assertIn("no loop of t1 runs", self.submit("--stop")[2])
        self.submit("--base", self.arm_file)
        self.assertIn("no loop of t1 runs", self.submit("--stop")[2])
        os.makedirs(self.improve_dir(), exist_ok=True)
        with improve.only_one(self.improve_dir(), "t1"):
            code_, out, _ = self.submit("--stop")
            self.assertEqual(code_, 0)
            self.assertIn("after the step", out)
            self.assertTrue(os.path.exists(self.improve_dir(improve.STOP_FILE)))
            with self.assertRaisesRegex(improve.ImproveError, "another process"):
                with improve.only_one(self.improve_dir(), "t1"):
                    pass


class WholeLoopTest(CommandBase):
    """The job `improve-run` with the real hands: real explorations and real series over the stand-in for the arm, from the first profile to the commands that adopt."""

    FINDINGS = [finding("experts", cure_arm("--elastic", "1", what="lend the context's memory"), part="trunk"), finding("few", cure_arm("--lookup", "3", what="suffix drafts"), part="drafts", workload="u2")]

    def setUp(self):
        super().setUp()
        self.gains = {"--elastic": 1.08, "--lookup": 0.9}
        self.profiled: list = []

        def profile_of(hands, spec, sid):
            self.profiled.append(sid)
            return {"sid": sid, "file": "/none"}

        def findings_of(hands, made, spec):
            held = improve.engine_args(spec)
            return {"start": {"flags": {}, "options": {}, "env": {}}, "parts": [{"part": "trunk", "ms": 18.0, "floor_ms": 9.0, "room_ms": 9.0, "bound": False, "error": None}], "notes": [],
                    "findings": [{**found, "cures": [cure for cure in found["cures"] if cure["extra_args"][0] not in held]} for found in copy.deepcopy(self.FINDINGS)]}

        for name, value in (("profile", profile_of), ("findings", findings_of)):
            patch = mock.patch.object(improve.Hands, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(flags, "help_text", lambda binary: "--elastic N\n--lookup N")
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(improve.firemine_config, "load", lambda *args, **kwargs: self.cfg)
        patch.start()
        self.addCleanup(patch.stop)
        self.submit("--base", self.arm_file, "--workloads", "u2,w2", "--rule", "runs=3", "--rule", "warmup=0")

    def run_job(self, *argv: str) -> tuple:
        return self.cli("improve-run", "t1", "--root", self.root, *argv)

    def test_from_the_profile_to_the_commands_that_adopt(self):
        code_, out, err = self.run_job()
        self.assertEqual((code_, err), (0, ""))
        doc = improve.load(self.improve_dir())
        self.assertEqual(self.ran, ["base1", "base2", "improve-r1-e1", "improve-r1-e2", "base1", "improve-r1-best1", "improve-r1-best2", "base2"])
        self.assertEqual([(entry["id"], entry["tries"][0]["says"]) for entry in doc["rounds"][0]["plan"]], [("arm --elastic 1", "better"), ("arm --lookup 3", "worse")])
        self.assertEqual(doc["rounds"][0]["winner"]["sid"], "improve-r1-best")
        self.assertEqual(doc["rounds"][0]["series"][0]["verdicts"], {"u2": "faster", "w2": "faster"})
        self.assertTrue(doc["runs"][0]["finished"])
        self.assertEqual(self.profiled, ["improve-r1-profile", "improve-r2-profile"])
        with open(self.improve_dir(improve.ARM_FILE), encoding="utf-8") as stream:
            kept = json.load(stream)
        self.assertEqual((kept["name"], kept["config_patch"], kept["workloads"]), ("improve-r1-best", {"llama": {"llama-vulkan": {"extra_args": ["--elastic", "1"]}}}, ["u2", "w2"]))
        self.assertIn("--elastic", out)
        self.assertIn("scripts/overgear adopt t1 --arm %s" % self.improve_dir(improve.ARM_FILE), out)
        self.assertIn("improve", self.diario())

    def test_a_base_that_never_had_the_machine_to_itself_ends_the_run_and_tries_no_cure(self):
        """The two arms of the base are what every exploration of the round is read beside: a pair that something else slowed makes each cure read `better`."""
        self.loud = (1, 2, 3, 4)
        code_, out, err = self.run_job()
        self.assertEqual((code_, err, self.ran), (0, "", ["base1", "base1", "base2"]))  # one arm once more by the series, which then knows that the noise stays, and not the pair again by the loop
        self.assertIn("improve ended: ", out)
        doc = improve.load(self.improve_dir())
        run, round_ = doc["runs"][0], doc["rounds"][0]
        self.assertEqual((run["finished"], run["stopped"], round_["ended"], round_["against"]), (False, False, None, None))
        self.assertIn("did not have the machine to themselves", run["why"])
        self.assertEqual([(entry["id"], entry["state"], entry["tries"]) for entry in round_["plan"]], [("arm --elastic 1", "waiting", []), ("arm --lookup 3", "waiting", [])])
        self.loud = ()
        self.assertEqual(self.run_job()[0], 0)
        self.assertEqual(self.ran[3:], ["base1", "base2", "improve-r1-e1", "improve-r1-e2", "base1", "improve-r1-best1", "improve-r1-best2", "base2"])
        self.assertEqual(improve.load(self.improve_dir())["base"]["from"], "series improve-r1-best")

    def test_a_base_off_a_card_with_room_fails_the_job_and_leaves_the_cures_to_a_later_one(self):
        self.away = (1, 2)
        code_, out, err = self.run_job()
        self.assertEqual((code_, self.ran), (1, ["base1", "base2"]))
        self.assertIn("overgear: the base was not all on the card, so no cure can be compared with it (series improve-r1-pair-off-card-1: base1: " + OFF_CARD_SAYS, err)
        doc = improve.load(self.improve_dir())
        self.assertEqual((doc["runs"][0]["ended"], doc["rounds"][0]["ended"], doc["rounds"][0]["against"]), (None, None, None))
        self.assertEqual([(entry["state"], entry["tries"]) for entry in doc["rounds"][0]["plan"]], [("waiting", []), ("waiting", [])])
        self.away = ()  # a person corrected the engine
        self.assertEqual(self.run_job()[0], 0)
        self.assertEqual(self.ran[2:], ["base1", "base2", "improve-r1-e1", "improve-r1-e2", "base1", "improve-r1-best1", "improve-r1-best2", "base2"])

    def test_a_base_that_other_programs_moved_away_from_costs_a_round_and_not_the_run(self):
        """The desktop leaves the card between the pair and the arms after it, or comes onto it. Every word beside that pair is withheld, and it was the base of the next round too: four explorations, no word, and the
        loop ended as finished, with nothing learned."""
        for pair_at, after in ((700, 27), (27, 700)):
            with self.subTest(pair_at=pair_at, after=after):
                for name in ("improve", "explore", "series"):
                    shutil.rmtree(os.path.join(self.c.dir, name), ignore_errors=True)
                self.submit("--base", self.arm_file, "--workloads", "u2,w2", "--rule", "runs=3", "--rule", "warmup=0")
                self.ran, self.vram = [], {1: pair_at, 3: after}
                self.assertEqual(self.run_job()[0], 0)
                self.assertEqual((self.ran[:3], self.ran[-4:]), (["base1", "base2", "improve-r1-e1"], ["base1", "improve-r2-best1", "improve-r2-best2", "base2"]))
                self.assertEqual(self.ran.count("base1"), 3)  # the pair, one more on the machine of the explorations, and the series
                doc = improve.load(self.improve_dir())
                self.assertEqual((doc["base"]["from"], doc["runs"][0]["finished"]), ("series improve-r2-best", True))
                self.assertIn("more than 256 MiB apart", doc["rounds"][0]["plan"][0]["tries"][0]["why"])

    def test_a_round_whose_base_the_machine_moved_away_from_loses_one_word_and_goes_on_beside_a_new_pair(self):
        """As a round that was open when the levers of the clocks changed: each of its explorations was withheld for the one base, and the round counted as one that found nothing."""
        self.vram = {1: 700, 3: 27}
        self.assertEqual(self.run_job()[0], 0)
        self.assertEqual(self.ran, ["base1", "base2", "improve-r1-e1", "base1", "base2", "improve-r1-e2", "improve-r2-e1", "base1", "improve-r2-best1", "improve-r2-best2", "base2"])
        doc = improve.load(self.improve_dir())
        self.assertEqual([entry["tries"][0]["says"] for entry in doc["rounds"][0]["plan"]], ["unclear", "worse"])
        self.assertEqual([round_["against"] for round_ in doc["rounds"][:2]], ["improve-r1-pair-2/base1"] * 2)
        self.assertEqual(doc["base"]["from"], "series improve-r2-best")

    def test_killed_at_every_arm_it_goes_on_and_no_finished_arm_runs_twice(self):
        whole = self.run_job() and list(self.ran)
        for die in range(1, len(whole) + 1):
            with self.subTest(arm=whole[die - 1], number=die):
                for name in ("improve", "explore", "series"):
                    shutil.rmtree(os.path.join(self.c.dir, name), ignore_errors=True)
                self.submit("--base", self.arm_file, "--workloads", "u2,w2", "--rule", "runs=3", "--rule", "warmup=0")
                self.ran, self.die_at = [], die
                with self.assertRaises(Killed):
                    self.run_job()
                self.die_at = None
                self.assertEqual(self.run_job()[0], 0)
                self.assertEqual(self.ran, whole[:die] + whole[die - 1:])  # the arm that died, again, and the ones after it
                self.assertEqual(improve.load(self.improve_dir())["base"]["from"], "series improve-r1-best")

    def test_what_a_round_had_found_better_is_judged_by_the_next_job_whatever_closed_the_round(self):
        """By the commands: the job dies at the first arm of its series, or between the series and its proof, and then `improve` is asked for fewer workloads, other rules or another base, or the launcher's configuration changes."""
        other = {"env": {"CLOSED_ROUND_TEST": "1"}}
        closings = {"--workloads": (("--workloads", "u2"), {}), "--rule": (("--rule", "runs=4", "--rule", "warmup=0"), {}), "configuration": ((), other),
                    "--base": (("--base", self.spec_file("other", config_patch={"llama": {"llama-vulkan": other}})), {})}
        for moment in ("before the series", "before the proof"):
            for closing, (asked, configured) in closings.items():
                with self.subTest(moment, closed_by=closing):
                    for name in ("improve", "explore", "series"):
                        shutil.rmtree(os.path.join(self.c.dir, name), ignore_errors=True)
                    self.submit("--base", self.arm_file, "--workloads", "u2,w2", "--rule", "runs=3", "--rule", "warmup=0")
                    self.ran, self.die_at = [], 5 if moment == "before the series" else None  # the pair, two explorations, and the first arm of the series
                    with mock.patch.object(improve.Hands, "prove", side_effect=Killed), self.assertRaises(Killed):
                        self.run_job()
                    self.die_at = None
                    self.assertEqual([each["outcome"] for each in improve.load(self.improve_dir())["rounds"][0]["series"]], [] if moment == "before the series" else ["faster"])
                    with mock.patch.dict(self.cfg["llama"]["llama-vulkan"], configured):
                        self.assertEqual((self.submit(*asked)[0], self.run_job()[0]), (0, 0))
                    doc = improve.load(self.improve_dir())
                    self.assertTrue(doc["rounds"][0]["rebuilt"])
                    self.assertEqual([entry["id"] for entry in doc["rounds"][1]["plan"]], ["arm --elastic 1"])  # and not `--lookup`, which was worse
                    self.assertEqual(doc["base"]["from"], "series improve-r2-best")

    def test_other_workloads_are_profiled_by_the_next_job_and_what_was_tried_on_them_too_is_not_tried_again(self):
        self.run_job()
        ran = list(self.ran)
        self.assertEqual(self.submit("--workloads", "u2")[0], 0)
        self.assertEqual(self.run_job()[0], 0)
        self.assertEqual((self.profiled, self.ran), (["improve-r1-profile", "improve-r2-profile", "improve-r3-profile"], ran))
        self.assertEqual([round_["workloads"] for round_ in improve.load(self.improve_dir())["rounds"]], [["u2", "w2"], ["u2", "w2"], ["u2"]])

    def test_the_loop_does_not_bundle_a_stopped_cure_and_ends_its_ladder(self):
        """`--lookup` is 10 % slower: the arm of its first value ends after `u2`, and neither `w2`, nor its second value, nor a series with it is run."""
        lookup = finding("few", cure_arm("--lookup", "3", what="suffix drafts", ladder={"flag": "--lookup", "values": ["3", "5"]}), part="drafts", workload="u2")
        with mock.patch.object(self, "FINDINGS", [self.FINDINGS[0], lookup]):
            self.assertEqual(self.run_job()[0], 0)
        self.assertEqual(self.ran, ["base1", "base2", "improve-r1-e1", "improve-r1-e2", "base1", "improve-r1-best1", "improve-r1-best2", "base2"])
        doc = improve.load(self.improve_dir())
        entry = doc["rounds"][0]["plan"][1]
        self.assertEqual((entry["id"], entry["state"], entry["best"], entry["values_left"]), ("arm --lookup 3/5", "tried", None, None))
        self.assertEqual([(each["name"], each["value"], each["says"]) for each in entry["tries"]], [("improve-r1-e2", "3", "worse")])
        self.assertEqual((doc["rounds"][0]["bundle"], doc["rounds"][0]["winner"]["cures"]), (["arm --elastic 1"], ["arm --elastic 1"]))
        for name, sizes, stopped in (("improve-r1-e1", {"u2": 10, "w2": 3}, False), ("improve-r1-e2", {"u2": 10}, True)):
            records = {}
            for file in ("arm.json", "EXPLORE.json"):
                with open(os.path.join(self.c.dir, "explore", name, file), encoding="utf-8") as stream:
                    records[file] = json.load(stream)
            self.assertEqual(dict(collections.Counter(request["workload"] for request in records["arm.json"]["requests"])), sizes)
            self.assertEqual(records["EXPLORE.json"]["stopped"] is not None, stopped)
        self.assertEqual(entry["tries"][0]["stopped"], records["EXPLORE.json"]["stopped"])

    def test_a_workload_that_a_stopped_cure_did_not_run_is_asked_when_the_loop_is_given_it_alone(self):
        self.run_job()
        ran = list(self.ran)
        self.assertEqual(self.submit("--workloads", "w2")[0], 0)
        self.assertEqual(self.run_job()[0], 0)
        self.assertEqual(self.ran[len(ran):], ["improve-r3-e1"])
        tried = improve.load(self.improve_dir())["rounds"][2]["plan"][0]["tries"][0]
        self.assertEqual((tried["value"], tried["says"], list(tried["cells"]), tried["stopped"]), (None, "worse", ["w2"], None))

    def test_a_step_that_fails_says_so_and_the_loop_can_go_on(self):
        with mock.patch.object(explore, "run", side_effect=launcher.LauncherError(503, "gpu_stuck", "the engine is stuck")), mock.patch.object(improve, "_sleep"):
            code_, _, err = self.run_job()
        self.assertEqual(code_, 1)
        self.assertIn("gpu_stuck", err)
        self.assertIsNone(improve.load(self.improve_dir())["runs"][0]["ended"])
        self.assertEqual(self.run_job()[0], 0)
        self.assertEqual(improve.load(self.improve_dir())["base"]["from"], "series improve-r1-best")

    def test_an_engine_that_an_update_broke_ends_the_run_and_its_cures_are_tried_once_it_is_mended(self):
        """Refused for a part that the engine lost, every cure was refused for good, and the loop was finished with none left to try."""
        mends, real = [], improve.Hands.check

        def check(hands, spec):  # after the pair of the base
            if not mends:
                mends.append(self.break_engine())
            return real(hands, spec)

        with mock.patch.object(improve.Hands, "check", check):
            code_, out, err = self.run_job()
        self.assertEqual((code_, err, self.ran), (0, "", ["base1", "base2"]))
        self.assertIn("improve ended: Il motore llama-vulkan non parte dopo l'aggiornamento: manca la libreria libvulkan.so.1.", out)
        doc = improve.load(self.improve_dir())
        run, round_ = doc["runs"][0], doc["rounds"][0]
        self.assertEqual((run["finished"], run["stopped"], round_["ended"]), (False, False, None))
        self.assertEqual([(entry["state"], entry["why"], entry["tries"]) for entry in round_["plan"]], [("waiting", None, [])] * 2)
        mends[0]()
        self.assertEqual(self.run_job()[0], 0)
        self.assertEqual(self.ran[2:], ["improve-r1-e1", "improve-r1-e2", "base1", "improve-r1-best1", "improve-r1-best2", "base2"])
        self.assertEqual(improve.load(self.improve_dir())["base"]["from"], "series improve-r1-best")

    def test_the_same_command_again_goes_on_with_the_open_round_and_says_how_to_adopt_what_it_keeps(self):
        """The round that the first call had begun was counted among those of another start, so the loop said that nothing was kept of the arm that it had found."""
        self.die_at = 3
        with self.assertRaises(Killed):
            self.run_job()
        self.die_at = None
        self.submit("--base", self.arm_file)
        code_, out, _ = self.run_job()
        doc = improve.load(self.improve_dir())
        self.assertEqual((code_, doc["base"]["from"], len(doc["rounds"])), (0, "series improve-r1-best", 2))
        self.assertIn("scripts/overgear adopt t1 --arm %s" % self.improve_dir(improve.ARM_FILE), out)

    def more_workloads(self, gain: dict, **configured) -> tuple:
        """The loop on `u2` alone, which keeps `--elastic`, then on `w2` too (with `configured` laid in the launcher's configuration): (IMPROVE.json, the arms that the second job ran, what it printed)."""
        def run_arm(spec, *args, **kwargs):
            """`--elastic` gives each workload its own change, where the `gains` are of all of them."""
            with mock.patch.object(self, "SPEEDS", {name: speed * (gain[name] if "--elastic" in improve.engine_args(spec) else 1.0) for name, speed in self.SPEEDS.items()}):
                return self.fake_run_arm(spec, *args, **kwargs)

        self.gains, self.FINDINGS = {}, self.FINDINGS[:1]
        with mock.patch.object(arms, "run_arm", side_effect=run_arm):
            self.submit("--base", self.arm_file, "--workloads", "u2", "--rule", "runs=3", "--rule", "warmup=0")
            self.assertEqual((self.run_job()[0], improve.load(self.improve_dir())["base"]["from"]), (0, "series improve-r1-best"))
            self.ran = []
            with mock.patch.dict(self.cfg["llama"]["llama-vulkan"], configured):
                self.assertEqual(self.submit("--workloads", "u2,w2")[0], 0)
                code_, out, err = self.run_job()
        self.assertEqual((code_, err), (0, ""))
        return improve.load(self.improve_dir()), self.ran, out

    def test_a_base_that_does_not_hold_on_one_workload_more_is_not_offered_for_adoption(self):
        doc, ran, out = self.more_workloads({"u2": 1.08, "w2": 0.9})
        self.assertEqual(ran, ["base1", "improve-r3-check11", "improve-r3-check12", "base2"])
        self.assertEqual((doc["base"]["from"], improve._words_of(doc["base"]), doc["next"]), (doc["start"]["from"], "", []))
        self.assertNotIn("adopt t1 --arm %s" % self.improve_dir(improve.ARM_FILE), out)  # the `next:` line of the campaign names no arm
        self.assertIn("round 3: The arm `--elastic 1` was kept by series `improve-r1-best`, which did not run w2.", out)
        self.assertTrue(self.diario()[self.diario().rindex("kept: "):].startswith("kept: nothing\n"))

    def test_a_base_that_holds_on_one_workload_more_is_adopted_on_the_words_of_both(self):
        doc, ran, out = self.more_workloads({"u2": 1.08, "w2": 1.06})
        self.assertEqual((ran, doc["base"]["from"]), (["base1", "improve-r3-check11", "improve-r3-check12", "base2"], "series improve-r3-check1"))
        self.assertIn("scripts/overgear adopt t1 --arm %s" % self.improve_dir(improve.ARM_FILE), out)
        spec = series.spec_file(self.improve_dir(improve.ARM_FILE), ["u2", "w2"])
        speed = adopt._speed(self.c, spec, adopt._plan_start(spec, self.cfg, self.root, self.c.state["invariants"]))
        self.assertEqual((speed["sid"], speed["compared"], sorted((row["workload"], row["word"].split(" (")[0]) for row in speed["rows"])), ("improve-r3-check1", True, [("u2", "faster"), ("w2", "faster")]))

    def test_a_base_that_the_configuration_took_in_since_is_the_start_and_is_compared_with_nothing(self):
        """The user put the winner's words in the launcher's configuration: the arm before it has them too, and an A-B-B-A of the two would be one of the same engine twice."""
        doc, ran, _ = self.more_workloads({"u2": 1.08, "w2": 0.9}, extra_args=["--elastic", "1"])
        self.assertEqual(ran, [])
        (check,) = doc["rounds"][2]["base_checks"]
        self.assertEqual((check["sid"], check["outcome"], check["back"], check["why"]), (None, "none", [], "the launcher's configuration has now what the winner changed, so the two are the same start"))
        self.assertTrue(doc["runs"][1]["finished"])


class HowToAdoptTest(HandsBase):
    """What is left to do is said in the order it must be done, and only what is left."""

    def steps(self, spec: arms.ArmSpec | None = None) -> list:
        return improve.how_to_adopt(self.c, self.cfg, spec or improve.with_args(self.base, ["--elastic", "1"]), "/dossier/ARM.json")

    def test_a_campaign_that_has_not_adopted_yet(self):
        found = self.steps()
        self.assertIn("scripts/overgear numerics t1", found[0])
        self.assertFalse([step for step in found if "config.json" in step or "systemctl" in step or "set_start" in step], found)  # `adopt` puts the patch of the arm in the start
        self.assertIn("scripts/overgear adopt t1 --arm /dossier/ARM.json", found[-2])
        self.assertIn("scripts/overgear cookbook learn t1", found[-1])

    def test_an_adopted_campaign_is_told_to_adopt_again(self):
        self.c.state["phases"]["adopt"]["status"] = "done"
        self.c.save()
        command = "`scripts/firemine stop && scripts/overgear adopt t1 --again --arm /dossier/ARM.json`"
        held = {"engine": "llama-vulkan", "options": {"max_context": CONTEXT}, "config_patch": None}
        Registry(self.cfg["data_dir"]).set_start(self.model_id, None)
        self.assertEqual(self.steps()[-2], "Adopt it: %s." % command)
        Registry(self.cfg["data_dir"]).set_start(self.model_id, held)
        found = self.steps()
        self.assertEqual(found[-2:], ["Adopt it in the place of the start that the launcher has, `%s`: %s." % (json.dumps(held, sort_keys=True), command),
                                      "Keep what was learned for the next model on this engine: `scripts/overgear cookbook learn t1`."])
        self.assertEqual([step for step in found if "python3 -c" in step or "calibrate" in step or "set_start" in step], [])

    def test_a_start_that_is_the_arms_already_is_adopted_as_it_is(self):
        """The two are compared as the launcher starts them: without what its configuration holds by now. The record of the adoption, which may be of another start, is not asked."""
        self.c.state["phases"]["adopt"]["status"] = "done"
        self.c.save()
        spec, patch = improve.with_args(self.base, ["--elastic", "1"]), {"llama": {"llama-vulkan": {"extra_args": ["--elastic", "1"]}}}
        self.assertEqual(spec.config_patch, patch)
        start = {"engine": "llama-vulkan", "options": {"max_context": CONTEXT}}
        for more, words, same in (({}, [], False), ({"config_patch": patch}, [], True), ({}, ["--elastic", "1"], True), ({"config_patch": patch}, ["--elastic", "1"], True), ({"engine": "llama-hip", "config_patch": patch}, [], False)):
            with self.subTest(more=more, words=words):
                Registry(self.cfg["data_dir"]).set_start(self.model_id, {**start, **more})
                self.cfg["llama"]["llama-vulkan"]["extra_args"] = words
                with mock.patch.object(improve, "_judged_in_place", return_value=True):
                    self.assertEqual("The launcher starts the model with this arm already" in self.steps(spec)[-2], same)
                    self.assertIn("scripts/overgear adopt t1 --again --arm /dossier/ARM.json", self.steps(spec)[-2])

    def test_a_start_that_is_the_arms_already_and_that_no_series_judged_on_this_engine_leaves_nothing_to_adopt(self):
        """Nano, 2026-12-31: the engine was built again after the series, and the winner's words were in the configuration: `adopt --again` refuses such an arm, so it is not what is said to do."""
        self.c.state["phases"]["adopt"]["status"] = "done"
        self.c.save()
        Registry(self.cfg["data_dir"]).set_start(self.model_id, {"engine": "llama-vulkan", "options": {"max_context": CONTEXT}})
        self.cfg["llama"]["llama-vulkan"]["extra_args"] = ["--elastic", "1"]
        found = self.steps(improve.with_args(self.base, ["--elastic", "1"]))
        self.assertIn("nothing is left to adopt", found[-2])
        self.assertIn("`scripts/firemine stop && scripts/firemine calibrate %s`" % self.model_id, found[-2])
        self.assertFalse([step for step in found if "overgear adopt" in step], found)

    def test_a_list_that_the_loop_made_is_put_where_the_launcher_reads_it(self):
        made = os.path.join(self.c.dir, "improve", "make", "gpt2-x-1000.txt")
        found = self.steps(improve.with_args(self.base, ["--draft-vocab", made]))
        self.assertIn(made, found[0])
        self.assertIn("firemine/mtp_vocab/gpt2-x-1000.txt", found[0])
        self.assertIn("take `--draft-vocab` out of `/dossier/ARM.json` and judge that arm against the old start (`scripts/overgear series new`)", found[0])  # `adopt` compares the start with the arm that was measured

    def test_the_engines_own_numerics_and_a_variant_are_said(self):
        spec = dataclasses.replace(self.base, engine=ENGINE, config_patch={SECTION: {"extra_args": ["--elastic", "1"]}}, variant="improve-x")
        with mock.patch.object(variants, "load", return_value={"tree": {"patches": [{"name": "0001-a.patch"}, {"name": "0002-b.patch"}]}}):
            found = self.steps(spec)
        self.assertIn("the pin with 0001-a.patch, 0002-b.patch", found[0])
        with mock.patch.object(variants, "load", return_value={"tree": {"patches": []}}):
            self.assertIn("the pin with no patch", self.steps(spec)[0])
        self.assertIn("scripts/build-strata-nemochonk.sh", found[0])
        self.assertTrue(any("scripts/overgear ncnumerics t1 --arm /dossier/ARM.json" in step for step in found), found)


class LlamaHowToAdoptTest(HandsBase):
    """What is left to do for a llama.cpp arm: the options and the patch of a start go where the launcher keeps a start, and the sentence of the numbers is the loop's proof."""

    PROOF = {"says": improve.PASSED, "name": "numerics-improve-r1-best", "directory": "/dossier/numerics-improve-r1-best", "file": "/dossier/numerics-improve-r1-best/NUMERICS.json", "sentence": "mean KL20 0.00100 against the base's 0.00100",
             "classes": ["rounding"]}
    DRAFTS_ALONE = {**PROOF, "name": None, "file": None, "directory": None, "sentence": "the target verifies every draft", "classes": []}
    EXACT = {**PROOF, "name": "improve-r2-best-exact", "file": None, "sentence": "the answers are the base's", "classes": ["bitwise"]}
    NOT_MADE = {**PROOF, "says": improve.NOT_MADE, "file": None, "sentence": "ref_tool is missing"}

    def whole(self, *proofs: dict, cannot: str | None = None) -> dict:
        return {"proofs": list(proofs), "plain": "/dossier/WHOLE.plain.arm.json", "base": "/dossier/WHOLE.base.arm.json", "cannot": cannot}

    def steps(self, whole: dict | None = None, **options) -> list:
        spec = dataclasses.replace(changes.with_change(self.base, {"options": options} if options else {"env": {"X": "1"}}), name="improve-r3-best")
        return improve.how_to_adopt(self.c, self.cfg, spec, "/dossier/ARM.json", whole)

    def numbers(self, *proofs: dict, **more) -> str:
        (step,) = [step for step in self.steps(self.whole(*proofs, **more)) if "numbers of this arm" in step]
        return step

    def phase(self, status: str) -> None:
        self.c.state["phases"]["numerics"]["status"] = status
        self.c.save()

    def test_a_proof_that_passed_is_named_with_what_is_left_of_the_phase(self):
        self.phase("pending")
        step = self.numbers(self.PROOF)
        self.assertIn("passed against the base of its round, in the trial `numerics-improve-r1-best`, `/dossier/numerics-improve-r1-best/NUMERICS.json` (mean KL20 0.00100", step)
        self.assertIn("`scripts/overgear numerics t1 --base /dossier/WHOLE.base.arm.json --arm /dossier/ARM.json`", step)  # the whole change, against the start: the campaign's own record
        self.assertIn("scripts/overgear skip t1 numerics", step)
        self.phase("done")
        step = self.numbers(self.PROOF)
        self.assertNotIn("scripts/overgear", step)
        self.assertIn("No other record is needed", step)

    def test_drafts_alone_say_that_nothing_was_to_prove(self):
        self.assertIn("need no check: the target verifies every draft", self.numbers(self.DRAFTS_ALONE))

    def test_changes_of_one_class_that_passed_one_after_the_other_need_no_more_where_the_bits_are_the_same(self):
        step = self.numbers(self.PROOF, self.EXACT, self.DRAFTS_ALONE)
        self.assertIn("No other record is needed", step)
        for name in ("numerics-improve-r1-best", "improve-r2-best-exact"):
            self.assertIn("`%s`" % name, step)

    def test_one_proof_that_was_not_made_leaves_the_numerics_of_the_whole_change_against_the_start_whatever_the_last_one_says(self):
        for proofs in ((self.NOT_MADE,), (self.NOT_MADE, self.EXACT), (self.NOT_MADE, self.DRAFTS_ALONE), (self.EXACT, self.NOT_MADE)):
            with self.subTest([proof["name"] for proof in proofs]):
                step = self.numbers(*proofs)
                self.assertIn("are not proved against the start", step)
                self.assertIn("`numerics-improve-r1-best` could not be made (ref_tool is missing)", step)
                self.assertIn("`scripts/overgear numerics t1 --base /dossier/WHOLE.base.arm.json --arm /dossier/ARM.json --name numerics-whole-improve-r3-best`", step)
                self.assertNotIn("No other record is needed", step)
                self.assertNotIn("scripts/overgear probe", step)  # what promises the same bits was looked at

    def test_two_winners_that_changed_the_arithmetic_leave_it_too_because_nobody_compared_their_sum(self):
        step = self.numbers(self.PROOF, {**self.PROOF, "name": "numerics-improve-r3-best"})
        self.assertIn("2 winners changed the arithmetic", step)
        self.assertIn("--base /dossier/WHOLE.base.arm.json --arm /dossier/ARM.json --name numerics-whole-improve-r3-best`", step)
        self.phase("pending")
        self.assertIn("--arm /dossier/ARM.json`", self.numbers(self.PROOF, {**self.PROOF, "name": "numerics-improve-r3-best"}))  # the open phase's own record is of the whole change already

    def test_bits_that_were_not_compared_leave_the_probe_of_the_two_arms(self):
        step = self.numbers({**self.EXACT, "says": improve.NOT_MADE, "sentence": "the base failed in the exactness probe"})
        for words in ("`scripts/overgear probe t1 /dossier/WHOLE.plain.arm.json --name whole-improve-r3-best-old`", "`scripts/overgear probe t1 /dossier/WHOLE.base.arm.json --name whole-improve-r3-best-new`",
                      "`scripts/overgear exact t1 probes/whole-improve-r3-best-old probes/whole-improve-r3-best-new`"):
            self.assertIn(words, step)
        self.assertNotIn("overgear numerics", step)  # nothing of it changes the arithmetic

    def test_a_change_that_the_reference_tool_cannot_express_has_the_reason_in_the_place_of_a_command_that_it_would_refuse(self):
        step = self.numbers(self.NOT_MADE, cannot="--new-switch is not measurable by teacher forcing")
        self.assertIn("--new-switch is not measurable by teacher forcing", step)
        self.assertNotIn("scripts/overgear numerics", step)



class RealProofTest(NcBase):
    """The proof of a winner through the real `Hands` and the real `ncnumerics`, over the fake strata-nemochonk of the numerics tests (no GPU, no real engine): the loop's series are the world's, and
    the numerics are made by the engine that the arm names. The reference is that of an earlier trial, made by hand."""

    def setUp(self):
        super().setUp()
        self.cfg = self.timing_config("--template-file", TEMPLATE)
        self.cfg["port"] = unused_port()
        self.cfg["strata_nemochonk"] = {**self.cfg["strata_nemochonk"], "exe": self.nc_exe, "python": sys.executable, "root": self.nc_root, "extra_args": [], "env": {}}
        self.full(name="seed")
        self.hands = improve.Hands(self.c, self.cfg, ["u2", "u5"], root=self.root, note=self.notes.append)
        self.dir = self.hands.directory
        self.said: list = []

    def spec(self, *words: str) -> arms.ArmSpec:
        return arms.ArmSpec(name="x", model_id=self.model_id, engine=ENGINE, options={"max_context": CONTEXT}, extra_argv=[], env={}, workloads=["u2"],
                            config_patch={SECTION: {"extra_args": list(words)}} if words else None)

    def loop(self, world: World) -> dict:
        os.makedirs(self.dir, exist_ok=True)
        hands = FakeHands(world)
        hands.prove = self.hands.prove  # the one step that is not made up
        doc = improve.load(self.dir) or improve.fresh("t1", self.spec(), "the arm of the test", ["u2", "u5", "ccn"])
        return improve.Loop(self.dir, doc, hands, note=self.said.append, clock=Clock()).run(480)

    def test_the_numerics_of_the_arm_are_made_as_a_trial_of_the_campaign_from_the_series_name(self):
        found = self.hands.prove(self.spec("--promote", "8"), "improve-r1-best")
        self.assertEqual((found["says"], found["name"], found["directory"], found["file"]), ("passed", "improve-r1-best", self.nc_dir(name="improve-r1-best"), self.nc_dir(ncnumerics.RECORD_FILE, name="improve-r1-best")))
        self.assertTrue(found["sentence"].startswith("the read path has mean KL20 "), found["sentence"])
        record = ncnumerics.read_record(found["file"])
        self.assertEqual((record["trial"], record["passed"], record["options"]["extra_args"]), (True, True, ["--promote", "8"]))
        with open(os.path.join(self.dir, "improve-r1-best.arm.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream)["config_patch"], {SECTION: {"extra_args": ["--promote", "8"]}})
        calls = len(self.engine_calls())
        with mock.patch.object(ncnumerics, "run", wraps=ncnumerics.run) as run:
            self.assertEqual(self.hands.prove(self.spec("--promote", "8"), "improve-r1-best"), found)  # a record that is there is found
        run.assert_not_called()  # and nothing is made again: the engine does not start, the record is not judged again
        self.assertEqual(len(self.engine_calls()), calls)

    def test_an_engine_that_fails_is_not_passed_and_a_check_that_cannot_be_made_is_not_made(self):
        os.environ["FAKE_NC_FAIL"] = "3"
        found = self.hands.prove(self.spec("--promote", "8"), "improve-r1-best")
        self.assertEqual((found["says"], found["file"]), ("not passed", None))
        self.assertRegex(found["sentence"], "^the engine failed: the engine exited with code 3")
        del os.environ["FAKE_NC_FAIL"]
        os.environ["FAKE_NC_NO_PATCH"] = "1"
        found = self.hands.prove(self.spec("--promote", "8"), "improve-r1-bundle")
        self.assertEqual((found["says"], found["file"]), ("not made", None))
        self.assertIn("was built without --dump-list", found["sentence"])

    def test_the_machines_faults_go_to_the_loop_and_the_invariants_stop_it(self):
        with mock.patch.object(ncnumerics, "prove", side_effect=launcher.LauncherError(409, "reservation_lost", "the launcher was restarted")), self.assertRaises(launcher.LauncherError):
            self.hands.prove(self.spec("--promote", "8"), "improve-r1-best")
        with mock.patch.object(ncnumerics, "prove", side_effect=arms.InvariantError("the model changed")), self.assertRaises(arms.InvariantError):
            self.hands.prove(self.spec("--promote", "8"), "improve-r1-best")

    def test_a_winner_of_the_loop_is_proved_by_the_engine_and_the_record_is_in_the_round(self):
        world = World(settled([finding("a", cure_arm("--promote", "8"))]), {"--promote": 1.06})
        doc = self.loop(world)
        proof = doc["rounds"][0]["series"][0]["proof"]
        self.assertEqual((proof["says"], proof["name"], doc["base"]["from"]), ("passed", "improve-r1-best", "series improve-r1-best"))
        record = ncnumerics.read_record(proof["file"])
        self.assertEqual((record["trial"], record["passed"], record["options"]["extra_args"]), (True, True, ["--promote", "8"]))  # the arm that the series judged, and nothing else
        self.assertEqual(len(self.engine_calls()), 4)  # the seed's two starts and the proof's two
        self.assertIn("passed: the read path has mean KL20", self.text())

    def test_a_winner_whose_engine_computes_another_model_is_not_the_next_base(self):
        os.environ["FAKE_NC_SHIFT_DECODE"] = "6"
        world = World(settled([finding("a", cure_arm("--promote", "8"))]), {"--promote": 1.06})
        doc = self.loop(world)
        first = doc["rounds"][0]
        self.assertEqual((first["winner"], first["series"][0]["proof"]["says"], first["plan"][0]["state"], doc["base"]["from"]), (None, "not passed", "refused", "the arm of the test"))
        self.assertIn("the decode path is degraded", first["plan"][0]["why"])
        self.assertTrue(os.path.isfile(os.path.join(os.path.dirname(first["series"][0]["proof"]["file"]), ncnumerics.REPORT_FILE)))  # the figures the user may look at

    def text(self) -> str:
        with open(os.path.join(self.dir, improve.IMPROVE_MD), encoding="utf-8") as stream:
            return stream.read()


class LlamaHandsBase(NumericsBase):
    """The real hands on a llama.cpp campaign over the tests' llama-server (`timing_engine.py`) and their fake reference tool: no GPU and no model. The server answers at the speed of the switch that the arm
    sets (`GGML_VK_FORCE_MMVQ` is twice as fast, `GGML_VK_DISABLE_MMVQ` half) and, with the graph logger on, its log has the blocks of a real decode."""

    def setUp(self):
        super().setUp()
        blocks = {name: os.path.join(self.work, name) for name in ("serial.log", "concurrent.log")}
        for name, text in (("serial.log", repeated()), ("concurrent.log", CONC_BLOCK * 4)):
            with open(blocks[name], "w", encoding="utf-8") as stream:
                stream.write(text)
        engine = self.script("timing", TIMING_ENGINE, "--no-timing", "--chunks", "6", "--usage-prompt-tokens", "90")
        server = os.path.join(self.work, "bin", "llama-server")  # a directory of its own: every file beside the server is part of the engine's identity
        os.makedirs(os.path.dirname(server))
        with open(server, "w", encoding="utf-8") as stream:
            stream.write("#!/bin/sh\ndelay=0.004\n[ -n \"$GGML_VK_FORCE_MMVQ\" ] && delay=0.002\n[ -n \"$GGML_VK_DISABLE_MMVQ\" ] && delay=0.008\n"
                         "if [ -n \"$GGML_VK_PERF_LOGGER_CONCURRENT\" ]; then cat '%s'; elif [ -n \"$GGML_VK_PERF_LOGGER\" ]; then cat '%s'; fi\nexec '%s' --delay $delay \"$@\"\n"
                         % (blocks["concurrent.log"], blocks["serial.log"], engine))
        os.chmod(server, 0o755)
        self.cfg["llama"]["llama-vulkan"]["server_bin"] = server
        fsio.write_json(os.path.join(self.c.dir, "intake.json"), {"slug": "t1", "context": CONTEXT, "choice": "llama-vulkan", "sizes": {"vram_bytes": 24 << 30},
                                                                  "model": {"id": self.model_id, "arch": "llama", "path": self.model, "layers": 2, "moe": False, "mtp": False, "quant": {}},
                                                                  "engines": {"llama-vulkan": {"config": {"max_context": CONTEXT}}}})
        self.c.state["phases"]["intake"]["status"] = "done"  # an exploration asks for it: the files of the model are the intake's
        self.c.save()
        self.patch(machine, "facts", lambda *args, **kwargs: dict(MACHINE))
        self.compute, self.asked_steps = lambda step, cells: 1000, []  # MiB of the buffers of a step at so many cells: no larger one fits
        self.patch(steps, "_ask", self.ask_steps)
        self.hands = improve.Hands(self.c, self.cfg, ["u2", "w2"], root=self.root, note=self.notes.append, rules={"runs": 3, "warmup": 0}, repo=self.work)
        self.base = arms.ArmSpec(name="start", model_id=self.model_id, engine="llama-vulkan", options={"max_context": CONTEXT}, extra_argv=[], env={}, workloads=["u2"])

    def ask_steps(self, launch, log: str) -> steps.Reading:
        step, cells = (int(launch.argv[launch.argv.index(flag) + 1]) if flag in launch.argv else 512 for flag in ("-ub", "-c"))
        self.asked_steps.append((step, cells))
        return steps.Reading(500, self.compute(step, cells))

    def with_(self, **change) -> arms.ArmSpec:
        return changes.with_change(self.base, change)


class LargerStepsHandsTest(LlamaHandsBase):
    """The larger steps for a prompt that fit in the buffers of the base (`overgear.steps`), which the loop measures with the findings when nobody did on this build."""

    def larger(self, spec: arms.ArmSpec | None = None) -> tuple:
        notes: list = []
        return self.hands._larger_steps(spec or self.base, notes), notes

    def measured(self) -> list:
        return Registry(self.cfg["data_dir"]).steps(self.model_id).get("llama-vulkan", [])

    def test_they_are_measured_once_for_a_build(self):
        self.compute = lambda step, cells: 1000 if step == 512 else 500 if step == 1024 and cells <= CONTEXT // 2 else 2000
        found = "1024:%d" % (CONTEXT // 2)
        self.assertEqual(self.larger(), (found, []))
        asked = len(self.asked_steps)
        self.assertGreater(asked, 2)
        self.assertEqual((self.larger(), len(self.asked_steps)), ((found, []), asked))
        self.assertEqual([figures["steps"] for figures in self.measured()], [[[1024, CONTEXT // 2]]])
        self.compute = lambda step, cells: 1000 if step == 512 else 2000
        with open(self.cfg["llama"]["llama-vulkan"]["server_bin"], "a", encoding="utf-8") as stream:
            stream.write("# built again\n")
        found, notes = self.larger()
        self.assertEqual((found, len(self.measured())), ("", 1))
        self.assertEqual(notes, ["no larger step for a prompt than the micro-batch fits in the buffers of this start (`overgear steps`), so there is none to try"])

    def test_a_start_with_nothing_to_try_is_not_measured(self):
        for spec in (self.with_(options={"short_ubatch": "1024:4096"}), self.with_(options={"ubatch": 256}), dataclasses.replace(self.base, engine="strata-nemochonk")):
            self.assertEqual(self.larger(spec), (None, []))
        with mock.patch.object(improve.screen, "base_row", return_value={"cpu_moe_layers": 4, "measured_steps": None}):  # its row of the matrix has those that were measured
            self.assertEqual(self.larger(), (None, []))
        self.cfg["llama"]["llama-vulkan"]["patched"] = False
        self.assertEqual(self.larger(), (None, []))
        self.assertEqual(self.asked_steps, [])

    def test_an_engine_that_does_not_say_them_is_a_note_and_a_fault_of_the_machine_goes_to_the_loop(self):
        said = "the larger steps for a prompt are not known: llama-server ended with code 1"
        with mock.patch.object(steps, "_ask", side_effect=steps.StepsError("llama-server ended with code 1")):
            self.assertEqual(self.larger(), (None, [said]))
            notes: list = []
            self.hands.measure_steps(self.base, notes)
            self.assertEqual(notes, [said])
        for error in (launcher.LauncherError(409, "gpu_reserved", "another job has the card"), powerlog.PowerOffError("the PC went off")):
            with mock.patch.object(steps, "measure", side_effect=error):
                for asks in (self.larger, lambda: self.hands.measure_steps(self.base, [])):
                    with self.assertRaises(type(error)):
                        asks()

    def test_a_start_that_lacks_them_has_experts_in_the_ram_and_a_build_that_did_not_say_them(self):
        """Any other start has them as an arm, which the loop measures with the findings of a round."""
        self.assertFalse(self.hands.lacks_steps(self.base))
        with mock.patch.object(improve.screen, "base_row", return_value={"cpu_moe_layers": 4, "measured_steps": None}):
            self.assertTrue(self.hands.lacks_steps(self.base))
            for spec in (self.with_(options={"short_ubatch": ""}), self.with_(options={"ubatch": 256}), dataclasses.replace(self.base, engine="strata-nemochonk")):
                self.assertFalse(self.hands.lacks_steps(spec))
            self.hands.measure_steps(self.base, [])
            self.assertFalse(self.hands.lacks_steps(self.base))
        self.assertGreater(len(self.asked_steps), 1)

    def test_an_adopted_start_whose_engine_an_update_broke_ends_the_run(self):
        """The first look at such a start is for the steps that it lacks, before its round is there."""
        self.break_engine()
        os.makedirs(self.hands.directory)
        doc = improve.Loop(self.hands.directory, improve.fresh("t1", self.base, ADOPTED, ["u2"]), self.hands, note=self.notes.append).run()
        self.assertEqual([(run["why"], run["finished"], run["stopped"]) for run in doc["runs"]], [("Il motore llama-vulkan non parte dopo l'aggiornamento: manca la libreria libvulkan.so.1.", False, False)])
        self.assertTrue(doc["runs"][0]["ended"])

    def test_what_a_start_keeps_in_the_ram_beside_another_program_is_not_kept_as_its_own(self):
        """A mixture of experts that is whole on the card, whose round opens while another campaign's arm holds 18,000 MiB. The steps are measured once for a build: those of a start with experts in the RAM would be of no use to
        this one, and it would never be asked again."""
        entry = Registry(self.cfg["data_dir"]).add(classify.classify(fixtures.hybrid_gguf(self.work, "whole.gguf", "Q8_0")))
        base = dataclasses.replace(self.base, model_id=entry["id"], options={"max_context": 131072})
        self.compute = lambda step, cells: 100 + step * cells // (1 << 18)
        self.write_vram(18000 << 20)
        self.assertTrue(self.hands.lacks_steps(base))
        launch, said = self.hands.identity(base)["launch"], self.notes.append
        self.hands.note = lambda text: (said(text), self.write_vram(500 << 20) if text.startswith("waiting for the card") else None)  # the arm ends while the steps wait for it
        self.hands.measure_steps(base, [])
        self.assertEqual([figures["experts_on_host"] for figures in Registry(self.cfg["data_dir"]).steps(entry["id"])["llama-vulkan"]], [False])
        self.assertEqual(self.hands.identity(base)["launch"], launch)  # the launcher gives them to no start that is whole on the card: they are an arm of the round
        self.assertEqual(self.larger(base), ("1024:63488,2048:30720", []))

    def test_a_start_that_the_launcher_gives_them_is_another_one(self):
        """The profile of the start without them is not taken for it (`Loop._find`), and a round that is open begins again."""
        own = self.with_(options={"short_ubatch": ""})  # an arm that says itself in how large steps it reads
        before, of_its_own = self.hands.identity(self.base), self.hands.identity(own)
        figures = {"kv_bytes": 2.0, "ubatch": 512, "experts_on_host": False, "context": CONTEXT, "steps": [[1024, CONTEXT // 2]], "reserved_mib": 4169, "adds_mib": 18, "build": "b", "at": "2026-12-29T04:19:52+01:00"}
        keep = lambda **changed: Registry(self.cfg["data_dir"]).set_steps(self.model_id, "llama-vulkan", {**figures, **changed})  # noqa: E731
        keep()  # of a start whole on the card: an arm has to try them
        self.assertEqual(self.hands.identity(self.base), before)
        keep(experts_on_host=True, steps=[])  # there is none to give
        self.assertEqual(self.hands.identity(self.base), before)
        keep(experts_on_host=True, drafter="dspark")  # of a start that drafts with a file, which this one does not
        self.assertEqual(self.hands.identity(self.base), before)
        keep(experts_on_host=True)
        after = self.hands.identity(self.base)
        self.assertEqual((after["binary"], after["launch"] == before["launch"]), (before["binary"], False))
        self.assertEqual(self.hands.identity(own), of_its_own)


class LlamaProofHandsTest(LlamaHandsBase):
    SID = "improve-r1-best"

    def prove(self, spec: arms.ArmSpec, classes: list, base: arms.ArmSpec | None = None, bitwise: arms.ArmSpec | None = None) -> dict:
        base = base or self.base
        return self.hands.prove(dataclasses.replace(spec, name=self.SID), self.SID, base=base, bitwise=bitwise or (spec if classes == ["bitwise"] else base), classes=classes)

    def test_a_change_of_the_arithmetic_is_proved_by_the_numerics_against_the_base(self):
        found = self.prove(self.with_(env={"GGML_VK_FORCE_MMVQ": "1", "FAKE_SHIFT": "0"}), ["rounding"], self.with_(env={"FAKE_SHIFT": "0"}))
        self.assertEqual((found["says"], found["name"]), ("passed", "numerics-improve-r1-best"))
        self.assertEqual(found["file"], os.path.join(self.c.dir, "numerics-improve-r1-best", "NUMERICS.json"))
        self.assertRegex(found["sentence"], r"^mean KL20 [\d.]+ against the base's")
        with open(os.path.join(self.c.dir, "numerics-improve-r1-best", "PLAN.json"), encoding="utf-8") as stream:
            doc = json.load(stream)
        self.assertEqual([entry["env"].get("GGML_VK_FORCE_MMVQ") for entry in (doc["base"], *doc["arms"])], [None, "1"])
        for name in ("improve-r1-best.base", "improve-r1-best"):  # what the command that is left to a person takes
            self.assertTrue(os.path.isfile(os.path.join(self.c.dir, "improve", name + ".arm.json")))
        calls = len(self.fake_calls())
        self.assertEqual(self.prove(self.with_(env={"GGML_VK_FORCE_MMVQ": "1", "FAKE_SHIFT": "0"}), ["rounding"], self.with_(env={"FAKE_SHIFT": "0"})), found)
        self.assertEqual(len(self.fake_calls()), calls)

    def test_a_wider_micro_batch_is_proved_on_a_prompt_that_shows_it_alone_and_in_a_bundle(self):
        wide = {"options": {"ubatch": 1024}}
        found = self.prove(self.with_(**wide), ["rounding"])
        self.assertEqual(found["says"], "passed", found["sentence"])
        self.assertIn("on the long prompt (1537 tokens", found["sentence"])
        bundle = dataclasses.replace(self.with_(env={"GGML_VK_FORCE_MMVQ": "1", "FAKE_WIDE": "1024:2.5"}, **wide), name="improve-r2-best")
        found = self.hands.prove(bundle, "improve-r2-best", base=self.base, bitwise=self.base, classes=["rounding"])
        self.assertEqual(found["says"], "not passed")

    def test_larger_steps_in_a_short_context_are_proved_on_a_prompt_that_they_read(self):
        change = {"options": {"short_ubatch": "1024:%d,2048:%d" % (CONTEXT, CONTEXT // 4)}}
        found = self.prove(self.with_(**change), ["rounding"])
        self.assertEqual(found["says"], "passed", found["sentence"])
        self.assertIn("on the long prompt (3072 tokens", found["sentence"])
        wrong = dataclasses.replace(self.with_(env={"FAKE_WIDE": "2048:2.5"}, **change), name="improve-r2-best")
        self.assertEqual(self.hands.prove(wrong, "improve-r2-best", base=self.base, bitwise=self.base, classes=["rounding"])["says"], "not passed")

    def test_numbers_that_are_far_do_not_pass(self):
        found = self.prove(self.with_(env={"FAKE_SHIFT": "0.5"}), ["rounding"])
        self.assertEqual(found["says"], "not passed")
        self.assertIn("times the baseline's", found["sentence"])

    def test_a_tool_that_is_not_built_and_a_switch_that_it_cannot_express_are_not_made_with_the_reason(self):
        found = self.prove(self.with_(extra_args=["--new-switch", "1"]), ["rounding"])
        self.assertEqual((found["says"], found["file"]), ("not made", None))
        self.assertIn("--new-switch is not measurable by teacher forcing", found["sentence"])
        os.unlink(self.tool)
        self.assertIn("scripts/build-ref-tool.sh", self.prove(self.with_(env={"GGML_VK_FORCE_MMVQ": "1"}), ["rounding"])["sentence"])

    def test_the_machines_faults_and_the_invariants_go_to_the_loop(self):
        for error in (launcher.LauncherError(409, "reservation_lost", "the launcher was restarted"), arms.InvariantError("the model changed")):
            with mock.patch.object(numerics, "prove", side_effect=error), self.assertRaises(type(error)):
                self.prove(self.with_(env={"A": "1"}), ["rounding"])

    def test_a_reference_tool_that_fails_for_a_broken_engine_goes_to_the_loop_and_the_proof_is_made_once_it_is_mended(self):
        """`not made` would leave the winner to a person, for a library that comes back with the next update."""
        change, mends = self.with_(env={"GGML_VK_FORCE_MMVQ": "1", "FAKE_SHIFT": "0"}), []

        def run_ref_tool(*args, **kwargs):
            mends.append(self.break_engine())  # the update came after the plan was made
            raise numerics.NumericsError("ref_tool exited with code 127 (see its log)")

        with mock.patch.object(numerics, "run_ref_tool", run_ref_tool), self.assertRaisesRegex(arms.EngineBroken, "manca la libreria libvulkan.so.1"):
            self.prove(change, ["rounding"], self.with_(env={"FAKE_SHIFT": "0"}))
        mends[0]()
        self.assertEqual(self.prove(change, ["rounding"], self.with_(env={"FAKE_SHIFT": "0"}))["says"], "passed")

    def test_bitwise_cures_are_proved_by_the_answers_of_two_fresh_engines(self):
        found = self.prove(self.with_(env={"GGML_VK_MAX_NODES_PER_SUBMIT": "200"}), ["bitwise"])
        self.assertEqual((found["says"], found["name"], found["file"]), ("passed", "improve-r1-best-exact", None))
        self.assertIn("6 of 6 prompts", found["sentence"])
        self.assertEqual(self.fake_calls(), [])  # no numerics
        other = dataclasses.replace(self.with_(extra_args=["--probe-shift", "3"]), name="improve-r2-best")
        found = self.hands.prove(other, "improve-r2-best", base=self.base, bitwise=other, classes=["bitwise"])
        self.assertEqual(found["says"], "not passed")
        self.assertIn("6 of 6 answers of the exactness probe are not the base's (quick-cold, ", found["sentence"])

    def test_a_winner_of_both_kinds_is_proved_by_the_answers_and_then_by_the_numerics_of_the_rest(self):
        """`threads` is a word of the command line that the reference tool cannot express: on both sides of the numerics it is no difference, and the answers say that it is none of the bits."""
        bits = self.with_(options={"threads": 14})
        both = changes.with_change(bits, {"env": {"GGML_VK_FORCE_MMVQ": "1"}})
        found = self.prove(both, ["bitwise", "rounding"], bitwise=bits)
        self.assertEqual((found["says"], found["name"]), ("passed", "numerics-improve-r1-best"))
        self.assertIn("6 of 6 prompts); mean KL20", found["sentence"])
        with open(os.path.join(self.c.dir, "numerics-improve-r1-best", "PLAN.json"), encoding="utf-8") as stream:
            doc = json.load(stream)
        self.assertEqual([entry["argv"][entry["argv"].index("-t") + 1] for entry in (doc["base"], *doc["arms"])], ["14", "14"])

    def test_bits_that_are_not_the_same_end_the_proof_before_the_numerics(self):
        bits = self.with_(extra_args=["--probe-shift", "3"])
        found = self.prove(changes.with_change(bits, {"env": {"GGML_VK_FORCE_MMVQ": "1"}}), ["bitwise", "rounding"], bitwise=bits)
        self.assertEqual((found["says"], found["name"], self.fake_calls()), ("not passed", "improve-r1-best-exact", []))

    def test_one_answer_of_six_that_is_not_the_bases_is_enough(self):
        other = dataclasses.replace(self.with_(extra_args=["--probe-shift", "3", "--probe-shift-request", "5"]), name=self.SID)
        found = self.hands.prove(other, self.SID, base=self.base, bitwise=other, classes=["bitwise"])
        self.assertEqual(found["says"], "not passed")
        self.assertIn("1 of 6 answers of the exactness probe are not the base's (", found["sentence"])

    def test_a_probe_that_cannot_be_made_ends_the_proof_of_a_winner_of_both_kinds(self):
        """The numerics alone would say `passed` of an arm whose promised bits nobody compared."""
        broken = changes.with_args(self.base, ["--probe-http-error"])
        bits = changes.with_change(broken, {"options": {"threads": 14}})
        found = self.hands.prove(dataclasses.replace(changes.with_change(bits, {"env": {"GGML_VK_FORCE_MMVQ": "1"}}), name=self.SID), self.SID, base=broken, bitwise=bits, classes=["bitwise", "rounding"])
        self.assertEqual((found["says"], found["name"], self.fake_calls()), ("not made", "improve-r1-best-exact", []))

    def test_the_probe_of_a_winner_of_both_kinds_runs_the_cures_that_promise_the_same_bits_and_no_other(self):
        """The other cures change the answers by a rounding, which is what their numerics are for: with them in the probe no such winner could pass it."""
        bits = self.with_(options={"threads": 14})
        self.prove(changes.with_change(bits, {"env": {"GGML_VK_FORCE_MMVQ": "1"}}), ["bitwise", "rounding"], bitwise=bits)
        with open(os.path.join(self.c.dir, "series", "improve-r1-best-exact", "SERIES.json"), encoding="utf-8") as stream:
            planned = json.load(stream)["arms"]
        self.assertEqual([(each["name"], changes.words(changes.of_arm(series.spec_from_dict(each)))) for each in planned], [("base", []), ("improve-r1-best", ["threads=14"])])

    def test_an_arm_that_fails_in_the_probe_does_not_pass_and_a_base_that_fails_leaves_it_not_made(self):
        for broken, says in (("improve-r3-best", "not passed"), ("base", "not made")):
            sid = "improve-r3-best" if broken != "base" else "improve-r4-best"
            spec, base = self.with_(env={"A": "1"}), self.base
            if broken == "base":
                base = changes.with_args(base, ["--probe-http-error"])
            else:
                spec = changes.with_args(spec, ["--probe-http-error"])
            found = self.hands.prove(dataclasses.replace(spec, name=sid), sid, base=base, bitwise=spec, classes=["bitwise"])
            self.assertEqual(found["says"], says)
            self.assertIn("failed in the exactness probe", found["sentence"])

    def test_drafts_alone_are_not_measured(self):
        found = self.prove(self.with_(options={"spec": 3}), [])
        self.assertEqual((found["says"], found["name"], found["file"]), ("passed", None, None))
        self.assertIn("the target verifies every draft", found["sentence"])
        self.assertEqual(self.fake_calls(), [])


class WholeChangeTest(LlamaHandsBase):
    """What the last steps leave of a llama.cpp loop, done as they say: the commands are run by the real command line (the job that each submits in this process), on the files that the loop wrote."""

    def setUp(self):
        super().setUp()
        self.patch(firemine_config, "load", lambda *args, **kwargs: self.cfg)
        self.c.skip("numerics", "test")
        self.spec = dataclasses.replace(self.with_(options={"ubatch": 1024, "threads": 14}, env={"GGML_VK_FORCE_MMVQ": "1"}), name="improve-r2-best")
        self.whole = {"proofs": [{**LlamaHowToAdoptTest.NOT_MADE}, {**LlamaHowToAdoptTest.EXACT}], "plain": self.base, "base": self.with_(options={"threads": 14})}

    def commands(self, whole: dict, spec: arms.ArmSpec | None = None) -> list:
        (step,) = [step for step in self.hands.next_steps(spec or self.spec, whole) if "numbers of this arm" in step]
        return [shlex.split(found)[1:] for found in re.findall(r"`(scripts/overgear [^`]*)`", step)]

    def test_the_numerics_of_the_whole_change_run_and_say_it(self):
        (command,) = self.commands(self.whole)
        code_, out, err = self.cli(*command, "--root", self.root)
        self.assertEqual((code_, err), (0, ""), err)
        self.assertEqual(self.submitted, [["numerics-run", "t1", "--name", "numerics-whole-improve-r2-best"]])
        code_, out, err = self.cli(*self.submitted[0], "--root", self.root)
        self.assertEqual((code_, err), (0, ""), err)
        with open(os.path.join(self.c.dir, "numerics-whole-improve-r2-best", "PLAN.json"), encoding="utf-8") as stream:
            doc = json.load(stream)
        (new,) = doc["arms"]
        self.assertEqual((new["env"].get("GGML_VK_FORCE_MMVQ"), doc["base"]["env"].get("GGML_VK_FORCE_MMVQ")), ("1", None))
        self.assertEqual([entry["argv"][entry["argv"].index("-t") + 1] for entry in (doc["base"], new)], ["14", "14"])  # what the tool cannot express is on both sides
        self.assertEqual(doc["long"]["prompt"]["tokens"], 1537)

    def test_the_probe_of_what_promises_the_same_bits_runs_and_says_identical(self):
        bits = dataclasses.replace(self.with_(options={"threads": 14}), name="improve-r2-best")
        old, new, compare = self.commands({**self.whole, "proofs": [{**LlamaHowToAdoptTest.EXACT, "says": improve.NOT_MADE}]}, bits)
        for command in (old, new):
            code_, _, err = self.cli(*command, "--root", self.root)
            self.assertEqual((code_, err), (0, ""), err)
            self.assertEqual(self.cli(*self.submitted[-1], "--root", self.root)[0], 0)
        code_, out, _ = self.cli(*compare)
        self.assertEqual(code_, 0, out)
        self.assertIn("identical (6 of 6", out)

    def test_a_switch_that_the_reference_tool_cannot_express_is_found_before_a_command_is_printed(self):
        self.assertEqual(self.commands(self.whole, dataclasses.replace(self.with_(options={"threads": 14}, extra_args=["--new-switch", "1"]), name="improve-r2-best")), [])


class StandingTest(LlamaHandsBase):
    """What an adopted campaign's loop stands at beyond its start. The loop is the real one on the made-up hands, and the numbers of the whole change are measured by the tests' reference tool."""

    WIDE, FORCED, DRAFTS = cure_option(1024), {"kind": "arm", "env": {"GGML_VK_FORCE_MMVQ": "1"}, "what": "a switch"}, cure_option(14, "threads", numerics=knobs.DRAFTS_VERIFIED)

    def setUp(self):
        super().setUp()
        self.patch(firemine_config, "load", lambda *args, **kwargs: self.cfg)
        self.patch(jobs, "submit", mock.Mock(side_effect=AssertionError("a job was submitted")))
        self.c.state["phases"]["adopt"]["status"] = "done"
        self.c.save()
        self.dir = os.path.join(self.c.dir, "improve")
        self.asked: list = []
        self.world = World(lambda words: settled(self.asked)(words), {"ubatch=1024": 1.06, "GGML_VK_FORCE_MMVQ=1": 1.10, "threads=14": 1.07})
        self.world.engine = "llama-vulkan"

    def loop(self, *cures: dict) -> dict:
        real = self.hands

        class Hands(FakeHands):
            def next_steps(self, spec, whole=None):  # it writes the files that the commands name
                return real.next_steps(spec, whole)

        self.asked = [finding("f%d" % number, cure) for number, cure in enumerate(cures)]
        os.makedirs(self.dir, exist_ok=True)
        doc = improve.load(self.dir) or improve.fresh("t1", self.base, "the arm of the test", ["u2", "u5"])
        return improve.Loop(self.dir, doc, Hands(self.world), note=self.notes.append, clock=Clock()).run(480)

    def standing(self) -> dict | None:
        return improve.standing(self.c, self.cfg, self.root)

    def whole(self, name: str, base: str = "WHOLE.base.arm.json") -> list:
        return ["scripts/overgear", "numerics", "t1", "--base", os.path.join(self.dir, base), "--arm", os.path.join(self.dir, "ARM.json"), "--name", name]

    def arm_of(self, name: str) -> arms.ArmSpec:
        return series.spec_file(os.path.join(self.dir, name), ["u2"], replace_workloads=True)

    def files(self) -> dict:
        found = {}
        for name in (improve.IMPROVE_JSON, improve.IMPROVE_MD, improve.START_FILE):
            with open(os.path.join(self.dir, name), encoding="utf-8") as stream:
                found[name] = stream.read()
        return found

    def test_standing_is_the_chain_of_winners_since_the_start(self):
        self.assertIsNone(self.standing())
        self.loop(cure_option(2048))  # which gives nothing
        self.assertIsNone(self.standing())
        doc = self.loop(self.WIDE)
        first = doc["rounds"][-2]["winner"]["sid"]
        found = self.standing()
        self.assertEqual((found["start"], found["arm"].name, found["arm"].options), (self.base, first, {"max_context": CONTEXT, "ubatch": 1024}))
        self.assertEqual([found[key] for key in ("series", "rounding", "enough", "left", "needs", "trial")], [[first], 1, True, None, [], None])
        self.loop(self.DRAFTS)
        found = self.standing()
        self.assertEqual((len(found["series"]), found["series"][0], found["arm"].name, found["rounding"], found["enough"]), (2, first, found["series"][1], 1, True))
        self.loop(cure_option(4096))  # a round with no winner
        self.assertEqual(self.standing(), found)
        self.world.proofs = {}
        self.loop(self.FORCED)  # the second one that changes the arithmetic: nobody compared their sum with the start
        found = self.standing()
        name = "numerics-whole-" + found["arm"].name
        self.assertEqual((len(found["series"]), found["rounding"], found["enough"], found["needs"]), (3, 2, False, [self.whole(name)]))
        self.assertIn("2 winners changed the arithmetic", found["says"])
        self.assertEqual(found["left"], "What is left to do: the numerics of the whole change: `%s`." % " ".join(self.whole(name)))

    def on(self, engine: str) -> None:
        """The campaign's loop on another engine, whose base is this start."""
        shutil.rmtree(self.dir, ignore_errors=True)
        self.base, self.world.engine = dataclasses.replace(self.base, engine=engine), engine
        self.world.series_gains, self.world.done = {}, {}

    def test_standing_where_the_loop_proves_nothing(self):
        """No winner of these engines is proved. The same bits need no check; a change of the arithmetic has the gate of strata-q4 (the numerics of the whole change), and elsewhere it is said that there is none."""
        exact, wide = {**cure_arm("--same", "1"), "exact": "bitwise"}, {**cure_arm("--other", "2"), "exact": "rounding"}
        self.world.gains.update({"--same": 1.08, "--other": 1.08})
        for engine in ("strata-q4", "strata-inkling", "strata"):
            with self.subTest(engine):
                self.on(engine)
                self.loop(exact)
                found = self.standing()
                self.assertEqual([found[key] for key in ("rounding", "enough", "left", "needs", "trial")], [0, True, None, [], None])
                self.loop(wide)
                found = self.standing()
                self.assertEqual((len(found["series"]), found["rounding"], found["enough"]), (2, 1, engine != "strata-q4"))
                if engine != "strata-q4":
                    self.assertEqual((found["left"], found["needs"]), (None, []))
                    self.assertIn("%s has no check of its numbers" % engine, found["says"])
                    continue
                name = "numerics-whole-" + found["arm"].name
                self.assertEqual(found["needs"], [self.whole(name)])
                self.assertEqual(found["left"], "What is left to do: the numerics of the whole change: `%s`." % " ".join(self.whole(name)))
                # the record that this command leaves, of these two arms
                base, spec = (dataclasses.replace(self.arm_of(file), workloads=list(numerics.PLACEHOLDER_WORKLOADS)) for file in ("WHOLE.base.arm.json", "ARM.json"))
                figures = {"mean": 0.001, "top1": 99.0}
                for passed, enough in ((True, True), (False, False)):
                    os.makedirs(os.path.join(self.c.dir, name), exist_ok=True)
                    fsio.write_json(os.path.join(self.c.dir, name, "PLAN.json"), {"base": {"spec": dataclasses.asdict(base)}, "arms": [{"spec": dataclasses.asdict(spec)}]})
                    fsio.write_json(os.path.join(self.c.dir, name, "NUMERICS.json"),
                                    {"arms": {spec.name: {"pass": passed, "reasons": ["too far"], "limits": [], "arm": figures, "base": figures, "ratio": None}}})
                    found = self.standing()
                    self.assertEqual((found["enough"], found["needs"]), (enough, []))
                self.assertIn("did not pass (too far), so the user decides", found["left"])
                fsio.write_json(os.path.join(self.c.dir, name, "PLAN.json"), {"base": {"spec": dataclasses.asdict(spec)}, "arms": [{"spec": dataclasses.asdict(spec)}]})
                self.assertEqual(self.standing()["needs"], [self.whole(name + "-2")])  # a record of two other arms

    def test_a_winner_that_was_not_proved_is_not_enough(self):
        self.world.proofs["improve-r1-best"] = improve.NOT_MADE
        self.loop(self.WIDE)
        found = self.standing()
        self.assertEqual((found["enough"], found["needs"]), (False, [self.whole("numerics-whole-improve-r1-best")]))

    def test_a_tool_that_is_older_than_the_engine_is_the_first_need(self):
        self.world.proofs["improve-r1-best"] = improve.NOT_MADE
        self.loop(self.WIDE)
        later = os.stat(numerics.REF_TOOL["llama-vulkan"]).st_mtime + 60
        os.utime(numerics.LIBLLAMA["llama-vulkan"], (later, later))
        found = self.standing()
        self.assertEqual(found["needs"], [shlex.split(numerics._commands("llama-vulkan")[1]), self.whole("numerics-whole-improve-r1-best")])
        self.assertRegex(found["left"], r"^What is left to do: the reference tool of the engine \(.* is older than .*\): `scripts/build-ref-tool\.sh .*`; the numerics of the whole change: ")

    def test_a_passed_record_of_the_whole_change_is_enough(self):
        self.world.proofs["improve-r1-best"] = improve.NOT_MADE
        self.loop(self.WIDE)
        spec, base, name = self.arm_of("ARM.json"), self.arm_of("WHOLE.base.arm.json"), "numerics-whole-improve-r1-best"
        other = changes.with_change(base, {"env": {"GGML_VK_FORCE_MMVQ": "1"}})
        self.assertTrue(numerics.prove(self.c, self.cfg, other, spec, name, root=self.root, note=self.notes.append)["arms"][spec.name]["pass"])
        found = self.standing()
        self.assertEqual((found["enough"], found["needs"]), (False, [self.whole(name + "-2")]))  # that record is against another arm
        numerics.prove(self.c, self.cfg, base, spec, name + "-2", root=self.root, note=self.notes.append)
        found = self.standing()
        self.assertEqual((found["enough"], found["left"], found["needs"]), (True, None, []))
        self.assertIn("The numbers of this arm were compared with the start's as a whole: its numerics passed in `%s-2`" % name, found["says"])

    def test_the_loop_stands_at_what_was_adopted(self):
        improve.stand_at(self.c, self.cfg, self.base)
        self.assertFalse(os.path.exists(self.dir))  # there was no loop, and none is made
        doc = self.loop(self.WIDE)
        winner = doc["rounds"][0]["winner"]
        doc["rounds"], doc["base"] = doc["rounds"][:1], {"arm": {**winner["arm"], "name": winner["sid"]}, "from": "series " + winner["sid"]}
        doc["rounds"][0]["ended"] = None  # cut with the winner kept
        fsio.write_json(os.path.join(self.dir, improve.IMPROVE_JSON), doc)

        def stand(spec: arms.ArmSpec) -> dict:
            improve.stand_at(self.c, self.cfg, spec)
            before = self.files()
            improve.stand_at(self.c, self.cfg, spec)
            self.assertEqual(self.files(), before)
            return json.loads(before[improve.IMPROVE_JSON])

        found = stand(dataclasses.replace(self.base, name="adopted"))  # the round is open on this very arm: its figures are of it, and its winner counts
        self.assertEqual((found["rounds"][0]["ended"], found["start_rounds"], found["start"]["from"], found["base"]["arm"]["name"], found["next"]), (None, 0, "the arm that the campaign adopted (adopted)", winner["sid"], []))
        self.assertEqual((found["runs"], self.standing()["series"]), (doc["runs"], [winner["sid"]]))
        kept = arms.ArmSpec(**{**winner["arm"], "name": winner["sid"]})
        found = stand(kept)  # and this one is not the arm that it is open on
        self.assertEqual((bool(found["rounds"][0]["ended"]), found["rounds"][0]["why"], found["start_rounds"]), (True, "the campaign adopted another arm while the round was open", 1))
        self.assertEqual((found["start"], found["base"], found["start"]["arm"]), (found["base"], found["start"], dataclasses.asdict(dataclasses.replace(kept, name="start", workloads=["u2"]))))
        self.assertIsNone(self.standing())
        self.assertEqual(self.arm_of(improve.START_FILE).options, kept.options)


class LlamaLoopTest(LlamaHandsBase):
    """One loop on a llama.cpp campaign with everything real but the engine, the reference tool and the figures of the machine: the profile by the graph logger, its findings, the switches explored, the series,
    the numerics of the winner, and the family's job for what is left."""

    def test_from_the_profile_to_a_proved_winner(self):
        self.at_the_engines_pace()
        made: list = []
        self.patch(improve.Hands, "family_job", lambda hands, label, family, profile_, why, recipe: made.append((label, family, why)) or "c1")
        directory = os.path.join(self.c.dir, "improve")
        os.makedirs(directory)
        doc = improve.Loop(directory, improve.fresh("t1", self.base, "the arm of the test", ["u2", "w2"]), self.hands, note=self.notes.append).run(480)
        first = doc["rounds"][0]
        self.assertEqual([found["id"] for found in first["findings"]], ["matrix-products", "small-operations"], first["notes"])
        self.assertEqual([(entry["id"], entry["tries"][0]["says"] if entry["tries"] else None) for entry in first["plan"]][:2], [("arm GGML_VK_FORCE_MMVQ=1", "better"), ("arm GGML_VK_DISABLE_MMVQ=1", "worse")])
        self.assertEqual((first["winner"]["sid"], first["winner"]["arm"]["config_patch"]), ("improve-r1-best", {"llama": {"llama-vulkan": {"env": {"GGML_VK_FORCE_MMVQ": "1"}}}}))
        self.assertEqual((first["series"][0]["proof"]["says"], first["series"][0]["proof"]["name"]), ("passed", "numerics-improve-r1-best"))
        self.assertEqual({label for label, _, _ in made}, {"improve-t1-matrix-products-r2", "improve-t1-small-operations-r1"})
        self.assertTrue(doc["runs"][0]["finished"], doc["runs"][0]["why"])
        with open(os.path.join(directory, improve.IMPROVE_MD), encoding="utf-8") as stream:
            text = stream.read()
        for words in ("with `GGML_VK_FORCE_MMVQ=1`", "The numerics of its arm, the trial `numerics-improve-r1-best`", "against the base of its round"):
            self.assertIn(words, text)
        self.assertTrue(any("scripts/overgear adopt t1 --arm %s" % os.path.join(directory, improve.ARM_FILE) in step for step in doc["next"]), doc["next"])


class ProvedHowToAdoptTest(HandsBase):
    """An arm of strata-nemochonk whose numbers the loop proved: the step names the trial, and the command stays only where `adopt` still needs the campaign's own record."""

    PROOF = {"says": improve.PASSED, "name": "improve-r1-best", "directory": "/dossier/engine-numerics-improve-r1-best", "file": "/dossier/engine-numerics-improve-r1-best/ENGINE-NUMERICS.json",
             "sentence": "the read path has mean KL20 0.00812"}

    def setUp(self):
        super().setUp()
        self.spec = dataclasses.replace(self.base, engine=ENGINE, config_patch={SECTION: {"extra_args": ["--elastic", "1"]}})
        self.c.state["phases"]["numerics"]["status"] = "pending"  # not decided yet: the phase's own record is still to be made
        self.c.save()

    def steps(self, proof: dict | None) -> list:
        return improve.how_to_adopt(self.c, self.cfg, self.spec, "/dossier/ARM.json", None if proof is None else {"proofs": [proof]})

    def numerics(self, proof: dict | None) -> str:
        found = [step for step in self.steps(proof) if "numbers" in step]
        self.assertEqual(len(found), 1, found)
        return found[0]

    def test_before_the_adoption_the_record_that_adopt_reads_is_still_to_be_made_and_the_trial_is_named(self):
        step = self.numerics(self.PROOF)
        self.assertIn("they passed in the trial `improve-r1-best`, `/dossier/engine-numerics-improve-r1-best/ENGINE-NUMERICS.json` (the read path has mean KL20 0.00812)", step)
        self.assertIn("refuses a trial whatever its figures", step)
        self.assertIn("`scripts/overgear ncnumerics t1 --arm /dossier/ARM.json`", step)
        self.assertNotIn("--name", step)  # the trial is made already

    def test_with_the_phase_decided_the_phases_own_record_is_made_again_the_way_adopt_says(self):
        self.c.state["phases"]["numerics"]["status"] = "done"
        self.c.save()
        self.assertIn("`scripts/overgear reopen t1 numerics \"<why>\"`, then `scripts/overgear ncnumerics t1 --arm /dossier/ARM.json --again \"<why>\"`", self.numerics(self.PROOF))

    def test_after_the_adoption_no_command_is_left_for_the_numerics(self):
        self.c.state["phases"]["adopt"]["status"] = "done"
        self.c.save()
        step = self.numerics(self.PROOF)
        self.assertIn("they passed in the trial `improve-r1-best`", step)
        self.assertIn("The campaign's adoption is done, so no other record is needed.", step)
        self.assertNotIn("ncnumerics", " ".join(self.steps(self.PROOF)))

    def test_numbers_that_could_not_be_proved_are_said_before_the_command_that_makes_them(self):
        proof = {**self.PROOF, "says": improve.NOT_MADE, "file": None, "sentence": "the engine was built without --dump-list"}
        step = self.numerics(proof)
        self.assertTrue(step.startswith("The loop could not prove the numbers of this arm (the engine was built without --dump-list). What is left to do: `scripts/overgear ncnumerics t1 --arm /dossier/ARM.json`."), step)

    def test_an_arm_with_no_proof_has_the_command_that_it_had(self):
        self.assertEqual(self.numerics(None), "The change of the engine's options can change its numbers. What is left to do: `scripts/overgear ncnumerics t1 --arm /dossier/ARM.json`.")
        self.c.state["phases"]["adopt"]["status"] = "done"
        self.c.save()
        self.assertIn("`scripts/overgear ncnumerics t1 --arm /dossier/ARM.json --name improve` (a trial", self.numerics(None))

    def test_a_proof_of_another_engines_arm_is_not_in_the_steps(self):
        self.spec = self.base  # llama-vulkan
        found = self.steps(None)
        self.assertTrue(any("If the engine is another build" in step for step in found), found)


if __name__ == "__main__":
    unittest.main()
