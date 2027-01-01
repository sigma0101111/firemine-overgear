"""overgear.ncnumerics: is strata-nemochonk's engine computing the model, as a job of phase 9, and `adopt`'s refusal of the engine without a record that says so.

Nothing real runs. The engine is tests/overgear/fake_nemochonk.py (its one-shot mode with `--dump-list`: logits that are a function of the ids, which the tests build the
reference's rows from too), the reference's tools are the fake `ref_tool` and the timing engine as llama-server of test_numerics.py (or files made by hand, where a test is about what
follows the reference), the machine is the fake sysfs of test_arms.py, the matrix is replaced by a row. No GPU, no model and no real launcher is touched."""
import contextlib
import dataclasses
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from overgear import adopt, arms, campaign as campaign_module, cli, duel, flags, fsio, gate, kl, launcher, ncnumerics, numerics, phases, rules, series, thinking, variants
from tests.launcher import fixtures
from tests.overgear import fake_nemochonk, fast
from tests.overgear.test_adopt import AdoptBase
from tests.overgear.test_arms import CONTEXT, group_members
from tests.overgear.test_numerics import NumericsBase, cut_copy, slurp
from tests.overgear.test_series import read_json, unused_port

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE_NC = os.path.join(HERE, "fake_nemochonk.py")
TEMPLATE = os.path.join(HERE, "fixtures", "templates", "nemochonk.jinja")
UNPATCHED_HELP = os.path.join(HERE, "fixtures", "flags", "strata-nemochonk.help.txt")  # the `--help` of the engine as the pin builds it, with no patch
OPEN, CLOSE = 7, 8
MADE = "2026-12-19T08:02:45+01:00"  # the `made` of the real record of 2026-12-19, the one that the user's words of that night were attached to
VOCAB = fake_nemochonk.VOCAB
READ, DECODE = ncnumerics.READ, ncnumerics.DECODE
# The engine's tokenizer of the tests: a token for each of the first 2,000 characters.
TOKENIZER = """class Tokenizer:
    @classmethod
    def from_gguf(cls, path):
        return cls()

    def encode(self, text):
        return [100 + ord(char) % 50 for char in text[:2000]]
"""


# ------------------------------------------------------------------ the rows of a reference

def tsv_line(name: str, row: kl.Row) -> str:
    """One line of ref_tool's `score` output: name, position, target, its logprob, the argmax and its logprob, then `id:logprob` of the likeliest ids."""
    return "\t".join([name, str(row.pos), str(row.target), "%.9f" % row.lp_target, str(row.argmax), "%.9f" % row.lp_argmax] + ["%d:%.6f" % pair for pair in row.top.items()]) + "\n"


def ref_row(values: list, pos: int, target: int, k: int = 64) -> kl.Row:
    """The `kl.Row` of the distribution that the logits `values` give (a softmax in double precision, the way `ref_tool` writes its rows), after position `pos`, listing the `k` likeliest ids
    with the logprob of `target` (the lowest listed one stands for an id outside the list)."""
    peak = max(values)
    norm = peak + math.log(math.fsum(math.exp(value - peak) for value in values))
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))[:k]
    top = {i: values[i] - norm for i in order}
    return kl.Row(pos, target, top.get(target, min(top.values())), order[0], top[order[0]], top)


def peaked(target: int) -> list:
    """Logits that give `target` all the probability: a position that the template forces."""
    return [30.0 if i == target % VOCAB else 0.0 for i in range(VOCAB)]


def prompt_ids(index: int) -> list:
    return [1] + [100 + 10 * index + j for j in range(5 + index)]


def continuation(index: int, thought: int = 20, answer: int = 6, closed: bool = True) -> list:
    """What the reference writes for a prompt: the opening marker, `thought` tokens of thought, the closing marker and `answer` tokens (a thought that is `closed`; else the model ended inside it:
    the opening marker and the thought's tokens, and the 27 tokens of the usual continuation are as many)."""
    if not closed:
        return [OPEN] + [200 + 10 * index + j for j in range(thought + 1 + answer)]
    return [OPEN] + [200 + 10 * index + j for j in range(thought)] + [CLOSE] + [300 + 10 * index + j for j in range(answer)]


def thinking_record() -> dict:
    return {"template_sha256": "t" * 64, "source": "a test", "mode": "forced", "switch": None, "efforts": ["low", "high", "max"], "off": None, "open": "[THINK]", "open_id": OPEN,
            "close": "[/THINK]", "close_id": CLOSE, "thought_tokens_max": 192}


# What a record that failed by its figures says in `why` (`figure_reasons` writes them from the figures: these words are the shape of it, for the tests that only carry them).
WHY_DECODE = "the decode path is worse: mean KL20 0.01510, p95 0.02010, top-1 93.10 %, where the limits are a test's"


def put_json(path: str, doc) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fsio.write_json(path, doc)


# ------------------------------------------------------------------ the base: a campaign whose arm runs strata-nemochonk, with a fake engine and a launch from the real adapter

class NcBase(NumericsBase):
    """The fake machine of the numerics tests, a campaign `t1` whose phases before the numerics are closed, a fake strata-nemochonk (an executable that runs
    tests/overgear/fake_nemochonk.py, with the real adapter and the real planning of the launch but for the matrix, which is a row), and the reference's tools of the numerics tests. The
    constants of the check are made small: 3 of the 6 prompts, 20 counted rows, a long prompt of 40 tokens and 24 forced ones."""

    def setUp(self):
        super().setUp()
        for name, value in (("DEFAULT_PROMPTS", 3), ("MIN_COUNTED", 20), ("LONG_TOKENS", 40), ("LONG_PAST", 5), ("LONG_FORCED", 24), ("SPARSE_FROM", 16)):
            self.patch(ncnumerics, name, value)
        patch = mock.patch.dict(rules.DEFAULTS["kl"], {"window_rows_min": 10})  # 81 judged rows a run, not 3,000
        patch.start()
        self.addCleanup(patch.stop)
        self.patch(ncnumerics, "vocabulary", lambda model: VOCAB)
        self.calls_file = os.path.join(self.work, "nc-calls.jsonl")
        os.environ["FAKE_NC_CALLS"] = self.calls_file
        for name in list(os.environ):
            if name.startswith("FAKE_NC_") and name != "FAKE_NC_CALLS":
                del os.environ[name]
        self.nc_exe = self.script("strata-nemochonk", FAKE_NC)
        self.nc_root = os.path.join(self.work, "nc-root")
        os.makedirs(os.path.join(self.nc_root, "terminal", "serve"))
        with open(os.path.join(self.nc_root, "terminal", "serve", "server.py"), "w", encoding="utf-8") as stream:
            stream.write("# the server\n")
        os.makedirs(os.path.join(self.nc_root, "terminal", "tools"))
        with open(os.path.join(self.nc_root, "terminal", "tools", "strata_tokenizer.py"), "w", encoding="utf-8") as stream:
            stream.write(TOKENIZER)
        self.cfg["strata_nemochonk"] = {**self.cfg["strata_nemochonk"], "exe": self.nc_exe, "python": sys.executable, "root": self.nc_root, "extra_args": [], "env": {}}
        self.ram_short = False
        self.plans = []  # the `memory` of every plan of the arm's launch, as the matrix is asked
        self.row_config = {"max_context": CONTEXT, "kv": "q4_0", "spec": 3, "chunk": 1024, "vram_reserve_mib": 384, "gpu": 0}

        def check_arm(app, spec, reading, memory=True, measured=None):
            """The matrix's row for the model: it holds the context, the K/V type and the chunk; with the RAM short it refuses a plan that judges the memory."""
            self.plans.append(memory)
            if memory and self.ram_short:
                raise arms.ArmError("strata-nemochonk cannot run %s: the engine holds 46.2 GiB in RAM and 3.0 GiB is left: at least 5 GiB must be left" % spec.model_id)
            entry = {"id": self.model_id, "path": self.model, "descriptor": {"path": self.model, "files": [self.model]}}
            row = {"config": dict(self.row_config), "warnings": []}
            return entry, app.adapters[ncnumerics.ENGINE], app.adapters[ncnumerics.ENGINE].check_options(spec.options), row

        self.patch(arms, "check_arm", check_arm)
        self.check_arms = mock.Mock(return_value={})
        self.patch(phases, "check_arms", self.check_arms)
        self.arm_path = self.arm_file()
        self.reference_engine = "llama-vulkan"

    # the arm
    def arm_file(self, name: str = "arm", **fields) -> str:
        path = os.path.join(self.work, name + "-nc.json")
        put_json(path, {"name": name, "model_id": self.model_id, "engine": ncnumerics.ENGINE, "options": {"max_context": CONTEXT}, **fields})
        return path

    def spec(self, **fields) -> arms.ArmSpec:
        return series.spec_file(self.arm_file(**fields), numerics.PLACEHOLDER_WORKLOADS, replace_workloads=True)

    def with_matrix(self, only_memory: bool = False, **config):
        """The matrix's row with `config` changed (a `chunk` or `vram_reserve_mib` that it plans now); with `only_memory` only the plan that judges the memory (`Check.start`'s) has it."""
        real = arms.check_arm

        def check_arm(app, spec, reading, memory=True, measured=None):
            entry, adapter, options, row = real(app, spec, reading, memory)
            return entry, adapter, options, {**row, "config": {**row["config"], **(config if memory or not only_memory else {})}}

        return mock.patch.object(arms, "check_arm", check_arm)

    # the dossier
    def nc_dir(self, *names: str, name: str | None = None) -> str:
        return os.path.join(ncnumerics.directory_of(self.c.dir, name), *names)

    def nc_plan(self, **kwargs) -> dict:
        return ncnumerics.plan(self.c, self.cfg, kwargs.pop("arm", self.arm_path), root=self.root, **kwargs)

    def nc_run(self, name: str | None = None, config=None) -> dict:
        return ncnumerics.run(self.c, config or self.cfg, name, root=self.root, note=self.notes.append)

    def chosen(self, name: str | None = None) -> list:
        """The prompts of the plan, by name."""
        return [os.path.splitext(entry["file"])[0] for entry in read_json(self.nc_dir("PLAN.json", name=name))["prompts"]]

    @staticmethod
    def forced_run(prompt: str, first: int, last: int) -> set:
        """The positions `first` to `last` tokens into the continuation of `prompt`, as `make_reference` takes them."""
        return {(prompt, k) for k in range(first, last + 1)}

    def make_reference(self, name: str | None = None, forced: set = frozenset(), thought: int = 20, answer: int = 6, stamp=None, floor_shift: float = 0.2, closed: bool = True) -> list:
        """The files of the reference of the plan in `engine-numerics`, made by hand: the ids and continuations of its prompts, its thinking record and the rows of every
        position from the distributions of `fake_nemochonk.logits` (a position of `forced`, `(prompt, k)`, k tokens into the continuation, is peaked: the template forces it), and, when
        the plan has a second reference, the floor `ref-kv.tsv`: the same rows moved by `floor_shift` (what llama.cpp's own cache type does to them). Returns the rows of ids.jsonl."""
        directory = self.nc_dir(name=name)
        second = read_json(self.nc_dir("PLAN.json", name=name))["second_reference"]
        rows = []
        for index, prompt in enumerate(self.chosen(name)):
            rows.append({"name": prompt, "file": prompt + ".txt", "ids": prompt_ids(index), "cont": continuation(index, thought, answer, closed)})
        with open(os.path.join(directory, numerics.IDS_FILE), "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        with open(os.path.join(directory, numerics.GEN_FILE), "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write("%s\t%s\n" % (row["name"], ",".join(str(i) for i in row["cont"])))
        put_json(os.path.join(directory, numerics.THINKING_FILE), thinking_record())
        for file, shift in ((numerics.REF_FILE, 0.0), (ncnumerics.SECOND_FILE, floor_shift)):
            if file == ncnumerics.SECOND_FILE and not second:
                continue
            with open(os.path.join(directory, file), "w", encoding="utf-8") as stream:
                for row in rows:
                    ids, cont = row["ids"], row["cont"]
                    for k in range(len(cont)):
                        values = peaked(cont[k]) if (row["name"], k) in forced else fake_nemochonk.logits(ids + cont[:k], shift=shift)
                        stream.write(tsv_line(row["name"], ref_row(values, len(ids) - 1 + k, cont[k])))
        put_json(os.path.join(directory, ncnumerics.REFERENCE_FILE), {"engine": self.reference_engine, "tool": numerics.REF_TOOL[self.reference_engine], "build_stamp": stamp, "second": second})
        return rows

    def full(self, name: str | None = None, **reference) -> dict:
        """A whole run: the plan, a reference made by hand and the starts of the fake engine; the record."""
        self.nc_plan(name=name)
        self.make_reference(name, **reference)
        return self.nc_run(name)

    def engine_calls(self) -> list:
        if not os.path.exists(self.calls_file):
            return []
        with open(self.calls_file, encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]

    def dump_dirs(self) -> list:
        """The directory of the dumps of each start that the fake engine was given, in the order of the starts."""
        return [call["argv"][call["argv"].index("--dump-taps") + 1] for call in self.engine_calls()]

    def long_row(self, name: str | None = None) -> dict:
        """The long prompt of the plan, as `ids.jsonl` has the others."""
        return ncnumerics.read_prompts(self.nc_dir(ncnumerics.LONG_FILE, name=name))[0]

    def extra(self, *words: str) -> None:
        """The launcher's configuration with `words` in the engine's `extra_args`."""
        self.cfg["strata_nemochonk"] = {**self.cfg["strata_nemochonk"], "extra_args": list(words)}

    def cli(self, *argv: str) -> tuple:
        """(exit code, stdout, stderr) of a command line, with the configuration that the tests use in place of `firemine.config.load()`."""
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(ncnumerics.firemine_config, "load", lambda *args, **kwargs: self.cfg), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()


# ------------------------------------------------------------------ the judgement: two paths, two runs, one floor

class World:
    """Hand-made rows for `ncnumerics.judge`: three prompts of `LENGTH` positions each whose reference rows are near ties (the two largest logits `gap` apart, so that swapping them is a
    top-1 miss and, for a small gap, no confident flip), the floor's rows (the reference's with some positions swapped) and the engine's, for each path and run, with the positions that
    each swaps. Nothing here is the engine's: it is the arithmetic of `judge` and of the rules, with distances that the test chooses. `wide` positions have their two largest logits
    far apart, so that swapping them is a confident flip; `width` is how many ids each row lists (the engine lists 64 of a vocabulary of 262,144: a narrower list leaves mass outside)."""

    PROMPTS, LENGTH = 3, 51

    def __init__(self, gap: float = 0.2, wide: dict | None = None, width: int = 64):
        self.gap, self.width = gap, width
        self.wide = wide or {}  # {(prompt index, k): gap}: positions whose two largest are far apart, so that a swap there is a confident flip
        self.prompts = []
        for index in range(self.PROMPTS):
            self.prompts.append({"name": "p%d" % index, "file": "p.txt", "ids": prompt_ids(index), "cont": [300 + 10 * index + j for j in range(self.LENGTH)]})
        self.ref = self.ref_with(frozenset())

    def values(self, index: int, k: int, swapped: bool = False, forced: bool = False) -> list:
        rng = random.Random(index * 1000 + k)
        found = [rng.gauss(0.0, 0.3) for _ in range(VOCAB)]
        gap = self.wide.get((index, k), self.gap)
        found[0], found[1] = (4.0, 4.0 - gap) if not swapped else (4.0 - gap, 4.0)
        return peaked(0) if forced else found

    def ref_with(self, forced: set) -> dict:
        """The reference's rows, peaked at the target (a position that the template forces) where `forced` says, `(prompt index, k)`."""
        return {row["name"]: [ref_row(peaked(row["cont"][k]) if (index, k) in forced else self.values(index, k), len(row["ids"]) - 1 + k, row["cont"][k], self.width)
                              for k in range(self.LENGTH)] for index, row in enumerate(self.prompts)}

    def rows(self, swaps: set = frozenset(), forced: set = frozenset(), right: set = frozenset()) -> dict:
        """`{prompt: {position: Row}}` of a run that swaps the two largest logits at the positions `swaps` (`(prompt index, k)`), is wildly wrong at `forced` ones and is right (peaked at
        the target, as a reference that forces the position is) at `right` ones."""
        found = {}
        for index, row in enumerate(self.prompts):
            found[row["name"]] = {len(row["ids"]) - 1 + k: ref_row(peaked(row["cont"][k]) if (index, k) in right else self.values(index, k, (index, k) in swaps, (index, k) in forced),
                                                                    len(row["ids"]) - 1 + k, row["cont"][k], self.width) for k in range(self.LENGTH)}
        return found

    def second(self, swaps: set = frozenset(), noise: float = 0.0) -> dict:
        """The floor's rows (`ref-kv.tsv`): as the reference's, with `swaps` swapped and, for a `noise`, every logit moved by up to that much."""
        def moved(index: int, k: int) -> list:
            values = self.values(index, k, (index, k) in swaps)
            if noise:
                rng = random.Random(7919 * index + k)
                values = [value + noise * (2 * rng.random() - 1) for value in values]
            return values

        return {name: [ref_row(moved(index, k), each.pos, each.target, self.width) for k, each in enumerate(self.ref[name])] for index, name in enumerate(self.ref)}

    def accepted(self, behind: set) -> dict:
        """What the forced decode says of its drafts, `{run: {prompt: [for each step, how many drafts of its window were accepted before it]}}`: 1 at the steps of `behind`, `(prompt
        index, k)`, and 0 elsewhere (the same in both runs)."""
        return {run: {row["name"]: [1 if (index, k) in behind else 0 for k in range(self.LENGTH)] for index, row in enumerate(self.prompts)} for run in (1, 2)}

    def judged(self, floor: set | None, read: tuple = (frozenset(), frozenset()), decode: tuple = (frozenset(), frozenset()), forced: set = frozenset(), ref=None, second=None,
               right: set = frozenset(), accepted: dict | None = None, depth: int = 0, dumps: dict | None = None) -> dict:
        """`ncnumerics.judge` with the floor swapping `floor` (None: no second reference; `second` gives the floor's rows themselves), each path's two runs swapping the sets of `read`
        and of `decode`, the drafts that the forced decode accepted (`accepted`, at `depth`) and, for `dumps`, the engine's rows themselves."""
        if dumps is None:
            dumps = {READ: {1: self.rows(read[0], forced, right), 2: self.rows(read[1], forced, right)}, DECODE: {1: self.rows(decode[0], forced, right), 2: self.rows(decode[1], forced, right)}}
        if second is None and floor is not None:
            second = self.second(floor)
        return ncnumerics.judge(self.prompts, ref or self.ref, second, dumps, {}, rules.DEFAULTS["kl"], accepted, depth)


def swaps(count: int, offset: int = 0) -> set:
    """`count` different positions (up to 150) spread over the three prompts, none of them k = 0 (the first position of a prompt counts in no figure), the first of each prompt first."""
    return {(n % 3, 1 + (n // 3 + offset) % 50) for n in range(count)}


def flips_at(ks) -> set:
    """The positions `(prompt index, k)` of the three prompts at each k of `ks`."""
    return {(index, k) for index in range(3) for k in ks}


WIDE = {(index, k): 1.1 for index in range(3) for k in range(10, 30)}  # positions where swapping the two largest logits is a confident flip (the reference prefers its own by 1.1 nats)


class FloorTest(unittest.TestCase):
    """The engine is judged against llama.cpp at its own K/V cache type, the floor, by the rule that exists (`kl.floor_class`), on both paths, each the mean of two runs; the exact limits
    apply only where there is no floor."""

    def setUp(self):
        self.world = World()
        patch = mock.patch.object(ncnumerics, "MIN_COUNTED", 20)
        patch.start()
        self.addCleanup(patch.stop)

    def reasons(self, judged: dict) -> list:
        return ncnumerics.reasons_of(judged, rules.DEFAULTS["kl"], 3)

    def test_an_engine_a_little_further_than_its_floor_is_within_and_passes(self):
        """The engine's mean KL20 is 1.2 times the floor's and its top-1 rate 0.7 points under it, both paths: inside `floor_within` times and `floor_top1_points` points."""
        floor, mine = swaps(5), swaps(6)
        found = self.world.judged(floor, read=(mine, mine), decode=(mine, mine))
        figures = found["figures"]
        self.assertEqual((figures["counted"], found["counted"], found["forced"], found["first"]), (150, 150, 0, 3))  # the first position of each prompt counts in no figure
        for path in (READ, DECODE):
            engine, floor_figures = figures[path]["engine"], figures[path]["floor"]
            self.assertGreater(engine["mean"], floor_figures["mean"])
            self.assertLess(engine["mean"], 2 * floor_figures["mean"])
            self.assertAlmostEqual(floor_figures["top1"] - engine["top1"], 100 / 150, places=6)  # one more position than the floor misses
            self.assertEqual((figures[path]["class"], engine["flips"]), ("within", 0))
        self.assertEqual(self.reasons(found), [])

    def test_a_top_1_rate_four_points_under_the_floor_is_worse_and_does_not_pass(self):
        floor, mine = swaps(5), swaps(11)
        found = self.world.judged(floor, read=(swaps(5), swaps(5)), decode=(mine, mine))
        figures = found["figures"]
        self.assertEqual((figures[READ]["class"], figures[DECODE]["class"]), ("within", "worse"))
        self.assertAlmostEqual(figures[DECODE]["floor"]["top1"] - figures[DECODE]["engine"]["top1"], 4.0, places=6)
        why = self.reasons(found)
        self.assertTrue(why[0].startswith("the decode path is worse: mean KL20 "), why)
        self.assertEqual([reason.split(" is ")[0] for reason in why if reason.startswith("the read path")], [])  # the read path is not blamed
        self.assertIn("top-1 at least 94.67 % (the floor's 96.67 % less 2 points)", why[0])  # the limits are said with the floor's own numbers
        self.assertTrue(all(reason.startswith(ncnumerics.FIGURE_REASONS) for reason in why))

    def test_a_distance_of_several_times_the_floor_is_degraded(self):
        found = self.world.judged(swaps(5), read=(swaps(30), swaps(30)), decode=(swaps(5), swaps(5)))
        self.assertEqual((found["figures"][READ]["class"], found["figures"][DECODE]["class"]), ("degraded", "within"))
        self.assertTrue(self.reasons(found)[0].startswith("the read path is degraded: "))

    def test_each_path_is_the_mean_of_its_two_runs_and_the_spread_is_the_runs_distance(self):
        found = self.world.judged(swaps(5), read=(swaps(2), swaps(10, 3)), decode=(swaps(6), swaps(6)))
        figures = found["figures"]
        runs = figures[READ]["engine"]["runs"]
        self.assertAlmostEqual(figures[READ]["engine"]["mean"], (runs[0]["mean"] + runs[1]["mean"]) / 2, places=12)
        self.assertAlmostEqual(figures[READ]["engine"]["top1"], (runs[0]["top1"] + runs[1]["top1"]) / 2, places=12)
        self.assertGreater(figures["spread"][READ]["mean_kl20"], 0.0)
        self.assertLess(figures["spread"][READ]["top1_pct"], 100.0)
        self.assertEqual((figures["spread"][DECODE]["mean_kl20"], figures["spread"][DECODE]["top1_pct"]), (0.0, 100.0))  # two runs that swap the same positions are the same distribution
        self.assertGreater(runs[1]["mean"], runs[0]["mean"])  # the figures of each run are kept beside the mean

    # ---- the confident flips (review I1)

    def flip_world(self) -> World:
        return World(wide=WIDE)

    def test_flips_at_the_floors_own_rate_are_not_held_against_the_engine(self):
        """review I1: an engine whose confident flips come at the floor's rate, at other positions, was refused about half the time (the most of two runs on two paths against one count
        of the floor's). The flips are judged as `kl.gate` judges them: `kl.flip_difference` of the engine's two runs against the floor's rows, refused only when the low end of the
        interval is above 0. The floor has 6 flips (2 in each prompt), the engine 6 in its first run and 7 in its second, at other positions."""
        world = self.flip_world()
        floor = swaps(5) | flips_at((10, 11))
        run1, run2 = swaps(5) | flips_at((12, 13)), swaps(5) | flips_at((13, 14)) | {(0, 15)}
        found = world.judged(floor, read=(run1, run2), decode=(run1, run2))
        flips = found["figures"]["flips"][READ]
        self.assertEqual((flips["engine"], flips["floor"]), (7, 6))  # the most of the two runs is above the floor's count: the old rule refused
        self.assertAlmostEqual(flips["arm"] - flips["base"], 0.5)
        self.assertLessEqual(flips["low"], 0)
        self.assertEqual(self.reasons(found), [])

    def test_many_more_flips_than_the_floor_are_refused_and_say_by_how_much(self):
        world = self.flip_world()
        floor = swaps(5) | flips_at((10, 11))
        many = swaps(5) | flips_at(range(10, 18))  # 8 in each prompt: 24 in each run, over the 6 of the floor
        found = world.judged(floor, read=(many, many), decode=(floor, floor))
        flips = found["figures"]["flips"][READ]
        self.assertEqual((flips["engine"], flips["floor"], flips["diff"]), (24, 6, 18))
        self.assertGreater(flips["low"], 0)
        why = [reason for reason in self.reasons(found) if reason.startswith("the confident flips of the read path")]
        self.assertEqual(len(why), 1)
        self.assertIn("24 a run on average against the floor's 6, more by 18 with a 95 % interval of ", why[0])
        self.assertEqual(found["figures"]["flips"][DECODE]["diff"], 0)
        self.assertTrue(ncnumerics._by_figures({"why": why}))

    def test_with_no_floor_no_confident_flip_is_allowed(self):
        world = self.flip_world()
        none = world.judged(None, read=({(0, 15)},) * 2, decode=(frozenset(), frozenset()))
        self.assertEqual((none["figures"]["flips"][READ]["engine"], none["figures"]["flips"][READ]["floor"], none["figures"]["flips"][READ]["low"]), (1, None, None))
        why = [reason for reason in self.reasons(none) if reason.startswith("the confident flips")]
        self.assertEqual(why, ["the confident flips of the read path are 1 in a run, and with no floor none is allowed (a flip is the engine's top token being under the reference's own by "
                               "more than 1 nats)"])
        self.assertEqual([reason for reason in self.reasons(world.judged(None)) if reason.startswith("the confident flips")], [])

    # ---- what KL20 does not see (review I2)

    def test_mass_that_leaves_the_20_likeliest_ids_is_judged_and_its_figures_are_kept(self):
        """review I2: half of the probability of every row moved to tokens that the row does not list (every listed log-probability less ln 2) is mean KL20 0, top-1 100 % and no flip:
        it passed. KL20 renormalises over the reference's 20 ids; a KL over those ids and one bucket for the rest sees it, with the floor rule that exists."""
        world = World(width=30)
        halved = {}
        for path in PATHS_OF_WORLD:
            halved[path] = {}
            for run in (1, 2):
                halved[path][run] = {name: {pos: kl.Row(pos, row.target, row.lp_target - math.log(2), row.argmax, row.lp_argmax - math.log(2), {i: v - math.log(2) for i, v in row.top.items()})
                                            for pos, row in rows.items()} for name, rows in world.rows(swaps(5)).items()}
        found = world.judged(swaps(5), dumps=halved)
        figures = found["figures"]
        for path in PATHS_OF_WORLD:
            self.assertEqual((figures[path]["class"], figures[path]["engine"]["top1"]), ("within", figures[path]["floor"]["top1"]))  # KL20 and top-1 see nothing
            self.assertAlmostEqual(figures[path]["engine"]["mean"], figures[path]["floor"]["mean"], places=6)
            self.assertGreater(figures[path]["engine"]["outside_mass"], 0.5)
            self.assertGreater(figures[path]["engine"]["outside_mass"], figures[path]["floor"]["outside_mass"] + 0.3)
            self.assertAlmostEqual(figures[path]["engine"]["target_lp_change"], -math.log(2), places=3)
            self.assertEqual(figures[path]["bucket"]["class"], "degraded")
            self.assertGreater(figures[path]["bucket"]["engine"]["mean"], 0.2)
            self.assertLess(figures[path]["bucket"]["floor"]["mean"], 0.01)
        why = self.reasons(found)
        self.assertEqual([reason.split(" is ")[0] for reason in why], ["the read path's mass beyond the 20 likeliest ids", "the decode path's mass beyond the 20 likeliest ids"])
        self.assertIn("the KL over those ids and one bucket for the rest is ", why[0])
        self.assertTrue(ncnumerics._by_figures({"why": why}))

    def test_the_mass_figures_of_the_engine_the_floor_and_the_reference_are_in_every_path(self):
        found = self.world.judged(swaps(5), read=(swaps(6), swaps(6)), decode=(swaps(6), swaps(6)))
        for path in PATHS_OF_WORLD:
            for who in ("engine", "floor"):
                self.assertEqual(sorted(key for key in found["figures"][path][who] if key.endswith("mass") or key == "target_lp_change"), ["outside_mass", "ref_outside_mass", "target_lp_change"])
                self.assertIsNotNone(found["figures"][path][who]["outside_mass"])
            self.assertEqual(found["figures"][path]["bucket"]["class"], "within")
            self.assertEqual(sorted(found["figures"][path]["bucket"]), ["class", "engine", "floor"])
        json.dumps(found)

    def test_the_same_rows_give_the_same_change_of_the_references_own_token_with_the_tools_marker_and_without_it(self):
        """The token after `thought_tokens_max` tokens of thought is the marker that `ref_tool` wrote, not one that the reference chose. The reference's file has its exact log-probability, many nats under the ids
        that a row of the engine lists, which gives it no less than the lowest of them: each such row read as a gain of all those nats, for an engine that nobody changed. Every listed id is ln 2 less likely in the
        engine's rows and 0.1 in the floor's, so the figure is those numbers as long as it is about the reference's own tokens."""
        limit, mark, own = 20, 900, 0  # no row lists the marker, and id 0 is the likeliest of every row

        def less(row: kl.Row, nats: float) -> kl.Row:
            """`row` with every listed id `nats` less likely, id 1 a little less still (a floor that is exactly the reference is refused)."""
            return dataclasses.replace(row, lp_argmax=row.lp_argmax - nats, top={i: lp - nats - (0.01 if i == 1 else 0.0) for i, lp in row.top.items()})

        dumps = {path: {run: {name: {row.pos: less(row, math.log(2)) for row in rows} for name, rows in self.world.ref.items()} for run in (1, 2)} for path in PATHS_OF_WORLD}
        found = {}
        for who, token in (("the tool", mark), ("the model", own)):
            directory = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, directory)
            prompts = [{**row, "cont": [OPEN] + [own] * (limit - 1) + [token] + [own] * (len(row["cont"]) - limit - 1)} for row in self.world.prompts]
            put_json(os.path.join(directory, numerics.THINKING_FILE), {**thinking_record(), "close_id": mark, "thought_tokens_max": limit})
            with open(os.path.join(directory, numerics.IDS_FILE), "w", encoding="utf-8") as stream:
                stream.writelines(json.dumps(row) + "\n" for row in prompts)
            for file, shown, exact in ((numerics.REF_FILE, lambda row: row, -25.0), (ncnumerics.SECOND_FILE, lambda row: less(row, 0.1), -25.3)):
                with open(os.path.join(directory, file), "w", encoding="utf-8") as stream:
                    for row in prompts:
                        for target, each in zip(row["cont"], map(shown, self.world.ref[row["name"]])):
                            stream.write(tsv_line(row["name"], dataclasses.replace(each, target=target, lp_target=exact if target == mark else each.top[target])))
            reference = ncnumerics.read_reference(directory, True)
            self.assertEqual(thinking.closed_here(reference["prompts"], reference["thinking"]), ["p0", "p1", "p2"] if who == "the tool" else [])
            found[who] = ncnumerics.judge(reference["prompts"], reference["ref"], reference["second"], dumps, thinking.closes(reference["prompts"], reference["thinking"]), rules.DEFAULTS["kl"])["figures"]
        for path in PATHS_OF_WORLD:
            for side, moved in (("engine", -math.log(2)), ("floor", -0.1)):
                for who in found:
                    self.assertAlmostEqual(found[who][path][side]["target_lp_change"], moved, places=5, msg="%s of the %s path, the token of %s" % (side, path, who))
                others = [{key: value for key, value in found[who][path][side].items() if key not in ("by_part", "runs", "target_lp_change")} for who in found]
                self.assertEqual(others[0], others[1])  # the row of the marker is in every other figure

    def test_the_bucket_kl_is_the_kl_over_the_20_ids_and_the_rest(self):
        ref = ref_row([5.0, 4.0, 3.0] + [0.0] * 61, 0, 0)
        self.assertEqual(ncnumerics.bucket_kl(ref, ref, 20), 0.0)
        shifted = kl.Row(0, 0, ref.lp_target - math.log(2), ref.argmax, ref.lp_argmax - math.log(2), {i: v - math.log(2) for i, v in ref.top.items()})
        p_top = math.fsum(math.exp(v) for v in list(ref.top.values())[:20])
        q_rest = 1 - p_top / 2
        expected = p_top * math.log(2) + (1 - p_top) * math.log((1 - p_top) / q_rest)
        self.assertAlmostEqual(ncnumerics.bucket_kl(ref, shifted, 20), expected, places=9)
        self.assertGreater(ncnumerics.bucket_kl(ref, shifted, 20), 0.3)

    # ---- no floor: the limits of an exact engine over every row (review I5)

    def test_with_no_second_reference_the_limits_of_an_exact_engine_apply_and_the_reason_says_so(self):
        """A bf16 or f16 K/V cache has no floor: an engine that is the reference passes, one that misses 4 positions in 150 (97.3 %) is inside the rules' 97 %, and one that misses 6 is not."""
        exact = self.world.judged(None)
        self.assertEqual((exact["figures"][READ]["floor"], exact["figures"][READ]["class"], exact["figures"]["spread"][READ]), (None, "within", {"mean_kl20": 0.0, "top1_pct": 100.0}))
        self.assertEqual(self.reasons(exact), [])
        near = self.world.judged(None, read=(swaps(4), swaps(4)), decode=(swaps(4), swaps(4)))
        self.assertEqual((near["figures"][READ]["class"], near["figures"][DECODE]["class"]), ("within", "within"))
        far = self.world.judged(None, read=(swaps(6), swaps(6)), decode=(swaps(4), swaps(4)))
        self.assertEqual((far["figures"][READ]["class"], far["figures"][DECODE]["class"]), ("degraded", "within"))
        why = self.reasons(far)
        self.assertEqual(len(why), 1)
        self.assertIn("mean KL20 at most 0.01, top-1 at least 97 % (the limits of an exact engine: the arm's K/V type has no second reference)", why[0])

    def test_with_no_second_reference_the_exact_limits_are_judged_over_every_row_the_forced_ones_in(self):
        """review I5: 97 % was set for all the continuation's rows; applied after the easy rows are taken out it is 1.7 points tighter. 60 of the 150 rows are forced, the engine misses
        4 of the other 90 (95.6 % of them, 97.3 % of all): with no floor it passes, and `judged_over` says what it was judged over. With a floor the forced rows stay out."""
        forced = {(index, k) for index in range(3) for k in range(1, 21)}
        ref = self.world.ref_with(forced)
        near = self.world.judged(None, read=(swaps(4, 20), swaps(4, 20)), decode=(swaps(4, 20), swaps(4, 20)), right=forced, ref=ref)
        self.assertEqual((near["counted"], near["forced"], near["judged_over"]), (150, 60, "every row"))
        self.assertEqual((near["figures"][READ]["class"], near["figures"][DECODE]["class"]), ("within", "within"))
        self.assertAlmostEqual(near["figures"][READ]["engine"]["top1"], 100 * 146 / 150, places=6)
        self.assertEqual(self.reasons(near), [])
        with_floor = self.world.judged(swaps(5, 20), read=(swaps(4, 20), swaps(4, 20)), decode=(swaps(4, 20), swaps(4, 20)), right=forced, ref=ref)
        self.assertEqual((with_floor["counted"], with_floor["forced"], with_floor["judged_over"]), (90, 60, "the rows that the reference does not force"))
        self.assertAlmostEqual(with_floor["figures"][READ]["engine"]["top1"], 100 * 86 / 90, places=6)

    def test_forced_positions_are_left_out_of_the_engines_and_of_the_floors_summaries(self):
        """The reference gives its top token more than 0.99 at three positions: the engine is wildly wrong there and so is the floor, and no figure of either holds them."""
        forced = {(0, 5), (1, 6), (2, 7)}
        peaked_rows = self.world.ref_with(forced)
        floor, mine = swaps(5), swaps(6)
        found = self.world.judged(floor, read=(mine, mine), decode=(mine, mine), forced=forced, ref=peaked_rows)
        figures = found["figures"]
        self.assertEqual((found["counted"], found["forced"], figures["counted"]), (147, 3, 147))
        self.assertEqual((figures[READ]["engine"]["n"], figures[READ]["floor"]["n"]), (147, 147))  # the same rows, on both sides
        self.assertLess(figures[READ]["engine"]["max"], 1.0)  # the forced rows' KL20 (the engine's rows there are peaked at another id) would be in the tens
        self.assertEqual(self.reasons(found), [])
        all_in = self.world.judged(floor, read=(mine, mine), decode=(mine, mine), forced=forced)  # the same engine against a reference that forces nothing: it is wrong at those three
        self.assertGreater(all_in["figures"][READ]["engine"]["max"], 1.0)

    def test_too_few_counted_rows_do_not_pass_and_say_how_many_the_reference_forced(self):
        world = World()
        mostly = world.ref_with({(index, k) for index in range(3) for k in range(51) if k % 5})
        found = world.judged({(0, 5), (1, 10), (2, 15)}, ref=mostly)
        self.assertEqual((found["counted"], found["forced"]), (30, 120))
        with mock.patch.object(ncnumerics, "MIN_COUNTED", 100):
            why = self.reasons(found)
        self.assertEqual(why, ["30 counted rows on each path, at least 100 are needed (the reference forces 120 of the positions of the continuations of 3 prompts)"])
        self.assertFalse(ncnumerics._by_figures({"why": why}))  # not a failure of the figures: the user's words cannot accept it
        every = world.ref_with({(index, k) for index in range(3) for k in range(51)})
        none = world.judged(frozenset(), ref=every)
        self.assertEqual((none["figures"], none["rows"], none["worst"]), (None, [], []))
        self.assertEqual(self.reasons(none)[0], "no row is counted: the reference forces every position of every prompt")

    # ---- the rows behind an accepted draft (review I4)

    def test_drafts_accepted_only_where_the_reference_forces_the_row_leave_no_window_row_compared(self):
        """review I4.1: 522 rows "after an accepted draft", none in any figure, passed. The count is over the judged rows only: here the drafts are accepted at the 60 forced rows,
        which no figure holds, and the record says that no row behind an accepted draft was compared."""
        forced = {(index, k) for index in range(3) for k in range(1, 21)}
        ref = self.world.ref_with(forced)
        found = self.world.judged(swaps(5, 20), read=(swaps(5, 20),) * 2, decode=(swaps(5, 20),) * 2, right=forced, ref=ref, accepted=self.world.accepted(forced), depth=3)
        runs = found["windows"]["runs"]
        self.assertEqual([(each["rows"], each["behind_accepted_draft"], each["first_of_window"]) for each in runs], [(90, 0, 90)] * 2)
        why = self.reasons(found)
        self.assertEqual(len(why), 1)
        self.assertEqual(why[0], "the decode path had only 0 rows behind an accepted draft in run 1 and 0 in run 2, and at least 100 are needed in each run: the verify windows ran, and the rows that "
                                 "only a window computes were not compared enough")
        self.assertFalse(ncnumerics._by_figures({"why": why}))
        self.assertIsNone(found["figures"][DECODE]["behind"])  # no run has a row of the group: no figure

    def test_the_least_rows_behind_an_accepted_draft_is_a_rule_and_a_run_with_fewer_does_not_pass(self):
        """review I4.2: one such row in 3,072 was enough. `kl.window_rows_min` (100) of the judged rows of each run."""
        def judged(count: int) -> dict:
            behind = {(index, k) for index in range(3) for k in range(1, 51)} if count == 150 else {(n % 3, 1 + n // 3) for n in range(count)}
            return self.world.judged(swaps(5), read=(swaps(5),) * 2, decode=(swaps(5),) * 2, accepted=self.world.accepted(behind), depth=3)

        self.assertEqual(self.reasons(judged(100)), [])
        self.assertEqual(judged(100)["windows"]["runs"][0]["behind_accepted_draft"], 100)
        self.assertEqual(self.reasons(judged(150)), [])
        short = judged(99)
        self.assertEqual((short["windows"]["runs"][0]["behind_accepted_draft"], short["windows"]["runs"][0]["first_of_window"]), (99, 51))
        self.assertEqual(self.reasons(short), ["the decode path had only 99 rows behind an accepted draft in run 1 and 99 in run 2, and at least 100 are needed in each run: the verify windows "
                                               "ran, and the rows that only a window computes were not compared enough"])

    def test_a_group_of_rows_behind_an_accepted_draft_that_is_worse_than_the_floor_is_not_diluted_by_the_rest_of_the_path(self):
        """review I4.3: 20 % of the decode rows at 2.3 times the floor's KL20 and 3.3 points under its top-1 were `within` as a path. The rows behind an accepted draft (102 of 150 here)
        are judged by `kl.floor_class` on their own, with the floor on the same rows: the engine misses 12 of them, the floor 6, and the path as a whole is 1.3 points under."""
        behind = {(index, k) for index in range(3) for k in range(1, 35)}
        floor = {(0, 2), (1, 5), (2, 8), (0, 11), (1, 14), (2, 17)} | {(0, 40), (1, 41), (2, 42), (0, 43)}
        mine = {(n % 3, 1 + n // 3 * 3 + n % 3 + 1) for n in range(12)}
        self.assertTrue(mine <= behind and len(mine) == 12, mine)
        found = self.world.judged(floor, read=(floor, floor), decode=(mine, mine), accepted=self.world.accepted(behind), depth=3)
        figures = found["figures"][DECODE]
        self.assertEqual(figures["class"], "within")  # the whole path
        self.assertEqual((figures["behind"]["class"], figures["first"]["class"]), ("degraded", "within"))
        self.assertAlmostEqual(figures["behind"]["floor"]["top1"] - figures["behind"]["engine"]["top1"], 100 * 6 / 102, places=6)  # on the same rows
        self.assertEqual(found["windows"]["runs"][0], {"run": 1, "rows": 150, "behind_accepted_draft": 102, "first_of_window": 48})
        why = self.reasons(found)
        self.assertEqual(len(why), 1)
        self.assertTrue(why[0].startswith("the decode path's rows behind an accepted draft are degraded: mean KL20 "), why)
        self.assertTrue(ncnumerics._by_figures({"why": why}))

    def test_a_window_that_accepted_three_drafts_has_three_rows_behind_one_and_a_draft_is_not_counted_twice(self):
        """review I4: `accepted` is the row's place in its window (0, 1, 2, 3 for a window of three accepted drafts), and the old count added them: 6 for 3."""
        accepted = {1: {"p": [0, 0, 1, 2, 3, 0]}, 2: {"p": [0, 0, 0, 1, 0, 0]}}
        windows = ncnumerics.windows_of(accepted, 3, {"p": [6, 7, 8, 9, 10]}, {"p": 6})  # the prompt's last token is position 5: step s is position 5 + s, and 5 is the first
        self.assertEqual(windows, {"depth": 3, "adaptive": False, "min_p": None, "runs": [{"run": 1, "rows": 5, "behind_accepted_draft": 3, "first_of_window": 2},
                                                                           {"run": 2, "rows": 5, "behind_accepted_draft": 1, "first_of_window": 4}]})
        self.assertNotIn("accepted_drafts", windows["runs"][0])
        self.assertEqual(ncnumerics.windows_of({1: {"p": [0, 0]}, 2: {"p": [0, 0]}}, 0, {"p": [6]}, {"p": 6}),
                         {"depth": 0, "adaptive": None, "min_p": None, "runs": [{"run": 1, "rows": 1, "behind_accepted_draft": 0, "first_of_window": 0}, {"run": 2, "rows": 1, "behind_accepted_draft": 0,
                                                                                                                                         "first_of_window": 0}]})

    def test_a_reference_that_is_not_the_one_of_the_ids_is_refused(self):
        wrong = {name: list(rows) for name, rows in self.world.ref.items()}
        wrong["p0"][3] = kl.Row(wrong["p0"][3].pos, 5, wrong["p0"][3].lp_target, wrong["p0"][3].argmax, wrong["p0"][3].lp_argmax, wrong["p0"][3].top)
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the reference's rows of p0 are not the positions 5 to 55 of its ids and continuation.*the reference is not the one of the ids"):
            self.world.judged(swaps(5), ref=wrong)
        short = {name: rows[:10] for name, rows in self.world.ref.items()}
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "are not the positions"):
            self.world.judged(swaps(5), ref=short)

    def test_a_floor_that_is_exactly_the_reference_is_an_error_and_not_the_exact_limits_in_disguise(self):
        """review I3: a `ref-kv.tsv` that is `ref.tsv` (the tool did not take the type, or the file is the wrong one) has a floor of exactly 0, which `kl.floor_class` reads as the limits of an
        exact engine while the reason said "2 times the floor's 0.00000"."""
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the floor is exactly the reference: mean KL20 0 over 150 rows.*ref-kv.tsv.*did not take --ctk and --ctv"):
            self.world.judged(None, second=self.world.second(frozenset()))

    def test_a_floor_that_is_no_cache_is_an_error_not_a_limit(self):
        """review I3: floor rows with a mean KL20 of 0.5 and a top-1 rate of 64 % were the engine's limit: engine rows as bad passed. The ceiling is `kl.floor_kl_max` and the least top-1 rate
        is `kl.floor_top1_min_pct`, both fixed before the run."""
        broken = World(gap=3.0)
        noisy = broken.second(frozenset(), noise=2.5)  # a floor far from the reference, with the clear top tokens that keep its top-1 rate up
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, r"the floor's mean KL20 over the 150 counted rows is 0\.\d+, above the 0\.03 \(kl\.floor_kl_max\)"):
            broken.judged(None, second=noisy)
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, r"the floor's top-1 rate over the 150 counted rows is 8\d\.\d+ %, under the 90 % \(kl\.floor_top1_min_pct\)"):
            self.world.judged(swaps(20))  # near ties, a fifth of them swapped: a mean of 0.002 and a top-1 rate of 86.7 %
        ok = self.world.judged(swaps(5))  # the floor that the test world uses elsewhere is inside both
        self.assertEqual(ok["figures"][READ]["class"], "within")

    def test_a_floor_whose_rows_are_not_the_references_positions_is_refused_and_not_a_traceback(self):
        """review M1: `ref-kv.tsv` short of a counted position was a `KeyError`, and short of a forced one was accepted in silence."""
        short = self.world.second(swaps(5))
        short["p1"] = short["p1"][:20] + short["p1"][21:]  # one position of the middle is not there
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the floor's rows of p1 are not the positions 6 to 56 of its ids and continuation.*not the one of the ids"):
            self.world.judged(None, second=short)
        wrong = self.world.second(swaps(5))
        wrong["p0"][3] = kl.Row(wrong["p0"][3].pos, 5, wrong["p0"][3].lp_target, wrong["p0"][3].argmax, wrong["p0"][3].lp_argmax, wrong["p0"][3].top)
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the floor's rows of p0 are not the positions"):
            self.world.judged(None, second=wrong)
        forced_row = self.world.ref_with({(1, 6)})
        gone = self.world.second(swaps(5))
        gone["p1"] = gone["p1"][:6] + gone["p1"][7:]  # a position that the reference forces
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the floor's rows of p1 are not the positions"):
            self.world.judged(None, second=gone, ref=forced_row)

    def test_a_dump_that_lacks_a_counted_position_is_refused(self):
        dumps = {READ: {1: self.world.rows(), 2: self.world.rows()}, DECODE: {1: self.world.rows(), 2: self.world.rows()}}
        del dumps[DECODE][2]["p1"][len(prompt_ids(1)) - 1 + 9]
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the decode dump of p1 \\(run 2\\) has no row of the positions"):
            ncnumerics.judge(self.world.prompts, self.world.ref, self.world.second(swaps(5)), dumps, {}, rules.DEFAULTS["kl"])

    def test_every_prompt_and_path_has_its_line_and_the_worst_rows_are_kept(self):
        found = self.world.judged(swaps(5), read=(swaps(8), swaps(8)), decode=(swaps(6), swaps(6)))
        self.assertEqual([(row["prompt"], row["path"]) for row in found["rows"]], [(name, path) for path in (READ, DECODE) for name in ("p0", "p1", "p2")])
        self.assertEqual(sum(row["counted"] for row in found["rows"] if row["path"] == READ), 150)
        self.assertEqual(sorted(found["rows"][0]), sorted(["counted", "floor_mean_kl20", "floor_top1_pct", "flips", "mean_kl20", "path", "prompt", "spread_kl20", "top1_pct"]))
        self.assertEqual(len(found["worst"]), 2 * ncnumerics.WORST_ROWS)
        self.assertEqual({row["path"] for row in found["worst"]}, {READ, DECODE})
        worst = [row["kl20"] for row in found["worst"] if row["path"] == READ]
        self.assertEqual(worst, sorted(worst, reverse=True))
        self.assertEqual(sorted(found["worst"][0]), ["engine_argmax", "flip", "k", "kl20", "path", "pos", "prompt", "ref_argmax", "ref_margin_nats", "ref_top1_p", "target", "top1"])
        json.dumps(found)  # all of it is a record's


PATHS_OF_WORLD = (READ, DECODE)


# ------------------------------------------------------------------ the dumps

class AllPositionsTest(unittest.TestCase):
    """What the engine writes for an item of `--dump-list`, as `read_all` and `read_decode` read it (the header of patch 0001): records of 64 x (int32 id, float32 log-probability) in position order, and a
    JSON that says how many; a file whose size is not that many records is refused."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.ids = prompt_ids(0) + continuation(0, 186, 6)

    def dump_all(self, count: int | None = None) -> None:
        count = len(self.ids) if count is None else count
        fake_nemochonk.write_dump(self.dir, "all_top64", "positions", [fake_nemochonk.record(fake_nemochonk.logits(self.ids[:upto + 1])) for upto in range(count)], VOCAB)

    def test_the_fake_dump_of_200_positions_is_read_with_every_position_in_order(self):
        self.assertEqual(len(self.ids), 200)
        self.dump_all()
        found = ncnumerics.read_all(self.dir)
        self.assertEqual(sorted(found), list(range(200)))
        for pos in (0, 1, 99, 199):
            expected = ref_row(fake_nemochonk.logits(self.ids[:pos + 1]), pos, ncnumerics.NO_TARGET)
            row = found[pos]
            self.assertEqual((row.pos, row.target, row.argmax, list(row.top)), (pos, ncnumerics.NO_TARGET, expected.argmax, list(expected.top)))
            self.assertEqual(len(row.top), 64)
            for id_, value in expected.top.items():
                self.assertAlmostEqual(row.top[id_], value, places=5)
        self.assertTrue(math.isnan(found[0].lp_target))  # the dump holds the distribution and not the text: `aim` gives a row its target
        aimed = ncnumerics.aim(found[5], 5, self.ids[6])
        self.assertEqual((aimed.pos, aimed.target, aimed.lp_target), (5, self.ids[6], found[5].lp(self.ids[6])))

    def test_the_rows_before_a_position_are_checked_and_not_kept_and_the_text_is_scored_at_every_one(self):
        """The long prompt's dump has 34,756 records and the judgement reads the last 256."""
        self.dump_all()
        whole = ncnumerics.read_all(self.dir)
        self.assertEqual({pos: row.top for pos, row in ncnumerics.read_all(self.dir, 190).items()}, {pos: whole[pos].top for pos in range(190, 200)})
        found = ncnumerics.text_lps(self.dir, self.ids)
        self.assertEqual(found, [whole[pos].lp(self.ids[pos + 1]) for pos in range(199)])
        with open(os.path.join(self.dir, "all_top64.bin"), "r+b") as stream:
            stream.write(struct.pack("<if", 5, float("nan")))  # the first record, which nothing would have read
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "record 0 is not 64 distinct ids"):
            ncnumerics.read_all(self.dir, 190)

    def test_a_file_of_the_wrong_size_is_refused_with_both_sizes(self):
        self.dump_all()
        with open(os.path.join(self.dir, "all_top64.bin"), "r+b") as stream:
            stream.truncate(200 * 512 - 100)
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "all_top64.bin holds 102300 bytes: 200 positions of 512 bytes are 102400 bytes"):
            ncnumerics.read_all(self.dir)
        with open(os.path.join(self.dir, "all_top64.bin"), "ab") as stream:
            stream.write(b"\0" * 612)
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "holds 102912 bytes: 200 positions of 512 bytes are 102400 bytes"):
            ncnumerics.read_all(self.dir)

    def test_a_dump_that_is_cut_short_by_the_engines_being_killed_is_refused(self):
        os.environ["FAKE_NC_SHORT"] = "512"
        try:
            self.dump_all()
        finally:
            del os.environ["FAKE_NC_SHORT"]
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "holds 101888 bytes: 200 positions of 512 bytes are 102400 bytes"):
            ncnumerics.read_all(self.dir)

    def test_a_dump_that_is_not_there_or_has_no_json_is_refused_with_the_item_that_makes_it(self):
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "all_top64.json.*a read item of --dump-list"):
            ncnumerics.read_all(self.dir)
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "decode_top64.json.*a decode item of --dump-list"):
            ncnumerics.read_decode(self.dir)
        self.dump_all(5)
        os.unlink(os.path.join(self.dir, "all_top64.bin"))
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "all_top64.bin.*a read item of --dump-list"):
            ncnumerics.read_all(self.dir)

    def test_a_json_that_is_not_the_engines_is_refused(self):
        self.dump_all(5)
        for doc in ({"positions": 5, "k": 32, "vocab": 64}, {"positions": "5", "k": 64, "vocab": 64}, {"k": 64, "vocab": 64}, {"positions": 5, "k": 64}, [5], {"positions": 5, "k": 64, "vocab": 10}):
            with self.subTest(doc=doc):
                put_json(os.path.join(self.dir, "all_top64.json"), doc)
                with self.assertRaisesRegex(ncnumerics.NcNumericsError, "is not what the engine writes"):
                    ncnumerics.read_all(self.dir)

    def test_a_record_that_is_not_a_distribution_is_refused(self):
        self.dump_all(3)
        path = os.path.join(self.dir, "all_top64.bin")
        with open(path, "rb") as stream:
            good = stream.read()
        first = struct.unpack_from("<if", good, 512)  # the second record's largest pair
        changes = {"not a number": lambda record: struct.pack_into("<f", record, 512 + 4 + 8 * 2, float("nan")),
                   "not in order": lambda record: struct.pack_into("<f", record, 512 + 4, -9.0),
                   "a log-probability above 0": lambda record: struct.pack_into("<f", record, 512 + 4, 0.5),
                   "an id twice": lambda record: struct.pack_into("<i", record, 512 + 8, first[0]),
                   "an id outside the vocabulary": lambda record: struct.pack_into("<i", record, 512, 64)}
        for label, change in changes.items():
            with self.subTest(label):
                record = bytearray(good)
                change(record)
                with open(path, "wb") as stream:
                    stream.write(bytes(record))
                with self.assertRaisesRegex(ncnumerics.NcNumericsError, "record 1 is not 64 distinct ids of the vocabulary with finite log-probabilities, largest first"):
                    ncnumerics.read_all(self.dir)

    def test_the_forced_decode_dump_has_its_rows_the_drafts_accepted_and_the_tokens_taken(self):
        force = continuation(0, 20, 6)
        fake_nemochonk.write_dump(self.dir, "decode_top64", "steps", [fake_nemochonk.record(fake_nemochonk.logits(prompt_ids(0) + force[:row])) for row in range(len(force))], VOCAB,
                                  {"accepted": fake_nemochonk.accepted_of(len(force), 3), "tokens": force})
        found = ncnumerics.read_decode(self.dir)
        self.assertEqual((sorted(found["rows"]) == list(range(len(force))), found["tokens"], len(found["accepted"])), (True, force, len(force)))
        self.assertEqual(found["accepted"][:8], [0, 0, 0, 1, 0, 1, 2, 0])  # row 0 is the prompt's; then windows that accept 0, 1 and 2 of their drafts in turn
        self.assertEqual(found["rows"][3].argmax, ref_row(fake_nemochonk.logits(prompt_ids(0) + force[:3]), 0, 0).argmax)
        doc = read_json(os.path.join(self.dir, "decode_top64.json"))
        for key in ("accepted", "tokens"):
            with self.subTest(key):
                put_json(os.path.join(self.dir, "decode_top64.json"), {**doc, key: doc[key][:-1]})
                with self.assertRaisesRegex(ncnumerics.NcNumericsError, "%r is not a list of %d whole numbers" % (key, len(force))):
                    ncnumerics.read_decode(self.dir)
        put_json(os.path.join(self.dir, "decode_top64.json"), {**doc, "accepted": ["a"] * len(force)})
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "'accepted' is not a list"):
            ncnumerics.read_decode(self.dir)

    def test_a_dump_written_to_the_layout_of_the_patch_is_read(self):
        """The layout of the patch's header, written here without `fake_nemochonk`'s writer: records of 64 x (int32 id, float32 log-probability), little endian, largest first, in position
        order, a vocabulary of 262,144 as Mistral 5 Nano's. (The first values below are those of the first record that the patched engine wrote on the quick prompt, 2026-12-19.)"""
        pairs = [(1035, -1.6205052137374878), (1468, -1.6757830381393433), (1377, -3.0405919551849365), (8058, -3.3257768154144287)] + [(200 + n, -4.0 - n / 8) for n in range(60)]
        second = [(1834, -0.010246013291180134), (40621, -4.586757183074951), (9529, -12.044185638427734), (13844, -13.411323547363281)] + [(300 + n, -13.5 - n / 8) for n in range(60)]
        with open(os.path.join(self.dir, "all_top64.bin"), "wb") as stream:
            for record in (pairs, second):
                stream.write(b"".join(struct.pack("<if", id_, value) for id_, value in record))
        put_json(os.path.join(self.dir, "all_top64.json"), {"positions": 2, "k": 64, "vocab": 262144})
        found = ncnumerics.read_all(self.dir)
        self.assertEqual(sorted(found), [0, 1])
        self.assertEqual((found[0].argmax, round(found[0].lp_argmax, 4), list(found[0].top)[:3]), (1035, -1.6205, [1035, 1468, 1377]))
        self.assertAlmostEqual(found[0].top[1468], -1.6757830381393433, places=6)
        self.assertEqual((found[1].argmax, len(found[1].top), math.exp(found[1].lp_argmax) > 0.98), (1834, 64, True))

    def test_the_vocabulary_is_the_count_of_the_headers_tokens(self):
        path = fixtures.write_gguf(os.path.join(self.dir, "m.gguf"), {"general.architecture": "nemochonk", "tokenizer.ggml.tokens": ["a", "b", "c", "d"]}, [])
        self.assertEqual(ncnumerics.vocabulary(path), 4)
        bare = fixtures.write_gguf(os.path.join(self.dir, "bare.gguf"), {"general.architecture": "nemochonk"}, [])
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "has no tokenizer.ggml.tokens"):
            ncnumerics.vocabulary(bare)


class PatchedEngineTest(unittest.TestCase):
    """An engine built without `--dump-list` stops with `Unknown argument`: the plan reads its `--help` first (review focus)."""

    def test_the_help_of_an_engine_without_the_list_is_refused_with_the_build_script(self):
        with open(UNPATCHED_HELP, encoding="utf-8") as stream:
            text = stream.read()
        for help_ in (text, text + "  --dump-all  x\n  --force CSV  y\n"):  # with patch 0001 alone it is the engine of the starts that this check made one by one: there is no such path any more
            with self.subTest(len(help_)), mock.patch.object(flags, "help_text", return_value=help_), self.assertRaises(ncnumerics.NcNumericsError) as caught:
                ncnumerics.check_patched("/engine/strata-nemochonk")
            said = str(caught.exception)
            self.assertIn("the engine /engine/strata-nemochonk was built without --dump-list: its --help does not name it", said)
            self.assertIn("(a mode of firemine's patches, scripts/strata-nemochonk-patches). Build the engine with them: scripts/build-strata-nemochonk.sh", said)
        with mock.patch.object(flags, "help_text", return_value=text + "  --dump-list FILE  x\n"):
            ncnumerics.check_patched("/engine/strata-nemochonk")
        with mock.patch.object(flags, "help_text", side_effect=flags.FlagsError("cannot run /x --help: no such file")), self.assertRaisesRegex(ncnumerics.NcNumericsError,
                                                                                                                                              "its build cannot be told.*no such file"):
            ncnumerics.check_patched("/x")


class StartArgsTest(unittest.TestCase):
    ARGS = ["--model", "/m/a-00001.gguf", "--ctx", "1048576", "--kv", "q4_0", "--cpu-threads", "12", "--expert-profile", "/state/nemochonk/m.eprof", "--chunk", "1024",
            "--vram-reserve-gb", "0.3750", "--mtp", "1", "--mtp-depth", "3", "--promote", "5"]
    COMMON = ["--model", "/m/a-00001.gguf", "--ctx", "1048576", "--kv", "q4_0", "--cpu-threads", "12", "--chunk", "1024", "--vram-reserve-gb", "0.3750", "--promote", "5",
              "--expert-profile", "off"]

    DRAFTS = ["--mtp", "1", "--mtp-depth", "3", "--mtp-adaptive", "0"]

    def test_a_start_is_the_arms_arguments_with_no_profile_the_arms_drafts_at_a_fixed_depth_and_the_list(self):
        """The decision: both paths run in one process with the arm's own drafts (`--mtp 1 --mtp-depth <depth>`) and with `--mtp-adaptive 0`, so that two runs run the same windows; the
        docstring of the module says why."""
        found = ncnumerics.start_args(self.ARGS, "/o/run1/list.tsv", "/o/run1")
        self.assertEqual(found, self.COMMON + self.DRAFTS + ["--dump-taps", "/o/run1", "--dump-list", "/o/run1/list.tsv"])
        for word in ("--serve", "--ids", "--gen", "--dump-all", "--force"):  # the engine's one-shot mode, not the Python server's, and no start of one item
            self.assertNotIn(word, found)
        self.assertIn("a fixed\n  depth", ncnumerics.__doc__)
        self.assertIn("`--mtp-adaptive 0`", ncnumerics.__doc__)
        self.assertEqual(ncnumerics.draft_args(5), ["--mtp", "1", "--mtp-depth", "5", "--mtp-adaptive", "0"])
        self.assertEqual(ncnumerics.draft_args(0), ["--mtp", "0"])  # an arm with no drafts decodes with none

    def test_every_other_word_of_the_arm_reaches_the_engine_as_the_launcher_passes_it(self):
        """The arm of 2026-12-19: the expert profile and the three words of the drafts are the check's, and nothing else is dropped, changed or moved."""
        own = ["--draft-vocab", "/v/tekken-32768.txt", "--promote", "8", "--elastic", "1", "--kv-init", "32768", "--expert-heat", "128", "--mtp-min-p", "0.3", "--cuda-graph", "0", "--mtp-sample=1"]
        args = self.ARGS[:self.ARGS.index("--promote")] + own
        found = ncnumerics.base_args(args)
        self.assertEqual(found, self.COMMON[:self.COMMON.index("--promote")] + own + ["--expert-profile", "off"])
        self.assertEqual(ncnumerics.start_argv({"exe": "/e", "args": args}), ["/e"] + found + self.DRAFTS)

    def test_the_arms_own_mtp_min_p_is_what_chooses_the_windows_and_stays_in_the_start(self):
        """`--mtp-min-p P` decides how many drafts a step makes by the drafter alone, whatever `--mtp-adaptive` is (nc_engine.cu, `step_mtp_impl`): the check runs the arm's own windows."""
        self.assertEqual([ncnumerics.draft_min_p(args) for args in ([], ["--mtp-min-p", "0"], ["--mtp-min-p", "0.3"], ["--mtp-min-p=0.3", "--mtp-min-p", "0.5"])], [None, None, 0.3, 0.5])
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "--mtp-min-p 'x', which is not a number"):
            ncnumerics.draft_min_p(["--mtp-min-p", "x"])
        found = ncnumerics.start_argv({"exe": "/e", "args": self.ARGS + ["--mtp-min-p", "0.3", "--mtp-adaptive", "1"]})
        self.assertEqual(found[-8:], ["--expert-profile", "off"] + self.DRAFTS)
        self.assertEqual(found[found.index("--mtp-min-p") + 1], "0.3")

    def test_the_long_prompt_is_longer_than_the_context_that_has_its_memory_at_the_start(self):
        for args, kv, tokens in (([], None, 34500), (["--elastic", "0", "--kv-init", "60000"], None, 34500), (["--elastic", "1"], 4096, 34500), (["--elastic", "1", "--kv-init", "32768"], 32768, 34500),
                                 (["--elastic=on", "--kv-init=65536"], 65536, 67036), (["--elastic", "1", "--kv-init", "10"], 256, 34500)):
            with self.subTest(args=args):
                args = args + ["--ctx", "1048576"]
                self.assertEqual((ncnumerics.kv_init(args), ncnumerics.long_tokens(args)), (kv, tokens))
        self.assertEqual(ncnumerics.long_tokens(["--ctx", "32768"]), 32768 - 256)  # no more than the context holds with the forced tokens
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "--kv-init 'x', which is not a whole number"):
            ncnumerics.kv_init(["--elastic", "1", "--kv-init", "x"])

    def test_the_depth_is_the_last_one_the_arms_own_arguments_give(self):
        for args, depth in (([], 0), (["--mtp", "0"], 0), (["--mtp", "1"], 3), (["--mtp", "1", "--mtp-depth", "2"], 2), (["--mtp=1", "--mtp-depth=4"], 4),
                            (["--mtp", "1", "--mtp-depth", "2", "--mtp-depth", "5"], 5), (["--mtp-depth", "4"], 0), (["--mtp", "1", "--mtp", "0", "--mtp-depth", "4"], 0)):
            with self.subTest(args=args):
                self.assertEqual(ncnumerics.drafts_depth(args), depth)
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "--mtp-depth 'x', which is not a whole number"):
            ncnumerics.drafts_depth(["--mtp", "1", "--mtp-depth", "x"])
        for bad in ("8", "6", "0", "-1"):  # review M5: the engine takes 1 to 5 and cuts what is above, so the record would have named a depth that did not run
            with self.subTest(depth=bad), self.assertRaisesRegex(ncnumerics.NcNumericsError, "--mtp-depth %s: the engine takes 1 to 5 draft steps" % bad):
                ncnumerics.drafts_depth(["--mtp", "1", "--mtp-depth", bad])
        self.assertEqual(ncnumerics.drafts_depth(["--mtp", "1", "--mtp-depth", "5"]), 5)
        self.assertEqual(ncnumerics.start_argv({"exe": "/e", "args": self.ARGS}), ["/e"] + self.COMMON + self.DRAFTS)
        self.assertEqual(ncnumerics.start_argv({"exe": "/e", "args": ["--model", "m"]}), ["/e", "--model", "m", "--expert-profile", "off", "--mtp", "0"])

    def test_what_a_start_decides_goes_last_so_that_a_repeated_option_of_the_arm_cannot_win(self):
        found = ncnumerics.base_args(["--mtp=1", "--expert-profile=auto", "--mtp-depth", "4", "--mtp-adaptive", "1", "--chunk", "512"])
        self.assertEqual(found, ["--chunk", "512", "--expert-profile", "off"])
        self.assertEqual(ncnumerics.start_argv({"exe": "/e", "args": ["--mtp=1", "--mtp-depth", "4", "--mtp-adaptive", "1"]}),
                         ["/e", "--expert-profile", "off", "--mtp", "1", "--mtp-depth", "4", "--mtp-adaptive", "0"])  # the arm's adaptive 1 is replaced by the fixed depth

    def test_an_argument_that_changes_the_mode_is_refused(self):
        for word in ("--serve", "--port", "--host", "--mmproj", "--ids", "--dump-taps", "--dump-all", "--dump-list", "--force", "--gen", "--bench", "--version", "-h", "--port=8080"):
            with self.subTest(word), self.assertRaisesRegex(ncnumerics.NcNumericsError, "the arm's engine arguments hold %s" % re.escape(word)):
                ncnumerics.base_args(["--model", "m", word, "1"])

    def test_an_argument_that_the_forced_decode_refuses_is_refused_with_why(self):
        for word in ("--lookup", "--temp", "--lookup=3"):
            with self.subTest(word), self.assertRaisesRegex(ncnumerics.NcNumericsError, "the arm's engine arguments hold %s: the engine's forced decode takes no n-gram lookup" % re.escape(word)):
                ncnumerics.base_args(["--model", "m", word, "3"])

    def test_an_older_engine_is_given_the_words_that_its_help_names_and_the_rest_is_named(self):
        """`same` starts the engine of the base with the new arm's words: those that its `--help` does not name are left out with their values (and the engine stops at `Unknown argument`
        for none of them), the ones the arm's own words and the three words of the drafts alike."""
        known = frozenset(self.ARGS[0::2]) - {"--promote", "--cpu-threads"}
        found = ncnumerics.engine_words(self.ARGS + ["--elastic=1"], known)
        self.assertEqual(found, ["--model", "/m/a-00001.gguf", "--ctx", "1048576", "--kv", "q4_0", "--chunk", "1024", "--vram-reserve-gb", "0.3750", "--expert-profile", "off", "--mtp", "1",
                                 "--mtp-depth", "3"])  # the arm's --elastic=1 and the check's --mtp-adaptive 0 are words that this engine does not name
        self.assertEqual(ncnumerics.unlisted(self.ARGS + ["--elastic=1"], known), ["--cpu-threads", "--promote", "--elastic", "--mtp-adaptive"])
        self.assertEqual(ncnumerics.engine_words(self.ARGS), self.COMMON + self.DRAFTS)  # with no list, every word
        self.assertEqual(ncnumerics.start_argv({"exe": "/e", "args": self.ARGS}, known), ["/e"] + found)
        self.assertEqual(ncnumerics.start_args(self.ARGS, "/o/list.tsv", "/o", known)[-4:], ["--dump-taps", "/o", "--dump-list", "/o/list.tsv"])
        everything = frozenset(self.ARGS[0::2]) | {"--expert-profile", "--mtp-adaptive"}
        self.assertEqual(ncnumerics.engine_words(self.ARGS, everything), self.COMMON + self.DRAFTS)
        self.assertEqual(ncnumerics.unlisted(self.ARGS, everything), [])

    def test_the_options_that_an_engines_help_names_are_its_flags_and_aliases(self):
        with open(UNPATCHED_HELP, encoding="utf-8") as stream:
            found = ncnumerics.listed(stream.read())
        self.assertLessEqual({"--model", "--kv", "--mtp-depth", "--dump-taps", "--elastic"}, found)
        self.assertNotIn("--dump-list", found)
        self.assertNotIn("usage:", found)

    def test_the_kv_type_is_the_starts_and_its_second_reference_is_the_same_type_or_none(self):
        self.assertEqual(ncnumerics.launch_kv(self.ARGS), "q4_0")
        self.assertEqual(ncnumerics.launch_kv(["--kv", "q8_0", "--kv=bf16"]), "bf16")
        self.assertEqual(ncnumerics.launch_kv([]), "bf16")  # the engine's default
        self.assertEqual([ncnumerics.second_type(kv) for kv in ("q4_0", "q8_0", "bf16", "f16")], ["q4_0", "q8_0", None, None])
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the engine's K/V cache type 'int4' is none that ref_tool takes"):
            ncnumerics.second_type("int4")


class CommandTest(NcBase):
    def test_the_command_checks_the_arm_starts_the_phase_writes_the_plan_and_submits_the_job(self):
        found = self.nc_plan()
        self.assertEqual((found["job"], found["arm"], found["trial"], found["reference_engine"], found["prompts"]), ("j1", "arm", False, "llama-vulkan", 3))
        self.assertEqual(self.submitted, [["ncnumerics-run", "t1"]])
        self.assertEqual((self.stato()["phases"]["numerics"]["status"], self.stato()["jobs"]), ("running", ["j1"]))
        self.check_arms.assert_called_once()
        self.assertEqual(self.check_arms.call_args.args[0], self.cfg)
        self.assertEqual([spec.name for spec in self.check_arms.call_args.args[1]], ["arm"])  # as every arm is checked, with the campaign's invariants
        self.assertEqual(self.check_arms.call_args.args[3].state["slug"], "t1")
        doc = read_json(self.nc_dir("PLAN.json"))
        self.assertEqual(sorted(doc), ["arm", "kv", "model", "name", "options", "prompts", "reference_engine", "reference_from", "rules", "second_reference", "slug", "thought_cap", "total_prompts", "trial",
                                       "trial_reasons"])
        self.assertEqual((doc["arm"]["engine"], doc["trial"], doc["trial_reasons"], doc["total_prompts"], doc["thought_cap"]), ("strata-nemochonk", False, [], 6, 192))
        self.assertEqual((doc["kv"], doc["second_reference"]), ("q4_0", "q4_0"))  # the K/V cache type of the arm's start, and the type that the floor is made at
        self.assertEqual(doc["options"], {"kv_type": "q4_0", "cpu_threads": 12, "chunk": None, "max_context": CONTEXT, "spec": None, "extra_args": [], "env": {}})
        self.assertEqual(doc["model"], self.c.state["invariants"]["files"])
        self.assertEqual(self.chosen(), ["quick", "code", "u2_01"])  # every second prompt of the plan, in order
        self.assertIsNone(doc["reference_from"])  # no other check of the campaign has made it
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "numerics")))  # no plan of llama arms, and no NUMERICS.json

    def test_the_command_is_registered_with_its_job_and_prints_the_job_lines(self):
        cli.build_parser()
        self.assertIn("ncnumerics", cli.COMMANDS)
        self.assertIn("ncnumerics-run", cli.COMMANDS)
        code, out, err = self.cli("ncnumerics", "t1", "--arm", self.arm_path, "--root", self.root)
        self.assertEqual((code, err), (0, ""), err)
        self.assertIn("planned the numerics of the engine: arm arm, 3 prompts, the reference by the tools of llama-vulkan", out)
        self.assertIn("file: %s" % self.nc_dir("PLAN.json"), out)
        self.assertIn("announced j1", out)  # `wait` is the wait of every job: the job is announced as the others are

    def test_a_trial_has_a_directory_of_its_own_starts_no_phase_and_is_a_trial(self):
        found = self.nc_plan(name="smoke", prompts=2)
        self.assertEqual((found["trial"], found["prompts"], self.submitted), (True, 2, [["ncnumerics-run", "t1", "--name", "smoke"]]))
        self.assertEqual(self.stato()["phases"]["numerics"]["status"], "pending")  # no phase
        doc = read_json(self.nc_dir("PLAN.json", name="smoke"))
        self.assertEqual((doc["trial"], doc["name"], len(doc["prompts"])), (True, "smoke", 2))
        self.assertEqual(doc["trial_reasons"], ["it has a name of its own (smoke)", "2 prompts, fewer than the 3 of the default"])
        self.assertTrue(os.path.basename(self.nc_dir(name="smoke")).startswith("engine-numerics-"))
        self.assertFalse(os.path.exists(self.nc_dir()))  # not the phase's directory
        self.nc_plan()  # the phase's own run is still to be planned, and is not a trial
        self.assertFalse(read_json(self.nc_dir("PLAN.json"))["trial"])

    def test_the_phases_own_run_is_never_a_trial_so_fewer_prompts_and_changed_rules_need_a_name(self):
        for kwargs, pattern in (({"prompts": 2}, "2 prompts, fewer than the 3 of the default"),
                                ({"rule_overrides": {"kl": {"zero_floor_kl_max": 0.05}, "notes": "a reason"}}, "kl.zero_floor_kl_max differs from the default"),
                                ({"rule_overrides": {"kl": {"flip_margin_nats": 2.0}}}, "kl.flip_margin_nats differs from the default")):
            with self.subTest(kwargs=kwargs):
                self.refused(pattern + ".*give --name", **kwargs)
        found = self.nc_plan(name="more", prompts=5, rule_overrides={"kl": {"zero_floor_kl_max": 0.05}, "notes": "a reason"})
        self.assertTrue(found["trial"])
        self.assertIn("kl.zero_floor_kl_max differs from the default", read_json(self.nc_dir("PLAN.json", name="more"))["trial_reasons"][1])
        self.assertEqual(read_json(self.nc_dir("PLAN.json", name="more"))["rules"]["kl"]["zero_floor_kl_max"], 0.05)

    def test_more_prompts_than_the_default_are_the_phases_own_run(self):
        self.nc_plan(prompts=6)
        self.assertEqual((read_json(self.nc_dir("PLAN.json"))["trial"], len(self.chosen())), (False, 6))

    def refused(self, pattern: str, exception=ncnumerics.ERRORS, **kwargs) -> None:
        before = self.stato()
        with self.assertRaisesRegex(exception, pattern):
            self.nc_plan(**kwargs)
        if kwargs.get("name") != "Two Words":  # no directory has such a name
            self.assertFalse(os.path.exists(self.nc_dir(name=kwargs.get("name"))))
        self.assertEqual((self.submitted, self.stato()["jobs"], self.stato()["phases"]["numerics"]["status"]), ([], [], before["phases"]["numerics"]["status"]))

    def test_a_refusal_leaves_the_phase_pending_and_writes_nothing(self):
        self.refused("runs llama-vulkan: this check is of strata-nemochonk", arm=self.arm_file("llama", engine="llama-vulkan"))
        self.refused("bad name 'Two Words'", name="Two Words")
        self.refused("--prompts takes a number from 1 to 6", prompts=7, name="x")
        self.refused("differs from the defaults and the rules say no reason|a limit of the gate", rule_overrides={"kl": {"zero_floor_top1_min_pct": 50}}, name="x")
        with mock.patch.object(phases, "check_arms", side_effect=phases.PhaseError("arm arm: the memory does not hold it")):
            self.refused("the memory does not hold it")
        with mock.patch.object(numerics, "check_tool", side_effect=numerics.NumericsError("ref_tool is missing: rebuild it: scripts/build-ref-tool.sh llama vulkan")):
            self.refused("rebuild it: scripts/build-ref-tool.sh llama vulkan")

    def test_a_plan_that_exists_is_refused_and_the_phase_cannot_start_while_an_earlier_one_is_open(self):
        self.nc_plan()
        with self.assertRaisesRegex(ncnumerics.ERRORS, "numerics is running|exists"):
            self.nc_plan()
        self.nc_plan(name="a")
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "engine-numerics-a/PLAN.json exists: the check is planned once; `scripts/overgear run t1 -- ncnumerics-run t1 --name a` continues it"):
            self.nc_plan(name="a")

    def test_the_model_that_drives_the_command_is_refused_before_anything_is_written(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}), self.assertRaisesRegex(ncnumerics.ERRORS, "drives|own|campaign's model|model"):
            self.nc_plan()
        self.assertEqual((self.submitted, os.path.exists(self.nc_dir())), ([], False))

    def test_the_arm_is_the_adopted_ones_options_in_the_plan(self):
        self.nc_plan(arm=self.arm_file(options={"max_context": CONTEXT, "cpu_threads": 16, "chunk": 2048}, config_patch={"strata_nemochonk": {"kv_type": "q8_0", "extra_args": ["--promote", "5"]}}))
        self.assertEqual(read_json(self.nc_dir("PLAN.json"))["options"], {"kv_type": "q8_0", "cpu_threads": 16, "chunk": 2048, "max_context": CONTEXT, "spec": None,
                                                                         "extra_args": ["--promote", "5"], "env": {}})

    def test_an_arm_whose_config_patch_the_configuration_holds_is_planned_without_it(self):
        """The finding of review2-measure I2: the user put the confirmed arm's `extra_args` in the configuration, and `arms.patch_config` extends a list, so the plan of the adopted arm
        file recorded `--promote 8` twice and `adopt` refused the record for good. The arm that the launcher starts is the arm without the patch it holds: the plan has one `--promote 8`
        in its options and no patch in its arm, and a patch that the configuration does not hold is kept as it is."""
        self.cfg["strata_nemochonk"] = {**self.cfg["strata_nemochonk"], "extra_args": ["--promote", "8"]}
        patch = {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}
        self.nc_plan(arm=self.arm_file("promote8", config_patch=patch))
        doc = read_json(self.nc_dir("PLAN.json"))
        self.assertEqual(doc["options"]["extra_args"], ["--promote", "8"])
        self.assertIsNone(doc["arm"]["config_patch"])
        self.assertEqual(self.check_arms.call_args.args[1][0].config_patch, None)  # the memory and the invariants are checked for the arm as the launcher starts it
        other = {"strata_nemochonk": {"extra_args": ["--promote", "16"]}}
        self.assertEqual(ncnumerics.arm_options(self.cfg, self.spec(name="p16", config_patch=other))["extra_args"], ["--promote", "8", "--promote", "16"])  # not held: laid over, as it is run
        self.assertEqual(ncnumerics.start_arm(self.cfg, self.spec(name="p16", config_patch=other)).config_patch, other)
        both = self.spec(name="both", config_patch={"strata_nemochonk": {"extra_args": ["--promote", "8"], "env": {"STRATA_ROUTE_WIN": "1"}}})  # held in part: the start lays the rest
        self.assertEqual(ncnumerics.start_arm(self.cfg, both).config_patch, {"strata_nemochonk": {"env": {"STRATA_ROUTE_WIN": "1"}}})
        options = ncnumerics.arm_options(self.cfg, both)
        self.assertEqual((options["extra_args"], options["env"]), (["--promote", "8"], {"STRATA_ROUTE_WIN": "1"}))
        self.assertEqual(ncnumerics.arm_options(self.cfg, self.spec(name="promote8", config_patch=patch)), ncnumerics.arm_options(self.cfg, self.spec()))  # the options of the base arm under this configuration

    def test_the_options_of_an_arm_name_the_depth_of_its_drafts(self):
        """The finding of review2-measure C1 (its last sentence): the options of the record had no `spec`, so a record made for one depth of the drafts was reused for another."""
        self.assertIsNone(ncnumerics.arm_options(self.cfg, self.spec())["spec"])
        self.assertEqual(ncnumerics.arm_options(self.cfg, self.spec(options={"max_context": CONTEXT, "spec": 5}))["spec"], 5)

    def test_an_arm_whose_extra_args_undo_a_condition_is_refused_before_the_plan(self):
        self.refused("--expert-profile is refused: it is the adapter's own", arm=self.arm_file(config_patch={"strata_nemochonk": {"extra_args": ["--expert-profile", "auto"]}}))
        self.refused("--mmproj is refused", arm=self.arm_file(config_patch={"strata_nemochonk": {"extra_args": ["--mmproj", "/x.gguf"]}}))

    def test_an_arm_whose_arguments_the_one_shot_starts_cannot_take_is_refused_at_the_plan_and_not_at_the_first_start(self):
        """`--lookup` is the n-gram drafter, which the engine's forced decode refuses: the arm's decode path could not be checked."""
        self.refused("the arm's engine arguments hold --lookup: the engine's forced decode takes no n-gram lookup", arm=self.arm_file(config_patch={"strata_nemochonk": {"extra_args": ["--lookup", "3"]}}))
        self.assertEqual(self.engine_calls(), [])

    def test_an_engine_without_the_patch_is_refused_at_the_plan(self):
        """An engine built without `--dump-list` stops with "Unknown argument"; the plan sees that from `--help` and says which script builds it, before anything is written."""
        os.environ["FAKE_NC_NO_PATCH"] = "1"
        self.refused("the engine %s was built without --dump-list: .*Build the engine with them: scripts/build-strata-nemochonk.sh" % re.escape(self.nc_exe))
        self.assertEqual(self.engine_calls(), [])  # the help is not a start
        del os.environ["FAKE_NC_NO_PATCH"]
        self.nc_plan()  # the patched one is planned

    def test_the_engine_is_asked_for_its_help_again_when_the_job_runs(self):
        """A rebuild between the plan and the run changes the engine: the job reads `--help` again before the first start."""
        self.nc_plan()
        self.make_reference()
        os.environ["FAKE_NC_NO_PATCH"] = "1"
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "was built without --dump-list"):
            self.nc_run()
        self.assertEqual(self.engine_calls(), [])

    def test_an_arm_with_a_bf16_cache_has_no_second_reference_and_the_plan_says_so(self):
        self.row_config["kv"] = "bf16"
        self.nc_plan()
        doc = read_json(self.nc_dir("PLAN.json"))
        self.assertEqual((doc["kv"], doc["second_reference"]), ("bf16", None))

    def test_an_arm_with_a_q8_cache_is_judged_against_a_floor_at_q8_0(self):
        self.row_config["kv"] = "q8_0"
        self.nc_plan()
        self.assertEqual(read_json(self.nc_dir("PLAN.json"))["second_reference"], "q8_0")


class AgainTest(NcBase):
    """`ncnumerics --again "<why>"` (review2-control I3): a record that `adopt` refuses for good (other options than the adopted arm's, a rebuilt engine, a command line that the matrix
    changed) could not be made again: `plan` refused a `PLAN.json` that exists, the phase was not reopenable, and the real campaign got out only with a `mv` of the directory while the
    phase was still running."""

    def listing(self, directory: str) -> dict:
        return {os.path.relpath(os.path.join(root, name), directory): _file_bytes(os.path.join(root, name)) for root, _, files in os.walk(directory) for name in files}

    def aside(self, number: int = 1) -> str:
        return os.path.join(self.c.dir, "%s-%d" % (ncnumerics.RECORD_DIR, number))

    def journal(self) -> str:
        return slurp(os.path.join(self.c.dir, "DIARIO.md"))

    def test_the_old_check_is_moved_aside_whole_and_the_check_is_planned_anew(self):
        old = self.full()
        held = self.listing(self.nc_dir())
        found = self.nc_plan(again="the matrix changed the chunk")
        self.assertEqual((found["aside"], found["arm"], found["directory"]), (self.aside(), "arm", self.nc_dir()))
        self.assertEqual(self.listing(self.aside()), held)  # every file, byte for byte: the record, the reference, every dump
        self.assertEqual(read_json(os.path.join(self.aside(), ncnumerics.RECORD_FILE)), old)
        made = [ncnumerics.PLAN_FILE, ncnumerics.LONG_FILE, ncnumerics.REFERENCE_FILE, ncnumerics.SECOND_FILE, numerics.THINKING_FILE, numerics.IDS_FILE, numerics.GEN_FILE, numerics.REF_FILE]
        self.assertEqual(sorted(os.listdir(self.nc_dir())), sorted(made))  # a plan, the long prompt and the reference of the old check, the same one: every start is made again
        self.assertEqual((found["reused"], read_json(self.nc_dir(ncnumerics.PLAN_FILE))["reference_from"]), (self.aside(), self.aside()))
        self.assertEqual(self.submitted[-1], ["ncnumerics-run", "t1"])
        self.assertEqual(self.stato()["phases"]["numerics"]["status"], "running")  # no new phase: the phase it was
        self.assertTrue(self.nc_run()["passed"])
        self.assertEqual(len(self.engine_calls()), 4)  # two starts for the old record and two for the new one

    def test_the_journal_has_the_reason_and_the_figures_of_the_old_record(self):
        old = self.full()
        self.nc_plan(again="the matrix changed the chunk")
        text = self.journal()
        self.assertRegex(text, r"(?m)^## \S+ ncnumerics-again\nthe matrix changed the chunk\nthe check is made again; the old directory is moved to %s \(never deleted\)\n" % re.escape(self.aside()))
        self.assertIn("the old one held the record made %s: 81 counted rows of 3 prompts, the read path within (mean KL20 0.00000, top-1 100.0 %%, 0 confident flips), the decode path within "
                      "(mean KL20 0.00000, top-1 100.0 %%, 0 confident flips); the engine %s, the options " % (old["made"], old["binary"]["sha256"][:12]), text)
        self.assertIn('"chunk": null', text)

    def test_a_record_that_did_not_pass_a_run_that_made_none_and_a_record_that_cannot_be_read_are_each_said(self):
        self.nc_plan()
        self.nc_plan(again="the plan was made with the wrong arm")  # no record yet: the job did not run
        self.assertIn("the old one held no record: the run did not finish", self.journal())
        self.make_reference()
        record = self.nc_run()
        put_json(self.nc_dir(ncnumerics.RECORD_FILE), {**record, "passed": False, "why": [WHY_DECODE]})
        self.nc_plan(again="the user does not accept it")
        self.assertIn("; it did not pass: %s" % WHY_DECODE, self.journal())
        self.make_reference()
        self.nc_run()
        put_json(self.nc_dir(ncnumerics.RECORD_FILE), {"junk": 1})
        self.nc_plan(again="and again")
        self.assertIn("the old one held a record that cannot be read now (", self.journal())

    def test_the_reference_of_a_check_of_the_version_before_is_taken_and_only_its_floor_is_missing(self):
        """The campaign of 2026-12-19: `engine-numerics` has the f16 reference, no floor and a note that says nothing of one (`second`), and a record that this version refuses. The plan of a trial, or
        of the phase again, copies the files, and the job makes the floor alone."""
        self.full()
        os.unlink(self.nc_dir(ncnumerics.SECOND_FILE))
        note = read_json(self.nc_dir(ncnumerics.REFERENCE_FILE))
        put_json(self.nc_dir(ncnumerics.REFERENCE_FILE), {key: value for key, value in note.items() if key != "second"})
        held = {file: _file_bytes(self.nc_dir(file)) for file in (numerics.THINKING_FILE, numerics.IDS_FILE, numerics.GEN_FILE, numerics.REF_FILE)}
        found = self.nc_plan(name="tonight")
        self.assertEqual(found["reused"], self.nc_dir())
        self.assertEqual({file: _file_bytes(self.nc_dir(file, name="tonight")) for file in held}, held)
        self.assertFalse(os.path.exists(self.nc_dir(ncnumerics.SECOND_FILE, name="tonight")))
        self.assertEqual(read_json(self.nc_dir(ncnumerics.REFERENCE_FILE, name="tonight")), note)  # what the job compares with its tools: the floor will be at the arm's type
        code, out, err = self.cli("ncnumerics", "t1", "--arm", self.arm_path, "--root", self.root, "--name", "printed")
        self.assertEqual((code, err), (0, ""), err)
        self.assertIn("the reference's files are those of %s: the same model, prompts and tools" % self.nc_dir(), out)

    def test_a_reference_of_other_prompts_tools_model_or_length_is_not_taken(self):
        self.full()
        self.assertIsNone(self.nc_plan(name="fewer", prompts=2)["reused"])  # other prompts
        plan, note = read_json(self.nc_dir(ncnumerics.PLAN_FILE)), read_json(self.nc_dir(ncnumerics.REFERENCE_FILE))
        longer = {**plan["rules"], "kl": {**plan["rules"]["kl"], "continuation_tokens": 65}}
        for number, (file, doc) in enumerate(((ncnumerics.REFERENCE_FILE, {**note, "tool": "/other"}), (ncnumerics.REFERENCE_FILE, {**note, "build_stamp": {"pin": "x"}}),
                                              (ncnumerics.PLAN_FILE, {**plan, "model": []}), (ncnumerics.PLAN_FILE, {**plan, "thought_cap": 1024}), (ncnumerics.PLAN_FILE, {**plan, "rules": longer}),
                                              (ncnumerics.PLAN_FILE, []), (ncnumerics.PLAN_FILE, {**plan, "model": [{**plan["model"][0], "sha256": "0" * 64}]}))):  # the last: another file under the same path
            with self.subTest(number):
                put_json(self.nc_dir(ncnumerics.PLAN_FILE), plan)
                put_json(self.nc_dir(ncnumerics.REFERENCE_FILE), note)
                put_json(self.nc_dir(file), doc)
                self.assertIsNone(self.nc_plan(name="t%dx" % number)["reused"])
        put_json(self.nc_dir(ncnumerics.PLAN_FILE), plan)
        put_json(self.nc_dir(ncnumerics.REFERENCE_FILE), note)
        os.unlink(self.nc_dir(numerics.REF_FILE))  # a reference that was not finished
        self.assertIsNone(self.nc_plan(name="cut")["reused"])

    CORE = (numerics.THINKING_FILE, numerics.IDS_FILE, numerics.GEN_FILE, numerics.REF_FILE)  # the files of a reference with no floor

    def another(self, slug: str = "t2") -> campaign_module.Campaign:
        """Another campaign of the model's file, with the phases before the numerics closed."""
        c = campaign_module.Campaign.create(os.path.dirname(self.c.dir), self.model, "Q8_0", CONTEXT, slug)
        c.record_files(self.model_files())
        self.open_phase("numerics", c)
        return c

    def plan_of(self, c: campaign_module.Campaign) -> tuple:
        """(the directory of the check planned in the campaign `c`, the directory that its reference's files were taken from)."""
        found = ncnumerics.plan(c, self.cfg, self.arm_path, root=self.root)
        self.assertEqual(read_json(os.path.join(found["directory"], ncnumerics.PLAN_FILE))["reference_from"], found["reused"])
        return found["directory"], found["reused"]

    def test_the_reference_and_the_floor_of_another_campaign_are_taken(self):
        self.full()
        other = self.another()
        directory, source = self.plan_of(other)
        self.assertEqual(source, self.nc_dir())
        for file in self.CORE + (ncnumerics.SECOND_FILE,):
            self.assertEqual(_file_bytes(os.path.join(directory, file)), _file_bytes(self.nc_dir(file)))
        self.assertIn("the reference's files are those of %s: the same model, prompts and tools" % self.nc_dir(), slurp(os.path.join(other.dir, "DIARIO.md")))
        self.assertTrue(ncnumerics.run(other, self.cfg, None, root=self.root, note=self.notes.append)["passed"])
        self.assertEqual(self.fake_calls(), [])  # no tool of the reference ran

    def test_a_reference_of_a_tool_that_was_built_again_since_is_not_taken(self):
        """The path of `ref_tool` and the stamp of llama.cpp are the same when the tool alone is built again, from another source: only the time of the files says which of the two made them."""
        self.full()
        later = time.time() + 50
        os.utime(self.tool, (later, later))
        self.assertIsNone(self.plan_of(self.another())[1])
        self.assertIsNone(self.nc_plan(name="tonight")["reused"])  # nor in the campaign that made it

    def test_every_file_of_it_was_made_by_the_tool_of_now(self):
        self.full()
        built = os.stat(self.tool).st_mtime_ns
        for number, file in enumerate(self.CORE):
            with self.subTest(file):
                path = self.nc_dir(file)
                status = os.stat(path)
                os.utime(path, ns=(built, built))
                self.assertIsNone(self.nc_plan(name="t%dx" % number)["reused"])
                os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))
        os.utime(self.nc_dir(ncnumerics.SECOND_FILE), ns=(built, built))
        self.assertEqual(self.nc_plan(name="floor")["reused"], self.nc_dir())
        self.assertFalse(os.path.exists(self.nc_dir(ncnumerics.SECOND_FILE, name="floor")))  # the job makes the floor, and nothing else
        os.unlink(self.nc_dir(ncnumerics.SECOND_FILE))  # a job that was killed before it made the floor that its note names
        self.assertEqual(self.nc_plan(name="cut")["reused"], self.nc_dir())

    def test_a_floor_of_another_kv_type_is_not(self):
        self.full()
        self.row_config["kv"] = "q8_0"
        other = self.another()
        os.makedirs(ncnumerics.directory_of(other.dir, None))
        shutil.copy(self.nc_dir(ncnumerics.SECOND_FILE), ncnumerics.directory_of(other.dir, None))  # what a planning of an arm with the first type left when it was cut
        directory, source = self.plan_of(other)
        self.assertEqual((source, read_json(os.path.join(directory, ncnumerics.REFERENCE_FILE))["second"]), (self.nc_dir(), "q8_0"))  # the reference is, and the job makes the floor
        self.assertFalse(os.path.exists(os.path.join(directory, ncnumerics.SECOND_FILE)))

    def test_the_campaigns_own_is_taken_first_and_one_that_has_the_floor_before_it(self):
        self.full()
        other = self.another()
        own, _ = self.plan_of(other)
        self.assertEqual(ncnumerics.prepare(other, self.cfg, self.arm_path, name="second", root=self.root)["reused"], own)
        os.unlink(os.path.join(own, ncnumerics.SECOND_FILE))
        os.unlink(os.path.join(ncnumerics.directory_of(other.dir, "second"), ncnumerics.SECOND_FILE))
        self.assertEqual(ncnumerics.prepare(other, self.cfg, self.arm_path, name="third", root=self.root)["reused"], self.nc_dir())

    def test_a_copy_that_was_cut_leaves_no_file_that_the_job_takes_for_a_whole_one(self):
        self.full()
        for number, file in enumerate(self.CORE + (ncnumerics.SECOND_FILE,)):
            with self.subTest(file):
                other = self.another("u%d" % number)
                directory = ncnumerics.directory_of(other.dir, None)
                with cut_copy(file), self.assertRaises(SystemExit):
                    self.plan_of(other)
                self.assertFalse(os.path.exists(os.path.join(directory, file)))
                self.assertEqual(self.plan_of(other)[1], self.nc_dir())  # the plan is written last: it is made again
                self.assertEqual(_file_bytes(os.path.join(directory, file)), _file_bytes(self.nc_dir(file)))

    def test_every_again_goes_to_the_next_free_number_and_leaves_the_earlier_ones_alone(self):
        self.full()
        self.nc_plan(again="first")
        held = self.listing(self.aside(1))
        self.make_reference()
        self.nc_run()
        self.nc_plan(again="second")
        self.assertEqual(self.listing(self.aside(1)), held)
        self.assertTrue(os.path.isfile(os.path.join(self.aside(2), ncnumerics.RECORD_FILE)))
        self.assertFalse(os.path.exists(self.aside(3)))
        os.makedirs(self.aside(3))  # a directory that is there is never replaced
        self.make_reference()
        self.nc_run()
        self.nc_plan(again="third")
        self.assertTrue(os.path.isfile(os.path.join(self.aside(4), ncnumerics.RECORD_FILE)))

    def refused(self, pattern: str, **kwargs) -> None:
        before = (self.listing(self.c.dir), self.submitted[:], self.stato()["phases"]["numerics"])
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, pattern):
            self.nc_plan(**kwargs)
        self.assertEqual((self.listing(self.c.dir), self.submitted, self.stato()["phases"]["numerics"]), before)  # nothing moved, nothing written, nothing submitted

    def test_the_reason_the_phase_and_a_job_that_reads_the_files_are_checked_before_anything_is_moved(self):
        self.refused("numerics is pending: there is no record of it to make again; run `ncnumerics` without --again", again="why")
        self.full()
        self.refused("--again takes the reason why the record is made again, got none", again="  ")
        self.refused("--again makes the phase's own record again, and a trial has a name of its own \\(--name smoke\\)", again="why", name="smoke")
        self.refused("2 prompts, fewer than the 3 of the default.*give --name", prompts=2, again="why")  # what a first plan refuses, `again` refuses too, and moves nothing
        self.c.add_job("j9")
        os.makedirs(os.path.join(self.c.dir, "jobs"), exist_ok=True)
        put_json(os.path.join(self.c.dir, "jobs", "j9.json"), {"id": "j9", "state": "running", "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid()), "scope": None})
        self.refused("job j9 of the campaign still runs and reads engine-numerics/: `scripts/overgear wait t1 j9` first", again="why")

    def test_a_decided_phase_is_reopened_first_and_its_mark_goes_when_the_old_record_is_put_aside(self):
        put_json(os.path.join(self.c.dir, "intake.json"), {"choice": ncnumerics.ENGINE})  # what `next` reads of the campaign's arm
        self.full()
        self.c.decide("numerics", "the record passed")
        self.refused("numerics is done: `scripts/overgear reopen t1 numerics \"<why>\"` sets it back to running while adopt is not done, and then `--again` makes the record again", again="why")
        self.c.reopen("numerics", "adopt refuses the record: another binary")
        self.assertEqual(self.c.next_step(), 'scripts/overgear ncnumerics t1 --arm <arm.json> --again "<why>"')
        self.nc_plan(again="adopt refuses the record: another binary")
        self.assertNotIn("reopened", self.stato()["phases"]["numerics"])  # the old record is not the phase's report any more: it was put aside
        self.assertEqual(self.c.next_step(), "scripts/overgear run t1 -- ncnumerics-run t1")  # the plan is new, the record is to be made
        with self.assertRaisesRegex(campaign_module.CampaignError, r"numerics has no report \(engine-numerics/ENGINE-NUMERICS.json\): scripts/overgear run t1 -- ncnumerics-run t1"):
            self.c.decide("numerics", "before the record is made")
        self.make_reference()
        self.nc_run()
        self.assertEqual(self.c.next_step(), 'scripts/overgear decide t1 numerics "<what you decided>"')
        self.c.decide("numerics", "the new record passed")

    def test_a_trial_planned_while_the_phase_is_reopened_leaves_the_mark_on(self):
        self.full()
        self.c.decide("numerics", "the record passed")
        self.c.reopen("numerics", "why")
        self.nc_plan(name="smoke", prompts=2)
        self.make_reference(name="smoke")
        self.nc_run("smoke")
        self.assertIn("reopened", self.stato()["phases"]["numerics"])  # a trial is no phase's report, and nothing was put aside
        self.assertTrue(os.path.isfile(self.nc_dir(ncnumerics.RECORD_FILE)))

    def test_a_number_is_no_name_for_a_trial_and_a_word_is(self):
        for name in ("1", "42"):
            with self.subTest(name), self.assertRaisesRegex(ncnumerics.NcNumericsError, "a number is the name of a record that `--again` put aside"):
                ncnumerics.check_name(name)
        self.assertEqual(ncnumerics.check_name("again-1"), "again-1")

    def test_the_phase_with_no_directory_has_nothing_to_make_again(self):
        self.c.start_phase("numerics")
        self.refused("does not exist: there is no check to make again; run `ncnumerics` without --again", again="why")

    def test_the_plan_that_exists_names_the_way_out(self):
        self.nc_plan()
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, r"the check is planned once; `scripts/overgear run t1 -- ncnumerics-run t1` continues it from its files, and "
                                                                r"`scripts/overgear ncnumerics t1 --arm <arm.json> --again \"<why>\"` makes it again \(the old files are moved aside, never deleted\)"):
            self.nc_plan()

    def test_the_command_prints_where_the_old_check_went_and_is_a_call_of_claudes(self):
        self.full()
        with mock.patch.dict(os.environ, {campaign_module.ENV_EXECUTOR: "1"}):
            code, out, err = self.cli("ncnumerics", "t1", "--arm", self.arm_path, "--root", self.root, "--again", "why")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ncnumerics --again is a call of Claude's", err)
        self.assertTrue(os.path.isfile(self.nc_dir(ncnumerics.RECORD_FILE)))  # nothing was moved
        code, out, err = self.cli("ncnumerics", "t1", "--arm", self.arm_path, "--root", self.root, "--again", "adopt refuses the record")
        self.assertEqual((code, err), (0, ""), err)
        self.assertIn("moved the old check aside, never deleted: %s" % self.aside(), out)
        self.assertLess(out.index("moved the old check aside"), out.index("planned the numerics of the engine"))


def _file_bytes(path: str) -> bytes:
    with open(path, "rb") as stream:
        return stream.read()


# ------------------------------------------------------------------ the reference

class ReferenceTest(NcBase):
    """The reference is of the campaign's own model, made on the CPU by the tools of the llama.cpp family, in `engine-numerics/`: no llama arm is planned, no NUMERICS.json."""

    def setUp(self):
        super().setUp()
        self.cfg = self.timing_config("--template-file", TEMPLATE)
        self.cfg["port"] = unused_port()
        self.cfg["strata_nemochonk"] = {**self.cfg["strata_nemochonk"], "exe": self.nc_exe, "python": sys.executable, "root": self.nc_root, "extra_args": [], "env": {}}

    def test_the_reference_steps_are_the_numerics_and_the_duels_on_the_cpu_in_the_dossier_of_the_phase(self):
        self.nc_plan()
        record = self.nc_run()
        for name in (numerics.IDS_FILE, numerics.THINKING_FILE, numerics.GEN_FILE, numerics.REF_FILE, numerics.GEN_IN, numerics.SCORE_IN, ncnumerics.REFERENCE_FILE):
            self.assertTrue(os.path.exists(self.nc_dir(name)), name)
        self.assertEqual(self.kinds(), [("cpu", "gen"), ("cpu", "score"), ("cpu", "score")])  # no GPU run of ref_tool and no arm: the continuations, the f16 reference and the floor
        for call in self.fake_calls():
            self.assertEqual(call["env"]["HIP_VISIBLE_DEVICES"], "-1")  # every GPU hidden
        self.assertIn("--think", self.fake_calls()[0]["args"])  # the template has no switch: the thought, then the answer
        self.assertEqual(self.option(self.fake_calls()[0], "--answer"), str(rules.DEFAULTS["kl"]["continuation_tokens"]))
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "numerics")))
        self.assertNotIn("NUMERICS.json", [name for _, _, files in os.walk(self.c.dir) for name in files])
        self.assertEqual(read_json(self.nc_dir(ncnumerics.REFERENCE_FILE)), {"engine": "llama-vulkan", "tool": numerics.REF_TOOL["llama-vulkan"], "build_stamp": None, "second": "q4_0"})
        floor = self.fake_calls()[2]["args"]
        self.assertEqual((floor[floor.index("--mode") + 1], floor[floor.index("--ctk") + 1], floor[floor.index("--ctv") + 1]), ("score", "q4_0", "q4_0"))  # the same tool at the arm's K/V type
        self.assertEqual(floor[floor.index("--in") + 1], self.nc_dir(numerics.SCORE_IN))  # over the same prompts and continuations as the f16 reference
        self.assertNotIn("--ctk", self.fake_calls()[1]["args"])
        self.assertTrue(os.path.exists(self.nc_dir(ncnumerics.SECOND_FILE)))
        self.assertEqual(record["reference"]["kv_type"], "q4_0")
        self.assertEqual(record["reference"]["kv_rows_sha256"], hashlib.sha256(slurp(self.nc_dir(ncnumerics.SECOND_FILE)).encode()).hexdigest())
        self.assertEqual(record["reference"]["thinking"], "forced")
        self.assertEqual(record["reference"]["ids_sha256"], hashlib.sha256(slurp(self.nc_dir(numerics.IDS_FILE)).encode()).hexdigest())
        self.assertEqual(record["reference"]["rows_sha256"], hashlib.sha256(slurp(self.nc_dir(numerics.REF_FILE)).encode()).hexdigest())

    def test_the_reference_writes_no_more_thought_than_the_check_needs(self):
        """The continuation of a prompt is capped at `THOUGHT_CAP` tokens of thought and the rules' answer, not at the numerics' 1024: it cut the CPU part of a prompt from about
        2.7 minutes to well under one. `numerics.reference_steps` reads the cap from THINKING.json, which this changes after the ids step wrote it and before the continuations."""
        self.nc_plan()
        record = self.nc_run()
        self.assertEqual(numerics.read_thinking(self.nc_dir())["thought_tokens_max"], ncnumerics.THOUGHT_CAP)
        self.assertEqual(ncnumerics.THOUGHT_CAP, 192)
        for line in slurp(self.nc_dir(numerics.GEN_IN)).splitlines():
            self.assertEqual(line.split("\t")[1], str(ncnumerics.THOUGHT_CAP + 1 + rules.DEFAULTS["kl"]["continuation_tokens"]))  # the most tokens of a continuation
        self.assertEqual(record["reference"]["thought_cap"], 192)

    def test_the_engines_record_names_the_closed_thoughts(self):
        """The record of 2026-12-19 on the real model: none of its 12 thoughts closed in the tokens of the continuation, every row was thought and no answer was compared. `ref_tool` closes them after
        `THOUGHT_CAP` tokens."""
        self.nc_plan()
        os.environ["FAKE_NO_CLOSE"] = ",".join(self.chosen())
        record = self.nc_run()
        self.assertEqual(self.option(self.fake_calls()[0], "--thought"), "192")
        self.assertEqual((record["positions"]["closed_here"], record["positions"]["unfinished"]), (self.chosen(), []))
        for path in ncnumerics.PATHS:
            self.assertEqual({part: summary["n"] for part, summary in record["figures"][path]["engine"]["by_part"].items()}, {"thought": 3 * 192, "answer": 3 * 64})
        words = "the thought of 3 of 3 prompts was closed by the tool after 192 tokens, and the answer after it is scored"
        self.assertIn(words, slurp(self.nc_dir(ncnumerics.REPORT_FILE)))
        self.assertIn(words, ncnumerics.record_line(record))
        del record["positions"]["closed_here"]  # a record that was finished before the tool closed a thought is read as it is
        self.assertNotIn("closed by the tool", ncnumerics.record_line(record))

    def test_the_engines_record_names_the_prompts_whose_model_ended_at_the_marker(self):
        self.nc_plan()
        first, second, third = self.chosen()
        os.environ["FAKE_NO_CLOSE"], os.environ["FAKE_ENDS_AT_MARKER"] = ",".join(self.chosen()), second
        record = self.nc_run()
        self.assertEqual({key: record["positions"][key] for key in ("closed_here", "unanswered", "unfinished")}, {"closed_here": [first, second, third], "unanswered": [second], "unfinished": []})
        words, text = "the thought of 2 of 3 prompts was closed by the tool after 192 tokens, and the answer after it is scored", slurp(self.nc_dir(ncnumerics.REPORT_FILE))
        self.assertIn(words, text)
        self.assertIn(words, ncnumerics.record_line(record))
        self.assertIn("1 prompts have no answer, because the model ended right after the closing marker of their thought: %s." % second, text)

    def test_the_cap_is_changed_only_before_the_continuations_exist_and_for_a_model_that_thinks_whatever_the_request_says(self):
        directory = self.nc_dir()
        os.makedirs(directory)
        put_json(os.path.join(directory, numerics.THINKING_FILE), {**thinking_record(), "thought_tokens_max": 1024})
        self.assertEqual(ncnumerics.limit_thought(directory, 192)["thought_tokens_max"], 192)
        self.assertEqual(numerics.read_thinking(directory)["thought_tokens_max"], 192)
        open(os.path.join(directory, numerics.GEN_FILE), "w", encoding="utf-8").close()
        self.assertEqual(ncnumerics.limit_thought(directory, 192)["thought_tokens_max"], 192)  # already the plan's: nothing changes
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "ref-gen.tsv was made with a cap of 192 tokens of thought and the plan's is 96"):
            ncnumerics.limit_thought(directory, 96)
        put_json(os.path.join(directory, numerics.THINKING_FILE), {**thinking_record(), "mode": "off", "off": {"enable_thinking": False}, "thought_tokens_max": 0})
        self.assertEqual(ncnumerics.limit_thought(directory, 192)["thought_tokens_max"], 0)  # a model with a switch has no thought to cap

    def test_the_reference_comes_first_in_one_hold_and_the_engine_never_runs_beside_it(self):
        entered = []
        real = series.gpu_hold

        @contextlib.contextmanager
        def spy(*args, **kwargs):
            entered.append(("in", len(self.fake_calls()), len(self.engine_calls())))
            with real(*args, **kwargs):
                yield
            entered.append(("out", len(self.fake_calls()), len(self.engine_calls())))

        starts_after_reference = []
        real_start = ncnumerics.Check.start

        def start(check, run, rid, position):
            starts_after_reference.append((len(self.fake_calls()), os.path.exists(self.nc_dir(ncnumerics.SECOND_FILE))))
            return real_start(check, run, rid, position)

        self.nc_plan()
        with mock.patch.object(series, "gpu_hold", spy), mock.patch.object(ncnumerics.Check, "start", start):
            self.nc_run()
        self.assertEqual([step[0] for step in entered], ["in", "out"])  # one hold for the whole run
        self.assertEqual(entered[0][1:], (0, 0))
        self.assertEqual(entered[1][1:], (3, 2))  # three ref_tool runs and two starts, all inside it
        self.assertEqual(starts_after_reference, [(3, True)] * 2)  # every start is after the reference, which made its three ref_tool runs
        line = next(note for note in self.notes if note.startswith("ncnumerics: the reference's model is"))
        self.assertIn("the engine holds its experts in anonymous RAM, so it never runs beside the reference", line)

    def test_the_reference_is_made_only_when_it_is_missing_and_a_run_with_nothing_missing_takes_no_hold(self):
        self.nc_plan()
        self.nc_run()
        calls = len(self.fake_calls()), len(self.engine_calls())
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("a hold was taken with nothing to make")):
            again = self.nc_run()
        self.assertEqual((len(self.fake_calls()), len(self.engine_calls())), calls)
        self.assertEqual(again["starts"], 2)

    def test_the_tools_of_a_build_with_no_true_stamp_are_refused_with_the_rebuild_command_at_the_plan_and_at_the_run(self):
        """The finding of 2026-12-19 (review-control C3): the reference's tools are those of a llama-next build that has no stamp on this machine; the refusal says how to make one."""
        message = "the llama-next-hip build in /b has no build stamp (/b/build-stamp.json): it was not made by build-llama-next.sh; run scripts/build-llama-next.sh --backend hip"
        with mock.patch.object(arms, "REQUIRE_BUILD_STAMP", True), mock.patch.object(variants, "pinned_stamp", side_effect=variants.VariantError(message)) as stamp:
            with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the tools of the reference are not of a build with a true stamp: .*run scripts/build-llama-next.sh --backend hip"):
                self.nc_plan(engine="llama-vulkan")
            self.assertEqual(stamp.call_args.args, ("llama-vulkan", self.cfg["llama"]["llama-vulkan"]["server_bin"]))
        self.assertFalse(os.path.exists(self.nc_dir()))
        self.nc_plan()
        with mock.patch.object(arms, "REQUIRE_BUILD_STAMP", True), mock.patch.object(variants, "pinned_stamp", side_effect=variants.VariantError(message)):
            with self.assertRaisesRegex(ncnumerics.NcNumericsError, "run scripts/build-llama-next.sh --backend hip"):
                self.nc_run()
        self.assertEqual(self.fake_calls(), [])

    def test_the_stamp_of_the_tools_is_in_the_note_and_the_record_and_another_build_cannot_be_scored_as_the_one_that_made_the_reference(self):
        stamp = {"pin": "a" * 40, "patches": "b" * 64, "script": "c" * 64, "tools": {}, "since": "2026-12-19T10:00:00+01:00"}
        with mock.patch.object(arms, "REQUIRE_BUILD_STAMP", True), mock.patch.object(variants, "pinned_stamp", return_value=stamp):
            self.nc_plan()
            record = self.nc_run()
            self.assertEqual(record["reference"]["build_stamp"], stamp)
            self.assertEqual(read_json(self.nc_dir(ncnumerics.REFERENCE_FILE))["build_stamp"], stamp)
        other = {**stamp, "pin": "d" * 40}
        with mock.patch.object(arms, "REQUIRE_BUILD_STAMP", True), mock.patch.object(variants, "pinned_stamp", return_value=other):
            with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the reference was made by .* and the tools of now are .*delete the reference's files"):
                self.nc_run()

    def test_a_reference_with_no_note_of_its_tools_is_not_scored(self):
        self.nc_plan()
        self.make_reference()
        os.unlink(self.nc_dir(ncnumerics.REFERENCE_FILE))
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "nothing says which tools made the reference"):
            self.nc_run()

    def test_the_engine_that_reads_the_architecture_makes_the_reference(self):
        listed = {"llama-vulkan": frozenset({"llama"}), "llama-hip": None, "llama-next-vulkan": None, "llama-next-hip": frozenset({"llama", "nemochonk"}), "llama-fm-vulkan": None, "llama-fm-hip": None}
        with mock.patch.object(duel, "architectures_of", side_effect=lambda config, engine: listed[engine]):
            self.assertEqual(ncnumerics.reference_engine(self.cfg, "llama"), "llama-vulkan")  # a model that the pinned build reads stays on it
            self.assertEqual(ncnumerics.reference_engine(self.cfg, "nemochonk"), "llama-next-hip")
            with self.assertRaisesRegex(ncnumerics.NcNumericsError, "no llama.cpp build of this machine lists the architecture qwen9 \\(llama-vulkan lists 1, llama-next-hip lists 2\\)"):
                ncnumerics.reference_engine(self.cfg, "qwen9")
            self.assertEqual(ncnumerics.reference_engine(self.cfg, "nemochonk", "llama-next-hip"), "llama-next-hip")
            with self.assertRaisesRegex(ncnumerics.NcNumericsError, "llama-vulkan's build does not read the architecture nemochonk.*--engine llama-next-hip"):
                ncnumerics.reference_engine(self.cfg, "nemochonk", "llama-vulkan")
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the reference's engine is one of"):
            ncnumerics.reference_engine(self.cfg, "llama", "strata-q4")
        with mock.patch.object(duel, "architectures_of", return_value=None):
            self.assertEqual(ncnumerics.reference_engine(self.cfg, "nemochonk"), duel.DEFAULT_ENGINE)  # no build says what it reads: nothing is said against the default

    def test_a_model_whose_template_can_turn_thinking_off_is_scored_on_every_position_of_its_answer(self):
        """The first version put its places in the thought and refused such a model; every position of the continuation is scored now, whatever the continuation is, and the record has no
        thought and no answer to tell apart."""
        self.nc_plan()
        self.make_reference()
        put_json(self.nc_dir(numerics.THINKING_FILE), {**thinking_record(), "mode": "off", "off": {"enable_thinking": False}, "source": "the server's /props", "thought_tokens_max": 0})
        record = self.nc_run()
        self.assertEqual((record["passed"], record["reference"]["thinking"], record["figures"][READ]["engine"]["by_part"]), (True, "off", {}))

    def test_a_reference_that_lacks_its_floor_makes_only_the_floor(self):
        """A directory with the reference of an earlier run and no floor: only what is missing is made, and the score's input is made again from `ids.jsonl`."""
        self.nc_plan()
        self.nc_run()  # the reference by the fake tool, its floor, and every start
        os.unlink(self.nc_dir(ncnumerics.SECOND_FILE))
        os.unlink(self.nc_dir(numerics.SCORE_IN))
        before = len(self.fake_calls())
        record = self.nc_run()
        made = self.fake_calls()[before:]
        self.assertEqual([(self.option(call, "--dev"), self.option(call, "--mode")) for call in made], [("cpu", "score")])  # no gen, no f16 score: one run of the tool
        self.assertEqual(self.option(made[0], "--ctk"), "q4_0")
        self.assertTrue(os.path.exists(self.nc_dir(numerics.SCORE_IN)))
        self.assertEqual(len(slurp(self.nc_dir(numerics.SCORE_IN)).splitlines()), 3)
        self.assertEqual(record["reference"]["kv_type"], "q4_0")

    def test_the_reference_files_say_which_cache_type_the_floor_was_made_at(self):
        """A floor made at another K/V type than the plan's is not scored: `REFERENCE.json` names it."""
        self.nc_plan()
        self.make_reference()
        put_json(self.nc_dir(ncnumerics.REFERENCE_FILE), {**read_json(self.nc_dir(ncnumerics.REFERENCE_FILE)), "second": "q8_0"})
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the reference was made by .*.second.: .q8_0.* and the tools of now are .*.second.: .q4_0.*delete the reference's files"):
            self.nc_run()

    def test_an_arm_with_no_second_reference_makes_none_and_the_record_says_so(self):
        self.row_config["kv"] = "bf16"
        self.nc_plan()
        self.make_reference()
        record = self.nc_run()
        self.assertEqual(len(self.engine_calls()), 2)
        self.assertFalse(os.path.exists(self.nc_dir(ncnumerics.SECOND_FILE)))
        self.assertEqual((record["reference"]["kv_type"], record["reference"]["kv_rows_sha256"], record["figures"][READ]["floor"], record["figures"][DECODE]["floor"]), (None, None, None, None))
        self.assertTrue(record["passed"], record["why"])  # the fake engine is the reference: inside the limits of an exact engine
        self.assertIn("no second reference", ncnumerics.record_line(record))
        self.assertIn("no second reference and no floor", ncnumerics.markdown(record))



# ------------------------------------------------------------------ the run: what the starts are made of

def start_options(call: dict) -> dict:
    """The flags of a start of the fake engine with their values, the last of a repeated one."""
    argv = call["argv"]
    return dict(zip(argv[0::2], argv[1::2]))


class ProveTest(NcBase):
    """What `improve` asks of the check: the numerics of an arm as a trial, planned and run in the process that asks (`prepare`, `prove`), a record that is there not made again, a half-made
    one gone on with, and an engine that fails told from a check that cannot be made. The reference is that of an earlier trial, made by hand (`seed`): the fake tools of the reference do
    not make the fake engine's distributions."""

    def setUp(self):
        super().setUp()
        self.cfg = self.timing_config("--template-file", TEMPLATE)
        self.cfg["port"] = unused_port()
        self.cfg["strata_nemochonk"] = {**self.cfg["strata_nemochonk"], "exe": self.nc_exe, "python": sys.executable, "root": self.nc_root, "extra_args": [], "env": {}}
        self.full(name="seed")
        self.began = (len(self.engine_calls()), len(self.fake_calls()))
        self.jobs_before = (list(self.submitted), list(self.stato()["jobs"]))  # the seed's own job

    def prove(self, name: str = "improve-r1-best", arm: str | None = None) -> dict:
        return ncnumerics.prove(self.c, self.cfg, arm or self.arm_path, name, root=self.root, note=self.notes.append)

    def started(self) -> tuple:
        """The starts of the engine and the runs of the reference's tools since the seed."""
        return len(self.engine_calls()) - self.began[0], len(self.fake_calls()) - self.began[1]

    def test_the_planning_alone_writes_the_plan_and_submits_nothing(self):
        found = ncnumerics.prepare(self.c, self.cfg, self.arm_path, name="smoke", root=self.root)
        self.assertEqual(sorted(found), sorted(["arm", "directory", "warnings", "trial", "reference_engine", "prompts", "aside", "reused"]))
        self.assertTrue(os.path.isfile(self.nc_dir("PLAN.json", name="smoke")))
        self.assertEqual((self.submitted, self.stato()["jobs"]), self.jobs_before)
        self.assertEqual(self.nc_plan(name="job")["job"], "j2")  # the command is the planning and the job

    def test_a_proof_is_planned_and_made_here_as_a_trial_with_no_job_and_no_phase(self):
        record = self.prove()
        self.assertEqual((record["trial"], record["passed"], record["starts"]), (True, True, 2))
        self.assertEqual(record["trial_reasons"], ["it has a name of its own (improve-r1-best)"])
        self.assertEqual((self.submitted, self.stato()["jobs"], self.stato()["phases"]["numerics"]["status"]), (*self.jobs_before, "pending"))
        self.assertEqual(read_json(self.nc_dir(ncnumerics.RECORD_FILE, name="improve-r1-best")), json.loads(json.dumps(record)))
        self.assertTrue(os.path.isfile(self.nc_dir(ncnumerics.REPORT_FILE, name="improve-r1-best")))
        self.assertEqual(self.started(), (2, 0))  # two loads of the engine and no tool of the reference: its files are the seed's
        self.assertTrue(any("the reference's files are those of %s" % self.nc_dir(name="seed") in note for note in self.notes), self.notes)

    def test_a_proof_inside_a_hold_takes_none(self):
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the caller holds the GPU")):
            record = ncnumerics.prove(self.c, self.cfg, self.arm_path, "c26", root=self.root, note=self.notes.append, held=True)
        self.assertEqual((record["passed"], self.started()), (True, (2, 0)))

    def test_a_record_that_is_there_is_returned_as_it_is_and_nothing_is_made_again(self):
        first = self.prove()
        with mock.patch.object(ncnumerics, "run", wraps=ncnumerics.run) as run:
            again = self.prove()
        self.assertEqual(again, first)
        run.assert_not_called()  # it was not judged again from the dumps, and no engine started
        self.assertEqual(self.started(), (2, 0))

    def test_a_record_of_another_engine_is_made_again_from_the_start(self):
        self.prove()
        with open(self.nc_exe, "a", encoding="utf-8") as stream:
            stream.write("\n# the engine was built again\n")
        self.assertIsNone(ncnumerics.made_record(self.c, self.cfg, "improve-r1-best", self.root, self.notes.append))
        self.assertEqual(self.prove()["starts"], 2)
        self.assertEqual(self.started(), (4, 0))

    def test_a_half_made_proof_goes_on_from_its_files(self):
        self.prove()
        shutil.rmtree(self.nc_dir("starts", "run2", name="improve-r1-best"))
        os.unlink(self.nc_dir(ncnumerics.RECORD_FILE, name="improve-r1-best"))
        record = self.prove()
        self.assertEqual((record["passed"], self.started()), (True, (3, 0)))  # one start more

    def test_a_name_that_was_planned_for_another_arm_is_refused(self):
        self.prove()
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "is the plan of another arm than the one in .*other-nc.json: move that directory away"):
            self.prove(arm=self.arm_file("other"))

    def test_an_engine_that_fails_is_a_failed_engine_and_a_check_that_cannot_be_made_is_not(self):
        os.environ["FAKE_NC_FAIL"] = "3"
        with self.assertRaisesRegex(ncnumerics.EngineFailed, "the engine exited with code 3"):
            self.prove("exits")
        del os.environ["FAKE_NC_FAIL"]
        os.environ["FAKE_NC_SHORT"] = "100"
        with self.assertRaises(ncnumerics.EngineFailed):  # a dump that is cut: the engine wrote it
            self.prove("cut")
        del os.environ["FAKE_NC_SHORT"]
        os.environ["FAKE_NC_NO_PATCH"] = "1"
        with self.assertRaises(ncnumerics.NcNumericsError) as caught:
            self.prove("no-list")
        self.assertNotIsInstance(caught.exception, ncnumerics.EngineFailed)
        self.assertIn("was built without --dump-list", str(caught.exception))

    def test_the_sentence_of_a_record_has_its_figures_when_it_passed_and_its_reasons_when_it_did_not(self):
        sentence = ncnumerics.figures_sentence(self.prove())
        self.assertRegex(sentence, r"^the read path has mean KL20 0\.0000\d and top-1 100\.0 % \(floor 0\.\d+\), the decode path has mean KL20 .*, over 81 counted rows of 3 prompts, the long prompt within$")
        os.environ["FAKE_NC_SHIFT_DECODE"] = "6"
        failed = self.prove("wrong")
        self.assertFalse(failed["passed"])
        self.assertEqual(ncnumerics.figures_sentence(failed), "; ".join(failed["why"]))
        self.assertTrue(ncnumerics.figures_sentence(failed).startswith("the decode path is degraded"))


class RunTest(NcBase):
    def test_every_run_is_one_start_with_every_prompt_on_both_paths_and_the_record_scores_every_position(self):
        record = self.full()
        calls = self.engine_calls()
        self.assertEqual(self.dump_dirs(), [self.nc_dir("starts", "run1"), self.nc_dir("starts", "run2")])
        long = self.long_row()
        self.assertEqual((long["name"], long["file"], len(long["ids"]), len(long["cont"])), ("long", "long64k.txt", 40, 24))
        rows = [(prompt, prompt_ids(index), continuation(index)) for index, prompt in enumerate(self.chosen())] + [("long", long["ids"], long["cont"])]
        expected = []
        for prompt, ids, cont in rows:  # the long prompt last: the engine writes the block taps of its first pass
            expected += [[prompt + "-read", ids + cont, None], [prompt + "-decode", ids, cont]]  # one pass gives every position of the continuation; then the continuation forced after the prompt
        for call in calls:
            given = start_options(call)
            self.assertEqual(call["items"], expected)
            self.assertEqual((given["--mtp"], given["--mtp-depth"], given["--mtp-adaptive"], given["--dump-list"]), ("1", "3", "0", os.path.join(given["--dump-taps"], "list.tsv")))
            self.assertFalse({"--ids", "--gen", "--dump-all", "--force"} & set(given))
        self.assertEqual(sorted(os.listdir(self.nc_dir("starts", "run1"))), sorted(["engine.log", "list.tsv", "start.json"] + [name for name, _, _ in expected]))  # the block taps are gone
        self.assertEqual(record["starts"], 2)
        self.assertEqual(record["figures"]["counted"], 81)  # 3 prompts of 28 positions of continuation, the first of each counted in no figure
        self.assertEqual((record["positions"]["counted"], record["positions"]["forced"], record["positions"]["first"], record["positions"]["of_prompts"]), (81, 0, 3, 3))
        for path in (READ, DECODE):
            self.assertEqual((record["figures"][path]["class"], record["figures"][path]["engine"]["flips"], record["figures"][path]["engine"]["n"]), ("within", 0, 81))
            self.assertLess(record["figures"][path]["engine"]["mean"], 1e-6)  # the fake engine is the reference
            self.assertGreater(record["figures"][path]["floor"]["mean"], 0.0)  # and the floor is a distance from it
        self.assertEqual(record["figures"]["spread"], {READ: {"mean_kl20": 0.0, "top1_pct": 100.0}, DECODE: {"mean_kl20": 0.0, "top1_pct": 100.0}})  # the fake engine repeats itself
        self.assertEqual((record["passed"], record["why"], record["trial"], record["version"]), (True, [], False, 5))
        self.assertEqual(read_json(self.nc_dir(ncnumerics.RECORD_FILE)), json.loads(json.dumps(record)))
        self.assertEqual(sorted(record), sorted(ncnumerics.RECORD_KEYS))

    def test_a_start_is_the_arms_launch_with_the_run_conditions(self):
        """The conditions of the engine (scripts/strata-nemochonk-patches/README.md): `HIP_VISIBLE_DEVICES=0`, the executable by absolute path, `--expert-profile off`, no server, the arm's own
        drafts, and the engine's `oom_score_adj` raised as the supervisor does for an engine."""
        record = self.full()
        for call in self.engine_calls():
            argv = call["argv"]
            self.assertEqual(call["hip"], "0")
            self.assertEqual(call["oom"], 1000)
            self.assertEqual(call["cwd"], self.nc_root)
            self.assertEqual(argv[argv.index("--expert-profile") + 1], "off")
            for flag in ("--serve", "--port", "--host", "--mmproj", "--slot-save-path"):
                self.assertNotIn(flag, argv)
            self.assertEqual((argv[argv.index("--model") + 1], argv[argv.index("--ctx") + 1], argv[argv.index("--kv") + 1], argv[argv.index("--cpu-threads") + 1],
                              argv[argv.index("--chunk") + 1]), (self.model, str(CONTEXT), "q4_0", "12", "1024"))
        self.assertTrue(os.path.isabs(record["binary"]["exe"]))
        self.assertEqual(record["binary"]["exe"], self.nc_exe)
        self.assertEqual(record["engine_argv"][0], self.nc_exe)
        self.assertEqual(record["engine_argv"][-6:], ["--mtp", "1", "--mtp-depth", "3", "--mtp-adaptive", "0"])
        for call in self.engine_calls():
            self.assertEqual(record["engine_argv"][1:] + ["--dump-taps"], call["argv"][:len(record["engine_argv"])])  # the record's command line is the start's, but for the list and its directory

    def test_the_words_of_the_arm_reach_the_start_and_the_record_says_which_windows_ran(self):
        """The arm of 2026-12-19 (`--elastic`, `--expert-heat`, `--mtp-min-p`) in the launcher's configuration: its words are the start's, its `--mtp-min-p` chooses the windows, and the long
        prompt is longer than the context that has its memory at the start."""
        words = ["--elastic", "1", "--kv-init", "300", "--expert-heat", "128", "--mtp-min-p", "0.3", "--draft-vocab", "/v/list.txt"]
        self.extra(*words)
        record = self.full()
        argv = record["engine_argv"]
        self.assertEqual(argv[argv.index("--elastic"):argv.index("--elastic") + len(words)], words)
        self.assertTrue(record["passed"], record["why"])
        self.assertEqual((record["windows"]["depth"], record["windows"]["adaptive"], record["windows"]["min_p"]), (3, False, 0.3))
        self.assertIn("the verify windows that the arm's own start makes (`--mtp-min-p 0.3`: drafts while the product of their probabilities is at least that, up to 3)", ncnumerics.record_line(record))
        self.assertIn("the verify windows that the arm's own start makes (`--mtp-min-p 0.3`", slurp(self.nc_dir(ncnumerics.REPORT_FILE)))
        self.assertEqual((record["long"]["tokens"], record["long"]["kv_init"]), (305, 300))
        self.assertIn("the memory of the context begins at 300 tokens (`--kv-init`) and grew", slurp(self.nc_dir(ncnumerics.REPORT_FILE)))
        self.assertEqual([(each["from"], each["to"]) for each in record["long"]["text_lp"]], [(0, 16), (16, 300), (300, 328)])  # before the attention chooses, with the first memory, and past it

    def full_with_depth(self, depth: int) -> dict:
        """A whole run of an arm whose start option `spec` (the depth of its drafts) is `depth`."""
        self.nc_plan(arm=self.arm_file(options={"max_context": CONTEXT, "spec": depth}))
        self.make_reference()
        return self.nc_run()

    def test_an_arm_with_no_drafts_decodes_with_none_and_the_record_says_so(self):
        record = self.full_with_depth(0)
        given = [start_options(call) for call in self.engine_calls()]
        self.assertEqual({each["--mtp"] for each in given}, {"0"})
        self.assertTrue(all("--mtp-depth" not in each for each in given))
        self.assertEqual(record["windows"], {"depth": 0, "adaptive": None, "min_p": None, "runs": [{"run": 1, "rows": 81, "behind_accepted_draft": 0, "first_of_window": 0},
                                                                                    {"run": 2, "rows": 81, "behind_accepted_draft": 0, "first_of_window": 0}]})
        self.assertTrue(record["passed"], record["why"])  # no drafts: no row behind an accepted draft is asked for
        self.assertIsNone(record["figures"][DECODE]["behind"])
        self.assertIn("one token a step, the arm has no drafts", ncnumerics.record_line(record))

    def test_the_arms_own_depth_is_the_decode_paths_and_its_windows_are_counted_in_the_record(self):
        record = self.full_with_depth(5)
        windows = record["windows"]
        self.assertEqual((windows["depth"], windows["adaptive"], [each["run"] for each in windows["runs"]]), (5, False, [1, 2]))
        for each in windows["runs"]:
            self.assertEqual(each["rows"], 81)  # the judged rows: three prompts of 28 positions, the first of each out
            self.assertGreater(each["behind_accepted_draft"], 10)  # rows that only a verify window computes, judged: at least `kl.window_rows_min` (10 in these tests)
            self.assertEqual(each["behind_accepted_draft"] + each["first_of_window"], 81)
        behind = record["figures"][DECODE]["behind"]
        self.assertEqual((behind["class"], [run["n"] for run in behind["engine"]["runs"]]), ("within", [each["behind_accepted_draft"] for each in windows["runs"]]))
        self.assertEqual(record["figures"][DECODE]["first"]["class"], "within")
        for call in self.engine_calls():
            self.assertEqual(start_options(call)["--mtp-depth"], "5")
        line = ncnumerics.record_line(record)
        self.assertIn("a fixed depth of 5 (`--mtp-adaptive 0`)", line)
        self.assertTrue(record["passed"], record["why"])

    def test_a_decode_path_in_which_no_draft_was_accepted_is_not_a_pass_that_claims_the_windows(self):
        """The brief's condition: the record must not claim that the verify windows ran when they did not, and `accepted` says how many did."""
        os.environ["FAKE_NC_NO_ACCEPT"] = "1"
        record = self.full()
        self.assertFalse(record["passed"])
        self.assertEqual([each["behind_accepted_draft"] for each in record["windows"]["runs"]], [0, 0])
        self.assertEqual(len(record["why"]), 1)
        self.assertEqual(record["why"][0], "the decode path had only 0 rows behind an accepted draft in run 1 and 0 in run 2, and at least 10 are needed in each run: the verify windows ran, and "
                                           "the rows that only a window computes were not compared enough")
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "That is not a failure of its figures alone"):
            ncnumerics.require(self.c, self.cfg, self.spec(), "si", record["made"], root=self.root)  # the user's words accept figures and nothing else

    def test_the_path_that_is_wrong_is_the_path_that_fails(self):
        """A kernel of the generating path that is wrong and one of the reading path are told apart: the shift is of one kind of item, and the record names that path."""
        os.environ["FAKE_NC_SHIFT_DECODE"] = "6"
        record = self.full()
        self.assertEqual(record["long"]["class"], "degraded")  # the engine repeats itself here, so its decode that is far from its own read on the long prompt is judged by the limits of an exact engine
        self.assertEqual((record["figures"][READ]["class"], record["figures"][DECODE]["class"], record["passed"]), ("within", "degraded", False))
        self.assertTrue(record["why"][0].startswith("the decode path is degraded: mean KL20 "), record["why"])
        self.assertTrue(record["why"][-1].startswith("the long prompt's decode path does not agree with the engine's own read"), record["why"])
        self.assertTrue(all("the read path" not in reason for reason in record["why"]), record["why"])  # the read path is not blamed
        self.assertTrue(ncnumerics._by_figures(record))
        shutil.rmtree(self.nc_dir())
        os.environ["FAKE_NC_SHIFT_DECODE"] = "0"
        os.environ["FAKE_NC_SHIFT_READ"] = "6"
        worse = self.full()
        self.assertEqual((worse["figures"][READ]["class"], worse["figures"][DECODE]["class"]), ("degraded", "within"))
        self.assertTrue(worse["why"][0].startswith("the read path is degraded: "))

    def test_an_engine_as_far_from_the_reference_as_its_floor_passes_and_a_much_further_one_does_not(self):
        """The reason of the second reference: a quantized cache is not exact. An engine that is `floor_shift` from the reference, as the floor is, passes where the exact limits (the mean
        KL20 at most 0.01) would not."""
        os.environ["FAKE_NC_SHIFT"] = "0.28"
        near = self.full(floor_shift=0.28)
        self.assertGreater(near["figures"][READ]["engine"]["mean"], rules.DEFAULTS["kl"]["zero_floor_kl_max"])  # the exact limit says no
        self.assertEqual((near["figures"][READ]["class"], near["figures"][DECODE]["class"], near["passed"]), ("within", "within", True))
        shutil.rmtree(self.nc_dir())
        os.environ["FAKE_NC_SHIFT"] = "6"
        far = self.full(floor_shift=0.28)
        self.assertFalse(far["passed"])

    def test_a_floor_that_is_the_reference_stops_the_job_before_any_start(self):
        """review I3: the check of the floor is of files that exist before the first start, so a `ref-kv.tsv` that is not a cache costs no load of the engine."""
        self.nc_plan()
        self.make_reference(floor_shift=0.0)
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the floor is exactly the reference"):
            self.nc_run()
        self.assertEqual(self.engine_calls(), [])

    def test_a_floor_that_lacks_a_position_stops_the_job_before_any_start(self):
        """review M1: no traceback after the starts."""
        self.nc_plan()
        self.make_reference()
        lines = slurp(self.nc_dir(ncnumerics.SECOND_FILE)).splitlines(True)
        with open(self.nc_dir(ncnumerics.SECOND_FILE), "w", encoding="utf-8") as stream:
            stream.write("".join(lines[:30] + lines[31:]))
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the floor's rows of .* are not the positions"):
            self.nc_run()
        self.assertEqual(self.engine_calls(), [])

    def test_the_engines_spread_from_run_to_run_is_in_the_record(self):
        """review2-measure I1: the engine does not repeat itself; the record has its distance from itself beside its distance from the reference."""
        os.environ["FAKE_NC_NOISE"] = "0.3"
        record = self.full(floor_shift=0.25)
        for path in (READ, DECODE):
            self.assertGreater(record["figures"]["spread"][path]["mean_kl20"], 0.0)
            self.assertLess(record["figures"]["spread"][path]["top1_pct"], 100.0)
            runs = record["figures"][path]["engine"]["runs"]
            self.assertEqual(len(runs), 2)
            self.assertNotEqual(runs[0]["mean"], runs[1]["mean"])
            self.assertAlmostEqual(record["figures"][path]["engine"]["mean"], (runs[0]["mean"] + runs[1]["mean"]) / 2, places=12)
        self.assertIn("the engine against itself from run to run: mean KL20", ncnumerics.record_line(record))

    def test_the_ram_is_judged_before_each_start_by_the_matrix_and_a_start_that_leaves_less_than_its_floor_stops_the_run(self):
        self.nc_plan()
        self.make_reference()
        self.nc_run()
        self.assertEqual(self.plans, [False, False] + [True] * 2)  # the plan's launch, the job's launch without the memory, then each start with it
        shutil.rmtree(self.nc_dir("starts"))
        os.unlink(self.calls_file)
        self.plans.clear()
        self.ram_short = True
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the arm cannot be started: strata-nemochonk cannot run .*at least 5 GiB must be left"):
            self.nc_run()
        self.assertEqual(self.engine_calls(), [])  # no engine was started
        self.assertEqual(self.plans, [False, True])

    def test_the_gpu_hold_is_one_and_the_reservation_is_asked_between_the_starts(self):
        asked = []
        real = launcher.check_held

        def check(rid):
            asked.append(len(self.engine_calls()))
            if len(asked) == 2:  # before the second start
                raise launcher.LauncherError(409, "reservation_lost", "the launcher dropped the reservation")
            return real(rid)

        self.nc_plan()
        self.make_reference()
        with mock.patch.object(launcher, "check_held", check), self.assertRaisesRegex(launcher.LauncherError, "reservation_lost"):
            self.nc_run()
        self.assertEqual(asked, [0, 1])  # before every start, whatever the starts made so far
        self.assertEqual(len(self.engine_calls()), 1)  # the second start was never made, and the dumps of the first are kept
        self.assertEqual(self.sidecars(), [1])
        self.nc_run()  # go on from the files
        self.assertEqual((self.dump_dirs(), self.sidecars()), ([self.nc_dir("starts", "run1"), self.nc_dir("starts", "run2")], [1, 2]))

    def sidecars(self) -> list:
        """The runs that a sidecar vouches for."""
        return [run for run in (1, 2) if os.path.exists(self.nc_dir("starts", "run%d" % run, ncnumerics.SIDE_FILE))]

    def test_a_run_whose_item_fails_is_made_again_whole_and_the_run_before_it_is_kept(self):
        """The engine stops at the first item that fails: the dumps of the items before it are there, and nothing vouches for them."""
        self.nc_plan()
        self.make_reference()
        real = ncnumerics.Check.start

        def start(check, run, rid, position):
            if run == 2:
                os.environ["FAKE_NC_FAIL_ITEM"] = "code-decode"
            return real(check, run, rid, position)

        with mock.patch.object(ncnumerics.Check, "start", start), self.assertRaisesRegex(ncnumerics.NcNumericsError, "the engine exited with code 1: .*run2/engine.log .*--dump-list code-decode: context overflow"):
            self.nc_run()
        del os.environ["FAKE_NC_FAIL_ITEM"]
        self.assertEqual(self.sidecars(), [1])
        self.assertTrue(os.path.exists(self.nc_dir("starts", "run2", "quick-read", "all_top64.bin")))
        with open(self.nc_dir("starts", "run2", "left"), "w", encoding="utf-8") as stream:
            stream.write("of the run that was cut")
        self.nc_run()
        self.assertEqual(self.dump_dirs(), [self.nc_dir("starts", run) for run in ("run1", "run2", "run2")])
        self.assertEqual([len(call["items"]) for call in self.engine_calls()], [8, 8, 8])
        self.assertFalse(os.path.exists(self.nc_dir("starts", "run2", "left")))

    def test_the_card_is_waited_for_before_each_start(self):
        self.nc_plan()
        self.make_reference()
        waited = []
        with mock.patch.object(series, "wait_for_card", side_effect=lambda root, note: waited.append(len(self.engine_calls()))):
            self.nc_run()
        self.assertEqual(waited, [0, 1])

    def test_a_start_that_fails_stops_the_run_with_what_the_engine_said_and_nothing_of_it_is_left(self):
        self.nc_plan()
        self.make_reference()
        os.environ["FAKE_NC_FAIL"] = "3"
        with self.assertRaisesRegex(ncnumerics.EngineFailed, "the engine exited with code 3: .*engine.log \\(.*ERROR loading engine: out of memory\\)"):
            self.nc_run()
        self.assertEqual(len(self.engine_calls()), 1)
        for call in self.engine_calls():
            self.assertFalse(group_members(call["pgid"]))
        self.assertFalse(os.path.exists(self.nc_dir(ncnumerics.RECORD_FILE)))
        self.assertEqual(self.sidecars(), [])  # no sidecar: no dump to reuse
        del os.environ["FAKE_NC_FAIL"]
        self.assertEqual(self.nc_run()["starts"], 2)

    def test_a_dump_of_the_wrong_size_is_an_error_and_has_no_sidecar(self):
        """review focus: a dump cut short (the engine killed while writing) is refused by the reader, with both sizes, and the start leaves no sidecar for it."""
        self.nc_plan()
        self.make_reference()
        os.environ["FAKE_NC_SHORT"] = "100"
        with self.assertRaisesRegex(ncnumerics.EngineFailed, "all_top64.bin holds 17308 bytes: 34 positions of 512 bytes are 17408 bytes"):
            self.nc_run()
        self.assertEqual(self.sidecars(), [])

    def test_a_forced_decode_that_took_other_tokens_than_the_forced_ones_is_an_error(self):
        self.nc_plan()
        self.make_reference()
        os.environ["FAKE_NC_WRONG_TOKEN"] = "1"
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the engine took 28 tokens for the 28 forced ones, or others than them: the forced decode did not follow the continuation"):
            self.nc_run()
        self.assertEqual((len(self.engine_calls()), self.sidecars()), (1, []))

    def test_a_dump_of_another_vocabulary_than_the_models_is_an_error(self):
        self.nc_plan()
        self.make_reference()
        os.environ["FAKE_NC_VOCAB"] = "70"
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "names a vocabulary of 70 tokens, and the model's is 64: it is not a dump of this model"):
            self.nc_run()

    def test_nothing_of_the_engine_is_left_when_a_start_never_ends(self):
        self.nc_plan()
        self.make_reference()
        pids = os.path.join(self.work, "nc-pids.json")
        os.environ.update(FAKE_NC_HANG="1", FAKE_NC_PIDS=pids)
        self.patch(ncnumerics, "START_TIMEOUT_S", 1.0)
        real_wait = subprocess.Popen.wait

        def wait(proc, timeout=None):
            if proc.args and proc.args[0] == self.nc_exe and "--dump-list" in proc.args:  # a start: its second begins once its child is there too
                self.assertTrue(fast.until(lambda: os.path.exists(pids)))
            return real_wait(proc, timeout)

        with mock.patch.object(subprocess.Popen, "wait", wait), self.assertRaisesRegex(ncnumerics.NcNumericsError, "the engine did not finish in 1 s"):
            self.nc_run()
        found = read_json(pids)
        self.assertFalse(group_members(found["pgid"]))  # neither the engine nor its child
        self.assertEqual(len(self.engine_calls()), 1)

    def test_nothing_of_the_engine_is_left_when_the_run_is_interrupted(self):
        """Ctrl-C, or the SIGTERM that unwinds the job as a SystemExit (`jobs.sigterm_unwinds`), is raised in the main thread while the engine runs."""
        self.nc_plan()
        self.make_reference()
        pids = os.path.join(self.work, "nc-pids.json")
        os.environ.update(FAKE_NC_HANG="1", FAKE_NC_PIDS=pids)
        real_wait = subprocess.Popen.wait

        def wait(proc, timeout=None):
            if proc.args and proc.args[0] == self.nc_exe and "--dump-list" in proc.args:  # a start, not the `--help` that the job reads first
                self.assertTrue(fast.until(lambda: os.path.exists(pids)))
                raise KeyboardInterrupt
            return real_wait(proc, timeout)

        with mock.patch.object(subprocess.Popen, "wait", wait), self.assertRaises(KeyboardInterrupt):
            self.nc_run()
        found = read_json(pids)
        self.assertFalse(group_members(found["pgid"]))

    def test_the_memory_guard_of_the_rules_watches_each_start(self):
        guards = []
        real = gate.Guard

        class Watching(real):
            def __init__(self, *args, **kwargs):
                guards.append((args, kwargs))
                super().__init__(*args, **kwargs)

        self.nc_plan()
        self.make_reference()
        with mock.patch.object(gate, "Guard", Watching):
            self.nc_run()
        self.assertEqual(len(guards), 2)
        for args, kwargs in guards:
            self.assertEqual((kwargs["mem_min_gib"], kwargs["swap_in_max_mib_s"], kwargs["swap_in_window_s"], kwargs["swap_in_mem_gib"]), (3.0, 256, 15, 6.0))
            self.assertEqual(args[1], self.root)

    def test_the_options_of_the_plan_must_be_the_ones_of_the_configuration_now(self):
        self.nc_plan()
        self.make_reference()
        self.cfg["strata_nemochonk"]["cpu_threads"] = 8  # the user changed the launcher's configuration after the plan
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the options of the arm are not the plan's any more \\(cpu_threads was 12 and is 8\\)"):
            self.nc_run()
        self.assertEqual(self.engine_calls(), [])

    def test_the_kv_type_of_the_plan_must_be_the_one_the_matrix_chooses_now(self):
        self.nc_plan()
        self.make_reference()
        self.row_config["kv"] = "q8_0"
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the K/V cache type of the arm's start is not the plan's any more \\(q8_0 was q4_0\\)"):
            self.nc_run()
        self.assertEqual(self.engine_calls(), [])

    def test_the_model_files_must_be_as_the_campaign_recorded_them(self):
        self.nc_plan()
        self.make_reference()
        with open(self.model, "ab") as stream:
            stream.write(b"\0")
        with self.assertRaisesRegex(ncnumerics.ERRORS, "changed since intake"):
            self.nc_run()

    def test_the_model_that_drives_the_job_is_refused_inside_the_hold_so_that_its_engine_is_not_stopped(self):
        self.nc_plan()
        self.make_reference()
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}), self.assertRaisesRegex(ncnumerics.ERRORS, "model|drives"):
            self.nc_run()
        self.assertEqual(self.engine_calls(), [])

    def test_a_position_that_the_reference_forces_is_kept_out_of_every_figure_and_the_run_is_the_same_two_starts(self):
        """The reference forces positions (on Mistral 5 Nano 1,100 of 3,072): they are in the dumps, as every position is, and in no figure. The starts are made of the ids and not of the
        positions, so they cost the same."""
        forced = self.forced_run("quick", 5, 9) | self.forced_run("code", 20, 22)
        record = self.full(forced=forced)
        self.assertEqual((record["starts"], len(self.engine_calls()), record["figures"]["counted"], record["positions"]["forced"]), (2, 2, 73, 8))
        self.assertEqual(record["figures"][READ]["engine"]["n"], 73)
        self.assertEqual(sum(row["counted"] for row in record["rows"] if row["path"] == DECODE), 73)
        self.assertTrue(record["passed"], record["why"])

    def test_a_record_with_too_few_counted_rows_does_not_pass_and_says_why(self):
        record = self.full(forced=self.forced_run("quick", 1, 27) | self.forced_run("code", 1, 27) | self.forced_run("u2_01", 1, 11))
        self.assertFalse(record["passed"])
        self.assertEqual((record["figures"]["counted"], record["positions"]["forced"]), (16, 65))
        self.assertEqual(record["why"][0], "16 counted rows on each path, at least 20 are needed (the reference forces 65 of the positions of the continuations of 3 prompts)")
        self.assertEqual(len(record["why"]), 2)  # and 9 of the 16 rows are behind an accepted draft, of the 10 that each run needs (`kl.window_rows_min` of these tests)
        self.assertIn("the decode path had only 9 rows behind an accepted draft in run 1", record["why"][1])
        self.assertFalse(ncnumerics._by_figures(record))

    def test_nothing_is_judged_when_the_reference_forces_every_position(self):
        every = set().union(*(self.forced_run(prompt, 0, 27) for prompt in ("quick", "code", "u2_01")))
        record = self.full(forced=every)
        self.assertEqual((record["passed"], record["figures"], record["rows"], record["worst"]), (False, None, [], []))
        self.assertEqual(record["why"][0], "no row is counted: the reference forces every position of every prompt")
        self.assertIn("**NOT PASSED.**", slurp(self.nc_dir(ncnumerics.REPORT_FILE)))

    def test_an_ids_file_that_lacks_a_prompt_of_the_plan_is_refused_before_any_start(self):
        """review M4: with 11 of the 12 lines the record had 1,801 counted rows, no reason, and `prompts` still named 12."""
        self.nc_plan()
        self.make_reference()
        lines = slurp(self.nc_dir(numerics.IDS_FILE)).splitlines(True)
        with open(self.nc_dir(numerics.IDS_FILE), "w", encoding="utf-8") as stream:
            stream.write("".join(lines[:2]))
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "ids.jsonl does not hold the prompts of the plan \\(quick.txt, code.txt, u2_01.txt\\): delete it"):
            self.nc_run()
        self.assertEqual(self.engine_calls(), [])

    def test_a_thought_that_never_closed_has_no_answer_scored_and_the_record_says_so(self):
        """review M6: the texts said that an answer is scored when every row was thought."""
        record = self.full(closed=False)
        self.assertEqual((record["positions"]["unfinished"], record["positions"]["closed_here"]), (self.chosen(), []))
        self.assertEqual(sorted(record["figures"][READ]["engine"]["by_part"]), ["thought"])
        self.assertIn("3 of the 3 thoughts never closed (quick, code, u2_01): their answer is not scored, and every row is thought.", slurp(self.nc_dir(ncnumerics.REPORT_FILE)))
        record["positions"].update(unfinished=["quick", "code"], unanswered=["u2_01"])
        self.assertIn("2 of the 3 thoughts never closed (quick, code): their answer is not scored, and every row is thought.", ncnumerics.markdown(record))  # nothing follows the third one's marker
        record["positions"]["unanswered"] = []
        self.assertIn("2 of the 3 thoughts never closed (quick, code): their answer is not scored, and the rows after a thought that closed are answer.", ncnumerics.markdown(record))
        closed = self.full(name="closed")
        self.assertEqual(closed["positions"]["unfinished"], [])
        self.assertEqual(sorted(closed["figures"][READ]["engine"]["by_part"]), ["answer", "thought"])
        self.assertNotRegex(slurp(self.nc_dir(ncnumerics.REPORT_FILE, name="closed")), "never closed|closed by the tool|no answer")

    def test_the_report_is_written_beside_the_record(self):
        self.full()
        text = slurp(self.nc_dir(ncnumerics.REPORT_FILE))
        self.assertIn("**PASSED.**", text)
        self.assertIn("81 counted rows on each path (the rows that the reference does not force; the reference forces 0 positions and 3 first positions are in no figure); every item in two runs, each a start of the engine.", text)
        self.assertIn("What KL20 does not see", text)
        self.assertIn("| read | ", text)
        self.assertIn("| behind an accepted draft (judged) | ", text)
        self.assertIn("| first of a window | ", text)
        self.assertIn("| read | ", text)
        self.assertIn("| decode | ", text)
        self.assertIn("| quick | read | 27 |", text)
        self.assertIn("| quick | decode | 27 |", text)
        self.assertIn("the arm's drafts at a fixed depth of 3 (`--mtp-adaptive 0`), at least 10 judged rows behind an accepted draft in each run; run 1: 81 judged rows, ", text)
        self.assertIn("The 10 worst rows of each path", text)
        self.assertIn("floor `ref-kv.tsv` at the K/V cache type q4_0", text)

    def test_the_job_prints_the_report_and_exits_by_the_verdict(self):
        self.nc_plan()
        self.make_reference()
        code, out, err = self.cli("ncnumerics-run", "t1", "--root", self.root)
        self.assertEqual((code, err), (0, ""), err)
        self.assertIn("**PASSED.**", out)
        self.assertIn("file: %s" % self.nc_dir(ncnumerics.RECORD_FILE), out)
        self.assertIn("next: scripts/overgear decide t1 numerics", out)
        shutil.rmtree(self.nc_dir("starts"))
        os.environ["FAKE_NC_SHIFT"] = "12"
        code, out, err = self.cli("ncnumerics-run", "t1", "--root", self.root)
        self.assertEqual(code, numerics.NOT_PASSED_CODE)
        self.assertIn("**NOT PASSED.**", out)
        self.assertNotIn("next:", out)


# ------------------------------------------------------------------ the long prompt

class LongTest(NcBase):
    """The long prompt: no reference reads it, so the engine's decode rows are compared with its own read rows of the same positions, with a limit made of the same figure on the short ones."""

    def test_the_ids_are_the_first_tokens_of_a_text_of_the_repository_and_the_same_at_every_plan(self):
        with open(os.path.join(ncnumerics.workloads.PROMPT_DIR, "long64k.txt"), encoding="utf-8") as stream:
            text = [100 + ord(char) % 50 for char in stream.read(64)]
        with mock.patch.object(ncnumerics.gguf, "read_file", return_value=mock.Mock(metadata={"tokenizer.ggml.bos_token_id": 1})):
            found = ncnumerics.make_long(self.cfg, self.model, 40)
        self.assertEqual(found, {"name": "long", "file": "long64k.txt", "ids": [1] + text[:39], "cont": text[39:63]})  # the beginning-of-text token of the header, then the text
        self.nc_plan()
        self.nc_plan(name="two")
        self.assertEqual(self.long_row(), self.long_row("two"))

    def test_a_text_that_is_too_short_and_a_tokenizer_that_fails_are_refused_at_the_plan(self):
        self.extra("--elastic", "1", "--kv-init", "1990")
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, r"long64k.txt is 2000 tokens and the arm's start needs 1995 of them \(more than its --kv-init\) and 24 more to force"):
            self.nc_plan()
        self.extra()
        with open(os.path.join(self.nc_root, "terminal", "tools", "strata_tokenizer.py"), "w", encoding="utf-8") as stream:
            stream.write("import a_module_that_is_not_there\n")
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "the long prompt cannot be made: the tokenizer of the engine's checkout .*strata_tokenizer.py, run by .* failed: ModuleNotFoundError: .*a_module"):
            self.nc_plan()
        self.assertEqual((self.submitted, os.path.exists(self.nc_dir())), ([], False))

    def test_an_engine_whose_two_paths_agree_on_the_long_prompt_passes_and_the_record_says_what_that_is(self):
        os.environ["FAKE_NC_NOISE"] = "0.05"
        record = self.full()
        long = record["long"]
        self.assertTrue(record["passed"], record["why"])
        self.assertEqual((long["class"], long["repeat_class"], long["counted"], long["tokens"], long["forced_tokens"], long["kv_init"]), ("within", "within", 23, 40, 24, None))  # every forced position but the first
        self.assertEqual(long["check"], "the decode path against the engine's own read path: consistency, not a reference")
        self.assertGreater(long["engine"]["mean"], 0.0)
        self.assertLessEqual(long["engine"]["mean"], long["limit"]["mean"])
        self.assertEqual(len(long["behind_accepted_draft"]), 2)
        self.assertGreater(min(long["repeat"][path]["mean"] for path in (READ, DECODE)), 0.0)
        self.assertEqual(sorted(long["repeat"]), ["decode", "read", "worst"])
        self.assertNotIn("worst_short", long)  # the limit is not taken from the short prompts' figure between the paths
        text = slurp(self.nc_dir(ncnumerics.REPORT_FILE))
        self.assertIn("**The long prompt** (the first 40 tokens of `long64k.txt`, then 24 forced; the whole context has its memory from the start)", text)
        self.assertIn("so this is a consistency check and not a reference", text)
        line = ncnumerics.record_line(record)
        self.assertIn("a prompt of 40 tokens, which no reference reads, its decode path against the engine's own read of the same positions (a consistency check): mean KL20 ", line)

    def repeats(self, prompt: str, first: int, cont: list, rows: int) -> dict:
        """The two paths' run 2 against run 1 over the positions 1 to `rows` of the continuation of `prompt` (as `judge_long` reads them, with no row forced): `kl.summary` of each."""
        found = {}
        for path in (READ, DECODE):
            dumps = []
            for run in ("run1", "run2"):
                if path == READ:
                    shown = ncnumerics.read_all(self.nc_dir("starts", run, prompt + "-read"))
                    dumps.append([ncnumerics.aim(shown[first + k], first + k, cont[k]) for k in range(1, rows)])
                else:
                    shown = ncnumerics.read_decode(self.nc_dir("starts", run, prompt + "-decode"))["rows"]
                    dumps.append([ncnumerics.aim(shown[k], first + k, cont[k]) for k in range(1, rows)])
            found[path] = kl.summary(kl.positions({prompt: dumps[0]}, {prompt: dumps[1]}, {prompt: first + 1}, 1.0))
        return found

    def test_the_limit_is_the_engines_own_repetition_on_the_long_prompt_and_the_worst_short_prompts_bounds_that(self):
        os.environ["FAKE_NC_NOISE"] = "0.3"
        record = self.full()
        short = [self.repeats(prompt, len(prompt_ids(index)) - 1, continuation(index), 28) for index, prompt in enumerate(self.chosen())]
        long = self.long_row()
        again = self.repeats("long", len(long["ids"]) - 1, long["cont"], 24)
        found = record["long"]
        for path in (READ, DECODE):
            for key in ("mean", "p95", "top1", "flips"):
                self.assertAlmostEqual(found["repeat"][path][key], again[path][key], places=12)
        worst = found["repeat"]["worst"]  # the worse of the two paths, by each figure
        for key, choose in (("mean", max), ("p95", max), ("top1", min), ("flips", max)):
            self.assertAlmostEqual(worst[key], choose(again[path][key] for path in (READ, DECODE)), places=12)
        self.assertEqual(found["limit"], {"mean": 2 * worst["mean"], "p95": 2 * worst["p95"], "top1": worst["top1"] - 2.0, "flips": 2 * max(1, worst["flips"])})
        most = {key: max(each[path][key] for each in short for path in (READ, DECODE)) for key in ("mean", "p95")}  # every short prompt, both paths
        self.assertEqual(found["short_repeat"], {key: most[key] for key in ("mean", "p95")})
        self.assertEqual(found["repeat_limit"], {"mean": 2 * most["mean"], "p95": 2 * most["p95"]})

    def test_a_decode_that_goes_wrong_past_the_length_of_the_short_prompts_fails_by_that_figure_alone(self):
        """What the 12 prompts cannot see: the kernels of a long context, and the memory that the context takes from the experts."""
        os.environ.update(FAKE_NC_NOISE="0.05", FAKE_NC_SHIFT_LONG="6")
        record = self.full()
        self.assertEqual((record["figures"][READ]["class"], record["figures"][DECODE]["class"], record["long"]["class"], record["long"]["repeat_class"], record["passed"]),
                         ("within", "within", "degraded", "within", False))
        self.assertEqual(len(record["why"]), 1)
        self.assertRegex(record["why"][0], r"^the long prompt's decode path does not agree with the engine's own read of the same positions: mean KL20 \d.*degraded, where the limits are mean KL20 and p95 at "
                                           r"most 2 times the engine's own run-to-run on the same rows \(\d.*the worse of the two paths\), top-1 at most 2 points under its .* %, at most \d+ flips$")
        self.assertTrue(ncnumerics._by_figures(record))  # a figure, which the user may accept on his words
        self.assertEqual([check["check"] for check in ncnumerics.checks(record) if check["failed"]], ["long prompt's decode path against the engine's own read path"])

    def test_an_engine_that_repeats_itself_far_worse_on_the_long_prompt_than_on_the_short_ones_does_not_pass_by_a_sentence_of_its_own(self):
        """A repetition that is itself far would stretch the limit of the figure and hide a path that is wrong: it is bounded by the short prompts' own."""
        os.environ.update(FAKE_NC_NOISE="0.05", FAKE_NC_NOISE_LONG="1.0")  # 1.0 and not 0.5 or 3.0: with 23 rows one row is 4.3 points of top-1, and those two seeds put the top-1 between the paths under its limit
        record = self.full()
        long = record["long"]
        self.assertEqual((long["class"], long["repeat_class"], record["passed"]), ("within", "far", False))  # the two paths agree as far as the engine does with itself
        self.assertGreater(long["repeat"]["worst"]["mean"], long["repeat_limit"]["mean"])
        self.assertEqual(len(record["why"]), 1)
        self.assertRegex(record["why"][0], r"^the long prompt's two runs of the engine are far from each other: mean KL20 \d\.\d+, p95 \d\.\d+ on the worse of the two paths \(top-1 [\d.]+ %, \d+ confident flips\), "
                                           r"where the limits are mean KL20 and p95 at most 2 times the worst short prompt's run-to-run \(\d\.\d+, \d\.\d+\)$")
        self.assertTrue(ncnumerics._by_figures(record))
        self.assertEqual([check["check"] for check in ncnumerics.checks(record) if check["failed"]], ["long prompt's two runs against each other"])
        self.assertIn("far", "\n".join(ncnumerics._long_lines(record)))

    def test_a_wrong_decode_is_judged_whatever_the_repetition_is(self):
        os.environ.update(FAKE_NC_NOISE="0.05", FAKE_NC_NOISE_LONG="1.0", FAKE_NC_SHIFT_LONG="40")
        record = self.full()
        self.assertEqual((record["long"]["class"], record["long"]["repeat_class"], len(record["why"])), ("degraded", "far", 2))
        self.assertRegex(record["why"][0], "^the long prompt's decode path does not agree")
        self.assertRegex(record["why"][1], "^the long prompt's two runs of the engine are far from each other")

    # The figures of the first real run (2026-12-20, `engine-numerics-plan7`: Mistral 5 Nano, q4_0 K/V cache, 34,500 tokens past `--kv-init` 32,768, 99 judged rows).
    REAL_ENGINE = {"mean": 0.004388589959164366, "p95": 0.018206960765474955, "top1": 86.36363636363636, "flips": 0}
    REAL_REPEAT = {READ: {"mean": 0.003945250974447673, "p95": 0.01744972934330374, "top1": 84.84848484848484, "flips": 0},
                   DECODE: {"mean": 0.004009883584837015, "p95": 0.014015429100853575, "top1": 82.82828282828282, "flips": 0}}
    REAL_SHORT = {"mean": 0.01007978251914619, "p95": 0.03802354630961224}  # the worst of the 12 short prompts' run-to-run on both paths

    def verdict(self, engine: dict | None = None, repeat: dict | None = None, short: dict | None = None) -> dict:
        return ncnumerics.long_verdict(engine or self.REAL_ENGINE, repeat or self.REAL_REPEAT, short or self.REAL_SHORT, rules.DEFAULTS["kl"])

    def test_the_first_real_run_agrees_with_itself_as_the_engine_does_and_the_limit_taken_from_the_short_prompts_did_not_know_that(self):
        """86.4 % top-1 between the paths against 84.8 and 82.8 % from run to run on the same 99 rows (44 of them have less than 0.1 nats between their two likeliest tokens): the old limit
        was the worst short prompt's figure between the paths (mean KL20 0.00939, p95 0.03862, top-1 94.7 %), where 5 % of the rows are near ties."""
        found = self.verdict()
        self.assertEqual((found["class"], found["repeat_class"]), ("within", "within"))
        self.assertEqual(found["repeat"]["worst"], {"mean": 0.004009883584837015, "p95": 0.01744972934330374, "top1": 82.82828282828282, "flips": 0})
        self.assertAlmostEqual(found["limit"]["mean"], 0.00801976716967403, places=12)
        self.assertAlmostEqual(found["limit"]["top1"], 80.82828282828282, places=9)
        self.assertEqual(found["limit"]["flips"], 2)
        old = {"mean": 0.009389751462976267, "p95": 0.038618782353574146, "top1": 94.69696969696969}
        self.assertEqual(kl.floor_class(self.REAL_ENGINE, old, rules.DEFAULTS["kl"]), "degraded")

    def test_a_path_that_is_wrong_is_far_from_the_repetition_and_not_within(self):
        for mean, top1, word in ((0.0100, 86.0, "worse"), (0.0250, 86.0, "degraded"), (0.0044, 79.0, "worse"), (0.0044, 70.0, "degraded")):
            with self.subTest(mean=mean, top1=top1):
                found = self.verdict(engine={**self.REAL_ENGINE, "mean": mean, "top1": top1})
                self.assertEqual((found["class"], found["repeat_class"]), (word, "within"))
        found = self.verdict(engine={**self.REAL_ENGINE, "p95": 0.04})  # a tail that the mean does not show
        self.assertEqual(found["class"], "worse")

    def test_a_repetition_that_is_far_is_bounded_by_the_short_prompts_and_does_not_widen_the_limit_of_the_figure_without_a_word(self):
        wide = {READ: {**self.REAL_REPEAT[READ], "mean": 0.0250}, DECODE: self.REAL_REPEAT[DECODE]}
        found = self.verdict(engine={**self.REAL_ENGINE, "mean": 0.030}, repeat=wide)
        self.assertEqual((found["class"], found["repeat_class"]), ("within", "far"))  # 0.030 is under twice the repetition: it is the repetition that fails
        self.assertEqual(found["repeat_limit"], {"mean": 2 * self.REAL_SHORT["mean"], "p95": 2 * self.REAL_SHORT["p95"]})
        tail = {READ: {**self.REAL_REPEAT[READ], "p95": 0.08}, DECODE: self.REAL_REPEAT[DECODE]}  # the mean is within, the p95 is not
        self.assertEqual(self.verdict(repeat=tail)["repeat_class"], "far")
        exact = {READ: {**self.REAL_REPEAT[READ], "mean": 2 * self.REAL_SHORT["mean"], "p95": 2 * self.REAL_SHORT["p95"]}, DECODE: self.REAL_REPEAT[DECODE]}
        self.assertEqual(self.verdict(repeat=exact)["repeat_class"], "within")  # at most, not under

    def test_flips_are_judged_by_the_repetitions_with_a_worst_of_zero_taken_as_one(self):
        for flips, word in ((0, "within"), (2, "within"), (3, "worse")):
            with self.subTest(flips=flips):
                found = self.verdict(engine={**self.REAL_ENGINE, "flips": flips})
                self.assertEqual((found["limit"]["flips"], found["class"]), (2, word))
        three = {READ: {**self.REAL_REPEAT[READ], "flips": 3}, DECODE: self.REAL_REPEAT[DECODE]}
        for flips, word in ((6, "within"), (7, "worse")):
            with self.subTest(repeat_flips=3, flips=flips):
                found = self.verdict(engine={**self.REAL_ENGINE, "flips": flips}, repeat=three)
                self.assertEqual((found["limit"]["flips"], found["class"]), (6, word))

    def test_a_repetition_that_is_exactly_zero_is_judged_by_the_limits_of_an_exact_engine(self):
        zero = {path: {"mean": 0.0, "p95": 0.0, "top1": 100.0, "flips": 0} for path in (READ, DECODE)}
        found = self.verdict(engine={"mean": 0.004, "p95": 0.02, "top1": 98.0, "flips": 0}, repeat=zero)
        self.assertEqual((found["class"], found["limit"]), ("within", {"mean": 0.01, "p95": None, "top1": 97.0, "flips": 2}))
        self.assertEqual(self.verdict(engine={"mean": 0.004, "p95": 0.02, "top1": 90.0, "flips": 0}, repeat=zero)["class"], "degraded")
        self.assertEqual(self.verdict(engine={"mean": 0.0, "p95": 0.0, "top1": 100.0, "flips": 3}, repeat=zero)["class"], "worse")

    def test_flips_beyond_the_limit_are_not_within_and_an_engine_that_repeats_itself_is_judged_as_an_exact_one(self):
        record = self.full()
        self.assertEqual((record["long"]["repeat"]["worst"]["mean"], record["long"]["engine"]["mean"], record["long"]["class"], record["long"]["repeat_class"]), (0.0, 0.0, "within", "within"))
        self.assertIn("mean KL20 at most 0.01, top-1 at least 97 % and at most 2 flips: the engine's two runs are the same to the last bit on both paths", slurp(self.nc_dir(ncnumerics.REPORT_FILE)))
        prompts, long = ncnumerics.read_prompts(self.nc_dir(numerics.IDS_FILE)), self.long_row()
        dumps = {path: {run: {} for run in (1, 2)} for path in (READ, DECODE)}
        for row in prompts + [long]:
            first = len(row["ids"]) - 1
            for run in (1, 2):
                dumps[READ][run][row["name"]] = ncnumerics.read_all(self.nc_dir("starts", "run%d" % run, row["name"] + "-read"))
                dumps[DECODE][run][row["name"]] = {first + step: found for step, found in ncnumerics.read_decode(self.nc_dir("starts", "run%d" % run, row["name"] + "-decode"))["rows"].items()}
        accepted = {run: {"long": [0] * 24} for run in (1, 2)}
        judged = lambda: ncnumerics.judge_long(prompts, long, dumps, accepted, rules.DEFAULTS["kl"], None, {1: [-1.0] * 63, 2: [-2.0] * 63})  # noqa: E731
        self.assertEqual(judged()["text_lp"], [{"from": 0, "to": 16, "runs": [-1.0, -2.0]}, {"from": 16, "to": 63, "runs": [-1.0, -2.0]}])
        with mock.patch.object(kl, "floor_class", return_value="within"):  # whatever the mean says, three flips are more than two
            for flips, word in ((2, "within"), (3, "worse")):
                for step in range(1, flips + 1):
                    for run in (1, 2):  # in both runs the same, so that the engine repeats itself and the limit stays at 2
                        row = dumps[READ][run]["long"][39 + step]
                        last = list(row.top)[-1]
                        dumps[DECODE][run]["long"][39 + step] = ncnumerics._row(39 + step, [(last, -0.1)] + [(id_, -5.0 - k / 64) for k, id_ in enumerate(row.top) if id_ != last])
                with self.subTest(flips=flips):
                    self.assertEqual((judged()["engine"]["flips"], judged()["class"]), (flips, word))

    def test_a_long_prompt_with_no_row_to_compare_does_not_pass_and_no_words_accept_that(self):
        self.patch(ncnumerics, "FORCED_ABOVE", -1.0)  # every row of the engine's own read is forced, and so is every row of the reference
        record = self.full()
        self.assertEqual((record["long"]["class"], record["long"]["counted"]), (None, 0))
        self.assertEqual(record["why"][-1], "no row of the long prompt was compared: the engine's own read forces every position of its continuation, or of every short prompt's")
        self.assertFalse(ncnumerics._by_figures({**record, "why": record["why"][-1:]}))
        self.assertIn("- no row was compared", "\n".join(ncnumerics._long_lines(record)))


# ------------------------------------------------------------------ the dumps are reused only for the same start

class ReuseTest(NcBase):
    def setUp(self):
        super().setUp()
        self.nc_plan()
        self.make_reference()
        self.first = self.nc_run()
        self.assertEqual(len(self.engine_calls()), 2)

    def starts_again(self) -> int:
        before = len(self.engine_calls())
        self.nc_run()
        return len(self.engine_calls()) - before

    def test_a_run_of_the_same_engine_model_list_and_options_is_reused(self):
        self.assertEqual(self.starts_again(), 0)

    def test_a_rebuilt_engine_makes_every_start_again_and_the_record_names_the_engine_that_made_the_rows(self):
        """The finding of 2026-12-19 (review-measure I1 a): a rebuild between two runs reused every dump and the record named the new engine."""
        old = self.first["binary"]["sha256"]
        with open(self.nc_exe, "a", encoding="utf-8") as stream:
            stream.write("# another build\n")
        self.assertEqual(self.starts_again(), 2)
        record = read_json(self.nc_dir(ncnumerics.RECORD_FILE))
        self.assertNotEqual(record["binary"]["sha256"], old)
        self.assertEqual(record["binary"]["sha256"], ncnumerics.engine_identity(self.cfg))
        for sidecar in self.sidecars():
            self.assertEqual(sidecar["engine"], record["binary"]["sha256"])

    def test_a_changed_server_tree_makes_every_start_again(self):
        with open(os.path.join(self.nc_root, "terminal", "serve", "server.py"), "a", encoding="utf-8") as stream:
            stream.write("# changed\n")
        self.assertEqual(self.starts_again(), 2)

    def test_another_list_other_options_or_another_model_make_the_run_again_and_not_the_other_one(self):
        for run in ("run1", "run2"):
            sidecar = self.nc_dir("starts", run, ncnumerics.SIDE_FILE)
            for key, value in (("list_sha256", "0" * 64), ("options", {"kv_type": "bf16"}), ("model", []), ("engine", "x" * 64), ("vocabulary", 65), ("argv", ["x"]), ("run", 3)):
                with self.subTest(run=run, key=key):
                    doc = read_json(sidecar)
                    put_json(sidecar, {**doc, key: value})
                    self.assertEqual(self.starts_again(), 1)
                    self.assertEqual((self.dump_dirs()[-1], read_json(sidecar)[key]), (self.nc_dir("starts", run), doc[key]))

    def test_other_ids_or_other_forced_tokens_are_another_list(self):
        lists = set()
        for change in ({}, {"ids": [1, 2]}, {"cont": [3, 4]}, {"name": "other"}):
            row = {**self.long_row(), **change}
            lists.add(ncnumerics.list_text(ncnumerics.items([], row)))
        self.assertEqual(len(lists), 4)
        self.assertEqual(ncnumerics.list_text(ncnumerics.items([{"name": "a", "ids": [1, 2], "cont": [3]}], {"name": "long", "ids": [4], "cont": [5, 6]})),
                         "a-read\t1,2,3\na-decode\t1,2\t3\nlong-read\t4,5,6\nlong-decode\t4\t5,6\n")
        os.unlink(self.nc_dir(ncnumerics.LONG_FILE))  # it is made again, the same: no start
        self.assertEqual(self.starts_again(), 0)
        numerics._write_jsonl(self.nc_dir(ncnumerics.LONG_FILE), [{**self.long_row(), "cont": self.long_row()["cont"][:20]}])
        self.assertEqual(self.starts_again(), 2)

    def test_a_plan_made_before_a_key_of_the_rules_existed_has_the_keys_default(self):
        """The finding of review2-measure M1: the series and the duel freeze a plan's rules with `rules.fill` (a key added later is the default's) and `ncnumerics` validated them strictly,
        so a plan made before the next key could not be run again, and `ncnumerics-run` makes the record again at every run."""
        plan = read_json(self.nc_dir("PLAN.json"))
        del plan["rules"]["max_start_failures"]
        put_json(self.nc_dir("PLAN.json"), plan)
        self.assertEqual(self.starts_again(), 0)
        plan["rules"]["unknown_key"] = 1  # what `rules.validate` refuses is refused as before
        put_json(self.nc_dir("PLAN.json"), plan)
        with self.assertRaisesRegex(rules.RulesError, "unknown rules key unknown_key"):
            self.nc_run()

    def test_a_dump_made_with_another_command_line_than_the_start_has_now_is_not_reused(self):
        """The finding of review2-measure M2: the matrix adds its own `--chunk` and `--vram-reserve-gb` to the arm's options, and the dump's sidecar compared the options alone, so a
        change of the matrix's cost (`strata_nemochonk_chunk_tokens`) reused every dump of the other chunk."""
        with self.with_matrix(chunk=2048):
            self.assertEqual(self.starts_again(), 2)
        self.assertEqual({side["argv"][side["argv"].index("--chunk") + 1] for side in self.sidecars()}, {"2048"})
        with self.with_matrix(vram_reserve_mib=512):
            self.assertEqual(self.starts_again(), 2)
        self.assertEqual(self.starts_again(), 2)  # the matrix is as it was at the first run: every dump is another command line's
        self.assertEqual(self.starts_again(), 0)

    def test_a_start_whose_command_line_changed_since_the_run_began_is_refused_and_writes_no_sidecar(self):
        shutil.rmtree(self.nc_dir("starts"))
        before = len(self.engine_calls())
        with self.with_matrix(chunk=2048, only_memory=True), self.assertRaisesRegex(ncnumerics.NcNumericsError, r"the engine's command line is not the one the run began with \(only the run began "
                                                                                    r"with it has \[\"1024\"\], only this start has \[\"2048\"\]\): the matrix's plan changed meanwhile"):
            self.nc_run()
        self.assertEqual((len(self.engine_calls()), self.sidecars()), (before, []))

    def test_a_run_with_no_sidecar_a_sidecar_that_is_not_json_or_a_dump_that_is_gone_is_not_reused(self):
        os.unlink(self.nc_dir("starts", "run2", ncnumerics.SIDE_FILE))
        self.assertEqual(self.starts_again(), 1)
        with open(self.nc_dir("starts", "run1", ncnumerics.SIDE_FILE), "w", encoding="utf-8") as stream:
            stream.write("not json")
        self.assertEqual(self.starts_again(), 1)
        shutil.rmtree(self.nc_dir("starts", "run1", "code-decode"))
        self.assertEqual(self.starts_again(), 1)

    def test_a_dump_that_its_sidecar_vouches_for_and_that_is_cut_is_an_error_not_a_second_start(self):
        with open(self.nc_dir("starts", "run2", "quick-read", "all_top64.bin"), "r+b") as stream:
            stream.truncate(512)
        before = len(self.engine_calls())
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "all_top64.bin holds 512 bytes: 34 positions of 512 bytes are 17408 bytes"):
            self.nc_run()
        self.assertEqual(len(self.engine_calls()), before)

    def test_a_dump_that_a_power_loss_left_zeroed_under_its_sidecar_says_which_directory_to_delete(self):
        """review M2: the sidecar is synced and the engine's file is not, so a power loss can leave a good sidecar over a file of the right size and no content. The refusal named "the
        engine's computation failed" and no way out."""
        directory = self.nc_dir("starts", "run1")
        size = os.path.getsize(os.path.join(directory, "quick-decode", "decode_top64.bin"))
        with open(os.path.join(directory, "quick-decode", "decode_top64.bin"), "wb") as stream:
            stream.write(b"\0" * size)
        before = len(self.engine_calls())
        with self.assertRaises(ncnumerics.NcNumericsError) as caught:
            self.nc_run()
        said = str(caught.exception)
        self.assertIn("record 0 is not 64 distinct ids of the vocabulary with finite log-probabilities, largest first: the engine's computation failed, or the file is damaged", said)
        self.assertIn("The sidecar of %s vouches for this dump and the file is damaged" % directory, said)
        self.assertIn("delete that directory, and `scripts/overgear ncnumerics-run t1` makes that run again and no other", said)
        self.assertEqual(len(self.engine_calls()), before)
        shutil.rmtree(directory)
        self.assertEqual(self.starts_again(), 1)  # that run alone

    def test_the_sidecar_says_what_made_the_dumps(self):
        side = read_json(self.nc_dir("starts", "run2", ncnumerics.SIDE_FILE))
        self.assertEqual(sorted(side), ["argv", "engine", "list_sha256", "model", "options", "run", "seconds", "started", "vocabulary"])
        self.assertEqual((side["engine"], side["model"], side["options"], side["vocabulary"], side["run"], side["argv"]),
                         (self.first["binary"]["sha256"], self.c.state["invariants"]["files"], self.first["options"], VOCAB, 2, self.first["engine_argv"]))
        self.assertEqual(side["list_sha256"], hashlib.sha256(_file_bytes(self.nc_dir("starts", "run2", "list.tsv"))).hexdigest())

    def sidecars(self) -> list:
        return [read_json(os.path.join(root, ncnumerics.SIDE_FILE)) for root, _, files in os.walk(self.nc_dir("starts")) if ncnumerics.SIDE_FILE in files]


# ------------------------------------------------------------------ what `adopt` asks of the record

class RequireTest(NcBase):
    """`require`, called by `adopt` for an arm of this engine: a record that is a trial, of another model, of another engine, judged by other limits, made with other options than
    the adopted arm's, whose reference is not the files on the disk, or that did not pass, clears nothing."""

    TOP1_WORDS = WHY_DECODE

    def setUp(self):
        super().setUp()
        self.record = self.full()
        self.assertTrue(self.record["passed"])

    def require(self, spec=None, words=None, of=None) -> dict:
        return ncnumerics.require(self.c, self.cfg, spec or self.spec(), words, of, root=self.root)

    def rewrite(self, **changes) -> None:
        put_json(self.nc_dir(ncnumerics.RECORD_FILE), {**read_json(self.nc_dir(ncnumerics.RECORD_FILE)), **changes})

    def refused(self, pattern: str, spec=None, config=None, words=None, of=None) -> None:
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, pattern):
            ncnumerics.require(self.c, config or self.cfg, spec or self.spec(), words, of, root=self.root)

    def test_a_record_of_the_adopted_arm_and_the_engine_that_is_configured_is_what_adopt_asks_for(self):
        found = self.require()
        self.assertEqual(found, json.loads(json.dumps(self.record)))
        self.assertEqual(sorted(found), sorted(ncnumerics.RECORD_KEYS))
        self.assertTrue(self.record["figures"][READ]["floor"] is not None and self.record["reference"]["kv_type"] == "q4_0")

    def test_no_record_is_refused_with_the_command_that_makes_it(self):
        os.unlink(self.nc_dir(ncnumerics.RECORD_FILE))
        self.refused("strata-nemochonk has no numerics record .*Run `scripts/overgear ncnumerics t1 --arm <arm.json>`")

    def test_a_record_that_did_not_pass_is_refused_with_its_reasons(self):
        self.rewrite(passed=False, why=["the decode path is degraded: mean KL20 0.5"])
        self.refused("did not pass: the decode path is degraded: mean KL20 0.5")

    def test_a_trial_clears_nothing(self):
        """The finding of 2026-12-19 (review-measure I1 c): a trial of 2 prompts, or a limit changed with no reason, wrote `passed: true` that adopt accepted."""
        self.rewrite(trial=True, trial_reasons=["2 prompts, fewer than the 3 of the default"])
        self.refused("is a trial \\(2 prompts, fewer than the 3 of the default\\): it clears nothing; make it again for the arm that is adopted: `scripts/overgear ncnumerics t1 --arm <arm.json> --again \"<why>\"`")

    def test_a_trial_made_with_a_name_is_in_a_directory_that_adopt_does_not_read(self):
        shutil.rmtree(self.nc_dir())
        trial = self.full(name="smoke")
        self.assertTrue(trial["trial"] and trial["passed"])
        self.refused("strata-nemochonk has no numerics record")  # the phase's own directory has none

    def test_a_record_of_another_model_file_is_refused(self):
        self.rewrite(model=[{**self.record["model"][0], "sha256": "f" * 64}])
        self.refused("judged another model file than the campaign's")

    def test_a_record_of_another_engine_is_refused(self):
        with open(os.path.join(self.nc_root, "terminal", "serve", "server.py"), "a", encoding="utf-8") as stream:
            stream.write("# changed\n")
        self.refused("judged another engine \\(the executable or the tree of the Python server has changed since\\)")
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "no strata_nemochonk section"):
            ncnumerics.engine_identity({})

    def test_a_record_judged_by_other_limits_or_rules_is_refused(self):
        relaxed = {**self.record["limits"], "kl20_mean_max": 0.5}
        self.rewrite(limits=relaxed)
        self.refused("judged by other limits or rules than the rules' own \\(kl20_mean_max was 0.5 and is 0.01\\)")
        self.rewrite(limits=self.record["limits"], rules={**self.record["rules"], "kl.zero_floor_top1_min_pct": 50.0})
        self.refused("kl.zero_floor_top1_min_pct was 50.0 and is 97.0")
        self.rewrite(limits={**self.record["limits"], "min_counted": 1}, rules=self.record["rules"])
        self.refused("min_counted was 1 and is 20")
        self.rewrite(limits={**self.record["limits"], "floor_within": 5.0}, rules=self.record["rules"])
        self.refused("floor_within was 5.0 and is 2.0")

    def test_a_record_made_with_other_options_than_the_adopted_arms_is_refused(self):
        """The finding of 2026-12-19 (review-measure I2): an adopted `threads16` or `chunk4096` arm was cleared by a record of the defaults."""
        for fields, pattern in (({"options": {"max_context": CONTEXT, "cpu_threads": 16}}, "cpu_threads was 12 and is 16"), ({"options": {"max_context": CONTEXT, "chunk": 4096}}, "chunk was None and is 4096"),
                                ({"options": {"max_context": 65536}}, "max_context was %d and is 65536" % CONTEXT)):
            with self.subTest(fields=fields):
                self.refused("was made with other options than the adopted arm's \\(.*%s" % pattern, spec=self.spec(**fields))
        self.assertEqual(self.require(self.spec(options={"max_context": CONTEXT}))["options"], self.record["options"])  # the same arm under another name is the same options
        self.refused("kv_type was 'q4_0' and is 'q8_0'", spec=self.spec(config_patch={"strata_nemochonk": {"kv_type": "q8_0"}}))
        self.refused("extra_args was \\[\\] and is \\['--promote', '5'\\]", spec=self.spec(config_patch={"strata_nemochonk": {"extra_args": ["--promote", "5"]}}))

    def test_a_record_made_with_another_command_line_than_the_adopted_arms_start_has_now_is_refused(self):
        """The finding of review2-measure M2: `require` compared the arm's options, and the matrix's `--chunk`, `--vram-reserve-gb` and `--ctx` are in the record's `engine_argv` and in no option.
        The depth of the drafts is in it too: a configuration that changes it makes another start."""
        self.assertEqual(self.record["engine_argv"][self.record["engine_argv"].index("--chunk") + 1], "1024")
        with self.with_matrix(chunk=2048):
            self.refused("was made with another command line than the adopted arm's start has now \\(only the record has \\[\"1024\"\\], only the start has \\[\"2048\"\\]\\): make it again")
        with self.with_matrix(vram_reserve_mib=512):
            self.refused("another command line .*only the record has \\[\"0.3750\"\\], only the start has \\[\"0.5000\"\\]")
        with self.with_matrix(spec=2):  # the matrix's row gives the depth that the start runs with
            self.refused("another command line .*only the record has \\[\"3\"\\], only the start has \\[\"2\"\\]")
        self.assertEqual(self.require(), json.loads(json.dumps(self.record)))  # the matrix as it was: the same command line

    def test_a_record_with_a_floor_at_another_cache_type_than_the_adopted_arms_is_refused(self):
        self.rewrite(reference={**self.record["reference"], "kv_type": "q8_0"})
        self.refused("has a floor at the K/V cache type q8_0 and the adopted arm's start has q4_0")
        self.rewrite(reference={**self.record["reference"], "kv_type": None})
        self.refused("has a floor at the K/V cache type None and the adopted arm's start has q4_0")

    def test_the_options_of_a_record_made_before_the_depth_of_the_drafts_was_named_say_what_is_missing(self):
        options = {key: value for key, value in self.record["options"].items() if key != "spec"}
        self.rewrite(options=options)
        self.refused("was made with other options than the adopted arm's \\(spec was missing and is None\\)")

    def test_a_reference_that_is_not_the_files_on_the_disk_is_refused(self):
        with open(self.nc_dir(numerics.REF_FILE), "a", encoding="utf-8") as stream:
            stream.write("\n")
        self.refused("names a reference whose ref.tsv is not the one in .* now")
        os.unlink(self.nc_dir(numerics.IDS_FILE))
        self.refused("the reference's ids.jsonl cannot be read")

    def test_a_floor_that_is_not_the_file_on_the_disk_is_refused(self):
        with open(self.nc_dir(ncnumerics.SECOND_FILE), "a", encoding="utf-8") as stream:
            stream.write("\n")
        self.refused("names a reference whose ref-kv.tsv is not the one in .* now")

    def test_a_long_prompt_that_is_not_the_file_on_the_disk_is_refused(self):
        self.assertEqual(self.record["long"]["ids_sha256"], hashlib.sha256(_file_bytes(self.nc_dir(ncnumerics.LONG_FILE))).hexdigest())
        with open(self.nc_dir(ncnumerics.LONG_FILE), "a", encoding="utf-8") as stream:
            stream.write("\n")
        self.refused("names a reference whose long.jsonl is not the one in .* now")

    def test_a_record_with_fewer_counted_rows_than_it_says_is_refused(self):
        self.rewrite(figures={**self.record["figures"], "counted": 3})
        self.refused("has fewer than 20 counted rows on each path \\(it says 3\\)")
        self.rewrite(figures=self.record["figures"], rows=[{**row, "counted": 1} for row in self.record["rows"]])  # a table that does not add up to what the record says
        self.refused("has fewer than 20 counted rows on each path \\(it says 81\\)")

    def test_a_file_that_is_not_a_record_is_refused(self):
        path = self.nc_dir(ncnumerics.RECORD_FILE)
        for text in ("not json", "[]", json.dumps({"engine": "strata-q4"}), json.dumps({**self.record, "engine": "strata-q4"}), json.dumps({**self.record, "passed": "yes"}),
                     json.dumps({**self.record, "version": 2})):  # review M3: a file with another version and today's keys is no record of today
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(text)
            with self.subTest(text[:20]), self.assertRaises(ncnumerics.NcNumericsError):
                ncnumerics.read_record(path)
        os.unlink(path)
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, "does not exist"):
            ncnumerics.read_record(path)

    def test_a_record_of_an_earlier_rule_is_refused_in_a_sentence_that_says_so(self):
        """The campaign of 2026-12-19 has three records of the check before this one (without a version, and with the keys of that day) and one of version 4, which judged the long prompt by the
        worst short prompt's figure and failed the first real run on a limit taken from other texts."""
        for version in (3, 4):
            self.rewrite(version=version)
            self.refused("is a record of an earlier version of this check \\(%d; this one reads 5\\): it was made by an earlier rule of this check \\(other starts of the engine, or another limit of the long "
                         "prompt's figure\\), so it clears nothing and the check is made again" % version)
        put_json(self.nc_dir(ncnumerics.RECORD_FILE), {key: value for key, value in self.record.items() if key not in ("version", "long", "windows")})
        self.refused("is a record of an earlier version of this check \\(it names none; this one reads 5\\)")

    # ---- the user's words
    # A record like the one of 2026-12-19 in kind: it did not pass, by one figure alone, here the decode path's class.
    WORDS = "Ho letto le cifre, il decode e' un po' piu' lontano del floor: \"installalo\" su queste."

    def fail_by_figures(self, why=None, flips: int = 0) -> dict:
        """The record as a run would have made it if its decode path had been worse than its floor: the figures say so, and its reasons are the ones that the module writes."""
        figures = json.loads(json.dumps(self.record["figures"]))
        figures[DECODE]["class"] = "worse"
        figures[DECODE]["engine"].update(mean=0.0151, p95=0.0201, top1=93.1)
        if flips:
            figures[DECODE]["engine"]["flips"] = flips
            figures["flips"][DECODE] = {"engine": flips, "floor": 0, "arm": float(flips), "base": 0.0, "diff": float(flips), "low": 1.0, "high": 3.0}
        reasons = ncnumerics.figure_reasons(figures, rules.DEFAULTS["kl"])
        self.rewrite(passed=False, why=reasons if why is None else why, figures=figures)
        self.TOP1 = reasons[0]
        return read_json(self.nc_dir(ncnumerics.RECORD_FILE))

    def test_a_record_that_failed_by_its_figures_is_refused_without_words_in_a_sentence_with_the_figures_against_their_limits_and_the_flag(self):
        self.fail_by_figures()
        with self.assertRaises(ncnumerics.NcNumericsError) as caught:
            self.require()
        text = str(caught.exception)
        self.assertIn("did not pass: " + self.TOP1 + ".", text)
        self.assertIn("failed: decode path mean KL20 0.01510, p95 0.02010, top-1 93.1 %, worse (mean KL20 and p95 at most 2 times the floor's (", text)
        self.assertRegex(text, r"within: read path mean KL20 0\.0000\d, p95 .*, within \(.*\), decode path's mass beyond the 20 likeliest ids KL over those ids and one bucket .*, "
                               r"confident flips of the read path 0 a run against the floor's 0, more by 0, interval .*confident flips of the decode path 0 a run")
        self.assertIn("are not changed after a measurement", text)
        made = self.record["made"]
        self.assertIn("the engine's numerics record %s, made %s, did not pass: " % (self.nc_dir(ncnumerics.RECORD_FILE), made), text)
        self.assertIn("`scripts/overgear adopt t1 --arm <arm.json> --engine-numerics-ok \"<the user's words>\" --engine-numerics-of %s`" % made, text)  # the record that he reads is the one that is named
        self.assertIn("never write them", text)

    def test_the_owners_words_are_about_one_record_and_a_record_made_at_another_time_is_refused_with_its_figures(self):
        """The finding of review2-control I2 and review2-measure I3: the words of 07:05 answered the record of 06:37 (promote 3: top-1 22 of 24) and were printed in the adoption record
        of the one of 08:02 (promote 8: 23 of 24), which the user had not seen. The words need the time at which their record was made (`--engine-numerics-of`), and `adopt` refuses
        a record that was made at another time with its figures and says that the user is to be asked again with them."""
        measured = self.fail_by_figures()
        made = measured["made"]
        figures = "failed: decode path mean KL20 0.01510, p95 0.02010, top-1 93.1 %, worse"
        with self.assertRaises(ncnumerics.NcNumericsError) as caught:
            self.require(words=self.WORDS, of="2026-12-19T06:37:12+01:00")
        text = str(caught.exception)
        self.assertIn("the user's words were given for the record made 2026-12-19T06:37:12+01:00, and the record that adopt reads was made %s" % made, text)
        self.assertIn("the words of one record do not accept the figures of another", text)
        self.assertIn(figures, text)  # the figures of the record that adopt has
        self.assertIn("Ask the user again with these figures, then give `scripts/overgear adopt t1 --arm <arm.json> --engine-numerics-ok \"<the user's words>\" --engine-numerics-of %s`" % made, text)
        with self.assertRaises(ncnumerics.NcNumericsError) as caught:  # words with no record named
            self.require(words=self.WORDS)
        self.assertIn("--engine-numerics-ok was given with no --engine-numerics-of", str(caught.exception))
        self.assertIn(figures, str(caught.exception))
        self.refused("--engine-numerics-of says which record the user's words were given for, and there are no words", of=made)
        self.refused("--engine-numerics-of takes the time at which the record that the user read was made, got none", words=self.WORDS, of="  ")
        self.assertEqual(self.require(words=self.WORDS, of=" %s " % made)[ncnumerics.OWNER_OK_KEY], self.WORDS)  # the record he read: accepted
        self.rewrite(made="2026-12-19T09:30:00+01:00")  # the record is made again, with the same figures: the words were not said about it
        self.refused("given for the record made %s, and the record that adopt reads was made 2026-12-19T09:30:00\\+01:00" % re.escape(made), words=self.WORDS, of=made)

    def test_with_the_owners_words_the_record_is_returned_with_them_and_the_file_is_not_touched(self):
        measured = self.fail_by_figures()
        before = slurp(self.nc_dir(ncnumerics.RECORD_FILE))
        found = self.require(words=self.WORDS, of=measured["made"])
        self.assertEqual(found[ncnumerics.OWNER_OK_KEY], self.WORDS)  # verbatim
        self.assertEqual({key: value for key, value in found.items() if key != ncnumerics.OWNER_OK_KEY}, measured)
        self.assertEqual(slurp(self.nc_dir(ncnumerics.RECORD_FILE)), before)  # what was measured stays what was measured
        self.assertEqual(ncnumerics.read_record(self.nc_dir(ncnumerics.RECORD_FILE))["why"], [self.TOP1])
        self.assertNotIn(ncnumerics.OWNER_OK_KEY, ncnumerics.RECORD_KEYS)

    def test_every_check_that_is_not_the_judgement_is_refused_with_the_owners_words_as_without_them(self):
        """The words accept the figures and nothing else: no record, a trial, another model, another engine, other limits or rules, other options, a reference that changed and too few
        counted rows stay refusals of a record that did not pass, and are said before its judgement."""
        self.fail_by_figures()
        files = [self.nc_dir(ncnumerics.RECORD_FILE), self.nc_dir(numerics.REF_FILE), os.path.join(self.nc_root, "terminal", "serve", "server.py")]
        saved = {file: slurp(file) for file in files}
        failed = read_json(files[0])

        def append(file, text):
            with open(file, "a", encoding="utf-8") as stream:
                stream.write(text)

        cases = (("no record", lambda: os.unlink(files[0]), "strata-nemochonk has no numerics record", None),
                 ("a trial", lambda: self.rewrite(trial=True, trial_reasons=["2 prompts"]), "is a trial \\(2 prompts\\): it clears nothing", None),
                 ("another model", lambda: self.rewrite(model=[{**self.record["model"][0], "sha256": "f" * 64}]), "judged another model file than the campaign's", None),
                 ("another engine", lambda: append(files[2], "# changed\n"), "judged another engine", None),
                 ("other limits", lambda: self.rewrite(limits={**self.record["limits"], "top1_pct_min": 90.0}), "other limits or rules than the rules' own \\(top1_pct_min was 90.0 and is 97.0\\)", None),
                 ("other rules", lambda: self.rewrite(rules={**self.record["rules"], "kl.zero_floor_top1_min_pct": 50.0}), "kl.zero_floor_top1_min_pct was 50.0 and is 97.0", None),
                 ("other options", lambda: None, "was made with other options than the adopted arm's \\(.*cpu_threads was 12 and is 16", {"options": {"max_context": CONTEXT, "cpu_threads": 16}}),
                 ("a reference that changed", lambda: append(files[1], "\n"), "names a reference whose ref.tsv is not the one in .* now", None),
                 ("too few counted rows", lambda: self.rewrite(rows=[{**row, "counted": False} for row in failed["rows"]]), "has fewer than 20 counted rows", None))
        for label, change, pattern, spec in cases:
            for words in (None, self.WORDS):
                with self.subTest(label, words=words):
                    change()
                    with self.assertRaisesRegex(ncnumerics.NcNumericsError, pattern) as caught:
                        ncnumerics.require(self.c, self.cfg, self.spec(**spec) if spec else self.spec(), words, failed["made"] if words else None, root=self.root)
                    self.assertNotIn("did not pass", str(caught.exception))  # the refusal is the one that is not the judgement
                    for file, text in saved.items():
                        with open(file, "w", encoding="utf-8") as stream:
                            stream.write(text)

    def test_a_record_that_did_not_pass_for_another_reason_than_its_figures_is_refused_with_the_words_too(self):
        """A reason that the run wrote itself (not the gate's) is not what the user read the figures for."""
        for why in (["16 counted rows on each path, at least 1000 are needed (the reference forces 65 of the positions of the continuations of 12 prompts)"], ["a figure", "the run was cut"], []):
            self.fail_by_figures(why=why)
            for words in (None, self.WORDS):
                with self.subTest(why=why, words=words), self.assertRaisesRegex(ncnumerics.NcNumericsError, "did not pass: .*That is not a failure of its figures alone"):
                    self.require(words=words)

    def test_a_record_that_passed_is_refused_with_words_so_that_a_record_never_carries_words_that_decided_nothing(self):
        with self.assertRaisesRegex(ncnumerics.NcNumericsError, r"passed, so no words of the user's are needed.*run `adopt` without --engine-numerics-ok"):
            self.require(words=self.WORDS, of=self.record["made"])
        self.assertEqual(self.require(), json.loads(json.dumps(self.record)))  # without them it is accepted, and carries none
        self.assertNotIn(ncnumerics.OWNER_OK_KEY, self.require())

    def test_empty_words_are_refused(self):
        for record_failed in (False, True):
            if record_failed:
                self.fail_by_figures()
            for words in ("", " ", "\n\t"):
                with self.subTest(failed=record_failed, words=words), self.assertRaisesRegex(ncnumerics.NcNumericsError, "the user's words .* are empty: give the user's own words"):
                    self.require(words=words)

    def test_the_line_of_a_record_accepted_on_words_says_not_passed_which_check_failed_the_others_and_the_words_verbatim(self):
        self.fail_by_figures()
        found = self.require(words=self.WORDS, of=self.record["made"])
        line = ncnumerics.record_line(found)
        self.assertTrue(line.startswith("NOT PASSED, failed: decode path mean KL20 0.01510, p95 0.02010, top-1 93.1 %, worse (mean KL20 and p95 at most 2 times the floor's ("), line)
        self.assertIn("The user's words, verbatim: \"%s\", given for the record made %s. " % (self.WORDS, self.record["made"]), line)  # for which record: its time
        self.assertLess(line.index("NOT PASSED"), line.index("failed: decode path"))
        self.assertLess(line.index("failed: decode path"), line.index("The user's words"))
        self.assertIn("The engine against the CPU reference of llama.cpp (`overgear.ncnumerics`): 81 counted rows on each of two paths, over 3 prompts (every position of the reference's continuation, "
                      "but the ones that it forces), two runs each; read path (one pass over the prompt and the continuation): ", line)
        self.assertIn("; the reference by llama-vulkan", line)
        self.assertIn(self.record["binary"]["sha256"][:12], line)
        self.assertEqual(line.count("\n"), 0)
        self.fail_by_figures(flips=2)  # two checks fail: the class and the flips of the decode path are both named as failed
        line = ncnumerics.record_line(self.require(words="words", of=self.record["made"]))
        self.assertRegex(line, r"failed: decode path mean KL20 0\.01510, .*worse \(.*\), confident flips of the decode path 2 a run against the floor's 0, more by 2, interval 1 to 3 \(.*\); within: read path ")

    def test_the_options_of_an_arm_whose_patch_the_configuration_holds_are_those_of_the_base_arm_under_that_configuration_once_the_patch_is_left_off(self):
        """promote8 of 2026-12-19: the record was made with the base arm under a configuration that holds `extra_args --promote 8`. `arm_options` lays the arm's patch over the
        configuration as every arm is run, and a list extends the configured one, so the patch of the adopted arm laid over a configuration that holds it would say `--promote 8` twice:
        it leaves off a patch that the configuration holds (`start_arm`), as `adopt` does for the start, and a record is the same whichever of the two files it is asked for."""
        self.cfg["strata_nemochonk"] = {**self.cfg["strata_nemochonk"], "extra_args": ["--promote", "8"]}
        shutil.rmtree(self.nc_dir())
        record = self.full()  # the base arm, under the changed configuration
        self.assertEqual(record["options"]["extra_args"], ["--promote", "8"])
        promote8 = self.spec(name="promote8", config_patch={"strata_nemochonk": {"extra_args": ["--promote", "8"]}})
        start = dataclasses.replace(promote8, config_patch=None)
        self.assertEqual(ncnumerics.arm_options(self.cfg, start), record["options"])
        self.assertEqual(self.require(start)["options"], record["options"])
        self.assertEqual(self.require(promote8)["options"], record["options"])  # `arm_options` leaves a patch that the configuration holds off, whichever file it is given

    def test_the_engines_own_record_is_of_the_start_with_its_patch(self):
        """`adopt` writes a start that has the part of the arm's patch that the configuration does not hold, and the launcher lays it: the check is planned for that start (its arm has that part, its
        options and the command line of its starts have each word of the patch once), and its record clears the arm file and the start, and not the start without the patch."""
        self.extra("--promote", "8")
        patch = {"strata_nemochonk": {"extra_args": ["--promote", "8"], "env": {"STRATA_ROUTE_WIN": "1"}}}  # held in part
        shutil.rmtree(self.nc_dir())
        self.nc_plan(arm=self.arm_file("both", config_patch=patch))
        self.make_reference()
        record = self.nc_run()
        self.assertEqual(read_json(self.nc_dir("PLAN.json"))["arm"]["config_patch"], {"strata_nemochonk": {"env": {"STRATA_ROUTE_WIN": "1"}}})
        self.assertEqual((record["options"]["extra_args"], record["options"]["env"], record["engine_argv"].count("--promote")), (["--promote", "8"], {"STRATA_ROUTE_WIN": "1"}, 1))
        both = self.spec(name="both", config_patch=patch)
        for spec in (both, ncnumerics.start_arm(self.cfg, both)):
            self.assertEqual(self.require(spec)["options"], record["options"])
        self.refused("made with other options than the adopted arm's \\(env was \\{'STRATA_ROUTE_WIN': '1'\\} and is \\{\\}\\)", spec=self.spec())

    def test_the_line_of_the_adoption_record_is_made_from_the_accepted_record(self):
        line = ncnumerics.record_line(self.require())
        self.assertNotIn("NOT PASSED", line)  # a record that passed says what it always said
        self.assertTrue(line.startswith("the engine against the CPU reference of llama.cpp (`overgear.ncnumerics`): 81 counted rows on each of two paths, over 3 prompts (every position of the "
                                        "reference's continuation, but the ones that it forces), two runs each; read path (one pass over the prompt and the continuation): mean KL20 0.00000, "
                                        "top-1 100.0 %, against its floor, mean KL20 "), line)
        self.assertIn("(llama.cpp's CPU path with the K/V cache at q4_0, the same rows against the f16 one): within; mass beyond the 20 likeliest ids ", line)
        self.assertIn("; decode path (one token a step and the verify windows of the arm's drafts at a fixed depth of 3 (`--mtp-adaptive 0`), ", line)
        self.assertRegex(line, r" \d+ and \d+ of 81 and 81 judged rows behind an accepted draft; the rows behind an accepted draft: mean KL20 0\.0000\d, top-1 100\.0 %, within\)")
        self.assertIn("the reference's own token moved by", line)
        self.assertIn("the engine against itself from run to run: mean KL20 0.00000 and top-1 100.0 % on the read path, 0.00000 and 100.0 % on the decode path; 0 confident flips on the read path and "
                      "0 on the decode path (the floor's: 0 and 0); a prompt of 40 tokens, which no reference reads, its decode path against the engine's own read of the same positions (a consistency "
                      "check): mean KL20 0.00000, p95 0.00000, top-1 100.0 %, 0 confident flips, over 23 rows after 40 tokens, within; the reference by llama-vulkan", line)
        self.assertIn(self.record["binary"]["sha256"][:12], line)
        self.assertEqual(line.count("\n"), 0)
        self.assertNotIn("one pass over the prompt and the continuation so far", line)  # the first version said that the decode path was not compared: it is now


# ------------------------------------------------------------------ adopt

class AdoptTest(AdoptBase):
    """`adopt` does not adopt strata-nemochonk on its speed alone, and writes the engine's numerics line from the record that `require` accepted (not from NUMERICS.json)."""

    def engine_arm(self) -> str:
        return self.arm_file(engine="strata-nemochonk", options={"max_context": 65536})

    def test_the_engine_is_refused_without_a_passing_numerics_record_before_anything_is_written(self):
        c = self.make_campaign()
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, "strata-nemochonk has no numerics record"):
            self.adopt(c.state["slug"], self.engine_arm())
        self.assert_nothing_adopted(c, before)

    def test_a_record_that_did_not_pass_is_refused_and_another_engine_is_not_asked(self):
        """The refusal of `require` (its sentences are tested with real records in RequireTest) is the adoption's, with nothing written. The record is not a skeleton any more: the checks that
        are not the judgement come before it (the engine's identity among them), so a record with no `binary` is never judged."""
        c = self.make_campaign()
        before = self.commits()
        refusal = ncnumerics.NcNumericsError("the engine's numerics record x did not pass: the mean KL20 is 0.9. Its checks, failed: mean KL20 0.90000 (at most 0.01)")
        with mock.patch.object(ncnumerics, "require", side_effect=refusal), self.assertRaisesRegex(adopt.AdoptError, "did not pass: the mean KL20 is 0.9"):
            self.adopt(c.state["slug"], self.engine_arm())
        self.assert_nothing_adopted(c, before)
        with mock.patch.object(ncnumerics, "require", side_effect=AssertionError("asked for an engine that has no such record")):
            self.assertEqual(self.adopt(c.state["slug"], self.arm_file())["arm"]["engine"], "llama-vulkan")  # as every other test of the module adopts

    def test_require_is_asked_with_the_campaign_and_the_adopted_arm_and_its_record_is_the_numerics_line(self):
        c = self.make_campaign()
        record = {"engine": ncnumerics.ENGINE, "marker": "the accepted record"}

        class Stop(Exception):
            pass

        speed = {"sid": "c1", "rows": [{"workload": "u2", "judged": True, "new": 100.0}], "text": "", "table": "", "what": "arm", "records": [], "directory": "", "compared": False}
        with (mock.patch.object(ncnumerics, "require", return_value=record) as require, mock.patch.object(ncnumerics, "record_line", return_value="THE LINE") as line,
              mock.patch.object(adopt, "_numerics_text", side_effect=AssertionError("NUMERICS.json is not read for this engine")),
              mock.patch.object(adopt, "_speed", return_value=speed), mock.patch.object(adopt, "_calibrate", side_effect=Stop("after the numerics line"))):
            with self.assertRaises(Stop):
                self.adopt(c.state["slug"], self.engine_arm())
        require.assert_called_once()
        args = require.call_args.args
        self.assertEqual((args[0].state["slug"], args[1], args[2].name, args[2].engine), (c.state["slug"], self.config, "best", "strata-nemochonk"))
        self.assertEqual(args[3:], (None, None, "/"))  # no words were given, so no record that they were about; the machine is the one that `adopt` was asked about
        line.assert_called_once_with(record)

    def test_require_and_the_start_are_asked_for_the_arm_without_a_config_patch_that_the_configuration_holds(self):
        c = self.make_campaign()
        self.config["strata_nemochonk"] = {"extra_args": ["--promote", "8"]}
        patch = {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}

        class Stop(Exception):
            pass

        with mock.patch.object(ncnumerics, "require", side_effect=Stop("after require")) as require:
            with self.assertRaises(Stop):
                self.adopt(c.state["slug"], self.arm_file(engine="strata-nemochonk", options={"max_context": 65536}, config_patch=patch))
        self.assertIsNone(require.call_args.args[2].config_patch)  # the record is of the base arm under the configuration that holds the patch
        self.assertEqual((require.call_args.args[2].name, require.call_args.args[2].engine), ("best", "strata-nemochonk"))

    def test_require_is_asked_for_the_arm_with_the_part_of_its_patch_that_the_configuration_does_not_hold(self):
        c = self.make_campaign()

        class Stop(Exception):
            pass

        env = {"strata_nemochonk": {"env": {"STRATA_ROUTE_WIN": "1"}}}
        words = {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}
        for held, patch, laid in ([], words, words), (["--promote", "8"], {"strata_nemochonk": {**words["strata_nemochonk"], **env["strata_nemochonk"]}}, env):
            with self.subTest(held=held), mock.patch.object(ncnumerics, "require", side_effect=Stop("after require")) as require:
                self.config["strata_nemochonk"] = {"extra_args": held}
                with self.assertRaises(Stop):
                    self.adopt(c.state["slug"], self.arm_file(engine="strata-nemochonk", options={"max_context": 65536}, config_patch=patch))
                self.assertEqual(require.call_args.args[2].config_patch, laid)  # the record is of the start that is adopted

    def test_the_owners_words_go_to_require_as_they_were_given(self):
        c = self.make_campaign()
        words = "  va bene cosi'  "

        class Stop(Exception):
            pass

        with mock.patch.object(ncnumerics, "require", side_effect=Stop("after require")) as require:
            with self.assertRaises(Stop):
                self.adopt(c.state["slug"], self.engine_arm(), engine_numerics_ok=words)
        self.assertEqual(require.call_args.args[3], words)

    def test_the_time_of_the_record_that_the_words_were_given_for_goes_to_require_with_the_machine_that_adopt_reads(self):
        c = self.make_campaign()

        class Stop(Exception):
            pass

        with mock.patch.object(ncnumerics, "require", side_effect=Stop("after require")) as require:
            with self.assertRaises(Stop):
                self.adopt(c.state["slug"], self.engine_arm(), root="/the/machine", engine_numerics_ok="words", engine_numerics_of="2026-12-19T08:02:45+01:00")
        self.assertEqual(require.call_args.args[3:], ("words", "2026-12-19T08:02:45+01:00", "/the/machine"))

    def test_a_refusal_of_require_is_the_adoptions_with_nothing_written_whatever_the_words(self):
        c = self.make_campaign()
        before = self.commits()
        with mock.patch.object(ncnumerics, "require", side_effect=ncnumerics.NcNumericsError("the engine's numerics record x is a trial (2 prompts): it clears nothing")):
            with self.assertRaisesRegex(adopt.AdoptError, "is a trial"):
                self.adopt(c.state["slug"], self.engine_arm(), engine_numerics_ok="the user's words")
        self.assert_nothing_adopted(c, before)

    def accepted_on_words(self, words: str) -> dict:
        """What `require` returns for the real record of 2026-12-19 and the user's words: a record that did not pass by its top-1 rate, with the words."""
        mass = {"outside_mass": 0.27, "ref_outside_mass": 0.27, "target_lp_change": -0.001}
        engine = {"mean": 0.0071, "p95": 0.031, "top1": 96.2, "flips": 0, "n": 1955, "runs": [], **mass}
        floor = {"mean": 0.00655, "p95": 0.03, "top1": 97.04, "flips": 0, "n": 1955, **mass}
        bucket = {"engine": {"mean": 0.0069, "p95": 0.03}, "floor": {"mean": 0.0065, "p95": 0.03, "top1": 97.04}, "class": "within"}
        flips = {"engine": 0, "floor": 0, "arm": 0.0, "base": 0.0, "diff": 0.0, "low": 0.0, "high": 0.0}
        behind = {"engine": {**engine, "mean": 0.0151, "top1": 93.1}, "floor": floor, "class": "within"}
        figures = {READ: {"engine": engine, "floor": floor, "class": "within", "bucket": bucket},
                   DECODE: {"engine": {**engine, "mean": 0.0151, "top1": 93.1}, "floor": floor, "class": "worse", "bucket": bucket, "behind": behind, "first": behind},
                   "spread": {READ: {"mean_kl20": 0.005, "top1_pct": 98.0}, DECODE: {"mean_kl20": 0.006, "top1_pct": 97.5}}, "flips": {READ: flips, DECODE: flips}, "counted": 1955}
        record = {"engine": ncnumerics.ENGINE, "passed": False, "trial": False, "why": [RequireTest.TOP1_WORDS], "starts": 2,
                  "positions": {"of_prompts": 12, "forced_above": 0.99, "judged_over": ncnumerics.OVER_UNFORCED},
                  "made": MADE, "binary": {"sha256": "b" * 64}, "reference": {"engine": "llama-next-hip", "rows_sha256": "a" * 64, "kv_type": "q4_0"}, "figures": figures,
                  "long": {"tokens": 34500, "counted": 200, "engine": engine, "class": "within", "repeat_class": "within", "limit": {"mean": 0.016, "p95": 0.08, "top1": 92.0, "flips": 2},
                           "repeat": {"worst": {"mean": 0.008, "p95": 0.04, "top1": 94.0, "flips": 0}}, "short_repeat": {"mean": 0.009, "p95": 0.045}},
                  "windows": {"depth": 3, "adaptive": False, "min_p": None, "runs": [{"run": 1, "rows": 1955, "behind_accepted_draft": 1000, "first_of_window": 955},
                                                                        {"run": 2, "rows": 1955, "behind_accepted_draft": 990, "first_of_window": 965}]},
                  "limits": ncnumerics.limits()}
        return {**record, ncnumerics.OWNER_OK_KEY: words}

    def adopt_on_words(self, words: str, made: str = MADE):
        """A whole adoption of the engine's arm, with `require` accepting the record of 2026-12-19 on `words` (the fixture's engine is the one that the fake launcher runs: the check of the
        record is what is replaced, and nothing of what follows it)."""
        c = self.make_campaign()
        with mock.patch.object(ncnumerics, "ENGINE", "llama-vulkan"), mock.patch.object(ncnumerics, "require", return_value=self.accepted_on_words(words)) as require:
            found = self.adopt(c.state["slug"], self.arm_file(), engine_numerics_ok=words, engine_numerics_of=made)
        self.assertEqual(require.call_args.args[3:5], (words, made))
        return c, found

    def test_the_adoption_record_says_not_passed_and_has_the_owners_words_and_the_commit_is_the_one_it_always_makes(self):
        words = "Letti i numeri: il modello si installa su questi, top-1 91,7 %."
        c, found = self.adopt_on_words(words)
        numerics_line = next(line for line in slurp(self.docs).splitlines() if line.startswith("Numerics: "))
        self.assertTrue(numerics_line.startswith("Numerics: NOT PASSED, failed: decode path mean KL20 0.01510, p95 0.03100, top-1 93.1 %, worse (mean KL20 and p95 at most 2 times the floor's (0.00655, 0.03000), "
                                                 "top-1 at most 2 points under its 97.0 %); within: read path "), numerics_line)
        self.assertIn("The user's words, verbatim: \"%s\", given for the record made %s. The engine against the CPU reference" % (words, MADE), numerics_line)  # for which record
        self.assertEqual((found["engine_numerics_ok"], found["engine_numerics_of"]), (words, MADE))
        self.assertEqual(read_json(os.path.join(c.dir, "adopt", "ADOPT.json"))["engine_numerics_ok"], words)  # under a key of its own
        self.assertEqual(read_json(os.path.join(c.dir, "adopt", "ADOPT.json"))["engine_numerics_of"], MADE)
        self.assertEqual(self.git("log", "-1", "--format=%an%n%s").splitlines(), ["overgear", "docs(models): %s installed by overgear, u2 130.0 tok/s" % self.name])  # the commit is unchanged
        self.assertEqual(self.git("show", "--stat", "--format=", "HEAD").split()[0], "docs/amd-rdna3.md")
        self.assertIn("the numerics record of the engine, made %s, did not pass; adopted on the user's words: \"%s\"" % (MADE, words), slurp(os.path.join(c.dir, "DIARIO.md")))

    def test_an_adoption_with_no_words_has_the_key_with_null_and_says_nothing_of_them(self):
        c = self.make_campaign()
        passed = {key: value for key, value in self.accepted_on_words("x").items() if key != ncnumerics.OWNER_OK_KEY} | {"passed": True, "why": []}
        with mock.patch.object(ncnumerics, "ENGINE", "llama-vulkan"), mock.patch.object(ncnumerics, "require", return_value=passed) as require:
            found = self.adopt(c.state["slug"], self.arm_file())
        self.assertIsNone(require.call_args.args[3])
        self.assertIsNone(found["engine_numerics_ok"])
        self.assertIsNone(read_json(os.path.join(c.dir, "adopt", "ADOPT.json"))["engine_numerics_ok"])
        numerics_line = next(line for line in slurp(self.docs).splitlines() if line.startswith("Numerics: "))
        self.assertTrue(numerics_line.startswith("Numerics: the engine against the CPU reference of llama.cpp (`overgear.ncnumerics`): 1955 counted rows on each of two paths, over 12 prompts"), numerics_line)
        self.assertNotIn("NOT PASSED", numerics_line)
        self.assertNotIn("user's words, verbatim", slurp(self.docs))
        self.assertNotIn("adopted on the user's words", slurp(os.path.join(c.dir, "DIARIO.md")))


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
