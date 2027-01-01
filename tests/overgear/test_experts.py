"""Tests of `experts`: the trace of the experts every MoE call asked for, and the simulator that replays it under cache rules.

The simulator exists twice, in Python (`overgear.experts`) and in C++ (`overgear/native/expsim.cpp`, built on demand with g++): both give the same counts on every trace, and the traces
here are small ones whose counts were worked out by hand from the rules (see each scenario). The arm that records a trace runs for real in `TraceJobTest` against the fake machine of
the other tests with `arms.run_arm` replaced by a function that writes a trace, as the engine would.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import shutil
import struct
import tempfile
import unittest
from unittest import mock

from overgear import arms, cli, experts, gate, handoff, jobs, launcher, phases, powerlog, series, workloads

from .test_phases import PhasesBase

FIRST = 1 << 30
HAVE_GPP = shutil.which("g++") is not None


def write_trace(path: str, experts_total: int, k: int, slots: dict, calls: list, tail: bytes = b"") -> None:
    """A trace file as the engine writes it (`nc_trace_experts`): `slots` maps a layer to the experts its slots hold at first sight (-1: none), `calls` are (layer, rows, ids) with
    `rows * k` ids; the first-sight record of a layer comes before its first call."""
    seen = set()
    with open(path, "wb") as stream:
        for layer, rows, ids in calls:
            assert len(ids) == rows * k
            if layer not in seen:
                seen.add(layer)
                held = [65535 if e < 0 else e for e in slots[layer]]
                stream.write(struct.pack("<4i", layer | FIRST, len(held), 1, experts_total) + struct.pack("<%dH" % len(held), *held))
            stream.write(struct.pack("<4i", layer, rows, k, experts_total) + struct.pack("<%dH" % len(ids), *ids))
        stream.write(tail)


def lru_calls() -> list:
    """The scenario of the engine's rule, with 8 experts, K 1... 2, one layer with two slots [0, 1]: 21 calls of [0, 1] (the clock reaches 42, slot 0 was used last at 41), then 45 calls
    of [1, 5]. Expert 5 is cold in every one of them until it moves in. The rule `lru` with `promote` 2 lets it in only when a slot has not been used for 40 uses of the layer
    (the clock is over the slot's stamp by 40): that is the 39th call of [1, 5] (the clock is 42 + 39 = 81, the stamp of slot 0 is 41), so 39 colds, one move, and expert 5 hits in the
    six calls that are left."""
    return [(0, 1, [0, 1])] * 21 + [(0, 1, [1, 5])] * 45


def heat_calls() -> list:
    """K 1, 4 experts, slots [0, 1]: [0] three times, [1] three times, [2] six times, [0] three times: 15 decode steps. `heat` with a half-life of 10**9 rows (no decay to speak of),
    `times` 1.0 and `more` 0.5 moves an expert in when its heat is over the coldest slot's by more than 0.5: expert 2 reaches 4 > 3.5 at its fourth call and takes the place of expert 0
    (the coldest, used first), so its colds are the calls 1 to 4 (the move comes after the look-ups); then expert 0 is cold in its first call after, reaches 4 > 3.5 and takes the
    place of expert 1 (heat 3, the coldest). Colds 4 + 1 = 5, moves 2, hits 10 of 15."""
    return [(0, 1, [0])] * 3 + [(0, 1, [1])] * 3 + [(0, 1, [2])] * 6 + [(0, 1, [0])] * 3


QUIET = experts.heat(1e9, 1.0, 0.5)  # a half-life of 10**9 rows: no decay to speak of, so the heat of an expert is the number of its uses
FUTURE_2 = experts.future(2, 1.0, 0.5)  # the heat of an expert is its uses in the next 2 rows of its layer


def stamp_calls() -> list:
    """The scenario of `lru_calls` cut after the 39th call of [1, 5] (the call that moves expert 5 into slot 0), then 45 calls of [1, 6]. Without the stamp slot 0 keeps the stamp 41 it had and
    expert 6, cold twice, moves in at its second call (the clock is 83, 43 over the stamp): colds 39 + 2 = 41, moves 2. With the stamp (the engine's commit gives the slot a fresh clock, 82)
    slot 0 may be taken again only when the clock is 40 over it: the 40th call of [1, 6], so colds 39 + 40 = 79, moves 2."""
    return [(0, 1, [0, 1])] * 21 + [(0, 1, [1, 5])] * 39 + [(0, 1, [1, 6])] * 45


def counts_of(rows) -> dict:
    return {row.rule.name: (row.cold, row.moves, row.hit) for row in rows}


class TraceBase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = directory.name

    def trace_file(self, name: str, experts_total: int, k: int, slots: dict, calls: list, tail: bytes = b"") -> str:
        path = os.path.join(self.dir, name)
        write_trace(path, experts_total, k, slots, calls, tail)
        return path


class RegisteredTest(unittest.TestCase):
    def test_the_command_is_registered_with_its_three_actions(self):
        self.assertIn("experts", cli.MODULES)
        parser = cli.build_parser()
        self.assertIn("experts", cli.COMMANDS)
        action = next(each for each in parser._actions if isinstance(each, argparse._SubParsersAction)).choices["experts"]
        choices = next(each for each in action._actions if isinstance(each, argparse._SubParsersAction)).choices
        self.assertEqual(sorted(choices), ["simulate", "trace", "trace-run"])


class LoadTest(TraceBase):
    def test_it_reads_the_slots_of_each_layer_and_every_call(self):
        path = self.trace_file("a.trace", 8, 2, {0: [0, 1], 1: [3, -1, 4]}, [(0, 1, [0, 5]), (1, 2, [3, 4, 1, 2]), (0, 1, [2, 2])])
        trace = experts.load(path)
        self.assertEqual((trace.experts, trace.k, trace.slots), (8, 2, {0: [0, 1], 1: [3, -1, 4]}))
        self.assertEqual(list(trace.layers), [0, 1, 0])
        self.assertEqual(list(trace.rows), [1, 2, 1])
        self.assertEqual(trace.ids_of(1), [3, 4, 1, 2])
        self.assertEqual((trace.calls, trace.dropped), (3, 0))

    def test_a_torn_last_record_is_dropped_and_counted(self):
        whole = self.trace_file("a.trace", 8, 2, {0: [0, 1]}, [(0, 1, [0, 5]), (0, 1, [2, 3])])
        with open(whole, "rb") as stream:
            data = stream.read()
        for cut in (2, 12):  # the last record is 16 bytes of header and 4 of ids: a cut inside its ids, and inside its header
            torn = os.path.join(self.dir, "torn%d.trace" % cut)
            with open(torn, "wb") as stream:
                stream.write(data[:-cut])
            trace = experts.load(torn)
            with self.subTest(cut):
                self.assertEqual(trace.calls, 1)
                self.assertEqual(trace.dropped, 20 - cut)

    def test_a_file_that_is_not_a_trace_is_refused(self):
        for name, data in (("empty", b""), ("noise", bytes(range(256)) * 8), ("short", b"\x00\x00")):
            path = os.path.join(self.dir, name)
            with open(path, "wb") as stream:
                stream.write(data)
            with self.subTest(name):
                with self.assertRaisesRegex(experts.ExpertsError, "is not a trace of experts"):
                    experts.load(path)

    def test_a_call_of_a_layer_that_was_never_seen_is_refused(self):
        path = os.path.join(self.dir, "a.trace")
        with open(path, "wb") as stream:
            stream.write(struct.pack("<4i", 0 | FIRST, 2, 1, 8) + struct.pack("<2H", 0, 1))
            stream.write(struct.pack("<4i", 3, 1, 2, 8) + struct.pack("<2H", 0, 5))
        with self.assertRaisesRegex(experts.ExpertsError, "layer 3 has no first-sight record"):
            experts.load(path)

    def test_a_layer_seen_twice_and_a_k_that_changes_are_refused(self):
        path = os.path.join(self.dir, "twice")
        with open(path, "wb") as stream:
            for _ in range(2):
                stream.write(struct.pack("<4i", 0 | FIRST, 1, 1, 8) + struct.pack("<H", 0))
        with self.assertRaisesRegex(experts.ExpertsError, "layer 0 is seen twice"):
            experts.load(path)
        changed = os.path.join(self.dir, "k")
        with open(changed, "wb") as stream:
            stream.write(struct.pack("<4i", 0 | FIRST, 1, 1, 8) + struct.pack("<H", 0))
            stream.write(struct.pack("<4i", 0, 1, 2, 8) + struct.pack("<2H", 0, 1))
            stream.write(struct.pack("<4i", 0, 1, 3, 8) + struct.pack("<3H", 0, 1, 2))
        with self.assertRaisesRegex(experts.ExpertsError, "K changes from 2 to 3"):
            experts.load(changed)

    def test_the_decode_steps_are_the_calls_of_layer_zero_under_32_rows(self):
        path = self.trace_file("a.trace", 4, 1, {0: [0], 1: [0]}, [(0, 40, [1] * 40), (0, 1, [1]), (1, 1, [1]), (0, 2, [1, 2]), (1, 32, [0] * 32)])
        trace = experts.load(path)
        self.assertEqual((trace.decode_steps, trace.prompt_rows), (2, 40))


class SimulatorBase:
    """What the simulator does, on traces small enough to count by hand. `NATIVE` says which of the two programs runs."""

    NATIVE = False

    def setUp(self):
        super().setUp()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        if self.NATIVE:
            patch = mock.patch.object(experts, "native_cache", self.directory.name)
            patch.start()
            self.addCleanup(patch.stop)

    def trace(self, experts_total: int, k: int, slots: dict, calls: list) -> experts.Trace:
        path = os.path.join(self.directory.name, "t.trace")
        write_trace(path, experts_total, k, slots, calls)
        return experts.load(path)

    def run_rules(self, trace, rules, slots=None, move_cost=3.0) -> dict:
        return counts_of(experts.simulate(trace, rules, slots=slots, move_cost=move_cost, native=self.NATIVE))

    def test_the_engines_rule_moves_an_expert_in_after_forty_uses_of_the_layer_that_its_slots_missed(self):
        trace = self.trace(8, 2, {0: [0, 1]}, lru_calls())
        found = self.run_rules(trace, [experts.lru(2)])
        # 66 decode steps: 39 colds, 1 move, 93 of 132 look-ups hit (42 in the 21 first calls, 39 in the 39 colds' calls, 12 in the last six)
        self.assertEqual(found["lru promote 2"], (39 / 66, 1 / 66, 100 * 93 / 132))

    def test_a_moved_slot_keeps_its_old_stamp_unless_the_rule_stamps_it_as_the_engines_commit_does(self):
        trace = self.trace(8, 2, {0: [0, 1]}, stamp_calls())
        found = self.run_rules(trace, [experts.lru(2), experts.lru(2, stamp=True)])
        self.assertEqual(found["lru promote 2"], (41 / 105, 2 / 105, 100 * (210 - 41) / 210))
        self.assertEqual(found["lru promote 2 stamped"], (79 / 105, 2 / 105, 100 * (210 - 79) / 210))

    def test_a_heat_rule_moves_an_expert_in_when_it_is_hotter_than_the_coldest_slot_by_more_than_the_margin(self):
        trace = self.trace(4, 1, {0: [0, 1]}, heat_calls())
        found = self.run_rules(trace, [QUIET])
        self.assertEqual(found[QUIET.name], (5 / 15, 2 / 15, 100 * 10 / 15))

    def test_a_rule_that_never_moves_counts_the_colds_of_the_slots_it_started_with(self):
        trace = self.trace(4, 1, {0: [0, 1]}, heat_calls())
        found = self.run_rules(trace, [experts.NEVER])
        self.assertEqual(found["never moves"], (6 / 15, 0.0, 100 * 9 / 15))

    def test_a_future_rule_moves_in_what_the_next_rows_of_its_layer_will_use(self):
        # K 1, 4 experts, slots [0, 1], a window of 2 rows, margin x1.0 +0.5, at most 2 moves. After each call the heat of an expert is its uses in the next 2 calls:
        # c0 [0]: {2: 2}, 2 replaces 0 (the first of two cold slots); c1 [2]: {2: 1, 3: 1}, 3 replaces 1; c2 [2]: {3: 2}, nothing hotter than slot 2's 0 + 0.5 that has no slot; c3 [3]: {3: 1, 0: 1}, 0 replaces 2;
        # c4 [3]: {0: 1}, nothing; c5 [0]: nothing left. Colds 0, moves 3, hits 6 of 6; the rule that never moves has 4 colds (the calls of 2 and 3) and 2 hits.
        trace = self.trace(4, 1, {0: [0, 1]}, [(0, 1, [0]), (0, 1, [2]), (0, 1, [2]), (0, 1, [3]), (0, 1, [3]), (0, 1, [0])])
        found = self.run_rules(trace, [FUTURE_2, experts.NEVER])
        self.assertEqual(found[FUTURE_2.name], (0.0, 3 / 6, 100.0))
        self.assertEqual(found["never moves"], (4 / 6, 0.0, 100 * 2 / 6))

    def test_the_window_of_a_future_rule_is_a_number_of_rows_and_not_of_calls(self):
        # slots [0, 1]; the call c1 has 2 rows. A window of 2 rows after c0 is c1 alone: heat {0: 1, 2: 1}, and 2 (1) is not over the coldest slot's 0 + 1.5: no move, so c1 finds 2 cold.
        # After c1 the window is c2 and c3: {2: 2} is over 1.5 and 2 replaces 0: one move. (A window of 2 calls would move 2 in after c0 and c1 would find nothing cold.)
        trace = self.trace(4, 1, {0: [0, 1]}, [(0, 1, [0]), (0, 2, [0, 2]), (0, 1, [2]), (0, 1, [2]), (0, 1, [2])])
        found = self.run_rules(trace, [experts.future(2, 1.0, 1.5)])
        self.assertEqual(found["knows the next 2 rows x1.0 +1.5"], (1 / 5, 1 / 5, 100 * 5 / 6))

    def test_the_last_calls_of_a_layer_see_what_is_left_of_the_window(self):
        # a window of 5 rows after c0 is c1 and c2 (the layer ends): {2: 2}, 2 replaces 0, and c1 and c2 hit; after c2 nothing is left and nothing moves
        trace = self.trace(4, 1, {0: [0, 1]}, [(0, 1, [0]), (0, 1, [2]), (0, 1, [2])])
        found = self.run_rules(trace, [experts.future(5, 1.0, 0.5)])
        self.assertEqual(found["knows the next 5 rows x1.0 +0.5"], (0.0, 1 / 3, 100.0))

    def test_the_window_of_a_future_rule_holds_the_calls_of_its_own_layer(self):
        # layers 0 ([0, 1]) and 1 ([2, 1]) alternate; a window of 1 row is the next call of the same layer. Layer 1 finds 3 cold at its first call and 3 replaces 2 (the next call of the layer asks for it);
        # layer 0 asks for 0 every time, which it holds: nothing moves there (it would, were layer 1's [3] in its window). Steps 3 (the calls of layer 0), colds 1, moves 1, hits 5 of 6
        calls = [(0, 1, [0]), (1, 1, [3]), (0, 1, [0]), (1, 1, [3]), (0, 1, [0]), (1, 1, [3])]
        trace = self.trace(4, 1, {0: [0, 1], 1: [2, 1]}, calls)
        found = self.run_rules(trace, [experts.future(1, 1.0, 0.5)])
        self.assertEqual(found["knows the next 1 rows x1.0 +0.5"], (1 / 3, 1 / 3, 100 * 5 / 6))

    def test_fewer_slots_leave_more_colds(self):
        trace = self.trace(4, 1, {0: [0, 1]}, heat_calls())
        # one slot (expert 0): expert 1 is cold three times, expert 2 four times (it moves in on the fourth, replacing 0), expert 0 three times after: 10 colds, 1 move, 5 hits
        found = self.run_rules(trace, [QUIET], slots=1)
        self.assertEqual(found[QUIET.name], (10 / 15, 1 / 15, 100 * 5 / 15))

    def test_more_slots_than_the_trace_started_with_are_empty_and_the_heat_rule_fills_one_at_once(self):
        trace = self.trace(4, 1, {0: [0, 1]}, heat_calls())
        found = self.run_rules(trace, [QUIET], slots=3)
        self.assertEqual(found[QUIET.name], (0.0, 1 / 15, 100.0))

    def prompt_trace(self) -> experts.Trace:
        """A prompt chunk of 32 rows that all ask for expert 2 (slots [0, 1]), then decode steps [2], [2], [1]: a rule that moves expert 2 in during the chunk (it replaces expert 0, the oldest
        and coldest) has no cold expert and no move to count, one that never moves has 2 colds; the move in the chunk is not counted among the moves and its 32 look-ups are not counted at all."""
        return self.trace(4, 1, {0: [0, 1]}, [(0, 32, [2] * 32), (0, 1, [2]), (0, 1, [2]), (0, 1, [1])])

    def test_a_move_in_a_prompt_chunk_is_free_and_its_lookups_are_not_counted(self):
        found = self.run_rules(self.prompt_trace(), [experts.lru(8), QUIET, experts.NEVER])
        self.assertEqual(found["lru promote 8"], (0.0, 0.0, 100.0))
        self.assertEqual(found[QUIET.name], (0.0, 0.0, 100.0))
        self.assertEqual(found["never moves"], (2 / 3, 0.0, 100 * 1 / 3))

    def test_rows_are_ranked_by_cold_experts_plus_the_cost_of_a_move_times_the_moves(self):
        trace = self.trace(4, 1, {0: [0, 1]}, heat_calls())
        rules = [QUIET, experts.NEVER]
        rows = experts.simulate(trace, rules, move_cost=3.0, native=self.NATIVE)
        self.assertEqual([row.rule.name for row in rows], ["never moves", QUIET.name])  # 6 + 3 * 0 = 6 against 5 + 3 * 2 = 11, over 15 steps
        self.assertEqual([round(row.cost * 15, 9) for row in rows], [6.0, 11.0])
        cheap = experts.simulate(trace, rules, move_cost=0.25, native=self.NATIVE)  # 6 against 5 + 0.5
        self.assertEqual([row.rule.name for row in cheap], [QUIET.name, "never moves"])
        self.assertAlmostEqual(cheap[0].cost, 5 / 15 + 0.25 * 2 / 15)

    def test_a_trace_with_no_decode_step_is_refused(self):
        trace = self.trace(4, 1, {0: [0, 1]}, [(0, 32, [2] * 32)])
        with self.assertRaisesRegex(experts.ExpertsError, "no decode step"):
            experts.simulate(trace, [experts.NEVER], native=self.NATIVE)

    def test_a_slot_count_under_one_is_refused(self):
        trace = self.trace(4, 1, {0: [0, 1]}, heat_calls())
        with self.assertRaisesRegex(experts.ExpertsError, "slots must be at least 1"):
            experts.simulate(trace, [experts.NEVER], slots=0, native=self.NATIVE)

    def test_two_layers_count_each_its_own_cold_experts_in_one_step(self):
        # layer 0 is the step; layer 1 asks for expert 3 that its slots lack: 1 cold a step from it, and layer 0's [0] is a hit
        calls = [(0, 1, [0]), (1, 1, [3]), (0, 1, [0]), (1, 1, [3])]
        trace = self.trace(4, 1, {0: [0, 1], 1: [2, 1]}, calls)
        found = self.run_rules(trace, [experts.NEVER])
        self.assertEqual(found["never moves"], (1.0, 0.0, 50.0))


class PythonSimulatorTest(SimulatorBase, TraceBase):
    pass


@unittest.skipUnless(HAVE_GPP, "g++ is needed to build the C++ twin")
class NativeSimulatorTest(SimulatorBase, TraceBase):
    NATIVE = True


@unittest.skipUnless(HAVE_GPP, "g++ is needed to build the C++ twin")
class TwinsTest(TraceBase):
    """The two programs give the same counts, to the integer, on traces that nobody counted: random ones with layers, prompt chunks, heat that decays and every rule of the default table."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(experts, "native_cache", self.dir)
        patch.start()
        self.addCleanup(patch.stop)

    def random_trace(self, seed: int, layers: int = 3, calls: int = 400, experts_total: int = 40, k: int = 4, slots: int = 9) -> experts.Trace:
        rng = random.Random(seed)
        held = {layer: rng.sample(range(experts_total), slots) for layer in range(layers)}
        favourite = {layer: rng.sample(range(experts_total), 12) for layer in range(layers)}
        made = []
        for number in range(calls):
            layer = number % layers if number % 7 else 0
            rows = rng.choice([1, 1, 1, 2, 3, 5, 40]) if number > 3 else 1
            pool = favourite[layer] if (number // 60) % 2 == 0 else list(range(experts_total))
            made.append((layer, rows, [rng.choice(pool) if rng.random() < 0.8 else rng.randrange(experts_total) for _ in range(rows * k)]))
        path = os.path.join(self.dir, "r%d.trace" % seed)
        write_trace(path, experts_total, k, held, made)
        return experts.load(path)

    def test_every_rule_of_the_table_counts_the_same_in_both(self):
        rules = experts.default_rules() + [experts.lru(2, stamp=True), experts.heat(32, 1.5, 3.0, moves=3, chunk_moves=2)]
        for seed in (1, 2, 3):
            trace = self.random_trace(seed)
            for slots in (None, 5, 14):
                with self.subTest(seed=seed, slots=slots):
                    python = experts.counts(trace, rules, slots, native=False)
                    native = experts.counts(trace, rules, slots, native=True)
                    self.assertEqual(python, native)
                    self.assertTrue(any(c.moves for c in python), "a trace that moves nothing proves little")

    def test_the_future_rules_count_the_same_in_both(self):
        rules = experts.ceiling_rules() + [experts.future(33.5, 1.5, 0.5, moves=3, chunk_moves=2), experts.future(1, 1.0, 0.0, moves=1, chunk_moves=0), experts.future(1e9, 2.0, 2.0)]
        for seed in (1, 2, 3):
            trace = self.random_trace(seed)
            for slots in (None, 5, 14):
                with self.subTest(seed=seed, slots=slots):
                    python = experts.counts(trace, rules, slots, native=False)
                    native = experts.counts(trace, rules, slots, native=True)
                    self.assertEqual(python, native)
                    self.assertTrue(any(c.moves for c in python), "a trace that moves nothing proves little")

    def test_the_binary_is_built_once_and_a_changed_source_builds_another(self):
        trace = self.random_trace(4, calls=50)
        experts.counts(trace, [experts.NEVER], None, native=True)
        built = sorted(os.listdir(self.dir))
        binaries = [name for name in built if name.startswith("expsim-")]
        self.assertEqual(len(binaries), 1)
        stamp = os.stat(os.path.join(self.dir, binaries[0])).st_mtime_ns
        experts.counts(trace, [experts.NEVER], None, native=True)
        self.assertEqual(os.stat(os.path.join(self.dir, binaries[0])).st_mtime_ns, stamp)

    def test_a_compiler_that_fails_says_its_last_line(self):
        trace = self.random_trace(5, calls=20)
        with mock.patch.object(experts, "COMPILER", "false"):
            with self.assertRaisesRegex(experts.ExpertsError, "could not build the C\\+\\+ simulator"):
                experts.counts(trace, [experts.NEVER], None, native=True)

    def test_a_missing_compiler_is_said(self):
        trace = self.random_trace(6, calls=20)
        with mock.patch.object(experts, "COMPILER", "no-such-compiler-here"):
            with self.assertRaisesRegex(experts.ExpertsError, "needs g\\+\\+"):
                experts.counts(trace, [experts.NEVER], None, native=True)

    def test_a_long_trace_goes_to_the_twin_by_itself_and_a_short_one_does_not(self):
        trace = self.random_trace(7, calls=60)
        with mock.patch.object(experts, "NATIVE_FROM_CALLS", 50):
            self.assertTrue(experts.use_native(trace, None))
        with mock.patch.object(experts, "NATIVE_FROM_CALLS", 500):
            self.assertFalse(experts.use_native(trace, None))
        self.assertTrue(experts.use_native(trace, True))
        self.assertFalse(experts.use_native(trace, False))


class RulesTest(unittest.TestCase):
    def test_the_default_table_is_the_one_the_hand_made_simulator_printed(self):
        names = [rule.name for rule in experts.default_rules()]
        self.assertEqual(names[:4], ["lru promote 8", "lru promote 3", "lru promote 16", "never moves"])
        self.assertEqual(len(names), 4 + 4 * 3 * 4 + 1)
        self.assertEqual(names[-1], "lru promote 8 stamped")  # the engine's own rule as its commit stamps a moved slot: the table's one addition to the hand-made simulator's
        self.assertIn("heat 128 x2.0 +2", names)
        self.assertEqual(len(set(names)), len(names))
        heat = next(rule for rule in experts.default_rules() if rule.name == "heat 128 x2.0 +2")
        self.assertEqual((heat.moves, heat.chunk_moves), (2, 12))
        engine = experts.default_rules()[0]
        self.assertEqual((engine.promote, engine.moves, engine.chunk_moves, engine.stamp), (8, 1, 6, False))

    def test_the_ceiling_rules_know_the_next_rows_and_no_option_of_the_engine_runs_them(self):
        rules = experts.ceiling_rules()
        self.assertEqual([rule.name for rule in rules], ["knows the next %d rows x1.0 +%d" % (half, more) for half in (64, 128, 256) for more in (1, 3)])
        self.assertEqual({(rule.kind, rule.times, rule.moves, rule.chunk_moves) for rule in rules}, {("future", 1.0, 2, experts.DEFAULT_CHUNK_MOVES)})
        self.assertEqual({rule.chunk_moves for rule in experts.ceiling_rules(chunk_moves=4)}, {4})
        self.assertEqual([experts.engine_option(rule) for rule in rules], [None] * 6)
        self.assertEqual(experts.engine_option(experts.future(128, 2.0, 2.0)), None)  # the margin of the engine's option does not make it one
        self.assertFalse({rule.name for rule in rules} & {rule.name for rule in experts.default_rules()})
        self.assertEqual([rule for rule in experts.default_rules() if rule.kind == "future"], [])

    def test_a_future_rule_with_a_window_that_is_no_number_of_rows_is_refused(self):
        for half in (0, -3):
            with self.subTest(half):
                with self.assertRaisesRegex(experts.ExpertsError, "window of a future rule"):
                    experts.future(half)
        with self.assertRaisesRegex(experts.ExpertsError, "moves"):
            experts.future(128, moves=-1)

    def test_the_chunk_moves_of_the_heat_rules_are_a_parameter(self):
        self.assertEqual({rule.chunk_moves for rule in experts.default_rules(chunk_moves=4) if rule.kind == "heat"}, {4})

    def test_only_a_heat_rule_with_the_patchs_margin_is_an_option_of_the_engine(self):
        self.assertEqual(experts.engine_option(experts.heat(128, 2.0, 2.0)), ["--expert-heat", "128"])
        self.assertIsNone(experts.engine_option(experts.heat(128, 1.5, 2.0)))
        self.assertIsNone(experts.engine_option(experts.heat(128, 2.0, 4.0)))
        self.assertIsNone(experts.engine_option(experts.lru(8)))
        self.assertIsNone(experts.engine_option(experts.NEVER))
        self.assertEqual(experts.engine_option(experts.heat(64.5, 2.0, 2.0)), None)  # the option takes whole rows

    def test_a_rule_that_cannot_be_run_is_refused_when_it_is_made(self):
        for make, text in ((lambda: experts.heat(0), "half-life"), (lambda: experts.heat(-5), "half-life"), (lambda: experts.heat(128, moves=-1), "moves"),
                           (lambda: experts.lru(0), "promote"), (lambda: experts.lru(8, chunk_moves=-2), "moves")):
            with self.subTest(text):
                with self.assertRaisesRegex(experts.ExpertsError, text):
                    make()

    def test_names_say_the_numbers(self):
        self.assertEqual(experts.lru(3).name, "lru promote 3")
        self.assertEqual(experts.heat(256, 1.0, 6.0).name, "heat 256 x1.0 +6")
        self.assertEqual(experts.heat(256, 1.5, 0.5).name, "heat 256 x1.5 +0.5")


class ReportTest(TraceBase):
    def rows(self):
        trace = experts.load(self.trace_file("a.trace", 8, 2, {0: [0, 1]}, lru_calls()))
        rules = [experts.lru(2), experts.lru(8), QUIET, experts.NEVER]
        return trace, experts.simulate(trace, rules, move_cost=3.0, native=False)

    def test_the_report_names_the_best_rule_and_what_it_saves_against_the_engines(self):
        trace, rows = self.rows()
        text = experts.markdown(trace, rows, move_cost=3.0, slots=None, program="python")
        engine = next(row for row in rows if row.rule.name == "lru promote 8")
        best = rows[0]
        self.assertIn("Best: %s" % best.rule.name, text)
        saved = 100 * (1 - best.cost / engine.cost)
        self.assertIn("%.0f %% less than the engine's rule (lru promote 8)" % saved, text)
        self.assertIn("python", text)
        self.assertIn("| lru promote 8 |", text)
        self.assertIn("a simulation", text)

    def test_the_report_says_what_the_best_saves_against_the_engines_rule_with_the_stamp_too_when_it_was_simulated(self):
        trace = experts.load(self.trace_file("a.trace", 8, 2, {0: [0, 1]}, lru_calls()))
        rows = experts.simulate(trace, [experts.lru(8), experts.lru(8, stamp=True), QUIET, experts.NEVER], native=False)
        stamped = next(row for row in rows if row.rule.name == "lru promote 8 stamped")
        text = experts.markdown(trace, rows, move_cost=3.0, slots=None, program="python")
        saved = 100 * (1 - rows[0].cost / stamped.cost)
        self.assertIn("the engine's rule with the stamp that its commit gives a moved slot (lru promote 8 stamped, figure %.1f): %.0f %% less" % (stamped.cost, saved), text)
        document = experts.document(trace, rows, move_cost=3.0, slots=None, program="python")
        self.assertEqual(document["engine_stamped"]["rule"], "lru promote 8 stamped")
        self.assertAlmostEqual(document["saved_percent_stamped"], saved)
        without = experts.document(trace, [row for row in rows if row.rule.stamp is False], move_cost=3.0, slots=None, program="python")
        self.assertEqual((without["engine_stamped"], without["saved_percent_stamped"]), (None, None))
        self.assertNotIn("with the stamp", experts.markdown(trace, [row for row in rows if row.rule.stamp is False], move_cost=3.0, slots=None, program="python"))

    def test_the_report_says_when_there_is_no_engine_rule_to_compare_with(self):
        trace, rows = self.rows()
        without = [row for row in rows if row.rule.name != "lru promote 8"]
        self.assertIn("No rule of the engine's (lru promote 8) was simulated: no saving to state", experts.markdown(trace, without, move_cost=3.0, slots=None, program="python"))

    def test_the_report_names_the_engine_option_of_the_best_rule_that_has_one(self):
        trace = experts.load(self.trace_file("a.trace", 8, 2, {0: [0, 1]}, lru_calls()))
        rows = experts.simulate(trace, [experts.lru(8), experts.heat(128, 2.0, 2.0), experts.NEVER], native=False)
        text = experts.markdown(trace, rows, move_cost=3.0, slots=None, program="python")
        self.assertIn("`--expert-heat 128`", text)

    def test_the_document_has_every_row_and_the_figures_the_next_step_reads(self):
        trace, rows = self.rows()
        document = experts.document(trace, rows, move_cost=3.0, slots=None, chunk_moves=12, program="python")
        self.assertEqual(document["move_cost"], 3.0)
        self.assertEqual(document["best"]["rule"], rows[0].rule.name)
        self.assertEqual(document["engine"]["rule"], "lru promote 8")
        self.assertAlmostEqual(document["saved_percent"], 100 * (1 - rows[0].cost / document["engine"]["cost"]))
        self.assertEqual([row["rule"] for row in document["rows"]], [row.rule.name for row in rows])
        self.assertEqual(set(document["rows"][0]), {"rule", "kind", "cold", "moves", "cost", "hit_percent"})
        self.assertEqual((document["trace"]["layers"], document["trace"]["decode_steps"], document["trace"]["experts"], document["trace"]["k"]), (1, 66, 8, 2))
        self.assertEqual((document["slots"], document["program"]), (2, "python"))
        json.dumps(document, allow_nan=False)


class CeilingReportTest(TraceBase):
    """What the simulator says about how far the best rule is from the best that any rule could do: the rules that know the next uses are simulated with the table and are not ranked in it."""

    def figures(self, ceiling: float | None = 102.0, option: float | None = 116.0, engine: float | None = 136.0) -> tuple:
        """(trace, table rows, the cheapest ceiling row) with the costs of the hand count of 2026-12-19: LRU 136, `--expert-heat 128` 116, a rule that knows the next 128 rows 102."""
        trace = experts.load(self.trace_file("a.trace", 8, 2, {0: [0, 1]}, lru_calls()))
        table = [experts.Row(rule, cost, 0.0, cost, 80.0) for rule, cost in ((experts.heat(128), option), (experts.lru(8), engine), (experts.NEVER, 300.0)) if cost is not None]
        return trace, sorted(table, key=lambda row: row.cost), None if ceiling is None else experts.Row(experts.future(128, 1.0, 1.0), ceiling, 0.0, ceiling, 90.0)

    def test_the_table_is_ranked_without_the_rules_that_know_the_next_uses_and_the_cheapest_of_them_is_the_ceiling(self):
        trace = experts.load(self.trace_file("a.trace", 8, 2, {0: [0, 1]}, lru_calls()))
        rules = [experts.lru(8), experts.heat(128, 2.0, 2.0), experts.NEVER]
        together = experts.simulate(trace, rules + experts.ceiling_rules(), native=False)
        table, ceiling = experts.split_ceiling(together)
        alone = experts.simulate(trace, rules, native=False)
        self.assertEqual([(row.rule.name, row.cost) for row in table], [(row.rule.name, row.cost) for row in alone])
        self.assertEqual(ceiling.rule.name, min((row for row in together if row.rule.kind == "future"), key=lambda row: row.cost).rule.name)
        self.assertEqual(ceiling.cost, min(row.cost for row in together if row.rule.kind == "future"))
        self.assertEqual(experts.split_ceiling(alone)[1], None)
        document = experts.document(trace, table, 3.0, None, "python", ceiling=ceiling)
        self.assertEqual([row["rule"] for row in document["rows"]], [row.rule.name for row in alone])
        self.assertEqual((document["best"], document["engine_option"]["rule"]), (document["rows"][0], "heat 128 x2.0 +2"))

    def test_the_document_has_the_ceiling_and_the_room_it_leaves_against_the_best_option_of_the_engine(self):
        trace, table, ceiling = self.figures()
        document = experts.document(trace, table, 3.0, None, "python", ceiling=ceiling)
        self.assertEqual(document["ceiling"], {"rule": "knows the next 128 rows x1.0 +1", "kind": "future", "cold": 102.0, "moves": 0.0, "cost": 102.0, "hit_percent": 90.0, "room_percent": 100 * (1 - 102 / 116)})
        self.assertEqual(round(document["ceiling"]["room_percent"]), 12)
        self.assertEqual((document["best"]["rule"], document["saved_percent"]), ("heat 128 x2.0 +2", 100 * (1 - 116 / 136)))  # what is ranked and saved stays what it was
        json.dumps(document, allow_nan=False)

    def test_the_room_is_null_without_an_option_of_the_engine_and_the_ceiling_is_null_when_it_was_not_simulated(self):
        trace, table, ceiling = self.figures(option=None)
        self.assertIsNone(experts.document(trace, table, 3.0, None, "python", ceiling=ceiling)["ceiling"]["room_percent"])
        trace, table, _ = self.figures()
        self.assertIsNone(experts.document(trace, table, 3.0, None, "python")["ceiling"])

    def test_the_room_is_how_much_less_the_ceiling_costs_than_a_rule_and_none_when_one_is_missing_or_free(self):
        _, table, ceiling = self.figures()
        self.assertAlmostEqual(experts.room_percent(ceiling, table[0]), 100 * (1 - 102 / 116))
        self.assertLess(experts.room_percent(experts.Row(experts.future(128), 120.0, 0.0, 120.0, 0.0), table[0]), 0)  # a rule that already costs less than the ceiling leaves none
        self.assertIsNone(experts.room_percent(None, table[0]))
        self.assertIsNone(experts.room_percent(ceiling, None))
        self.assertIsNone(experts.room_percent(ceiling, experts.Row(experts.NEVER, 0.0, 0.0, 0.0, 100.0)))

    def test_the_report_says_the_figure_and_how_much_of_it_the_engines_option_already_reaches(self):
        trace, table, ceiling = self.figures()
        text = experts.markdown(trace, table, 3.0, None, "python", ceiling=ceiling)
        self.assertIn("Room left: a rule that knows the uses of the next 128 rows (`knows the next 128 rows x1.0 +1`, which no engine can run) would cost 102.0.", text)
        self.assertIn("The best rule that the engine has an option for (heat 128 x2.0 +2) costs 116.0: the rule that knows the next uses costs 12 % less, so no better rule can save more than about 12 %", text)
        self.assertIn("it already goes 59 % of the way from the engine's rule (lru promote 8, 136.0) to that figure", text)  # (136 - 116) / (136 - 102)
        self.assertNotIn("knows the next 128 rows x1.0 +1 |", text)  # not a row of the table

    def test_the_report_says_when_there_is_no_option_no_engine_rule_or_no_room(self):
        trace, table, ceiling = self.figures(option=None)
        self.assertIn("No rule of the table is an option of the engine to put against it", experts.markdown(trace, table, 3.0, None, "python", ceiling=ceiling))
        trace, table, ceiling = self.figures(engine=None)
        text = experts.markdown(trace, table, 3.0, None, "python", ceiling=ceiling)
        self.assertIn("costs 12 % less", text)
        self.assertNotIn("of the way", text)
        trace, table, ceiling = self.figures(ceiling=120.0)
        self.assertIn("costs 116.0, no more than that figure: a rule that knows the next uses leaves no room for a better one", experts.markdown(trace, table, 3.0, None, "python", ceiling=ceiling))

    def test_no_sentence_without_a_ceiling(self):
        trace, table, _ = self.figures()
        self.assertNotIn("knows the uses of the next", experts.markdown(trace, table, 3.0, None, "python"))


class SimulateCommandTest(TraceBase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.dir, "cache")})  # the GPU lock of the command is a file here, never the machine's
        patch.start()
        self.addCleanup(patch.stop)

    def cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def test_it_writes_sim_md_and_sim_json_beside_the_trace_and_names_them(self):
        path = self.trace_file("a.trace", 8, 2, {0: [0, 1]}, lru_calls())
        code, out, err = self.cli("experts", "simulate", path, "--python")
        self.assertEqual((code, err), (0, ""))
        for name in ("SIM.md", "SIM.json"):
            self.assertTrue(os.path.exists(os.path.join(self.dir, name)))
            self.assertIn("file: %s" % os.path.join(self.dir, name), out)
        with open(os.path.join(self.dir, "SIM.json"), encoding="utf-8") as stream:
            document = json.load(stream)
        self.assertEqual(document["rows"][0]["rule"], document["best"]["rule"])
        self.assertIn("best: ", out)
        self.assertEqual(len(document["rows"]), len(experts.default_rules()))  # the ceiling's rules are not in the table
        self.assertEqual(document["ceiling"]["kind"], "future")
        self.assertIn("ceiling: %s, figure %.1f" % (document["ceiling"]["rule"], document["ceiling"]["cost"]), out)
        with open(os.path.join(self.dir, "SIM.md"), encoding="utf-8") as stream:
            self.assertIn("a rule that knows the uses of the next", stream.read())

    def test_the_directory_slots_and_move_cost_are_options(self):
        path = self.trace_file("a.trace", 8, 2, {0: [0, 1]}, lru_calls())
        other = os.path.join(self.dir, "out")
        code, out, err = self.cli("experts", "simulate", path, "--python", "--out", other, "--slots", "1", "--move-cost", "1.5", "--chunk-moves", "4")
        self.assertEqual((code, err), (0, ""))
        with open(os.path.join(other, "SIM.json"), encoding="utf-8") as stream:
            document = json.load(stream)
        self.assertEqual((document["slots"], document["move_cost"], document["chunk_moves"]), (1, 1.5, 4))

    def test_a_file_that_is_missing_or_not_a_trace_or_a_bad_option_is_one_line_and_exit_one(self):
        noise = os.path.join(self.dir, "noise")
        with open(noise, "wb") as stream:
            stream.write(bytes(range(200)))
        for argv, pattern in ((("experts", "simulate", os.path.join(self.dir, "none")), "none"),
                              (("experts", "simulate", noise), "is not a trace of experts"),
                              (("experts", "simulate", self.trace_file("a.trace", 8, 2, {0: [0, 1]}, lru_calls()), "--slots", "0"), "slots must be at least 1")):
            with self.subTest(pattern):
                code, out, err = self.cli(*argv)
                self.assertEqual((code, out), (1, ""))
                self.assertRegex(err, r"^overgear: .*%s" % pattern)
                self.assertEqual(err.count("\n"), 1)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "SIM.md")))

    def test_the_command_waits_for_the_gpu_lock_so_that_no_measurement_runs_beside_it(self):
        path = self.trace_file("a.trace", 8, 2, {0: [0, 1]}, lru_calls())
        locks = []

        @contextlib.contextmanager
        def lock(lock_path, wait_note=None):
            locks.append(lock_path)
            yield 0.0

        with mock.patch.object(gate, "gpu_lock", lock):
            code, _, err = self.cli("experts", "simulate", path, "--python")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(locks), 1)
        self.assertTrue(locks[0].endswith(os.path.join("gpu-gate", "gpu.lock")))

    def test_the_simulator_is_a_step_of_its_own_for_the_load_log_and_is_refused_by_it_after_a_power_off(self):
        """Review 8, finding 4: a long step of the CPU that holds the lock is under the load log, with a name, as a hold is."""
        path = self.trace_file("a.trace", 8, 2, {0: [0, 1]}, lru_calls())
        steps = []

        @contextlib.contextmanager
        def watching(step, campaign=None, note=print, **more):
            steps.append(step)
            yield

        with mock.patch.object(powerlog, "watching", watching):
            code, _, err = self.cli("experts", "simulate", path, "--python")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(steps, ["overgear experts simulate %s" % os.path.basename(os.path.dirname(os.path.abspath(path)))])

        def refused(step, campaign=None, note=print, **more):
            raise powerlog.PowerOffError("the machine went off at 01:05 with this step under way: %s" % step)

        with mock.patch.object(powerlog, "watching", refused):
            code, out, err = self.cli("experts", "simulate", path, "--python")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("with this step under way: overgear experts simulate", err)


class TraceJobBase(PhasesBase):
    """The campaign `t1` with its intake done, and an arm file of strata-nemochonk for the registered model."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(workloads, "verify_frozen")  # the bodies of the workload ccn are in the lab, not in a test's temporary cache
        patch.start()
        self.addCleanup(patch.stop)
        self.c.start_phase("intake")
        self.c.decide("intake", "ok")
        self.arm_file = self.spec_file("base", engine="strata-nemochonk", options={"max_context": 1048576}, config_patch={"strata_nemochonk": {"extra_args": ["--chunk", "1024"]}},
                                       workloads=["u2"])

    def experts_dir(self) -> str:
        return os.path.join(self.c.dir, "experts")

    def patch_jobs(self) -> list:
        started = []
        for patch in (mock.patch.object(jobs, "submit", side_effect=lambda dossier, argv: started.append((dossier.state["slug"], list(argv))) or "j1"),
                      mock.patch.object(jobs, "announce", side_effect=lambda dossier, job, command="wait": print("announced %s %s" % (dossier.state["slug"], job))),
                      mock.patch.object(phases, "check_arms", return_value={})):
            patch.start()
            self.addCleanup(patch.stop)
        return started


class TraceCommandTest(TraceJobBase):
    def test_it_submits_the_job_with_everything_the_job_needs(self):
        started = self.patch_jobs()
        code, out, err = self.cli("experts", "trace", "t1", self.arm_file, "--name", "t1x", "--workloads", "u2,ccn", "--variant", "nc-trace", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(started, [("t1", ["experts", "trace-run", "t1", os.path.abspath(self.arm_file), "t1x", "--workloads", "u2,ccn", "--variant", "nc-trace"])])
        self.assertIn("announced t1 j1", out)

    def test_the_default_workloads_are_the_ones_of_the_hand_made_trace_and_there_is_no_variant(self):
        started = self.patch_jobs()
        code, _, err = self.cli("experts", "trace", "t1", self.arm_file, "--name", "t1x", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(started[0][1], ["experts", "trace-run", "t1", os.path.abspath(self.arm_file), "t1x", "--workloads", "u2,u5,ccn"])

    def refused(self, pattern: str, *argv: str) -> None:
        started = self.patch_jobs()
        code, out, err = self.cli("experts", "trace", *argv, "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*%s" % pattern)
        self.assertEqual(err.count("\n"), 1)
        self.assertEqual(started, [])
        self.assertFalse(os.path.exists(self.experts_dir()))

    def test_it_refuses_an_arm_of_another_engine(self):
        self.refused("only strata-nemochonk", "t1", self.spec_file("lv"), "--name", "t1x")

    def test_it_refuses_an_unknown_workload_and_a_name_that_has_a_directory(self):
        self.refused("unknown workload 'nope'", "t1", self.arm_file, "--name", "t1x", "--workloads", "u2,nope")
        os.makedirs(os.path.join(self.experts_dir(), "t1x"))
        started = self.patch_jobs()
        code, _, err = self.cli("experts", "trace", "t1", self.arm_file, "--name", "t1x", "--root", self.root)
        self.assertEqual(code, 1)
        self.assertRegex(err, "trace 't1x' exists")
        self.assertEqual(started, [])

    def test_it_refuses_an_arm_that_already_names_the_trace_flag_and_a_campaign_whose_intake_is_not_done(self):
        self.refused("--expert-trace", "t1", self.spec_file("had", engine="strata-nemochonk", config_patch={"strata_nemochonk": {"extra_args": ["--expert-trace", "x"]}}), "--name", "t1x")
        other = self.second_campaign("m-pending")
        self.refused("intake is pending", other.state["slug"], self.arm_file, "--name", "t1x")

    def test_it_refuses_the_model_that_drives_the_campaign(self):
        with mock.patch.object(handoff, "refuse_own_driver", side_effect=handoff.HandoffError("it drives")):
            self.refused("it drives", "t1", self.arm_file, "--name", "t1x")


class TraceRunTest(TraceJobBase):
    def setUp(self):
        super().setUp()
        self.specs = []

    @contextlib.contextmanager
    def fake_hold(self, *args, **kwargs):
        yield None

    def run_arm_that(self, writes: bool = True, failed: str | None = None):
        """`arms.run_arm` that records the spec it was given and writes the trace that the engine would to the path of `--expert-trace`."""

        def run(spec, out_dir, rules, config, root="/", note=print, invariants=None, **kwargs):
            self.specs.append((spec, out_dir))
            words = spec.config_patch["strata_nemochonk"]["extra_args"]
            target = words[words.index("--expert-trace") + 1]
            if writes:
                write_trace(target, 8, 2, {0: [0, 1]}, lru_calls())
            os.makedirs(os.path.join(out_dir, spec.name), exist_ok=True)
            return {"failed": failed, "name": spec.name}

        return run

    def run_job(self, *extra: str, run=None) -> tuple:
        with mock.patch.object(series, "gpu_hold", self.fake_hold), mock.patch.object(series, "_wait_for_quiet"), mock.patch.object(launcher, "check_held"), \
                mock.patch.object(arms, "run_arm", run or self.run_arm_that()):
            return self.cli("experts", "trace-run", "t1", self.arm_file, "t1x", *extra, "--root", self.root)

    def test_the_arm_runs_with_the_trace_flag_the_workloads_and_the_variant_and_the_trace_is_kept_whole(self):
        code, out, err = self.run_job("--workloads", "u2,ccn", "--variant", "nc-trace")
        self.assertEqual((code, err), (0, ""))
        (spec, out_dir), = self.specs
        self.assertEqual((spec.name, spec.engine, spec.workloads, spec.variant), ("t1x", "strata-nemochonk", ["u2", "ccn"], "nc-trace"))
        words = spec.config_patch["strata_nemochonk"]["extra_args"]
        self.assertEqual(words[:2], ["--chunk", "1024"])  # what the arm file said stays
        partial = os.path.join(self.experts_dir(), "t1x", "expert.trace.partial")
        self.assertEqual(words[2:], ["--expert-trace", partial])
        self.assertEqual(out_dir, os.path.join(self.experts_dir(), "t1x", "arm"))
        trace = os.path.join(self.experts_dir(), "t1x", "expert.trace")
        self.assertTrue(os.path.exists(trace))
        self.assertFalse(os.path.exists(partial))
        self.assertEqual(experts.load(trace).decode_steps, 66)
        self.assertIn("file: %s" % trace, out)
        self.assertIn("next: scripts/overgear experts simulate %s" % trace, out)

    def test_the_journal_says_which_arm_made_the_trace(self):
        self.run_job()
        with open(os.path.join(self.c.dir, "DIARIO.md"), encoding="utf-8") as stream:
            text = stream.read()
        self.assertIn(" experts\n", text)
        self.assertIn("t1x", text)

    def test_a_failed_arm_leaves_no_trace_and_exit_one_with_the_reason(self):
        code, out, err = self.run_job(run=self.run_arm_that(writes=True, failed="engine died"))
        self.assertEqual(code, 1)
        self.assertRegex(err, r"overgear: trace t1x failed: engine died")
        self.assertFalse(os.path.exists(os.path.join(self.experts_dir(), "t1x", "expert.trace")))

    def test_an_engine_that_wrote_no_trace_is_said(self):
        code, out, err = self.run_job(run=self.run_arm_that(writes=False))
        self.assertEqual(code, 1)
        self.assertRegex(err, "the engine wrote no trace")
        self.assertRegex(err, "--expert-trace")

    def test_a_trace_that_exists_is_not_made_again(self):
        self.run_job()
        self.specs.clear()
        code, out, err = self.run_job()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.specs, [])
        self.assertIn("done before, skipped", out)


if __name__ == "__main__":
    unittest.main()
