"""Tests of the counters that an engine prints of itself.

The logs are written here with the lines that llama.cpp's server prints when a request ends. The figures are those of the first requests of `u2` in two arms of one model of 2026-12-21: `PLAIN` as the launcher
starts it, 3 drafts a step, and `CUTOFF` with `--spec-draft-p-min 0.5` beside them. The record of a request is made from its lines, as an arm makes it. The arms of `DraftCostTest` are real records of that
campaign (`fixtures/counters/`, in the places that they had in its dossier): their requests keep only what says their steps, and the end of the engine's log is left out. No engine and no GPU.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from firemine import matrix
from overgear import changes, counters, logs, trees
from overgear.counters import CountersError

# (`graphs reused` at the end of the request, the drafts accepted, the drafts generated, tok/s) of requests of 256 tokens; the first is the warm-up.
PLAIN = ((101, 150, 309, 70.89), (221, 131, 368, 60.17), (320, 153, 305, 72.84), (420, 153, 306, 72.91))
CUTOFF = ((37, 130, 175, 58.51), (95, 110, 189, 51.13), (133, 143, 179, 65.35), (176, 134, 201, 60.63), (209, 141, 193, 63.70))
REUSE, REALLOC, KERNEL = "graph-reuse", "graph-realloc", "kernel-time"
# A dossier whose arms say what a draft costs: the base of a round, with 3 drafts a step, and its explorations with 2, 4 and 5; beside them that base with a floor of 0.5 on a draft's probability, and with the
# Vulkan logger.
MEASURED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "counters", "muse-glimmer-1-5-30b-heretic-q4-k-m")
THREE, TWO, FOUR, FIVE = "improve-r1-pair/base1", "explore/improve-r1-e4", "explore/improve-r1-e5", "explore/improve-r1-e6"
FLOOR, LOGGER = "explore/improve-r1-e3", "improve-r1-profile/base-perf"


def ended(reused: int | None, accepted: int, drafted: int, rate: float, tokens: int = 256, reallocs: tuple = (0, 0)) -> str:
    """The lines of a request that ended; without the two of its graphs when `reused` is None. `reallocs` are the two counts of `graph reallocs`: with the size as it was, with another."""
    lines = ["prompt eval time =     416.29 ms /   197 tokens (    2.11 ms per token,   473.23 tokens per second)",
             f"       eval time = {1000 * tokens / rate:10.2f} ms / {tokens:5d} tokens ({1000 / rate:8.2f} ms per token, {rate:8.2f} tokens per second)"]
    if reused is not None:
        lines += [f"   graphs reused = {reused:10d}", "  graph reallocs = %10d    / %5d        (same size) / (changed size)" % reallocs]
    lines.append(f"draft acceptance = {accepted / drafted:.5f} ({accepted:5d} accepted / {drafted:5d} generated), mean len =  2.51")
    return "".join(f"0.07.802.648 I slot print_timing: id  0 | task 0 | {line}\n" for line in lines)


def arm_of(requests: list, untimed: int = 1, start: str = "0.00.044.248 I srv  llama_server: initializing ...\n", workload: str = "u2", **record) -> tuple:
    """(the engine's log, the record) of an arm of llama-vulkan: `start` and then the lines of each of `requests`, whose first `untimed` are the warm-up."""
    log, made = start, []
    for index, lines in enumerate(requests):
        made.append({"workload": workload, "timed": index >= untimed, "engine": logs.parse("llama-vulkan", lines), "log_spans": {"engine.log": [len(log), len(log) + len(lines)]}})
        log += lines
    return log, {"engine": "llama-vulkan", "env_set": {}, "requests": made, **record}


def measured(*names: str) -> list:
    """The arms of `MEASURED` with these names, `[(name, its record), ...]`, as `overgear.clues.arm_records` gives those of a campaign."""
    found = []
    for name in names:
        first, second = name.split("/")
        directory = ("explore", second) if first == "explore" else ("series", first, "arms", second)
        with open(os.path.join(MEASURED, *directory, "arm.json"), encoding="utf-8") as handle:
            found.append((name, json.load(handle)))
    return found


def start_of(record: dict) -> dict:
    """The `start` that PROFILE.json has of the arm of `record`."""
    flags = {flag: value for flag, value in changes.start_flags(record["argv"]).items() if flag != "--port"}
    return {"options": record["options"], "flags": flags, "env": record["env_set"], "ubatch": 512, "threads": 16}


class ReadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.table = counters.load_table()

    def read(self, log: str, record: dict) -> dict:
        """What the counters of the repository's table say of the arm (`arm_of`)."""
        with open(os.path.join(self.dir, "engine.log"), "w", encoding="utf-8") as handle:
            handle.write(log)
        return counters.read(self.dir, record, self.table)

    def outside(self, found: dict) -> dict:
        """The workloads that are outside the bound of each counter, the worst first."""
        return {counter["id"]: [workload for workload, _ in counters.outside(counter, found[counter["id"]])] for counter in self.table if counter["id"] in found}

    def test_a_cumulative_counter_is_the_difference_between_two_requests(self):
        found = self.read(*arm_of([ended(*request) for request in CUTOFF[:4]]))
        self.assertEqual(found, {REUSE: {"u2": {"count": 139, "steps": 381, "requests": 3, "value": 0.365}}, REALLOC: {"u2": {"count": 0, "steps": 381, "requests": 3, "value": 0.0}}})
        self.assertEqual(self.outside(found), {REUSE: ["u2"], REALLOC: []})

    def test_an_arm_that_reuses_its_graphs_is_none(self):
        found = self.read(*arm_of([ended(*request) for request in PLAIN]))
        self.assertEqual(found[REUSE], {"u2": {"count": 319, "steps": 331, "requests": 3, "value": 0.964}})
        self.assertEqual(self.outside(found), {REUSE: [], REALLOC: []})

    def test_a_counter_that_begins_again_counts_from_zero(self):
        begun_again = [CUTOFF[0], CUTOFF[1], (38, *CUTOFF[2][1:]), (81, *CUTOFF[3][1:])]  # 58 graphs, then 38 and 43 of an engine that was started again
        self.assertEqual(self.read(*arm_of([ended(*request) for request in begun_again]))[REUSE], {"u2": {"count": 139, "steps": 381, "requests": 3, "value": 0.365}})

    def test_a_request_without_the_line_is_not_counted(self):
        """Neither is the one after it: its figure has the count of both. The next one is."""
        requests = [ended(*request) for request in CUTOFF]
        requests[2] = ended(None, *CUTOFF[2][1:])
        self.assertEqual(self.read(*arm_of(requests))[REUSE], {"u2": {"count": 58 + 33, "steps": 146 + 115, "requests": 2, "value": 0.349}})
        log, record = arm_of([ended(*request) for request in CUTOFF])
        for change, why in ((lambda request: request.pop("log_spans"), "an arm of before the spans"), (lambda request: request.update(log_spans={}), "the log had not grown")):
            with self.subTest(why):
                change(record["requests"][2])
                self.assertEqual(self.read(log, record)[REUSE]["u2"]["requests"], 2)
        record["requests"][1]["engine"] = {"requests": 0}  # the figure is there, and nobody knows its steps
        self.assertEqual(self.read(log, record), {REUSE: {"u2": {"count": 33, "steps": 115, "requests": 1, "value": 0.287}}, REALLOC: {"u2": {"count": 0, "steps": 115, "requests": 1, "value": 0.0}}})

    def test_what_the_engine_counted_before_the_first_record_is_not_the_first_requests(self):
        """The requests of a probe leave no record, and `w4` has no warm-up: its first request is timed."""
        found = self.read(*arm_of([ended(*request) for request in PLAIN[1:]], untimed=0, workload="w4", start=ended(37, *PLAIN[0][1:]) + ended(*PLAIN[0])))
        self.assertEqual(found[REUSE], {"w4": {"count": 319, "steps": 331, "requests": 3, "value": 0.964}})
        found = self.read(*arm_of([ended(*request) for request in PLAIN[:3]], untimed=0))
        self.assertEqual(found[REUSE]["u2"]["count"], 320)

    def test_the_micro_batches_of_a_long_prompt_are_in_the_figure(self):
        """`w4` of an arm of 2026-12-14 at `-ub 128`: its cold request counts 420 graphs, 72 of the decode, as each of the two that follow, and 348 of the 700 micro-batches of its prompt. What the decode builds
        again does not show under them: were it every step, the figure would be within the bound."""
        for why, reused, value in (("as it ran", (4642, 4714, 4786), 2.442), ("were every step to build its graph", (4570, 4570, 4570), 1.506)):
            with self.subTest(why):
                log, record = arm_of([ended(figure, 51, 75, 116, tokens=128) for figure in reused], untimed=0, workload="w4", start=ended(4222, 242, 268, 152.99, tokens=512))
                found = self.read(log, record)
                self.assertEqual(found[REUSE], {"w4": {"count": reused[-1] - 4222, "steps": 231, "requests": 3, "value": value}})
                self.assertEqual(self.outside(found), {REUSE: [], REALLOC: []})

    def test_the_second_count_of_the_reallocations_is_the_one_that_is_read(self):
        requests = [ended(*request, reallocs=(5 * index, 0)) for index, request in enumerate(PLAIN)]
        self.assertEqual(self.outside(self.read(*arm_of(requests)))[REALLOC], [])
        requests[3] = ended(*PLAIN[3], reallocs=(15, 1))
        found = self.read(*arm_of(requests))
        self.assertEqual(found[REALLOC], {"u2": {"count": 1, "steps": 331, "requests": 3, "value": 0.333}})
        self.assertEqual(self.outside(found), {REUSE: [], REALLOC: ["u2"]})

    def test_the_kernel_time_is_read_from_the_record_of_each_request(self):
        """It needs no log: the figure is of the engine's process, and `arm.json` has it."""
        _, record = arm_of([ended(*request) for request in PLAIN])
        for request, busiest in zip(record["requests"], (9000, 700, 900, 720)):  # the warm-up is not counted
            request["kernel_ms"] = {"busiest": busiest, "all": 5 * busiest}
        found = counters.read(self.dir, record, self.table)
        self.assertEqual(found, {KERNEL: {"u2": {"count": 2320, "steps": 331, "requests": 3, "value": 7.009}}})
        self.assertEqual(self.outside(found), {KERNEL: []})
        for request in record["requests"][1:]:
            request["kernel_ms"]["busiest"] = 7000
        self.assertEqual(self.outside(counters.read(self.dir, record, self.table)), {KERNEL: ["u2"]})
        record["requests"][1]["kernel_ms"] = None  # it could not be read
        self.assertEqual(counters.read(self.dir, record, self.table)[KERNEL]["u2"]["requests"], 2)
        self.assertEqual(counters.read(self.dir, {**record, "env_set": {"GGML_VK_PERF_LOGGER": "1"}}, self.table), {})

    def test_an_arm_that_changes_the_size_of_its_batches_on_purpose_is_not_judged_by_the_graphs_that_it_reuses(self):
        log, record = arm_of([ended(*request) for request in CUTOFF], argv=["llama-server", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.5"])
        self.assertEqual(set(self.read(log, record)), {REALLOC})  # the bound of the other counter is for it too
        self.assertEqual(self.outside(self.read(log, {**record, "argv": ["llama-server", "--spec-draft-n-max", "3"]})), {REUSE: ["u2"], REALLOC: []})

    def test_what_is_not_read(self):
        log, record = arm_of([ended(*request) for request in CUTOFF])
        for why, text, change in (("an arm with the Vulkan logger", log, {"env_set": {"GGML_VK_PERF_LOGGER": "1"}}), ("a record that does not say its variables", log, {"env_set": None}),
                                  ("a log over 8 MiB", log + "x" * counters.MAX_LOG_BYTES, {}), ("another engine", log, {"engine": "strata-q4"}), ("an arm with no requests", log, {"requests": []})):
            with self.subTest(why):
                self.assertEqual(self.read(text, {**record, **change}), {})
        with self.subTest("an arm with no log"):
            self.assertEqual(counters.read(os.path.join(self.dir, "gone"), record, self.table), {})
        for tokens, steps in ((179, {}), (180, {REUSE: 50, REALLOC: 50})):
            with self.subTest("a workload of fewer than 50 steps", steps=tokens - 130):
                found = self.read(*arm_of([ended(*CUTOFF[0]), ended(95, 130, 189, 51.13, tokens=tokens)]))
                self.assertEqual({name: by_workload["u2"]["steps"] for name, by_workload in found.items()}, steps)

    def test_a_counter_that_is_not_cumulative_is_each_requests_own(self):
        table = [{**self.table[0], "cumulative": False}, {**self.table[0], "id": "a-request", "cumulative": False, "per": "request"}]
        log, record = arm_of([ended(*request) for request in CUTOFF[:4]])
        self.read(log, record)
        found = counters.read(self.dir, record, table)
        self.assertEqual((found[REUSE]["u2"]["count"], found[REUSE]["u2"]["value"], found["a-request"]["u2"]["value"]), (95 + 133 + 176, 1.06, 134.667))

    def test_the_worst_workload_is_the_first(self):
        found = {"u2": {"value": 0.7}, "u5": {"value": 0.35}, "cc": {"value": 0.8}, "w4": {"value": 0.66}}
        self.assertEqual([name for name, _ in counters.outside({"min": 0.8}, found)], ["u5", "w4", "u2"])  # what is on the bound is within it
        self.assertEqual([name for name, _ in counters.outside({"max": 0.66}, found)], ["cc", "u2"])

    def test_the_milliseconds_of_a_step(self):
        _, record = arm_of([ended(*request) for request in CUTOFF[:4]])
        self.assertEqual({workload: round(ms, 2) for workload, ms in counters.step_ms(record["requests"]).items()}, {"u2": 34.51})
        record["requests"] += [{"workload": "cc", "timed": True, "engine": {"requests": 0}}, {"workload": "w4", "timed": True, "engine": None}]  # nobody knows their steps
        self.assertEqual(set(counters.step_ms(record["requests"])), {"u2"})


class DraftCostTest(unittest.TestCase):
    """What one draft more costs a step, on arms that ran: `arms` is the base and the explorations of its number of drafts, `start` that of the base."""

    def setUp(self):
        self.arms = measured(THREE, TWO, FOUR, FIVE)
        self.start = start_of(self.arms[0][1])

    def cost(self, arms: list | None = None, start: dict | None = None) -> dict | None:
        """The cost by `arms` with its figures to two decimals."""
        found = counters.draft_cost(self.arms if arms is None else arms, start or self.start)
        return found and {key: round(value, 2) if isinstance(value, float) else value for key, value in found.items()}

    def changed(self, name: str, **fields) -> list:
        """`arms` with some fields of one of them replaced."""
        return [(each, {**record, **fields} if each == name else record) for each, record in self.arms]

    @staticmethod
    def faster(record: dict, factor: float, *workloads: str) -> list:
        """The requests of the arm with those of `workloads` (all of them without one) made `factor` times as fast."""
        return [{**each, "engine": {**each["engine"], "eval_tok_s": each["engine"]["eval_tok_s"] * factor}} if not workloads or each["workload"] in workloads else each for each in record["requests"]]

    def test_the_cost_of_a_draft_on_the_measured_arms(self):
        names = [THREE, TWO, FOUR, FIVE]
        self.assertEqual(self.cost(), {"cutoff": 0.14, "workload": "u2", "draft_ms": 2.12, "token_ms": 14.85, "arms": names})  # the smallest of the three
        for workload, cutoff, draft_ms, token_ms in (("u2", 0.14, 2.12, 14.85), ("u5", 0.19, 2.18, 11.53), ("cc", 0.23, 2.64, 11.46)):
            with self.subTest(workload):
                alone = [(name, {**record, "requests": [each for each in record["requests"] if each["workload"] == workload]}) for name, record in self.arms]
                self.assertEqual(self.cost(alone), {"cutoff": cutoff, "workload": workload, "draft_ms": draft_ms, "token_ms": token_ms, "arms": names})

    def test_an_arm_with_a_cutoff_another_ubatch_another_binary_or_a_logger_is_no_point(self):
        self.assertEqual(self.cost([*measured(FLOOR, LOGGER), *self.arms]), self.cost())
        without, five = self.cost(self.arms[:3]), self.arms[3][1]
        self.assertNotEqual(without, self.cost())
        silent, untold = ([{**each, "engine": {key: value for key, value in each["engine"].items() if not key.startswith(gone)}} for each in five["requests"]] for gone in ("draft_", "eval_tok_s"))
        for why, fields in (("a cutoff", {"argv": [*five["argv"], "--spec-draft-p-min", "0.14"]}), ("another micro-batch", {"argv": [*five["argv"], "-ub", "2048"]}),
                            ("the logger", {"env_set": {**five["env_set"], "GGML_VK_PERF_LOGGER": "1"}}), ("another variable", {"env_set": {**five["env_set"], "GGML_VK_DISABLE_FUSION": "1"}}),
                            ("the binary of before", {"binary_sha256": "0" * 64, "started": "2026-12-20T17:48:59+01:00"}), ("it failed", {"failed": "the engine died"}),
                            ("it drafted nothing", {"requests": silent}), ("it said no time", {"requests": untold}), ("a probe", {"requests": []}), ("it never started", {"argv": None, "requests": None})):
            with self.subTest(why):
                self.assertEqual(self.cost(self.changed(FIVE, **fields)), without)
        self.assertIsNone(self.cost(self.changed(FIVE, binary_sha256="1" * 64)))  # the newest arm has another binary: it is alone, and the arms of the engine before it say nothing of this one
        self.assertEqual(self.cost(self.changed(FIVE, argv=[word if word != "18110" else "18200" for word in five["argv"]])), self.cost())  # the port is no setting

    def test_one_spec_a_slope_that_is_not_above_zero_or_a_profile_without_a_start_is_no_cost(self):
        five = self.arms[3][1]
        self.assertIsNone(self.cost([self.arms[0], ("improve-r1-pair/base2", self.arms[0][1])]))
        self.assertIsNone(self.cost([self.arms[0], (FIVE, {**five, "requests": self.faster(five, 1.2)})]))
        self.assertEqual(self.cost([self.arms[0], (FIVE, {**five, "requests": self.faster(five, 1.2, "u2", "cc")})])["workload"], "u5")  # a workload that says it is enough
        self.assertIsNone(counters.draft_cost(self.arms, None))
        self.assertIsNone(self.cost([]))

    def test_without_an_arm_at_the_starts_own_number_nobody_knows_what_a_token_costs(self):
        self.assertIsNone(self.cost(self.arms[1:]))
        self.assertEqual(self.cost(self.arms[1:], start_of(self.arms[3][1])), {"cutoff": 0.15, "workload": "u2", "draft_ms": 2.15, "token_ms": 14.81, "arms": [TWO, FOUR, FIVE]})  # as a start with 5 drafts reads them

    def test_an_engine_that_a_round_tried_after_the_start_hides_no_arm_of_it(self):
        """A patch that a round tries runs the start's own words, later than every arm of the start and on a binary of its own: the companions of the start's profile say which binary the start is of."""
        later = {"binary_sha256": "1" * 64, "started": "2026-12-21T19:00:00+01:00"}
        [companion], tried = measured(LOGGER), ("explore/improve-r1-e7", {**self.arms[0][1], **later})
        self.assertIsNone(self.cost([*self.arms, tried]))  # without a companion the newest arm says it
        self.assertEqual(self.cost([*self.arms, companion, tried]), self.cost())
        again = {**companion[1], **later, "env_set": {**companion[1]["env_set"], "GGML_VK_PERF_LOGGER_CONCURRENT": "1"}}
        self.assertIsNone(self.cost([*self.arms, companion, tried, ("improve-r2-profile/base-conc", again)]))  # the start was profiled again, on that binary
        for why, fields in (("of a start with 5 drafts", {"argv": self.arms[3][1]["argv"]}), ("of a start with one variable more", {"env_set": {**again["env_set"], "GGML_VK_DISABLE_FUSION": "1"}}),
                            ("that failed", {"failed": "the engine died"})):
            with self.subTest("a companion " + why):
                self.assertEqual(self.cost([*self.arms, companion, tried, ("improve-r2-profile/base-conc", {**again, **fields})]), self.cost())

    def test_two_numbers_that_draft_the_same_are_no_two_points(self):
        """llama.cpp takes a number over what the drafter writes at once down to that: the drafts a step of the two arms then differ by chance, and so do their milliseconds."""
        name, five = self.arms[3]
        for why, requests in (("the same drafts", five["requests"]), ("by chance", [{**each, "engine": {**each["engine"], "draft_generated": each["engine"]["draft_generated"] + 1}} for each in self.faster(five, 0.99)])):
            with self.subTest(why):
                deeper = {**five, "argv": [word if word != "5" else "9" for word in five["argv"]], "requests": requests}
                self.assertIsNone(self.cost([(name, five), ("explore/deeper", deeper)], start_of(five)))


class TableTest(unittest.TestCase):
    def test_the_table_of_the_repository(self):
        table = {counter["id"]: counter for counter in counters.load_table()}
        self.assertEqual({name: (table[name]["cumulative"], table[name]["per"], table[name].get("min"), table[name].get("max")) for name in (REUSE, REALLOC)},
                         {REUSE: (True, "step", 0.8, None), REALLOC: (True, "request", None, 0)})
        for name in (REUSE, REALLOC):
            self.assertEqual(set(table[name]["engines"]), set(trees.LLAMA_ENGINES))
        self.assertEqual((table[KERNEL]["of"], table[KERNEL]["per"]), ("kernel_ms", "step"))
        self.assertEqual(set(table[KERNEL]["engines"]), {engine for engine in trees.LLAMA_ENGINES if engine.endswith("-vulkan")})
        self.assertEqual(len(table), len(counters.load_table()))  # an id is of one counter
        for counter in table.values():
            with self.subTest(counter["id"]):
                self.assertLessEqual(set(counter["engines"]), set(matrix.ENGINES))
                self.assertTrue(counter["why"].strip() and counter["italian"].strip())

    def test_a_table_that_cannot_be_used_is_one_line(self):
        good = next(counter for counter in counters.load_table() if counter["id"] == REUSE)
        wrong = ["x", {key: value for key, value in good.items() if key != "why"}, {key: value for key, value in good.items() if key != "min"}, {**good, "max": 1}, {**good, "per": "token"}, {**good, "cumulative": "no"}, {**good, "unless": "spec-draft-p-min"}, {**good, "of": "kernel_ms"},
                 {**{key: value for key, value in good.items() if key not in ("re", "cumulative")}, "of": "user_ms"}]
        cases = [("{", "cannot read .*counters.json: .*put a good copy of it back"), ("[]", "is not {schema: 1, counters}; "), ('{"schema": 2, "counters": []}', "is not {schema: 1, counters}; "),
                 ('{"schema": 1, "counters": {}}', "is not {schema: 1, counters}; "), *((json.dumps({"schema": 1, "counters": [counter]}), "is not {id, engines, re and cumulative ") for counter in wrong),
                 (json.dumps({"schema": 1, "counters": [{**good, "re": "("}]}), "the expression of graph-reuse is wrong: "),
                 (json.dumps({"schema": 1, "counters": [{**good, "re": r"(\d+) / (\d+)"}]}), "the expression of graph-reuse has 2 groups")]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "counters.json")
            for text, why in cases:
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(text)
                with self.subTest(text[:120]), self.assertRaisesRegex(CountersError, why) as raised:
                    counters.load_table(path)
                self.assertEqual(len(str(raised.exception).splitlines()), 1)
            with self.assertRaisesRegex(CountersError, "cannot read .*none.json: No such file or directory; "):
                counters.load_table(os.path.join(directory, "none.json"))


if __name__ == "__main__":
    unittest.main()
