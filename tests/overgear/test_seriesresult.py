"""overgear.seriesresult: the words of a series, its figures, RESULT.json and RESULT.md."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import os
import re
import unittest
from unittest import mock

from overgear import arms, fsio, gate, logs, paths, rules, series, seriesresult, stats, workloads
from tests.launcher import fixtures

from .test_series import BURST, BURST_SAYS, FAST, MIB, SeriesBase, WORDS, counted_request, read_arm, read_json, requests_of, synthetic_arm, unused_port

# The `engine_memory` of an arm whose memory went to the PC's although the card had room (muse-glimmer-1-5-q4-k-m-1m, series short2, arm steps20481, 2026-12-29), and what is said of it.
OFF_CARD = {"requested": 24211124224, "vram": 23137382400, "gtt": 2288902144, "evicted": 0, "short": 1073741824, "free": 2142294016, "request": 1, "samples": 116, "samples_off": 8}
OFF_CARD_SAYS = ("not all on the card, which had room for it: 1024 MiB of the 23089 MiB that the engine asked of the card were in the PC's memory, with 2043 MiB of the card free "
                 "(8 of 116 samples)")


class ResultFiguresTest(SeriesBase):
    """RESULT.md and RESULT.json carry, for every arm, the figures of the machine and the prompt reading, whether or not anything is judged."""

    COLD = ("--prompt-tokens", "5000")  # the timing engine says its prompt eval read 5000 tokens at 40 tok/s

    def setUp(self):
        super().setUp()
        self.cfg = self.series_config(*FAST)  # an arm lives long enough for the samples of the machine

    def timing_series_config(self, *args: str) -> dict:
        config = self.timing_config("--chunks", "6", "--delay", "0.02", *args)
        config["port"] = unused_port()
        return config

    def result_text(self, sid: str = "s1") -> str:
        with open(os.path.join(self.series_dir(sid), "RESULT.md"), encoding="utf-8") as stream:
            return stream.read()

    def rewrite(self, sid: str, name: str, **changes) -> dict:
        """Change figures of an arm's arm.json, as an arm of a real run could have had them, and write RESULT.* again from the arms."""
        path = os.path.join(self.series_dir(sid), "arms", name, "arm.json")
        data = read_json(path)
        data.update(changes)
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        for result in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(sid), result))
        return self.resume_series(sid)

    def test_the_machine_table_comes_after_the_decode_tables_with_a_row_per_arm(self):
        self.create()
        self.run_series()
        text = self.result_text()
        self.assertLess(text.index("### w2"), text.index("## Machine"))
        rows = [line for line in text.splitlines() if re.match(r"\| (A1|B1|B2|A2) \| [\d.]+ \| ", line)]
        self.assertEqual([line.split(" | ")[0][2:] for line in rows], ["A1", "B1", "B2", "A2"])  # the order they ran in
        self.assertIn("| arm | ready s | VRAM before GiB | VRAM ready GiB | VRAM peak GiB | peak at request | GTT ready GiB | MemAvailable min GiB | swap growth MiB | swap-in MiB "
                      "| KFD pauses | KFD total ms | KFD evicted ms | sclk MHz | junction max °C | other GPU ms | other CPU cores | confined CPU cores | drafter | guard | quiet before |", text)
        for name in ("A1", "B1", "B2", "A2"):
            arm = read_json(os.path.join(self.series_dir(), "arms", name, "arm.json"))
            self.assertIsNone(arm["kfd_pauses"])  # llama.cpp's log has no KFD line: the pauses were not counted, not zero
            peak = "%.2f | %d" % (arm["vram_peak"] / 2**30, arm["vram_peak_request"]) if arm["vram_peak_request"] is not None else "%.2f | -" % (arm["vram_peak"] / 2**30)
            self.assertIn("| %s | %.1f | %.2f | %.2f | %s | %.2f | %.2f | %.1f | %.1f | - | - | - | 2480 | 61 | 0 | - | - | - | none | ok |" % (
                name, arm["ready_s"], arm["vram_before"] / 2**30, arm["vram_ready"] / 2**30, peak, arm["gtt_ready"] / 2**30,
                arm["mem_available_min"] / 2**30, arm["swap_growth"] / 2**20, arm["swap_in_mib"]), text)

    def test_an_engine_that_does_not_count_kfd_pauses_shows_a_dash_and_null_not_a_zero(self):
        self.create("base", "sweep", [self.arm("x"), self.arm("y")], [])
        result = self.run_series("base")
        self.assertEqual([arm["machine"]["kfd_pauses"] for arm in result["arms"].values()], [None, None])
        self.assertEqual(read_json(os.path.join(self.series_dir("base"), "RESULT.json"))["arms"]["x"]["machine"]["kfd_pauses"], None)
        text = self.result_text("base")
        self.assertRegex(text, r"(?m)^\| x \| .* \| - \| - \| 2480 \| 61 \| 0 \| - \| - \| - \| none \| ok \|$")
        self.assertIn("in the two KFD columns it is also an engine whose log does not count the pauses (llama.cpp's has no such line)", text)

    def test_an_engine_that_counts_kfd_pauses_keeps_its_figures_and_a_zero_is_a_zero(self):
        for found in ({"count": 3, "total_ms": 412}, {"count": 0, "total_ms": 0}):
            with self.subTest(found=found):
                arm = {"ready_s": 1.0, "vram_before": 0, "vram_ready": 0, "gtt_ready": 0, "mem_available_min": 1, "swap_growth": 0,
                       "swap_in_mib": 0.0, "kfd_pauses": found, "guard": None, "quiet_before": None, "gpu": None, "drafter_active": None, "requests": []}
                self.assertEqual(seriesresult.machine(arm)["kfd_pauses"], found)
                self.assertEqual(seriesresult.machine({**arm, "kfd_pauses": None})["kfd_pauses"], None)

    def test_the_machine_figures_are_in_gib_and_mib_in_the_table_and_raw_in_the_json(self):
        self.create("base", "sweep", [self.arm("x"), self.arm("y")], [])
        self.run_series("base")
        gpu = {"sclk_mhz_median": 2437.0, "mclk_mhz_median": 1249.0, "junction_c_max": 83.4, "power_w_median": 301.2, "others_ms": 1234.6}
        figures = {"ready_s": 12.34, "vram_before": 598499328, "vram_ready": 6668279808, "vram_peak": 7000000000, "vram_peak_request": 3, "gtt_ready": 465682432,
                   "mem_available_min": 58068418560, "swap_growth": 3 * 2**20, "swap_in_mib": 12.5, "kfd_pauses": {"count": 3, "total_ms": 412},
                   "guard": "swap_in", "quiet_before": {"ok": False, "busy_cores": 2.0, "disk_kbps": 0.0, "top": [], "gpu_busy_pct": 55,
                                                            "gpu_others_ms": 0.0},
                   "gpu": gpu, "drafter_active": False,
                   "cpu_others": {"cores_max": 1.34, "process": [4001, "updatedb"], "process_cores": 0.8, "requests": [2, 2], "confined_max": 11.9, "samples": 40}}
        self.rewrite("base", "x", **figures)
        result = self.rewrite("base", "y", ready_s=None, vram_ready=None, vram_peak=None, vram_peak_request=None, gtt_ready=None, mem_available_min=None, swap_growth=None,
                              swap_in_mib=None, quiet_before=None, requests=[], summary={}, failed="cannot start y", gpu=None, drafter_active=None)
        text = self.result_text("base")
        self.assertIn("\n| x | 12.3 | 0.56 | 6.21 | 6.52 | 3 | 0.43 | 54.08 | 3.0 | 12.5 | 3 | 412 | - | 2437 | 83 | 1235 | 1.3 | 11.9 | OFF | swap_in | DISTURBED |\n", text)
        self.assertIn("\n| y | - | %.2f | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | none | - |\n" % (
            read_json(os.path.join(self.series_dir("base"), "arms", "y", "arm.json"))["vram_before"] / 2**30), text)
        expected = {key: value for key, value in figures.items() if key not in ("quiet_before", "gpu", "cpu_others")}
        expected.update(sclk_mhz=2437.0, junction_c_max=83.4, gpu_others_ms=1234.6, cpu_others_max=1.34, cpu_others_process="updatedb", cpu_confined_max=11.9, kfd_evicted_ms=None)  # the fake engine's requests have no kernel counter
        self.assertEqual(result["arms"]["x"]["machine"], {**expected, "quiet_before_ok": False})
        written = read_json(os.path.join(self.series_dir("base"), "RESULT.json"))
        self.assertEqual(written["arms"]["x"]["machine"], {**expected, "quiet_before_ok": False})
        self.assertEqual({key: result["arms"]["y"]["machine"][key] for key in ("sclk_mhz", "junction_c_max", "gpu_others_ms", "drafter_active")},
                         dict.fromkeys(("sclk_mhz", "junction_c_max", "gpu_others_ms", "drafter_active")))
        self.assertEqual(result["arms"]["y"]["machine"]["ready_s"], None)
        self.assertEqual((result["arms"]["y"]["machine"]["quiet_before_ok"], result["arms"]["y"]["machine"]["kfd_pauses"]),
                         (None, None))  # the fake engine is llama.cpp's: no KFD line, so no count

    def test_a_quiet_sample_that_could_not_be_taken_is_not_called_disturbed(self):
        self.create("base", "sweep", [self.arm("x")], [])
        self.run_series("base")
        result = self.rewrite("base", "x", quiet_before={"error": "cannot read /proc/stat"})
        self.assertIsNone(result["arms"]["x"]["machine"]["quiet_before_ok"])
        self.assertRegex(self.result_text("base"), r"(?m)^\| x \| .* \| none \| - \|$")

    def test_the_machine_table_shows_the_time_the_kernel_kept_the_queues_of_each_arm_evicted_beside_the_pause_figures(self):
        """The finding of 2026-12-18 (review-measure C1): llama.cpp's HIP engine and strata-nemochonk print no pause line, so `KFD pauses` and `KFD total ms` read `-` for them, and the
        kernel's own counter of the time their queues were evicted (7 requests of 27 had 0.6 to 4.1 s in the Nano baseline) was in `arm.json` and in no table. The column is the sum
        over the arm's requests of the larger of the two nodes' growth of it."""
        self.create("base", "sweep", [self.arm("x"), self.arm("y"), self.arm("z")], [])
        self.run_series("base")
        def requests_with(name: str, *evicted) -> list:
            """The requests of the arm as the fake engine answered them (none has the counter), the first ones with `evicted`."""
            found = read_json(os.path.join(self.series_dir("base"), "arms", name, "arm.json"))["requests"]
            self.assertTrue(all(record["kfd_evicted_ms"] is None for record in found))
            for record, growth in zip(found, evicted):
                record["kfd_evicted_ms"] = growth
            return found

        self.rewrite("base", "x", requests=requests_with("x", {"0": 2211, "1": 3}, {"0": 0, "1": 612}, {"0": 0, "1": 0}))
        self.rewrite("base", "y", requests=requests_with("y", {"0": 0, "1": 0}))
        result = self.rewrite("base", "z")  # an engine with no counter: not a zero
        self.assertEqual([result["arms"][name]["machine"]["kfd_evicted_ms"] for name in "xyz"], [2211 + 612, 0, None])
        text = self.result_text("base")
        self.assertRegex(text, r"(?m)^\| x \| .* \| - \| - \| 2823 \| 2480 \| 61 \| 0 \| - \| - \| - \| none \| ok \|$")
        self.assertRegex(text, r"(?m)^\| y \| .* \| - \| - \| 0 \| 2480 \| 61 \| 0 \| - \| - \| - \| none \| ok \|$")
        self.assertRegex(text, r"(?m)^\| z \| .* \| - \| - \| - \| 2480 \| 61 \| 0 \| - \| - \| - \| none \| ok \|$")
        self.assertIn("`KFD evicted ms` is the kernel's own count of the time the driver kept the engine's queues evicted", text)

    def test_the_machine_table_has_the_gpu_columns(self):
        self.create("base", "sweep", [self.arm("x"), self.arm("y")], [])
        self.run_series("base")
        self.rewrite("base", "y", drafter_active=True, gpu={"sclk_mhz_median": 2398.6, "mclk_mhz_median": 1249.0, "junction_c_max": 70.5,
                                                             "power_w_median": 280.0, "others_ms": 0.0})
        text = self.result_text("base")
        header = next(line for line in text.splitlines() if line.startswith("| arm | ready s |"))
        columns = [cell.strip() for cell in header.strip("|").split("|")]
        self.assertEqual(columns[-10:], ["KFD total ms", "KFD evicted ms", "sclk MHz", "junction max °C", "other GPU ms", "other CPU cores", "confined CPU cores", "drafter", "guard", "quiet before"])
        self.assertRegex(text, r"(?m)^\| y \| .* \| 2399 \| 70 \| 0 \| - \| - \| on \| none \| ok \|$")  # %.0f of 70.5 is 70 (round half to even)
        self.assertRegex(text, r"(?m)^\| x \| .* \| 2480 \| 61 \| 0 \| - \| - \| - \| none \| ok \|$")
        self.assertIn("`sclk MHz`", text)  # the footnote says what the GPU columns are
        figures = read_json(os.path.join(self.series_dir("base"), "RESULT.json"))["arms"]["y"]["machine"]
        self.assertEqual((figures["sclk_mhz"], figures["junction_c_max"], figures["gpu_others_ms"], figures["drafter_active"]),
                         (2398.6, 70.5, 0.0, True))

    def test_the_swap_in_column_follows_the_swap_growth_column_and_is_explained(self):
        self.create("base", "sweep", [self.arm("x")], [])
        self.run_series("base")
        self.rewrite("base", "x", swap_in_mib=12.46)
        text = self.result_text("base")
        header = next(line for line in text.splitlines() if line.startswith("| arm | ready s |"))
        columns = [cell.strip() for cell in header.strip("|").split("|")]
        self.assertEqual(columns[columns.index("swap growth MiB") + 1], "swap-in MiB")
        self.assertRegex(text, r"(?m)^\| x \| [\d.]+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \| (?:\d+|-) \| [\d.]+ \| [\d.]+ \| [\d.]+ \| 12\.5 \| ")
        self.assertIn("`swap-in MiB`", text)  # the footnote says what it is, and that the swap growth is not it

    def test_the_machine_table_follows_the_arms_table_of_a_series_that_judges_nothing(self):
        self.create("base", "sweep", [self.arm("x"), self.arm("y")], [])
        self.run_series("base")
        text = self.result_text("base")
        self.assertLess(text.index("## Arms"), text.index("## Machine"))
        self.assertLess(text.index("## Machine"), text.index("## Prompt reading"))
        self.assertEqual(len(re.findall(r"(?m)^\| (x|y) \| [\d.]+ \| [\d.]+ \|", text)), 2)

    def test_prompt_reading_is_taken_from_the_cold_reads_the_arm_recorded(self):
        """The client's figure (`arms.read_of`: the prompt tokens the server read over the wait for the first token), of every request that has one, timed or not; the engine's own figure
        from its log, where it has one for exactly one request that read as much, beside it as `engine_median`. A request with no read has no prompt reading, whatever the log says."""
        def request(workload, read=None, timed=True, engine=None):
            figure = None if read is None else {"tokens": read[0], "seconds": round(read[0] / read[1], 3), "tok_s": read[1], "source": "client"}
            return {"workload": workload, "timed": timed, "read": figure, "engine": engine}

        def logged(tokens, speed, key="prompt_eval_tokens", requests=1):
            return {"requests": requests, key: tokens, "prompt_eval_tok_s": speed}

        arm = {"requests": [
            request("w1", None, timed=False),                                       # a short prompt: no read
            request("w4", (91380, 677.0), engine=logged(91380, 2657.35)),           # the cold read of the long prompt
            request("w4", None, engine=logged(1, 32.33)),                           # the second run: the prompt cache read 1 token
            request("w4", None, engine=logged(1, 33.69)),
            request("u2", None, engine=logged(64, 1579.51)),
            request("w5", (1500, 900.0), timed=False),                              # a warm-up counts: untimed requests are cold reads too
            request("w5", (1024, 1000.0), engine=logged(1024, 1200.0)),             # exactly the threshold
            request("w2", (5000, 600.0), engine=None),                              # no engine block: the client's figure alone
            request("w2", (5000, 620.0), engine={"requests": 0}),                   # a log that gave no timing line
            request("w2", (5000, 640.0), engine={"requests": 1, "prompt_eval_tokens": 5000}),                        # tokens without a speed
            request("w2", (5000, 660.0), engine=logged(5000, 2000.0, requests=2)),  # the lines of a request that ended late landed in this one's window: a blend of a read and a hit
            request("w2", (5000, 680.0), engine=logged(1023, 2000.0)),              # the log says one token under the threshold: the engine's figure is a hit's
            request("w2", (5000, 700.0), engine={"requests": 1, "prompt_read": True, "prompt_eval_tok_s": 600.0}),  # a flag is no count
            request("w3", None, engine=logged(5000, 600.0)),                        # the log says a read and the client has none: nothing is made up
            {"workload": "w4", "timed": True},                                      # an arm.json from before the client's figure was recorded: no read
        ]}
        reading = seriesresult.prompt_reading(arm)
        self.assertEqual(list(reading), ["w4", "w5", "w2"])  # in the order the workloads ran, only those with a cold read
        self.assertEqual(reading["w4"], {"n": 1, "median": 677.0, "min": 677.0, "max": 677.0, "tokens": 91380, "engine_median": 2657.35})
        self.assertEqual(reading["w5"], {"n": 2, "median": 950.0, "min": 900.0, "max": 1000.0, "tokens": 1262, "engine_median": 1200.0})
        self.assertEqual(reading["w2"], {"n": 6, "median": 650.0, "min": 600.0, "max": 700.0, "tokens": 5000, "engine_median": None})
        self.assertEqual(seriesresult.prompt_reading({"requests": []}), {})
        self.assertEqual(arms.COLD_READ_TOKENS, 1024)

    def test_the_prompt_reading_of_a_strata_arm_has_the_engines_figure_from_its_own_lines_beside_the_clients(self):
        """Every strata-q4 series said "No request read 1,024 tokens or more" while its `w4` read 89,516 tokens at 2,800 to 2,960 tok/s and a `cc` request read 10,600 at 2,875.5: the
        reading looked for the key of llama.cpp's log and Strata's parser writes `prompt_read`. The lines are the real ones of qwen4-q8-1m/series/pin33/arms/base2 (request 24 of `cc`)."""
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "fixtures", "strata-thinking-budget.engine.log"), encoding="utf-8") as stream:
            lines = stream.read().splitlines()
        engine = logs.parse("strata-q4", "\n".join(lines[10:20]) + "\n")  # the two lines of the request, which the server cut at its thinking budget
        self.assertEqual((engine["requests"], engine["prompt_read"], engine["prompt_eval_tok_s"]), (1, 10600, 2875.5))
        read = {"tokens": 10600, "seconds": 3.9, "tok_s": 2717.95, "source": "client"}
        arm = {"requests": [{"workload": "cc", "timed": True, "read": read, "engine": engine}]}
        self.assertEqual(seriesresult.prompt_reading(arm), {"cc": {"n": 1, "median": 2717.95, "min": 2717.95, "max": 2717.95, "tokens": 10600, "engine_median": 2875.5}})

    def test_result_md_and_json_report_the_prompt_reading_of_every_arm_that_has_one(self):
        self.create("base", "sweep", [self.arm("x"), self.arm("y")], [])
        result = self.run_series("base", config=self.timing_series_config(*self.COLD))
        for name in ("x", "y"):
            reading = result["arms"][name]["prompt_reading"]
            self.assertEqual(list(reading), ["w2"])
            self.assertEqual({key: reading["w2"][key] for key in ("n", "tokens", "engine_median")}, {"n": 2, "tokens": 5000, "engine_median": 40.0})  # the engine's log says 40 tok/s
            self.assertGreater(reading["w2"]["median"], 0)  # the client's: 5000 tokens over the wait for the first token of the fake engine
            self.assertEqual(read_json(os.path.join(self.series_dir("base"), "RESULT.json"))["arms"][name]["prompt_reading"], reading)
        text = self.result_text("base")
        self.assertIn("| arm | workload | reads | median [min-max] tok/s | tokens read | engine's log tok/s |", text)
        self.assertEqual(len(re.findall(r"(?m)^\| (x|y) \| w2 \| 2 \| \d+ \[\d+-\d+\] \| 5000 \| 40 \|$", text)), 2)
        self.assertIn("No verdict covers prompt reading", text)
        self.assertNotIn("No request read", text)

    def test_a_series_that_judges_something_reports_the_prompt_reading_too(self):
        arm_list, compare = self.abba()
        self.create(arm_list=arm_list, compare=compare)
        result = self.run_series(config=self.timing_series_config(*self.COLD))
        self.assertEqual([arm["prompt_reading"]["w2"]["n"] for arm in result["arms"].values()], [2, 2, 2, 2])
        text = self.result_text()
        self.assertLess(text.index("### w2"), text.index("## Prompt reading"))
        self.assertEqual(len(re.findall(r"(?m)^\| (A1|B1|B2|A2) \| w2 \| 2 \| \d+ \[\d+-\d+\] \| 5000 \| 40 \|$", text)), 4)

    def test_without_a_cold_read_the_section_says_so_and_has_no_table(self):
        self.create("base", "sweep", [self.arm("x")], [])
        result = self.run_series("base", config=self.timing_series_config("--prompt-tokens", str(arms.COLD_READ_TOKENS - 1)))
        self.assertEqual(result["arms"]["x"]["prompt_reading"], {})
        text = self.result_text("base")
        self.assertIn("## Prompt reading\n\nNo request read 1,024 tokens or more of its prompt, so no prompt reading is reported", text)
        self.assertNotIn("| reads |", text)
        self.assertNotIn("No verdict covers prompt reading", text)

    def test_a_server_that_sends_no_usage_gives_no_prompt_reading_whatever_its_log_says(self):
        """The engine's log says 5,000 tokens at 40 tok/s for every request, and the server sent no usage: nothing is made up of the figure that one side has."""
        self.create()
        result = self.run_series(config=self.timing_series_config(*self.COLD, "--no-usage"))
        self.assertEqual([arm["prompt_reading"] for arm in result["arms"].values()], [{}, {}, {}, {}])
        self.assertIn("No request read 1,024 tokens or more", self.result_text())
        self.assertNotIn("prompt reading", "\n".join(seriesresult.summary(result)))  # an arm without a cold read has no line of its own
        self.assertEqual([name for entry in result["compare"] for name in entry], ["w2"])  # and the series has no read cell

    def test_a_fake_engine_that_prints_no_timing_line_still_has_the_prompt_reading_of_the_client(self):
        self.create()
        result = self.run_series(config=self.timing_series_config(*self.COLD, "--no-timing"))
        self.assertEqual([arm["prompt_reading"]["w2"]["engine_median"] for arm in result["arms"].values()], [None] * 4)  # strata-nemochonk's server is such an engine
        self.assertEqual([arm["prompt_reading"]["w2"]["n"] for arm in result["arms"].values()], [2, 2, 2, 2])
        self.assertNotIn("the engine's log", "\n".join(seriesresult.summary(result)))

    def test_the_end_of_series_lines_say_the_prompt_reading_of_each_arm_that_has_one(self):
        self.create("base", "sweep", [self.arm("x"), self.arm("y")], [])
        result = self.run_series("base", config=self.timing_series_config(*self.COLD))
        lines = seriesresult.summary(result)
        self.assertRegex(lines[0], r"^arm x: w2 [\d.]+ tok/s \(n 2, [\d.]+-[\d.]+\)$")  # the lines that were there are as they were
        self.assertRegex(lines[1], r"^arm y: w2 [\d.]+ tok/s \(n 2, [\d.]+-[\d.]+\)$")
        self.assertRegex(lines[2], r"^arm x: prompt reading w2 \d+ tok/s \(n 2, 5000 tokens, the engine's log 40 tok/s\)$")
        self.assertRegex(lines[3], r"^arm y: prompt reading w2 \d+ tok/s \(n 2, 5000 tokens, the engine's log 40 tok/s\)$")
        self.assertEqual(len(lines), 4)

    def test_the_end_of_series_lines_of_a_series_that_judges_something_end_with_the_prompt_reading(self):
        arm_list, compare = self.abba()
        self.create(arm_list=arm_list, compare=compare)
        lines = seriesresult.summary(self.run_series(config=self.timing_series_config(*self.COLD)))
        self.assertEqual(lines[0], "compare 1: old A1+A2, new B1+B2")
        self.assertEqual([line.split(": ", 1)[0] for line in lines if "prompt reading" in line], ["arm %s" % name for name in ("A1", "B1", "B2", "A2")])
        self.assertTrue(lines[-1].startswith("arm A2: prompt reading"))


class ReadResultTest(SeriesBase):
    """A series that runs the long prompt on arms that read it, to its result: the read cell is in RESULT.json and RESULT.md beside the decode cell of `w4`, and says what it is. The
    timing engine says it read 5,000 tokens (`--prompt-tokens`) and reuses all but one of them of a prompt it was asked before (`--prompt-cache`)."""

    ENGINE = ("--prompt-tokens", "5000", "--prompt-cache")

    def engine_config(self, *args: str) -> dict:
        config = self.timing_config("--chunks", "6", "--delay", "0.02", *args)
        config["port"] = unused_port()
        return config

    def result_text(self, sid: str = "s1") -> str:
        with open(os.path.join(self.series_dir(sid), "RESULT.md"), encoding="utf-8") as stream:
            return stream.read()

    def abba_w4(self, new: tuple = (), old: tuple = ()) -> None:
        arm_list = [self.arm("A", *old, workloads=["w4"]), self.arm("B", *new, workloads=["w4"])]
        self.create(arm_list=arm_list, compare=[{"old": ["A"], "new": ["B"], "workloads": ["w4"]}], overrides={**self.OVERRIDES, "w4_runs": 2})

    def test_the_read_cell_is_in_the_result_beside_the_decode_cell_with_its_table_and_its_note(self):
        self.abba_w4()
        result = self.run_series(config=self.engine_config(*self.ENGINE))
        self.assertEqual([list(entry) for entry in result["compare"]], [["w4", "w4.read"]])
        cell = result["compare"][0]["w4.read"]
        self.assertEqual(cell["requests"]["A1"], {"timed": 1, "without_figure": 0, "paused": 0, "not_in_every_arm": 0, "judged": 1})  # the cold read; the second run hit the cache
        self.assertEqual(result["compare"][0]["w4"]["requests"]["A1"]["judged"], 2)
        self.assertEqual(result["read_notes"], [[]])
        text = self.result_text()
        self.assertLess(text.index("### w4\n"), text.index("### w4.read\n"))
        self.assertIn(seriesresult.READ_NOTE, text)  # what the numbers of the table are
        section = text[text.index("### w4.read"):text.index("## Machine")]
        self.assertIn("| arm | side | runs | median [min-max] tok/s | worst | note |", section)
        self.assertEqual(len(re.findall(r"(?m)^\| (A1|A2|B1|B2) \| (old|new) \| 1 \|", section)), 4)
        self.assertIn("Verdict: **%s**" % cell["word"], section)
        lines = seriesresult.summary(result)
        self.assertTrue(any(line.startswith("  w4.read: ") for line in lines), lines)
        self.assertEqual(lines.index(next(line for line in lines if line.startswith("  w4: "))) + 1, lines.index(next(line for line in lines if line.startswith("  w4.read: "))))

    def test_an_arm_whose_server_sends_no_usage_leaves_the_workload_with_no_read_cell_and_the_sentence_in_result_md(self):
        self.abba_w4(new=("--no-usage",))
        result = self.run_series(config=self.engine_config(*self.ENGINE))
        self.assertEqual(list(result["compare"][0]), ["w4"])
        self.assertEqual(len(result["read_notes"][0]), 1)
        self.assertRegex(result["read_notes"][0][0], r"^w4 has no read verdict: arms B1, B2 have no cold read of it \(.*\), where A1, A2 have one$")
        text = self.result_text()
        self.assertIn(result["read_notes"][0][0], text)
        self.assertLess(text.index("## Compare 1"), text.index(result["read_notes"][0][0]))
        self.assertNotIn("### w4.read", text)
        self.assertEqual(result["arms"]["B1"]["prompt_reading"], {})
        self.assertEqual(self.progress()["finished"], ["A1", "B1", "B2", "A2"])  # the arm runs on without usage, and judges decode as ever


class MessagesFiguresTest(SeriesBase):
    """The brain's workload `cc` in a series: the speed of a request is the engine's own figure and nothing else, so what an arm may lack is counted and shown:
    `engine_figures` of each arm in RESULT.json, "N of M without a figure" in the arm's row of RESULT.md and in the end-of-series lines. The frozen sessions asked for the
    effort `max`, which is `xhigh` in the words of the model of the class."""

    MODEL_METADATA = {"tokenizer.chat_template": fixtures.chat_template("muse-glimmer")}

    def setUp(self):
        super().setUp()
        self.lab = os.path.join(self.work, "lab")
        patch = mock.patch.object(paths, "lab_root", return_value=self.lab)
        patch.start()
        self.addCleanup(patch.stop)
        directory = os.path.join(self.lab, "workloads", "cc")
        os.makedirs(directory)
        sums = []
        for number in range(1, 4):
            name, text = "%02d.json" % number, json.dumps({"model": "brain", "max_tokens": 32000, "system": [{"type": "text", "text": "Agent."}], "tools": [], "output_config": {"effort": "max"},
                                                           "messages": [{"role": "user", "content": [{"type": "text", "text": "Task %d." % number}]}]})
            with open(os.path.join(directory, name), "w", encoding="utf-8") as stream:
                stream.write(text)
            sums.append("%s  %s\n" % (hashlib.sha256(text.encode("utf-8")).hexdigest(), name))
        with open(os.path.join(directory, "SHA256SUMS"), "w", encoding="utf-8") as stream:
            stream.writelines(sums)

    def run_cc(self, compare: bool = True) -> dict:
        arm_list = [self.arm("A", workloads=["cc"]), self.arm("B", workloads=["cc"])]
        self.create(arm_list=arm_list, compare=[{"old": ["A"], "new": ["B"], "workloads": ["cc"]}] if compare else [], kind="abba" if compare else "sweep")
        config = self.timing_config()
        config["port"] = unused_port()
        return self.run_series(config=config)

    def rewrite(self, name: str, figures: list, sid: str = "s1") -> dict:
        """The arm's requests with the given decode figures (None: no figure of the engine), and RESULT.* written again from the arms."""
        path = os.path.join(self.series_dir(sid), "arms", name, "arm.json")
        data = read_json(path)
        for record, figure in zip(data["requests"], figures):
            record["decode_tok_s"], record["decode_source"] = figure, None if figure is None else "engine"
        given = [figure for figure in figures if figure is not None]
        data["summary"] = {"cc": stats.describe(given)} if given else {}  # as the arm writes it: a workload with no figure at all has no entry
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        for result in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(sid), result))
        return self.resume_series(sid)

    def result_text(self, sid: str = "s1") -> str:
        with open(os.path.join(self.series_dir(sid), "RESULT.md"), encoding="utf-8") as stream:
            return stream.read()

    def test_every_arm_counts_the_requests_that_have_no_figure_and_the_json_and_the_table_say_so(self):
        result = self.run_cc()
        self.assertEqual({name: arm["engine_figures"] for name, arm in result["arms"].items()},
                         {name: {"cc": {"requests": 3, "without_figure": 0}} for name in ("A1", "B1", "B2", "A2")})
        text = self.result_text()
        self.assertEqual(len(re.findall(r"(?m)^\| (A1|B1|B2|A2) \| (old|new) \| 3 \| .* \| 0 of 3 without a figure \|$", text)), 4)
        self.assertIn("The speed of a request of this workload is the engine's own figure", text)
        self.assertEqual(read_json(os.path.join(self.series_dir(), "RESULT.json"))["arms"]["B1"]["engine_figures"], {"cc": {"requests": 3, "without_figure": 0}})

    def test_a_request_without_a_figure_is_left_out_of_the_median_of_every_arm_and_counted(self):
        self.run_cc()
        result = self.rewrite("B1", [10.0, None, 30.0])
        self.assertEqual(result["arms"]["B1"]["engine_figures"], {"cc": {"requests": 3, "without_figure": 1}})
        self.assertEqual(result["arms"]["A1"]["engine_figures"], {"cc": {"requests": 3, "without_figure": 0}})
        cell = result["compare"][0]["cc"]
        # every arm is judged on the two prompts that all of them have a figure for: a median of three prompts against one of two differs by the prompts
        self.assertEqual((cell["new"]["B1"]["n"], cell["old"]["A1"]["n"]), (2, 2))
        self.assertEqual(cell["requests"]["A1"], {"timed": 3, "without_figure": 0, "paused": 0, "not_in_every_arm": 1, "judged": 2})
        text = self.result_text()
        self.assertRegex(text, r"(?m)^\| B1 \| new \| 2 \| .* \| 1 of 3 without a figure \|$")
        self.assertRegex(text, r"(?m)^\| A1 \| old \| 2 \| .* \| 0 of 3 without a figure; 1 left out as another arm lost them \|$")
        lines = seriesresult.summary(result)
        self.assertRegex(next(line for line in lines if line.startswith("  cc:")), r"; requests without an engine figure: A1 0 of 3, A2 0 of 3, B1 1 of 3, B2 0 of 3$")

    def test_an_arm_none_of_whose_requests_has_a_figure_is_not_evaluated_and_says_why(self):
        self.run_cc()
        result = self.rewrite("B1", [None, None, None])
        word = result["compare"][0]["cc"]["word"]
        self.assertEqual(word, "not evaluated (arm B1 has no engine figure of cc: 3 of 3 requests without one)")
        self.assertRegex(self.result_text(), r"(?m)^\| B1 \| new \| 0 \| - \| - \| 3 of 3 without a figure \|$")

    def test_a_series_that_judges_nothing_shows_the_counts_in_its_arm_rows_and_lines(self):
        result = self.run_cc(compare=False)
        self.rewrite("B", [None, None, None])  # the sweep's arms are A and B
        result = read_json(os.path.join(self.series_dir(), "RESULT.json"))
        self.assertEqual(result["arms"]["B"]["engine_figures"], {"cc": {"requests": 3, "without_figure": 3}})
        text = self.result_text()
        self.assertRegex(text, r"(?m)^\| A \| cc \| 3 \| .* \| 0 of 3 without a figure \|$")
        self.assertRegex(text, r"(?m)^\| B \| cc \| 0 \| - \| - \| 3 of 3 without a figure \|$")
        lines = seriesresult.summary(result)
        self.assertIn("arm B: cc no figure of the engine (3 of 3 requests without one)", lines)
        self.assertRegex(next(line for line in lines if line.startswith("arm A:")), r"^arm A: cc [\d.]+ tok/s \(n 3, [\d.]+-[\d.]+\); 0 of 3 without a figure$")

    def test_a_series_taken_up_after_another_word_says_so(self):
        """An arm of before the change asked for the word of the frozen bodies, `max`, and those after it for the template's own: more thinking, or less, and no arm of one side is a run of the other's work.
        Like the machine that the arms ran on, that is said of the whole comparison: its prompts that ask for no effort have no word either."""
        self.cfg = self.timing_config()
        self.cfg["port"] = unused_port()
        self.create(arm_list=[self.arm(name, workloads=["w2", "cc"]) for name in ("A", "B")], compare=[{"old": ["A"], "new": ["B"], "workloads": ["w2", "cc"]}])
        with self.interrupt_at(2)[1], self.assertRaises(KeyboardInterrupt):
            self.run_series()
        path = os.path.join(self.series_dir(), "arms", "A1", "arm.json")
        record = read_json(path)
        for request in record["requests"]:
            if request["workload"] == "cc":
                self.assertEqual(request.pop("effort"), "xhigh")
        fsio.write_json(path, record)
        cells = self.resume_series()["compare"][0]
        self.assertLessEqual({"w2", "cc"}, set(cells))
        self.assertEqual({cell["word"] for cell in cells.values()}, {"not evaluated (effort: cc was asked for max in A1, xhigh in A2, xhigh in B1, xhigh in B2)"})

    def test_the_other_workloads_have_no_such_counts(self):
        self.create()
        result = self.run_series()
        self.assertEqual([arm["engine_figures"] for arm in result["arms"].values()], [{}, {}, {}, {}])
        self.assertNotIn("without a figure", self.result_text())
        self.assertNotIn("without an engine figure", "\n".join(seriesresult.summary(result)))


class OffCardTest(SeriesBase):
    """An arm of which more than 64 MiB were in the PC's memory while the card had as much free was slowed by where a buffer went and not by its start. On 2026-12-29 both new arms of Muse's series `short2` and `short3`
    ran so: `short3` called the larger prompt steps 41.6 % slower, and the same steps on an engine that puts the buffer on the card were 6.7 % faster (`short4`). Stopping after the first such arm spares 19.4 and 22.8
    minutes of the card."""

    def away(self, *names: str, sid: str = "s1", **figures) -> tuple:
        """`spy_arms`, with the arms `names` of the series `sid` off the card: their `arm.json` gets OFF_CARD, with `figures` in the place of its own."""
        def after(spec, result):
            if spec.name in names:
                result["engine_memory"] = {**OFF_CARD, **figures}
                fsio.write_json(os.path.join(self.series_dir(sid), "arms", spec.name, "arm.json"), result)

        return self.spy_arms(after=after)

    def words(self, result: dict) -> list:
        return [entry["w2"]["word"] for entry in result["compare"]]

    def test_an_arm_off_a_card_with_room_ends_the_comparison(self):
        for sid, held in (("alone", False), ("in-a-turn", True)):
            with self.subTest(held=held):
                self.create(sid)
                log, spy = self.away("B1", sid=sid)
                with spy:
                    result = self.run_series(sid, held=held)
                self.assertEqual(log, ["A1", "B1"])  # it is not run again: the second new arm of both series was off the card as the first was
                self.assertEqual(self.words(result), ["not evaluated (arm A2 not run, arm B1 %s, arm B2 not run)" % OFF_CARD_SAYS])
                self.assertEqual({name: arm["off_card"] for name, arm in result["arms"].items()}, {"A1": None, "B1": OFF_CARD_SAYS, "B2": None, "A2": None})
                self.assertEqual((result["arms"]["B1"]["disturbed"], result["arms"]["B1"]["repeated"], self.progress(sid)["disturbed"]), (False, None, {}))
                self.assertEqual(result["arms"]["B2"]["failed"], "refused before the engine started: not run: arm B1 was not all on the card, which had room for it, so no comparison of arm B2 can be judged")
                self.assertIn("arm B1: " + OFF_CARD_SAYS, seriesresult.summary(result))
                self.assertRegex(self.file("RESULT.md", sid=sid), r"\| B1 \| new \| .* \| NOT ALL ON THE CARD\b")

    def test_a_base_off_a_card_with_room_ends_the_comparison_before_the_new_arm(self):
        self.create()
        log, spy = self.away("A1")
        with spy:
            result = self.run_series()
        self.assertEqual(log, ["A1"])
        self.assertEqual(self.words(result), ["not evaluated (arm A1 %s, arm A2 not run, arm B1 not run, arm B2 not run)" % OFF_CARD_SAYS])

    def test_a_full_card_is_judged_as_today(self):
        """What the card has no room for is off it at every start: the arm's speed is that of its start, and so is one whose driver does not say what was free, or whose engine had 64 MiB elsewhere."""
        for sid, figures in (("full", {"free": OFF_CARD["short"] - 1}), ("unsaid", {"free": None}), ("little", {"short": 64 << 20})):
            with self.subTest(sid):
                self.create(sid)
                log, spy = self.away("B1", "B2", sid=sid, **figures)
                with spy:
                    result = self.run_series(sid)
                self.assertEqual(log, ["A1", "B1", "B2", "A2"])
                self.assertIn(self.words(result)[0], WORDS)
                self.assertEqual({arm["off_card"] for arm in result["arms"].values()}, {None})

    def test_a_screen_goes_on_with_its_other_knobs(self):
        self.create("sw", "sweep", [self.arm(name) for name in ("base1", "x1", "x2", "base2")], [{"old": ["base1", "base2"], "new": [name], "workloads": ["w2"]} for name in ("x1", "x2")])
        log, spy = self.away("x1", sid="sw")
        with spy:
            result = self.run_series("sw")
        self.assertEqual(log, ["base1", "x1", "x2", "base2"])
        self.assertEqual(self.words(result)[0], "not evaluated (arm x1 %s)" % OFF_CARD_SAYS)
        self.assertIn(self.words(result)[1], WORDS)

    def test_a_series_that_judges_nothing_runs_every_arm_and_says_it(self):
        self.create("sw", "sweep", [self.arm(name) for name in ("x", "y")], [])
        log, spy = self.away("x", sid="sw")
        with spy:
            result = self.run_series("sw")
        self.assertEqual(log, ["x", "y"])
        self.assertIn("arm x: " + OFF_CARD_SAYS, seriesresult.summary(result))

    def test_a_disturbed_arm_is_run_again_wherever_its_memory_was(self):
        """The disturbance has the first word: what else was on the card may be why the buffer found no place, and the second run says it."""
        self.create()
        bad, good = {"ok": False, "busy_cores": 3.0, "disk_kbps": 0.0, "top": []}, {"ok": True, "busy_cores": 0.0, "disk_kbps": 0.0, "top": []}
        log, spy = self.away("A1")
        with spy, mock.patch.object(series, "QUIET_WAIT_S", 0), mock.patch.object(gate, "quiet", side_effect=itertools.chain([bad], itertools.repeat(good))):
            result = self.run_series()
        self.assertEqual(log, ["A1", "A1"])
        self.assertEqual(self.words(result), ["not evaluated (arm A1 %s, arm A2 not run, arm B1 not run, arm B2 not run)" % OFF_CARD_SAYS])

    def test_a_resume_after_the_arm_starts_no_engine_and_gives_the_same_result(self):
        self.create()
        log, spy = self.away("B1")
        with spy:
            first = self.run_series()
            for name in ("RESULT.json", "RESULT.md", os.path.join("arms", "B2", "arm.json"), os.path.join("arms", "A2", "arm.json")):
                os.remove(os.path.join(self.series_dir(), name))
            fsio.write_json(os.path.join(self.series_dir(), "progress.json"), {**self.progress(), "finished": ["A1", "B1"]})
            self.assertEqual(self.resume_series(), first)
        self.assertEqual(log, ["A1", "B1"])

    def test_a_card_that_is_not_free_after_the_arm_stops_the_series_of_a_caller_before_the_others_are_given_up(self):
        """As after an arm that failed: what holds the card then may be why the buffer found no place on it, and the batch runs the four arms again when it has gone."""
        self.create()
        real = arms.run_arm

        def then_taken(spec, *args, **kwargs):
            result = real(spec, *args, **kwargs)
            if spec.name == "B1":
                self.write_vram(3_000_000_000)
            return result

        with mock.patch.object(arms, "run_arm", then_taken):
            log, spy = self.away("B1")
            with spy, self.assertRaisesRegex(series.SeriesError, "card not free"):
                self.run_series(held=True)
        self.assertEqual((log, self.progress()["finished"]), (["A1", "B1"], ["A1", "B1"]))
        self.assertFalse(os.path.exists(os.path.join(self.series_dir(), "RESULT.json")))


class EngineFilesRegimeTest(SeriesBase):
    """A layer that was made again between two arms of a comparison (`strata/rt/` on 2026-12-14 23:41, under the same command line) is another machine: the arms record the size and
    time of the files their engine's launch handed it, and the cell says when they differ."""

    ITEM = {"flag": "--mtp", "path": "/m/strata/rt", "size": 100, "mtime_ns": 1_700_000_000_000_000_000, "files": 3}

    def rewrite(self, name: str, **changes) -> dict:
        path = os.path.join(self.series_dir(), "arms", name, "arm.json")
        data = read_json(path)
        data.update(changes)
        fsio.write_json(path, data)
        for result in ("RESULT.json", "RESULT.md"):
            if os.path.exists(os.path.join(self.series_dir(), result)):
                os.remove(os.path.join(self.series_dir(), result))
        return self.resume_series()

    def test_a_file_that_is_not_the_same_in_every_arm_makes_the_cell_not_evaluated_and_names_it(self):
        self.create()
        self.run_series()
        for name in ("A1", "B1", "B2"):
            self.rewrite(name, engine_files=[self.ITEM])
        result = self.rewrite("A2", engine_files=[{**self.ITEM, "mtime_ns": self.ITEM["mtime_ns"] + 3_600 * 10**9}])
        word = result["compare"][0]["w2"]["word"]
        self.assertRegex(word, r"^not evaluated \(machine regime differs: /m/strata/rt is not the same in every arm, it was made again between them \(A1: 100 bytes in 3 files, "
                               r"\d{4}-\d\d-\d\dT[\d:]+[+-]\d\d:\d\d, A2: 100 bytes in 3 files, .*B1: 100 bytes in 3 files, ")

    def test_the_same_files_in_every_arm_and_an_arm_that_recorded_none_are_no_difference(self):
        self.create()
        self.run_series()
        for name in ("A1", "B1", "A2"):
            self.rewrite(name, engine_files=[self.ITEM])
        self.assertIn(self.rewrite("B2", engine_files=None)["compare"][0]["w2"]["word"], WORDS)  # B2 recorded none: nothing to compare it with
        self.assertIn(self.rewrite("B2", engine_files=[{**self.ITEM, "size": None, "mtime_ns": None, "files": None}])["compare"][0]["w2"]["word"], WORDS)  # a path that was not there

    def test_a_different_path_is_another_file_and_not_a_file_made_again(self):
        self.create()
        self.run_series()
        for name in ("A1", "B1", "B2"):
            self.rewrite(name, engine_files=[self.ITEM])
        result = self.rewrite("A2", engine_files=[{**self.ITEM, "path": "/m/strata/rt2", "size": 999}])
        self.assertIn(result["compare"][0]["w2"]["word"], WORDS)


class ThinkingOnTest(SeriesBase):
    """07, finding 2, in the series: a model whose chat template has no switch that turns thinking off ran the workloads that say "thinking off" with thinking on. The arm's
    record and the series' result say so, and nothing in them says otherwise. The model of the class is Mistral 5 Nano's: the header carries its real chat template."""

    MODEL_METADATA = {"tokenizer.chat_template": open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "templates", "nemochonk.jinja"), encoding="utf-8").read()}

    def test_the_result_names_the_arms_that_ran_with_thinking_on_and_the_workloads_that_asked_for_it_off(self):
        self.create("sw", "sweep", [self.arm(name, *FAST, workloads=["w2"]) for name in ("x", "y")], [])
        result = self.run_series("sw")
        self.assertEqual({name: arm["thinking"] for name, arm in result["arms"].items()},
                         {name: {"mode": "forced", "off": None, "asked_off": ["w2"], "ran_with_thinking": True, "efforts": ["low", "high", "max"]} for name in ("x", "y")})
        self.assertEqual(list(seriesresult.thinking_on(result)), ["x", "y"])
        text = self.file("RESULT.md", sid="sw")
        self.assertIn("## Thinking", text)
        self.assertIn("ran with thinking ON in x (w2), y (w2)", text)
        self.assertIn("their requests carry no `chat_template_kwargs`", text)
        self.assertTrue(any(line.startswith("arm x: thinking ON (w2 ask for it off") for line in seriesresult.summary(result)))
        self.assertEqual(read_json(os.path.join(self.series_dir("sw"), "RESULT.json"))["arms"]["x"]["thinking"]["ran_with_thinking"], True)
        self.assertLess(text.index("## Machine"), text.index("## Thinking"))

    def test_a_series_with_no_workload_that_asks_for_thinking_off_has_no_such_section(self):
        self.create("sw", "sweep", [self.arm("x", *FAST, workloads=["w1"])], [])
        result = self.run_series("sw")
        self.assertEqual(result["arms"]["x"]["thinking"], {"mode": "forced", "off": None, "asked_off": [], "ran_with_thinking": False, "efforts": ["low", "high", "max"]})
        self.assertEqual(seriesresult.thinking_on(result), {})
        self.assertNotIn("## Thinking", self.file("RESULT.md", sid="sw"))
        self.assertFalse(any("thinking ON" in line for line in seriesresult.summary(result)))

    def test_arms_that_ran_in_two_regimes_of_thinking_say_so_in_the_section_the_summary_and_the_note_of_each_row(self):
        """The review of 2026-12-19 (M2): a Strata arm (its server turns thinking off) beside a llama.cpp arm of Nano (the forced template: it reasons first) in one table."""
        self.create("sw", "sweep", [self.arm(name, *FAST, workloads=["w2"]) for name in ("x", "y")], [])
        self.run_series("sw")
        path = os.path.join(self.series_dir("sw"), "arms", "x", "arm.json")
        data = read_json(path)
        data["thinking"] = {"mode": "server", "off": {"enable_thinking": False}, "asked_off": ["w2"], "ran_with_thinking": False}
        fsio.write_json(path, data)
        for name in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir("sw"), name))
        result = self.resume_series("sw")
        self.assertEqual(seriesresult.thinking_regimes(result), {"x": "off", "y": "ON"})
        text = self.file("RESULT.md", sid="sw")
        self.assertIn("## Thinking", text)
        self.assertIn("thinking was off in x and ON in y", text)
        self.assertRegex(text, r"(?m)^\| x \| w2 \| .* \| thinking off \|$")
        self.assertRegex(text, r"(?m)^\| y \| w2 \| .* \| thinking ON \|$")
        self.assertIn("thinking differs between the arms: off in x, ON in y: their speeds are not of the same work", seriesresult.summary(result))

    def test_arms_that_ran_in_the_same_regime_say_nothing_of_the_difference(self):
        self.create("sw", "sweep", [self.arm(name, *FAST, workloads=["w2"]) for name in ("x", "y")], [])
        result = self.run_series("sw")  # both ran with thinking ON: the section says so, and no regime differs
        self.assertEqual(seriesresult.thinking_regimes(result), {"x": "ON", "y": "ON"})
        text = self.file("RESULT.md", sid="sw")
        self.assertNotIn("did not all run the same work", text)
        self.assertNotIn("thinking differs", "\n".join(seriesresult.summary(result)))
        self.assertNotRegex(text, r"(?m)\| thinking ON \|$")

    def test_an_arm_with_no_workload_that_asks_for_it_off_and_one_with_no_record_are_in_no_regime(self):
        result = {"arms": {"a": {"thinking": {"mode": "server", "asked_off": [], "ran_with_thinking": False}}, "b": {"thinking": None}, "c": {},
                           "d": {"thinking": {"mode": "server", "asked_off": ["w2"], "ran_with_thinking": False}}}}
        self.assertEqual(seriesresult.thinking_regimes(result), {"d": "off"})

    def test_a_series_made_of_arms_that_have_no_record_of_it_has_no_section(self):
        """An arm.json of a series that ran before the record, and a Strata arm, have `thinking` null."""
        result = {"arms": {"A1": {"thinking": None}, "A2": {}}}
        self.assertEqual(seriesresult.thinking_on(result), {})


class FiguresBesideTheWordTest(unittest.TestCase):
    """The decode time (04 F3) and the verify windows a second (04 F4) that a cell of RESULT.json carries beside its word: the verdict is on the median of the speeds of single
    requests, which weighs a request of 60 tokens as much as one of 700; the decode time weighs by tokens, and the drafts that a text happened to accept are left
    out of the windows a second. The figures are those of the report's evidence, worked by hand here."""

    def entry(self, workload: str = "cc") -> dict:
        return {"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": [workload], "targets": {}}

    def arm(self, requests: list, engine: str = "strata-q4") -> dict:
        return synthetic_arm([], "cc", requests=requests, engine=engine)

    def cell(self, old: list, new: list, engine: str = "strata-q4") -> dict:
        results = {"A1": self.arm(old, engine), "A2": self.arm(old, engine), "B1": self.arm(new, engine), "B2": self.arm(new, engine)}
        return seriesresult._cell(self.entry(), "cc", results, {}, copy.deepcopy(rules.DEFAULTS))

    # a short request that the new side speeds up by 2x and a long one that it speeds up by 10 %: the medians say +70 %, the time the brain waits +12 %
    OLD = [counted_request("short", 60, 100.0), counted_request("long", 700, 50.0)]
    NEW = [counted_request("short", 60, 200.0), counted_request("long", 700, 55.0)]

    def test_the_decode_time_is_the_tokens_over_the_sum_of_their_times_not_the_median_of_the_speeds(self):
        cell = self.cell(self.OLD, self.NEW)
        self.assertEqual(cell["word"], "faster")
        self.assertAlmostEqual(cell["rel"], 127.5 / 75 - 1, places=9)  # the verdict's figure: the medians of 100 and 50, of 200 and 55
        old_seconds, new_seconds = 2 * (60 / 100 + 700 / 50), 2 * (60 / 200 + 700 / 55)  # the two arms of a side pooled
        decode = cell["decode_time"]
        self.assertEqual((decode["old"]["tokens"], decode["new"]["tokens"]), (1520, 1520))
        self.assertAlmostEqual(decode["old"]["seconds"], old_seconds, places=2)
        self.assertAlmostEqual(decode["new"]["seconds"], new_seconds, places=2)
        self.assertAlmostEqual(decode["old"]["tok_s"], 1520 / old_seconds, places=2)
        self.assertAlmostEqual(decode["rel"], (1520 / new_seconds) / (1520 / old_seconds) - 1, places=2)
        self.assertAlmostEqual(decode["rel"], 0.1210, places=3)

    def test_the_speed_of_the_stream_is_that_of_one_token_fewer_than_it_counted_and_the_engines_is_that_of_all(self):
        """`arms._stream` measures from the first token to the last: (tokens - 1) over that span. The engine's own figure is all its tokens over its decode time."""
        stream = self.cell([counted_request("p", 101, 100.0, "stream")], [counted_request("p", 101, 200.0, "stream")])["decode_time"]
        self.assertEqual((stream["old"]["tokens"], round(stream["old"]["seconds"], 3)), (200, 2.0))  # 2 requests of 100 tokens, a second each
        engine = self.cell([counted_request("p", 100, 100.0)], [counted_request("p", 100, 200.0)])["decode_time"]
        self.assertEqual((engine["old"]["tokens"], round(engine["old"]["seconds"], 3)), (200, 2.0))

    def test_a_cell_that_is_not_evaluated_has_neither_figure(self):
        results = {"A1": self.arm(self.OLD), "A2": self.arm(self.OLD), "B1": self.arm(self.NEW), "B2": {**self.arm(self.NEW), "failed": "engine exited"}}
        cell = seriesresult._cell(self.entry(), "cc", results, {}, copy.deepcopy(rules.DEFAULTS))
        self.assertTrue(cell["word"].startswith("not evaluated"))
        self.assertEqual((cell["decode_time"], cell["windows"]), (None, None))

    def test_the_requests_that_were_judged_are_the_ones_the_figure_is_of(self):
        """A request that the graphics driver paused in one arm is left out of every arm (`left`), and so out of the decode time."""
        paused = {**counted_request("long", 700, 10.0), "engine": {"requests": 1, "kfd_pauses": {"count": 2, "total_ms": 800}}}
        cell = self.cell(self.OLD, [self.NEW[0], paused])
        self.assertEqual(cell["decode_time"]["old"]["tokens"], 120)  # the long request is in no arm
        self.assertEqual(cell["requests"]["B1"]["paused"], 1)

    def test_the_warm_up_body_of_cc_is_not_among_the_requests_the_arm_counts_or_the_cell_is_judged_on(self):
        """`cc` has 31 frozen bodies and the first is the warm-up (`warmup` 1): an arm has 30 timed requests, the counts of the figures and the share that the verdict needs
        follow from those 30 and not from 31 (12 of 30, not 13 of 31)."""
        def arm(speed: float) -> dict:
            requests = [{**counted_request("p%d" % number, 100, speed), "timed": number > 0} for number in range(31)]
            return synthetic_arm([], "cc", requests=requests, engine="strata-q4")

        self.assertEqual(seriesresult.engine_figures(arm(100.0)), {"cc": {"requests": 30, "without_figure": 0}})
        results = {"A1": arm(100.0), "A2": arm(100.0), "B1": arm(120.0), "B2": arm(120.0)}
        cell = seriesresult._cell(self.entry(), "cc", results, {}, copy.deepcopy(rules.DEFAULTS))
        self.assertEqual(cell["word"], "faster")
        self.assertEqual({name: counts["judged"] for name, counts in cell["requests"].items()}, {"A1": 30, "A2": 30, "B1": 30, "B2": 30})
        pause = {"requests": 1, "kfd_pauses": {"count": 1, "total_ms": 500}}
        many = [{**counted_request("p%d" % number, 100, 120.0), "timed": number > 0, **({"engine": pause} if 1 <= number < 20 else {})} for number in range(31)]  # 19 of 30 paused in B: 11 are left, the verdict needs 12
        results["B1"] = synthetic_arm([], "cc", requests=many, engine="strata-q4")
        results["B2"] = synthetic_arm([], "cc", requests=many, engine="strata-q4")
        self.assertIn("11 of 30 cc requests left to judge in all 4 arms, at least 12 needed", seriesresult._cell(self.entry(), "cc", results, {}, copy.deepcopy(rules.DEFAULTS))["word"])

    # ---- the verify windows a second

    def test_a_verify_window_yields_one_token_and_the_drafts_it_accepted(self):
        """100 tokens at 100 tok/s with 40 of them given by drafts is 60 windows in a second."""
        self.assertAlmostEqual(seriesresult.verify_windows_per_s(counted_request("p", 100, 100.0, accepted=40)), 60.0)
        self.assertAlmostEqual(seriesresult.verify_windows_per_s(counted_request("p", 200, 50.0, accepted=0)), 50.0)  # no drafts: the speed itself

    def test_a_request_without_the_engines_figures_has_no_windows(self):
        self.assertIsNone(seriesresult.verify_windows_per_s(counted_request("p", 100, 100.0)))  # an engine without a drafter: no accepted count
        joined = counted_request("p", 100, 100.0, accepted=40)
        joined["engine"]["requests"] = 2  # the lines of two requests in one window: a blend
        self.assertIsNone(seriesresult.verify_windows_per_s(joined))
        self.assertIsNone(seriesresult.verify_windows_per_s({"decode_tok_s": 100.0}))

    def test_a_strata_cell_carries_the_windows_of_its_requests_with_a_word_of_their_own(self):
        """The new arms accept fewer drafts (a run that drew worse) and decode slower for it: the tokens a second say slower, the windows a second say the engine is the same."""
        old = [counted_request("a", 100, 100.0, accepted=40), counted_request("b", 100, 100.0, accepted=40), counted_request("c", 100, 100.0, accepted=40)]
        new = [counted_request("a", 100, 90.0, accepted=33), counted_request("b", 100, 90.0, accepted=33), counted_request("c", 100, 90.0, accepted=33)]
        cell = self.cell(old, new)
        self.assertEqual(cell["word"], "slower")  # 90 against 100 tok/s
        windows = cell["windows"]
        self.assertAlmostEqual(windows["old"]["A1"]["median"], 60.0)
        self.assertAlmostEqual(windows["new"]["B1"]["median"], 90.0 * 67 / 100)  # 60.3
        self.assertEqual(windows["word"], "no difference measured")
        self.assertAlmostEqual(windows["rel"], 60.3 / 60 - 1, places=9)
        self.assertAlmostEqual(windows["drafted"]["old"], 0.40)
        self.assertAlmostEqual(windows["drafted"]["new"], 0.33)

    def test_a_cell_of_llama_arms_has_them_too_and_the_figures_of_a_prompt_step_that_wrote_another_text(self):
        """The three `w4` requests of a series that compared prompt steps, which no decode step uses: 94 of 128 tokens were given by drafts at best, 93 in every request of the new arms."""
        old = [counted_request("w", 128, speed, accepted=accepted) for speed, accepted in ((87.15, 94), (84.62, 93), (88.16, 94))]
        new = [counted_request("w", 128, speed, accepted=93) for speed in (84.33, 84.33, 84.34)]
        cell = self.cell(old, new, engine="llama-vulkan")
        self.assertEqual(cell["word"], "slower")
        self.assertEqual(cell["windows"]["word"], "no difference measured")
        self.assertAlmostEqual(cell["windows"]["new"]["B1"]["median"], 84.33 * 35 / 128)
        self.assertAlmostEqual(cell["windows"]["drafted"]["new"], 93 / 128)

    def test_arms_that_differ_only_in_how_a_prompt_is_read_are_judged_on_the_windows(self):
        """The same three requests: the text of the larger steps had one draft fewer accepted, and no step that decodes is another one for them."""
        old = [counted_request("w", 128, speed, accepted=accepted) for speed, accepted in ((87.15, 94), (84.62, 93), (88.16, 94))]
        new = [counted_request("w", 128, speed, accepted=93) for speed in (84.33, 84.33, 84.34)]
        argv, steps = ["/b/llama-server", "--model", "/m/a.gguf", "--port", "18110", "-c", "1048576"], {"LLAMA_UBATCH_SHORT": "2048:114688"}

        def judge(**new_start) -> dict:
            starts = {"A1": {}, "A2": {"argv": [*argv[:4], "18111", *argv[5:]]}, "B1": new_start, "B2": new_start}
            results = {name: {**self.arm(old if name[0] == "A" else new, "llama-vulkan"), "argv": argv, "env_set": {"X": "1"}, "binary_sha256": "b", **start} for name, start in starts.items()}
            return seriesresult._cell(self.entry(), "cc", results, {}, copy.deepcopy(rules.DEFAULTS))

        for said, start in (("larger steps", {"env_set": {"X": "1", **steps}}), ("another micro-batch", {"argv": [*argv, "-ub", "1024"]})):
            with self.subTest(said):
                cell = judge(**start)
                self.assertEqual((cell["word"], cell["speed_word"], cell["windows"]["word"]), ("no difference measured", "slower", "no difference measured"))
                self.assertLess(cell["rel"], -0.03)  # the figures beside the word stay those of the tokens a second
                self.assertIn(seriesresult.WINDOWS_DISAGREE, seriesresult._figures_beside_the_word(cell)[-1])
        for said, start in (("another variable", {"env_set": {"X": "2", **steps}}), ("another build", {"env_set": {"X": "1", **steps}, "binary_sha256": "c"}), ("another flag", {"argv": [*argv, "--spec", "3"]}),
                            ("another engine", {"engine": "llama-hip", "env_set": {"X": "1", **steps}})):
            with self.subTest(said):
                cell = judge(**start)
                self.assertEqual((cell["word"], cell["speed_word"], cell["windows"]["word"]), ("slower", None, "no difference measured"))

    def test_a_cell_that_lacks_a_figure_has_no_windows(self):
        self.assertIsNone(self.cell([counted_request("a", 100, 100.0)], [counted_request("a", 100, 100.0)], engine="llama-vulkan")["windows"])  # no drafter
        old = [counted_request("a", 100, 100.0, accepted=40), counted_request("b", 100, 100.0)]  # one request without
        new = [counted_request("a", 100, 100.0, accepted=40), counted_request("b", 100, 100.0, accepted=40)]
        self.assertIsNone(self.cell(old, new)["windows"])
        self.assertIsNotNone(self.cell(old, new)["decode_time"])

    def test_a_side_that_ran_without_drafts_has_no_windows_to_compare(self):
        """An engine that states a count of 0 drafts (strata-nemochonk with `--mtp 0`) decodes one token a step: beside the steps of a side that drafts, which carry more tokens each, its
        windows would read faster for a start that is slower."""
        off = [counted_request(name, 100, 60.0, accepted=0) for name in "abc"]
        on = [counted_request(name, 100, 100.0, accepted=50) for name in "abc"]
        for old, new in ((off, on), (on, off), (off, off)):
            cell = self.cell(old, new)
            self.assertIsNone(cell["windows"])
            self.assertIsNotNone(cell["decode_time"])

    def test_the_markdown_says_both_figures_and_how_to_read_them_and_the_summary_has_the_decode_time(self):
        old = [counted_request("a", 100, 100.0, accepted=40), counted_request("b", 100, 100.0, accepted=40), counted_request("c", 100, 100.0, accepted=40)]
        new = [counted_request("a", 100, 120.0, accepted=40), counted_request("b", 100, 120.0, accepted=40), counted_request("c", 100, 120.0, accepted=40)]
        cell = self.cell(old, new)
        arm = {"failed": None, "disturbed": False, "off_card": None, "summary": {}, "machine": {}, "prompt_reading": {}, "engine_figures": {}}
        result = json.loads(json.dumps({"sid": "s1", "kind": "abba", "order": ["A1", "B1", "B2", "A2"], "rules_sha256": "x", "rules_differ": {}, "rules_added_later": [],
                                        "arms": {name: arm for name in ("A1", "B1", "B2", "A2")}, "compare": [{"cc": cell}], "read_notes": [[]]}))
        with mock.patch.object(seriesresult, "_machine_markdown", return_value=[]), mock.patch.object(seriesresult, "_prompt_reading_markdown", return_value=[]):
            text = seriesresult._markdown(result, 0.4)
        self.assertIn("Decode time, token-weighted: old 100.00 tok/s (600 tokens in 6.0 s), new 120.00 tok/s (600 tokens in 5.0 s), +20.0 %.", text)
        self.assertIn(seriesresult.DECODE_TIME_NOTE, text)
        self.assertIn("Verify windows a second: the new arms minus the old arms +12.00 windows/s, +20.0 % of the old value: faster. Tokens that a draft gave: old 40.0 %, new 40.0 %. The speed in", text)
        self.assertNotIn(seriesresult.WINDOWS_DISAGREE, text)
        self.assertIn(seriesresult.WINDOWS_NOTE, text)
        self.assertIn("; decode time +20.0 %; verify windows +20.0 % (faster)", "\n".join(seriesresult.summary(result)))


class DecodedTokensTest(unittest.TestCase):
    """The review of 2026-12-19 (M4): `decode_time` counted the sentence that closes a thought at the server's budget as decoded. `eval_tok_s` is `eval_tokens` over the time they
    took, so the sentence's tokens (`wrapup_tokens`, in the stream's count) added to the time of the side about 18 tokens' worth that the engine never spent."""

    def test_the_engines_own_figure_counts_the_tokens_it_generated_and_not_the_wrapup_sentence(self):
        record = {"decode_source": "engine", "completion_tokens": 100, "engine": {"requests": 1, "eval_tokens": 82, "wrapup_tokens": 18, "eval_tok_s": 41.0}}
        self.assertEqual(seriesresult.decoded_tokens(record), 82)
        self.assertEqual(seriesresult.decoded_tokens({**record, "engine": {"requests": 1, "wrapup_tokens": 18}}), 82)  # no count in the line: the stream's less the sentence
        self.assertEqual(seriesresult.decoded_tokens({**record, "engine": {"requests": 1}}), 100)  # llama.cpp has no sentence
        self.assertEqual(seriesresult.decoded_tokens({"decode_source": "engine", "completion_tokens": 100}), 100)

    def test_the_streams_figure_is_one_token_fewer_and_a_record_that_does_not_say_has_none(self):
        self.assertEqual(seriesresult.decoded_tokens({"decode_source": "stream", "completion_tokens": 100, "engine": {"eval_tokens": 82}}), 99)
        self.assertIsNone(seriesresult.decoded_tokens({"decode_source": "engine"}))
        self.assertIsNone(seriesresult.decoded_tokens({"decode_source": "engine", "completion_tokens": True}))

    def test_a_request_cut_at_the_thinking_budget_weighs_what_the_engine_generated_in_the_decode_time(self):
        """100 tokens in the stream, 82 generated at 41 tok/s (2 s): the side is 82 tokens in 2 s, not 100 in 2 s."""
        arm = lambda tokens, speed, **engine: {"requests": [{"workload": "cc", "prompt_sha": "p", "timed": True, "decode_tok_s": speed, "decode_source": "engine", "completion_tokens": tokens,
                                                              "engine": {"requests": 1, **engine}}]}
        old = {"A": arm(100, 41.0, eval_tokens=82, wrapup_tokens=18)}
        left = {"arms": {name: {"records": found["requests"]} for name, found in old.items()}}
        found = seriesresult.decode_time({"old": ["A"], "new": ["A"]}, left)
        self.assertEqual(found["old"], {"tokens": 82, "seconds": 2.0, "tok_s": 41.0})


class LeftTest(unittest.TestCase):
    """`seriesresult.left` is public: `adopt` reads the decode time of a finished series from the arms' `arm.json` with it, and the verdict's cells with the same function."""

    def test_the_arms_are_judged_on_the_requests_that_every_arm_has_a_figure_for_and_none_was_paused_in(self):
        record = lambda prompt, speed, **fields: {"workload": "u2", "prompt_sha": prompt, "timed": True, "decode_tok_s": speed, "engine": {}, **fields}
        results = {"A": {"requests": [record("p1", 100.0), record("p2", 101.0), record("p3", 99.0)]},
                   "B": {"requests": [record("p1", 110.0), record("p2", 111.0, kfd_evicted_ms={"0": 250}), record("p3", None)]}}
        found = seriesresult.left({"old": ["A"], "new": ["B"]}, "u2", results)
        self.assertEqual(found["keys"], [("p1", 0)])
        self.assertEqual({name: arm["counts"] for name, arm in found["arms"].items()},
                         {"A": {"timed": 3, "without_figure": 0, "paused": 0, "not_in_every_arm": 2, "judged": 1},
                          "B": {"timed": 3, "without_figure": 1, "paused": 1, "not_in_every_arm": 0, "judged": 1}})
        self.assertEqual({name: arm["values"] for name, arm in found["arms"].items()}, {"A": [100.0], "B": [110.0]})
        self.assertFalse(hasattr(series, "_left"))


class ReadCellTest(unittest.TestCase):
    """The prompt reading of a workload has a word of its own in a compare entry, `<workload>.read`, made by `seriesresult._cell` with the figure of the request's cold read in place of its decode
    speed (`read_values`): the same words, the same filter of the requests that the graphics driver paused, the same counts and the same share of them that must be left. The case that made
    it: the first `w4` request of the screen of the Nano campaign waited 132 s for its first token on a prompt of 89,516 tokens, the knob `chunk` acts on that wait and was judged on decode."""

    OLD, NEW = (677.0, 690.0), (840.0, 852.0)  # the tok/s of the cold read of the long prompt in each arm of each side (the old arms' 132 s and the new arms' 107 s)

    def entry(self, workload: str = "w4") -> dict:
        return {"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": [workload], "targets": {}}

    def results(self, workload: str = "w4", **arms) -> dict:
        found = {name: read_arm([speed, None, None], workload) for name, speed in zip(("A1", "A2", "B1", "B2"), self.OLD + self.NEW)}  # a cold read and two hits of the cache
        found.update(arms)
        return found

    def cell(self, results: dict, workload: str = "w4", disturbed: dict | None = None, frozen: dict | None = None) -> dict:
        return seriesresult._cell(self.entry(workload), workload, results, disturbed or {}, frozen or copy.deepcopy(rules.DEFAULTS), read=True)

    def test_a_faster_read_is_a_word_of_its_own_with_the_keys_of_a_decode_cell(self):
        results = self.results()
        cell = self.cell(results)
        self.assertEqual(cell["word"], "faster")
        self.assertAlmostEqual(cell["rel"], (846.0 - 683.5) / 683.5)
        self.assertEqual((cell["old"]["A1"]["median"], cell["old"]["A1"]["n"], cell["new"]["B2"]["median"]), (677.0, 1, 852.0))  # the hits of the cache are no read: one value an arm
        self.assertEqual(cell["requests"]["A1"], {"timed": 1, "without_figure": 0, "paused": 0, "not_in_every_arm": 0, "judged": 1})
        self.assertEqual((cell["target"], cell["reached"], cell["decode_time"], cell["windows"]), (None, None, None, None))
        decode = seriesresult._cell(self.entry(), "w4", results, {}, copy.deepcopy(rules.DEFAULTS))
        self.assertEqual(decode["word"], "no difference measured")  # the same requests decode at 40 tok/s in every arm: the two cells are judged apart
        self.assertEqual(set(cell), set(decode))

    def test_a_slower_read_and_no_difference_are_said_as_a_decode_cell_says_them(self):
        self.assertEqual(self.cell(self.results(B1=read_arm([600.0, None, None]), B2=read_arm([610.0, None, None])))["word"], "slower")
        self.assertEqual(self.cell(self.results(B1=read_arm([679.0, None, None]), B2=read_arm([688.0, None, None])))["word"], "no difference measured")

    def test_the_cells_of_a_compare_entry_have_the_read_cell_after_the_decode_cell_of_its_workload(self):
        cells, notes = seriesresult._cells(self.entry(), self.results(), {}, copy.deepcopy(rules.DEFAULTS), None)
        self.assertEqual(list(cells), ["w4", "w4.read"])
        self.assertEqual((cells["w4"]["word"], cells["w4.read"]["word"], notes), ("no difference measured", "faster", []))

    def test_an_eviction_that_is_a_thousandth_of_the_read_does_not_throw_it_away(self):
        """The real cold reads of w4 on strata-nemochonk: 132 s each, with 128, 157, 164 and 320 ms of eviction in four of the first twelve. The limit of a decode (100 ms) would leave one
        A-B-B-A in five with a word; a read is paused from 1 % of its own time."""
        for evicted, word in ((128, "faster"), (320, "faster"), (1290, "faster"), (2211, "not evaluated")):
            with self.subTest(evicted=evicted):
                results = self.results()
                results["A2"]["requests"][0]["kfd_evicted_ms"] = {"25146": evicted, "4672": evicted - 1}
                self.assertEqual(self.cell(results)["word"].split(" (")[0], word)
        record = {"kfd_evicted_ms": {"1": 128}, "read": {"tokens": 1200, "seconds": 2.0, "tok_s": 600.0}}
        self.assertEqual((seriesresult.paused(record), seriesresult.paused(record, read=True)), (True, True))  # a short read keeps the limit of 100 ms
        line = {"engine": {"kfd_pauses": {"count": 2, "total_ms": 300}}, "read": {"tokens": 89516, "seconds": 31.0, "tok_s": 2900.0}}
        self.assertEqual((seriesresult.paused(line), seriesresult.paused(line, read=True)), (True, False))  # the same for an engine that prints its pauses

    def test_the_pause_of_a_read_is_the_real_one_and_not_the_sum_of_the_two_nodes_that_the_engine_prints(self):
        """A `w4` read of 60 s on strata-q4 with one pause of 400 ms, 0.67 % of it: the kernel's counter says 400 on each of the two nodes and the engine prints their sum, 800, which was held to the
        limit of 600 ms of real time and threw the only read of the arm away."""
        read = {"tokens": 89516, "seconds": 60.0, "tok_s": 1491.9, "source": "client"}
        printed = lambda total: {"requests": 1, "kfd_pauses": {"count": 1, "total_ms": total}}  # noqa: E731
        self.assertFalse(seriesresult.paused({"engine": printed(800), "kfd_evicted_ms": {"25146": 400, "4672": 400}, "read": read}, read=True))
        self.assertFalse(seriesresult.paused({"engine": printed(800), "kfd_evicted_ms": None, "read": read}, read=True))  # no counter: half of what the engine prints
        self.assertTrue(seriesresult.paused({"engine": printed(1200), "kfd_evicted_ms": None, "read": read}, read=True))  # 600 ms are 1 % of the read
        self.assertTrue(seriesresult.paused({"engine": printed(800), "kfd_evicted_ms": {"25146": 600, "4672": 200}, "read": read}, read=True))  # the counter is the measure where there is one
        self.assertTrue(seriesresult.paused({"engine": printed(800), "kfd_evicted_ms": {"25146": 50, "4672": 50}, "read": read}))  # a decode keeps the engine's own line, whatever the counter

    def test_reads_of_different_lengths_are_not_compared(self):
        """An arm that kept less of the conversation in its cache reads 40,000 tokens at 780 tok/s where the others read 1,200 at 530: more tokens a second and twenty times the wait."""
        results = self.results()
        for name in ("B1", "B2"):
            results[name]["requests"][0]["read"] = {"tokens": 40000, "seconds": 47.6, "tok_s": 840.0, "source": "client"}
        word = self.cell(results)["word"]
        self.assertTrue(word.startswith("not evaluated (0 of 1 w4 cold read requests left to judge"), word)
        self.assertIn("1 prompts that the arms did not read to one length", word)
        for name in ("B1", "B2"):
            results[name]["requests"][0]["read"] = {"tokens": 89000, "seconds": 105.9, "tok_s": 840.0, "source": "client"}
        self.assertEqual(self.cell(results)["word"], "faster")  # half a percent apart: a template's stamp, not another read

    def test_a_workload_with_no_cold_read_in_any_arm_has_no_read_cell_and_nothing_to_say(self):
        results = {name: read_arm([None, None, None]) for name in ("A1", "A2", "B1", "B2")}
        cells, notes = seriesresult._cells(self.entry(), results, {}, copy.deepcopy(rules.DEFAULTS), None)
        self.assertEqual((list(cells), notes), (["w4"], []))  # u2 and u5 read tens of tokens: every compare entry of them is like this

    def test_an_arm_with_no_cold_read_leaves_the_workload_with_no_read_cell_and_a_sentence_that_says_why(self):
        results = self.results(B2=read_arm([None, None, None]))
        cells, notes = seriesresult._cells(self.entry(), results, {}, copy.deepcopy(rules.DEFAULTS), None)
        self.assertEqual(list(cells), ["w4"])
        self.assertEqual(notes, ["w4 has no read verdict: arm B2 has no cold read of it (its server sent no usage, or it read fewer than 1,024 tokens: a hit of the prompt cache), "
                                 "where A1, A2, B1 have one"])

    def test_an_arm_that_failed_is_said_to_have_failed_and_not_to_have_a_server_that_sent_no_usage(self):
        """Review3 M5: an arm that failed before its cold read had no server to send usage or to find a prompt in a cache, and the sentence gave those two causes."""
        results = self.results(B2=read_arm([None, None, None]), B1=read_arm([None, None, None]))
        results["B2"]["failed"] = "engine exited with code 1 before it was ready"
        cells, notes = seriesresult._cells(self.entry(), results, {}, copy.deepcopy(rules.DEFAULTS), None)
        self.assertEqual(list(cells), ["w4"])
        self.assertEqual(notes, ["w4 has no read verdict: arm B1 has no cold read of it (its server sent no usage, or it read fewer than 1,024 tokens: a hit of the prompt cache); "
                                 "arm B2 failed, so it has no cold read of it, where A1, A2 have one"])
        results["B1"]["failed"] = "engine exited with code 1 before it was ready"
        self.assertEqual(seriesresult._cells(self.entry(), results, {}, copy.deepcopy(rules.DEFAULTS), None)[1],
                         ["w4 has no read verdict: arms B1, B2 failed, so they have no cold read of it, where A1, A2 have one"])

    def test_an_arm_that_was_not_run_is_said_so_and_not_to_have_failed(self):
        results = self.results(**{name: read_arm([]) for name in ("A2", "B1", "B2")})
        results["B1"]["failed"] = "engine exited with code 3 during request 1 of 3 (w4 w4)"
        for name in ("A2", "B2"):
            results[name]["failed"] = arms.REFUSED_PREFIX + arms.NOT_RUN + "arm B1 failed, so no comparison of arm %s can be judged" % name
        cells, notes = seriesresult._cells(self.entry(), results, {}, copy.deepcopy(rules.DEFAULTS), None)
        self.assertEqual(cells["w4"]["word"], "not evaluated (arm A2 not run, arm B1 failed, arm B2 not run)")
        self.assertEqual(notes, ["w4 has no read verdict: arm B1 failed, so it has no cold read of it; arms A2, B2 were not run, where A1 has one"])

    def test_a_cold_read_that_the_graphics_driver_paused_is_not_evaluated_by_the_counts_of_a_decode_cell(self):
        """The driver kept the queues of the engine evicted for 2,211 ms in the one cold read of B1: the figure is the pause's and not the engine's."""
        results = self.results()
        results["B1"]["requests"][0]["kfd_evicted_ms"] = {"25146": 2211, "4672": 2212}
        cell = self.cell(results)
        self.assertEqual(cell["word"], "not evaluated (0 of 1 w4 cold read requests left to judge in all 4 arms, at least 1 needed; paused by the graphics driver: B1 1 of 1)")
        self.assertEqual(cell["requests"]["B1"], {"timed": 1, "without_figure": 0, "paused": 1, "not_in_every_arm": 0, "judged": 0})
        self.assertEqual(cell["requests"]["A1"], {"timed": 1, "without_figure": 0, "paused": 0, "not_in_every_arm": 1, "judged": 0})
        self.assertNotIn("pooled_diff", cell)
        self.assertEqual(seriesresult._cell(self.entry(), "w4", results, {}, copy.deepcopy(rules.DEFAULTS))["requests"]["B1"]["paused"], 1)  # and the decode cell counts the same pause

    def test_an_arm_that_failed_or_was_disturbed_is_not_evaluated_here_as_in_a_decode_cell(self):
        sample = {"ok": False, "why": ["disk 2500 KiB/s, sda 2500 (limit 2048)"], "busy_cores": 0.1, "disk_kbps": 2500.0, "top": []}
        self.assertEqual(self.cell(self.results(), disturbed={"A2": sample})["word"], "not evaluated (arm A2 disturbed: disk 2500 KiB/s, sda 2500 (limit 2048))")
        self.assertEqual(self.cell(self.results(B1=read_arm([840.0, None, None], failed="engine died")))["word"], "not evaluated (arm B1 failed)")

    def test_arms_are_judged_on_the_prompts_they_all_read_and_never_on_different_ones(self):
        """`cc`: each body reuses the cache of the one before, so an arm may read a body that another arm found cached. A median of the bodies that one arm read is not a median of the bodies
        that another did."""
        prompts = lambda *names: {number: name for number, name in enumerate(names)}  # noqa: E731
        results = {"A1": read_arm([300.0, 1000.0, 900.0], "cc", prompts=prompts("p1", "p2", "p3")), "A2": read_arm([310.0, 1010.0, 910.0], "cc", prompts=prompts("p1", "p2", "p3")),
                   "B1": read_arm([None, 1500.0, 900.0], "cc", prompts=prompts("p1", "p2", "p3")), "B2": read_arm([None, 1510.0, 910.0], "cc", prompts=prompts("p1", "p2", "p3"))}
        cell = self.cell(results, "cc")
        self.assertEqual([cell["old"][name]["n"] for name in ("A1", "A2")] + [cell["new"][name]["n"] for name in ("B1", "B2")], [2, 2, 2, 2])  # p2 and p3: p1 was no read in the new arms
        self.assertEqual(cell["requests"]["A1"], {"timed": 3, "without_figure": 0, "paused": 0, "not_in_every_arm": 1, "judged": 2})
        self.assertEqual(cell["requests"]["B1"], {"timed": 2, "without_figure": 0, "paused": 0, "not_in_every_arm": 0, "judged": 2})
        self.assertEqual(cell["old"]["A1"]["median"], 950.0)  # the median of 1000 and 900, not of the three that the arm read

    def test_the_share_of_the_cold_reads_that_must_be_left_is_the_rule_of_the_decode_cell(self):
        """Five bodies of `cc` that every arm read: two paused in B1 leave three of five, 40 % of five is two; four paused leave one."""
        prompts = {number: "p%d" % number for number in range(5)}
        arm = lambda start, **kwargs: read_arm([start + 10.0 * number for number in range(5)], "cc", prompts=prompts, **kwargs)  # noqa: E731
        results = {"A1": arm(700.0), "A2": arm(701.0), "B1": arm(840.0, paused=[0, 1]), "B2": arm(841.0)}
        cell = self.cell(results, "cc")
        self.assertEqual(cell["word"], "faster")
        self.assertEqual(cell["requests"]["B1"], {"timed": 5, "without_figure": 0, "paused": 2, "not_in_every_arm": 0, "judged": 3})
        results["B1"] = arm(840.0, paused=[0, 1, 2, 3])
        self.assertEqual(self.cell(results, "cc")["word"],
                         "not evaluated (1 of 5 cc cold read requests left to judge in all 4 arms, at least 2 needed; paused by the graphics driver: B1 4 of 5)")
        frozen = copy.deepcopy(rules.DEFAULTS)
        frozen["verdict"]["min_unpaused_share"] = 0.2  # a rule of the series, here as in a decode cell
        self.assertEqual(self.cell(results, "cc", frozen=frozen)["word"], "faster")

    def test_a_warm_up_is_no_cold_read_of_the_cell_and_a_read_is_what_the_arm_recorded_not_what_the_engine_logged(self):
        results = self.results()
        results["A1"]["requests"][0]["timed"] = False  # the first request of an arm that warms up: sent, reported, in no median
        self.assertEqual(seriesresult.read_values(results["A1"], "w4"), [])
        self.assertEqual([speed for speed, _ in seriesresult.read_values(results["B2"], "w4")], [852.0])
        self.assertEqual(seriesresult.read_values(results["B2"], "u2"), [])  # another workload
        self.assertEqual(seriesresult.read_values(results["B2"], "w4")[0][1], results["B2"]["requests"][0])  # with its request record
        results["A1"]["requests"][0]["engine"] = {"requests": 1, "prompt_eval_tokens": 89516, "prompt_eval_tok_s": 2657.35}  # the log's figure judges nothing
        self.assertEqual(seriesresult.read_values(results["A1"], "w4"), [])


class VerdictOnWhatTheMachineSparedTest(unittest.TestCase):
    """`seriesresult._cell`: a verdict word never rests on an arm that the machine disturbed, and where it cannot be made it says "not evaluated" with the reason and the counts,
    never "no difference measured". The numbers are those of the reports of 2026-12-18 (c7-drafter's df21 paused in ten requests of ten, the screen's base2)."""

    OLD, NEW = [100.0, 101.0, 99.0, 100.5, 100.2, 99.8, 100.1, 99.9, 100.3, 99.7], [110.0, 111.0, 109.0, 110.5, 110.2, 109.8, 110.1, 109.9, 110.3, 109.7]

    def entry(self, old=("A1", "A2"), new=("B1", "B2"), workload: str = "u2") -> dict:
        return {"old": list(old), "new": list(new), "workloads": [workload], "targets": {}}

    def results(self, workload: str = "u2", **arms) -> dict:
        """Four arms of the speeds OLD and NEW (A1, B1, B2, A2); `arms` replaces any of them (a dict of `synthetic_arm` arguments, or an arm)."""
        found = {"A1": synthetic_arm(self.OLD, workload), "A2": synthetic_arm(self.OLD, workload), "B1": synthetic_arm(self.NEW, workload), "B2": synthetic_arm(self.NEW, workload)}
        for name, arm in arms.items():
            found[name] = arm
        return found

    def cell(self, results: dict, workload: str = "u2", disturbed: dict | None = None, frozen: dict | None = None, **entry) -> dict:
        return seriesresult._cell(self.entry(workload=workload, **entry), workload, results, disturbed or {}, frozen or copy.deepcopy(rules.DEFAULTS))

    # ---- an arm that the machine disturbed

    def test_the_arms_own_quiet_sample_decides_though_the_series_wait_passed(self):
        """The finding: `progress["disturbed"]` is filled by the series' wait alone, a sample taken seconds earlier than the arm's own, so 17 arms that their own record
        called DISTURBED were judged (ds41-iq1s's +44 % among them)."""
        sample = {"ok": False, "why": ["disk 2500 KiB/s, sda 2500 (limit 2048)"], "busy_cores": 0.1, "disk_kbps": 2500.0, "top": []}
        results = self.results(A2=synthetic_arm(self.OLD, quiet_before=sample))
        word = seriesresult._cell(self.entry(), "u2", results, seriesresult.disturbed_arms(results, {"disturbed": {}}), rules.DEFAULTS)["word"]
        self.assertEqual(word, "not evaluated (arm A2 disturbed: disk 2500 KiB/s, sda 2500 (limit 2048))")

    def test_the_same_arm_with_a_quiet_sample_is_judged(self):
        results = self.results()
        self.assertEqual(seriesresult.disturbed_arms(results, {"disturbed": {}}), {})
        self.assertEqual(self.cell(results)["word"], "faster")

    def test_a_sample_that_could_not_be_taken_is_not_a_disturbance(self):
        for sample in ({"error": "cannot list /proc"}, None):
            with self.subTest(sample=sample):
                results = self.results(B1=synthetic_arm(self.NEW, quiet_before=sample))
                self.assertEqual(seriesresult.disturbed_arms(results, {"disturbed": {}}), {})

    def test_the_series_wait_and_the_arms_sample_both_say_disturbed_and_the_series_wait_is_the_one_kept(self):
        wait = {"ok": False, "busy_cores": 3.0, "disk_kbps": 0.0, "top": []}
        results = self.results(A1=synthetic_arm(self.OLD, quiet_before={"ok": False, "busy_cores": 4.0}))
        self.assertEqual(seriesresult.disturbed_arms(results, {"disturbed": {"A1": wait}}), {"A1": wait})

    def test_a_process_that_held_the_card_while_the_arm_ran_disturbs_it(self):
        results = self.results(B2=synthetic_arm(self.NEW, gpu={"others_ms": 0.0, "other_kfd": [[31000, "ComfyUI"]]}))
        found = seriesresult.disturbed_arms(results, {"disturbed": {}})
        self.assertEqual(list(found), ["B2"])
        word = seriesresult._cell(self.entry(), "u2", results, found, rules.DEFAULTS)["word"]
        self.assertEqual(word, "not evaluated (arm B2 disturbed: another process held the card while the arm ran: ComfyUI (31000))")


    def test_a_burst_of_other_programs_while_the_arm_ran_disturbs_it_as_a_machine_that_was_not_quiet_before_it_does(self):
        """The finding of 2026-12-22 (og-measure-7): the figure was in `arm.json` alone, no verdict read it, and every arm of the table said `quiet before: ok`."""
        results = self.results(B2=synthetic_arm(self.NEW, cpu_others=BURST))
        found = seriesresult.disturbed_arms(results, {"disturbed": {}}, rules.DEFAULTS)
        self.assertEqual(found, {"B2": {"ok": False, "why": [BURST_SAYS]}})
        self.assertEqual(self.cell(results, disturbed=found)["word"], "not evaluated (arm B2 disturbed: %s)" % BURST_SAYS)

    def test_programs_that_are_kept_to_the_other_half_of_the_processor_disturb_no_arm(self):
        """The queue of the machine's heavy jobs runs up to 16 cores of them beside every arm."""
        kept = {"cores_max": 0.7, "process": [7012, "code"], "process_cores": 0.09, "requests": [3, 4], "confined_max": 13.7, "samples": 150}
        results = {name: {**arm, "cpu_others": kept} for name, arm in self.results().items()}
        self.assertEqual(seriesresult.disturbed_arms(results, {"disturbed": {}}, rules.DEFAULTS), {})
        self.assertEqual(self.cell(results)["word"], "faster")

    def test_the_limit_on_other_programs_is_a_rule_of_the_series(self):
        frozen = copy.deepcopy(rules.DEFAULTS)
        frozen["verdict"]["max_others_cores"] = 32
        self.assertEqual(seriesresult.disturbed_arms(self.results(B2=synthetic_arm(self.NEW, cpu_others=BURST)), {"disturbed": {}}, frozen), {})

    def test_an_arm_that_ran_before_the_rule_is_read_as_it_was_judged(self):
        old = {"cores_max": 21.11, "process": [1220298, "ffmpeg"], "process_cores": 9.88, "samples": 152}  # the real record: one figure of every program, confined or not
        self.assertEqual(seriesresult.disturbed_arms(self.results(B2=synthetic_arm(self.NEW, cpu_others=old)), {"disturbed": {}}, rules.DEFAULTS), {})

    def test_an_arm_that_was_disturbed_in_more_than_one_way_says_every_one(self):
        sample = {"ok": False, "why": ["CPU 1.50 cores (limit 0.5)"], "busy_cores": 1.5}
        arm = synthetic_arm(self.NEW, quiet_before=sample, gpu={"others_ms": 0.0, "other_kfd": [[31000, "ComfyUI"]]}, cpu_others=BURST)
        found = seriesresult.disturbed_arms(self.results(B2=arm), {"disturbed": {}}, rules.DEFAULTS)
        self.assertEqual(found["B2"]["why"], ["CPU 1.50 cores (limit 0.5)", "another process held the card while the arm ran: ComfyUI (31000)", BURST_SAYS])
        self.assertEqual((found["B2"]["busy_cores"], sample["why"]), (1.5, ["CPU 1.50 cores (limit 0.5)"]))  # the sample's figures stay, and the arm's own record is not written into

    # ---- an arm whose memory was not all on a card that had room for it

    # the prompt reading of the coding sessions in the four arms of Muse's series short3 (tok/s, the median of each arm), and where the memory of the two new ones was
    SHORT3 = {"A1": 801.98, "A2": 800.46, "B1": 467.9, "B2": 468.17}
    AWAY = {"requested": 24125730816, "vram": 23054499840, "gtt": 1658187776, "evicted": 0, "short": 1071230976, "free": 2135973888, "request": 17, "samples": 155, "samples_off": 82}

    def short3(self, **away) -> dict:
        """The cell of that reading; `away` is the `engine_memory` of the arms that have one."""
        results = {name: read_arm([speed], "cc", engine_memory=away.get(name)) for name, speed in self.SHORT3.items()}
        return seriesresult._cell(self.entry(workload="cc"), "cc", results, {}, rules.DEFAULTS, read=True)

    def test_an_arm_that_was_slow_because_its_memory_was_elsewhere_is_not_called_slower(self):
        cell = self.short3()
        self.assertEqual((cell["word"], round(cell["rel"] * 100, 1)), ("slower", -41.6))  # what the series said
        says = ("not all on the card, which had room for it: 1021 MiB of the 23008 MiB that the engine asked of the card were in the PC's memory, with 2037 MiB of the card free (82 of 155 samples)")
        cell = self.short3(B1=self.AWAY, B2=self.AWAY)
        self.assertEqual(cell["word"], "not evaluated (arm B1 %s, arm B2 %s)" % (says, says))
        self.assertNotIn("rel", cell)
        self.assertEqual(self.short3(B2=self.AWAY)["word"], "not evaluated (arm B2 %s)" % says)

    def test_the_arms_that_are_off_a_card_with_room_are_told_from_those_of_a_full_one(self):
        figures = {"room": {}, "as-much": {"free": self.AWAY["short"]}, "full": {"free": self.AWAY["short"] - 1}, "unsaid": {"free": None}, "little": {"short": 64 << 20}}
        results = {name: synthetic_arm(self.OLD, engine_memory={**self.AWAY, **other}) for name, other in figures.items()}
        self.assertEqual(list(seriesresult.off_card_arms({**results, "silent": synthetic_arm(self.OLD, engine_memory=None), "older": synthetic_arm(self.OLD)})), ["room", "as-much"])

    def test_memory_that_the_driver_took_off_the_card_for_a_moment_is_a_pause_and_not_a_place(self):
        """The driver stops a ROCm engine and moves its memory away for some 0.1 s, and counts it as evicted; a buffer that was made in the PC's memory stays there and does not count so. One look at the chat model's engine
        in 9 minutes found 816 MiB off the card with 835 free, 0.25 s before all of it was back (2026-12-30; its `evicted` was not noted, and is taken here for all of `short`, as in the smaller ones that were read after it): the pause is judged request by request (`seriesresult.paused`), and the arm has its word."""
        pause = {"requested": 24156 << 20, "vram": 23340 << 20, "gtt": 824 << 20, "evicted": 816 << 20, "short": 816 << 20, "free": 835 << 20, "request": 3, "samples": 116, "samples_off": 1}
        self.assertEqual(seriesresult.off_card_arms({"B1": {"engine_memory": pause}, "B2": {"engine_memory": {**pause, "evicted": 0}}, "both": {"engine_memory": {**pause, "evicted": 751 << 20}}}).keys(), {"B2", "both"})
        self.assertEqual(self.cell(self.results(B1=synthetic_arm(self.NEW, engine_memory=pause)))["word"], self.cell(self.results())["word"])

    def test_an_arm_that_failed_or_was_disturbed_keeps_that_reason(self):
        failed = self.results(B1=synthetic_arm([], failed="engine exited with code 3 during request 1 of 2", engine_memory=self.AWAY))
        self.assertEqual(self.cell(failed)["word"], "not evaluated (arm B1 failed)")
        loud = {"B1": {"ok": False, "why": ["CPU 3.00 cores (limit 0.5)"]}}
        self.assertEqual(self.cell(self.results(B1=synthetic_arm(self.NEW, engine_memory=self.AWAY)), disturbed=loud)["word"], "not evaluated (arm B1 disturbed: CPU 3.00 cores (limit 0.5))")

    # ---- the requests that the graphics driver paused

    def test_an_arm_with_every_request_paused_is_not_evaluated_and_the_counts_are_in_the_cell(self):
        """c7-drafter: df21 had a pause in 10 of 10 u5 requests (median 124.7 against 162.4 unpaused) and DFlash2's +27 % read "no difference measured"."""
        results = self.results(B1=synthetic_arm(self.NEW, paused=range(10)))
        cell = self.cell(results)
        self.assertEqual(cell["word"], "not evaluated (0 of 10 u2 requests left to judge in all 4 arms, at least 4 needed; paused by the graphics driver: B1 10 of 10)")
        self.assertEqual(cell["requests"]["B1"], {"timed": 10, "without_figure": 0, "paused": 10, "not_in_every_arm": 0, "judged": 0})
        self.assertEqual(cell["requests"]["A1"], {"timed": 10, "without_figure": 0, "paused": 0, "not_in_every_arm": 10, "judged": 0})
        self.assertIsNone(cell["new"]["B1"])
        self.assertNotIn("pooled_diff", cell)

    def test_the_paused_requests_are_left_out_of_every_arm_and_the_verdict_is_made_on_the_rest(self):
        """sw-kvdma w4: +5.9 % "faster" came from the paused requests of both old arms, +0.9 % without them (a pause that hits both old arms makes a gain; PITFALLS said it could not)."""
        slow = [75.0, 76.0, 77.0, 78.0, 79.0]  # five requests that a pause slowed down in each old arm: their median is pulled below the unpaused requests'
        old_1, old_2 = slow + [100.0, 101.0, 99.0, 100.5, 100.2], [speed + 0.3 for speed in slow] + [100.3, 101.3, 99.3, 100.8, 100.5]
        new = [100.1, 99.9, 100.3, 99.7, 100.4, 100.0, 99.8, 100.2, 100.6, 99.6]
        results = self.results(A1=synthetic_arm(old_1, paused=range(5)), A2=synthetic_arm(old_2, paused=range(5)), B1=synthetic_arm(new), B2=synthetic_arm(new[::-1]))
        counted = {name: synthetic_arm([record["decode_tok_s"] for record in arm["requests"]]) for name, arm in results.items()}  # the same speeds, no pause line
        self.assertEqual(self.cell(counted)["word"], "faster")  # the old rule: the pauses are in the old medians
        cell = self.cell(results)
        self.assertEqual(cell["word"], "no difference measured")
        self.assertEqual([cell[side][name]["n"] for side, name in (("old", "A1"), ("old", "A2"), ("new", "B1"), ("new", "B2"))], [5, 5, 5, 5])  # the same five prompts in every arm
        self.assertEqual(cell["requests"]["A1"], {"timed": 10, "without_figure": 0, "paused": 5, "not_in_every_arm": 0, "judged": 5})
        self.assertEqual(cell["requests"]["B1"], {"timed": 10, "without_figure": 0, "paused": 0, "not_in_every_arm": 5, "judged": 5})

    def test_arms_are_not_judged_on_different_prompts(self):
        """The first version left the paused requests out of each arm alone, and the screen's fuse_wait u5 went from "slower" to "faster": a median of the prompts that one arm kept
        is not a median of the prompts that another did."""
        speeds = [60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0]  # the ten prompts differ by a factor of 2.5
        old_1 = synthetic_arm(speeds, paused=[8, 9])  # pauses in the fast prompts of one old arm: its median alone would be 95
        old_2 = synthetic_arm(speeds, paused=[0, 1])  # and in the slow prompts of the other: its median alone would be 115
        results = self.results(A1=old_1, A2=old_2, B1=synthetic_arm(speeds), B2=synthetic_arm(speeds))
        cell = self.cell(results)
        self.assertEqual(cell["word"], "no difference measured")  # the same engine in every arm
        self.assertEqual(cell["pooled_diff"], 0.0)
        self.assertEqual({median for side in ("old", "new") for median in (d["median"] for d in cell[side].values())}, {105.0})  # prompts 2 to 7 in all four

    def test_an_arm_is_judged_while_the_share_of_its_requests_that_is_left_reaches_the_rule(self):
        for paused, word in ((range(6), "faster"), (range(7), "not evaluated")):  # four clean prompts of ten are the 40 % of the rule, three are not
            with self.subTest(paused=len(paused)):
                results = self.results(B1=synthetic_arm(self.NEW, paused=paused))
                self.assertEqual(self.cell(results)["word"].split(" (")[0], word)

    def test_the_share_is_a_rule_of_the_series(self):
        frozen = copy.deepcopy(rules.DEFAULTS)
        frozen["verdict"]["min_unpaused_share"] = 0.2
        results = self.results(B1=synthetic_arm(self.NEW, paused=range(8)))
        self.assertEqual(self.cell(results, frozen=frozen)["word"], "faster")
        self.assertEqual(self.cell(self.results(B1=synthetic_arm(self.NEW, paused=range(10))), frozen=frozen)["word"].split(" (")[0], "not evaluated")  # none left is none left

    def test_a_workload_of_three_runs_needs_two_and_the_cold_run_is_paired_with_the_cold_run(self):
        results = {name: synthetic_arm(speeds, "w4") for name, speeds in (("A1", [50.0, 60.0, 61.0]), ("A2", [50.5, 60.5, 60.0]), ("B1", [70.0, 80.0, 81.0]), ("B2", [71.0, 80.5, 80.0]))}
        self.assertEqual(self.cell(results, "w4")["word"], "faster")
        results["A1"] = synthetic_arm([50.0, 60.0, 61.0], "w4", paused=[0])  # the cold run, as in 50 of 59 real arms
        cell = self.cell(results, "w4")
        self.assertEqual(cell["word"], "faster")
        self.assertEqual([d["n"] for side in ("old", "new") for d in cell[side].values()], [2, 2, 2, 2])  # the cold run is left out of every arm: runs 2 and 3 are compared
        results["A1"] = synthetic_arm([50.0, 60.0, 61.0], "w4", paused=[0, 1])
        self.assertEqual(self.cell(results, "w4")["word"],
                         "not evaluated (1 of 3 w4 requests left to judge in all 4 arms, at least 2 needed; paused by the graphics driver: A1 2 of 3)")

    def test_an_engine_that_prints_no_pause_line_has_no_paused_request(self):
        results = {name: synthetic_arm(speeds, figures=False) for name, speeds in (("A1", self.OLD), ("A2", self.OLD), ("B1", self.NEW), ("B2", self.NEW))}
        cell = self.cell(results)
        self.assertEqual(cell["word"], "faster")
        self.assertEqual(sum(counts["paused"] for counts in cell["requests"].values()), 0)

    def test_a_request_whose_queues_the_kernel_kept_evicted_is_paused_whatever_the_engine_printed(self):
        """strata-nemochonk and llama.cpp's HIP engine print no pause line; the arm reads the kernel's counter around every request. The figures are the baseline of Mistral 5
        Nano of 2026-12-19: 2211 and 2212 ms on the two nodes in a request of the llama-next-hip arm, 70 and 79 ms in the one of the strata-nemochonk arm that had any."""
        self.assertTrue(seriesresult.paused({"engine": {"requests": 1}, "kfd_evicted_ms": {"25146": 2211, "4672": 2212}}))
        self.assertTrue(seriesresult.paused({"engine": None, "kfd_evicted_ms": {"25146": 0, "4672": 100}}))
        self.assertFalse(seriesresult.paused({"engine": {"requests": 1}, "kfd_evicted_ms": {"25146": 70, "4672": 79}}))  # under the length of a pause line
        self.assertFalse(seriesresult.paused({"engine": {"requests": 1}, "kfd_evicted_ms": None}))  # no counter: nobody measured
        self.assertFalse(seriesresult.paused({"engine": {"requests": 1}}))
        self.assertTrue(seriesresult.paused({"engine": {"requests": 1, "kfd_pauses": {"count": 1, "total_ms": 500}}, "kfd_evicted_ms": {"25146": 0}}))  # the line alone is enough
        results = {name: synthetic_arm(speeds, figures=False) for name, speeds in (("A1", self.OLD), ("A2", self.OLD), ("B1", self.NEW), ("B2", self.NEW))}
        for number in range(10):
            results["B1"]["requests"][number]["kfd_evicted_ms"] = {"25146": 1150, "4672": 1153}
        cell = self.cell(results)
        self.assertEqual(cell["word"], "not evaluated (0 of 10 u2 requests left to judge in all 4 arms, at least 4 needed; paused by the graphics driver: B1 10 of 10)")
        self.assertEqual(cell["requests"]["B1"]["paused"], 10)

    def test_a_failed_arm_and_an_arm_with_no_run_say_so_before_the_pauses(self):
        results = self.results(B1=synthetic_arm(self.NEW, paused=range(10), failed="engine died"), A1=synthetic_arm([]))
        word = self.cell(results)["word"]
        self.assertIn("arm A1 has no timed run of u2", word)
        self.assertIn("arm B1 failed", word)
        self.assertNotIn("paused", word)


    def test_the_real_u5_requests_of_c7_drafter_are_not_evaluated_where_they_read_no_difference(self):
        """The decode speeds of the four arms of series `c7-drafter` of campaign qwen4-q8-1m (strata-q4, Qwen4-35B-A3B Q8, DFlash2 against none), u5, with the pause
        lines that their `arm.json` holds: df21 paused in ten requests of ten. The series said `no difference measured` with +15.6 %, a new gap of 37.6 tok/s and an old gap of 8.0."""
        real = {"base1": ([114.6, 132.3, 127.0, 129.5, 115.9, 131.7, 133.3, 126.1, 119.0, 130.8], []),
                "df21": ([122.4, 120.9, 133.4, 120.9, 127.0, 172.9, 135.5, 117.7, 103.1, 148.3], range(10)),
                "df22": ([132.8, 175.6, 170.4, 157.2, 160.9, 181.3, 188.2, 157.7, 133.6, 163.8], []),
                "base2": ([117.1, 132.9, 127.5, 122.3, 116.6, 105.7, 116.0, 129.2, 118.0, 130.6], [4, 5, 6])}
        results = {name: synthetic_arm(speeds, "u5", paused=paused) for name, (speeds, paused) in real.items()}
        entry = {"old": ["base1", "base2"], "new": ["df21", "df22"], "workloads": ["u5"], "targets": {}}
        cell = seriesresult._cell(entry, "u5", results, {}, rules.DEFAULTS)
        self.assertEqual(cell["word"], "not evaluated (0 of 10 u5 requests left to judge in all 4 arms, at least 4 needed; paused by the graphics driver: base2 3 of 10, df21 10 of 10)")
        self.assertEqual(cell["requests"]["df21"]["paused"], 10)
        without = {name: synthetic_arm(speeds, "u5") for name, (speeds, _) in real.items()}  # what the series did: every request counted
        self.assertEqual(seriesresult._cell(entry, "u5", without, {}, rules.DEFAULTS)["word"], "no difference measured")

    # ---- the requests that every arm answered

    def test_the_arms_of_a_messages_workload_are_judged_on_the_requests_that_every_arm_has_a_figure_for(self):
        """The finding: `cc` medians of 28 to 31 different prompts. A thinking that was cut at 512 tokens gives no figure, and the slowest prompt lacked one in one arm only."""
        speeds = [60.0 + 10 * number for number in range(9)]  # prompt 0 is the slowest
        ruined = [None] + speeds[1:]  # the arm that has no figure for the slowest prompt
        results = {"A1": synthetic_arm(speeds, "cc"), "A2": synthetic_arm(ruined, "cc"), "B1": synthetic_arm(speeds, "cc"), "B2": synthetic_arm(speeds, "cc")}
        cell = self.cell(results, "cc")
        self.assertEqual([cell["old"]["A1"]["median"], cell["old"]["A2"]["median"]], [cell["old"]["A1"]["median"]] * 2)  # the same prompts, the same median
        self.assertEqual(cell["old"]["A1"]["n"], 8)
        self.assertEqual(cell["requests"]["A1"], {"timed": 9, "without_figure": 0, "paused": 0, "not_in_every_arm": 1, "judged": 8})
        self.assertEqual(cell["requests"]["A2"], {"timed": 9, "without_figure": 1, "paused": 0, "not_in_every_arm": 0, "judged": 8})
        self.assertEqual(cell["word"], "no difference measured")  # every arm has the same speeds

    def test_a_run_that_one_arm_has_no_figure_for_is_left_out_of_every_arm_whatever_the_workload(self):
        results = self.results(A2=synthetic_arm([None] + self.OLD[1:]))
        cell = self.cell(results)
        self.assertEqual([cell[side][name]["n"] for side, name in (("old", "A1"), ("old", "A2"), ("new", "B1"), ("new", "B2"))], [9, 9, 9, 9])

    def test_a_messages_arm_with_no_figure_at_all_says_so_and_the_others_are_not_blamed(self):
        results = {"A1": synthetic_arm([60.0, 70.0], "cc"), "A2": synthetic_arm([60.0, 70.0], "cc"), "B1": synthetic_arm([None, None], "cc"), "B2": synthetic_arm([60.0, 70.0], "cc")}
        word = self.cell(results, "cc")["word"]
        self.assertEqual(word, "not evaluated (arm B1 has no engine figure of cc: 2 of 2 requests without one)")

    # ---- the machine regime

    def test_two_arms_that_had_the_desktop_on_the_card_or_not_are_not_compared(self):
        """c3-drafter: base1 and df21 at 517-520 MiB of VRAM in use before the start, df22 and base2 at 26 MiB."""
        results = self.results(B1=synthetic_arm(self.NEW, vram_before=520 * MIB))
        self.assertEqual(self.cell(results)["word"], "not evaluated (machine regime differs: A1 had 30 MiB of VRAM in use before its start and B1 520 MiB, more than 256 MiB apart)")
        results = self.results(B1=synthetic_arm(self.NEW, vram_before=286 * MIB))
        self.assertEqual(self.cell(results)["word"], "faster")  # exactly 256 MiB apart is not more than 256

    def test_the_vram_limit_is_a_rule_of_the_series(self):
        frozen = copy.deepcopy(rules.DEFAULTS)
        frozen["verdict"]["max_vram_before_gap_mib"] = 1000
        self.assertEqual(self.cell(self.results(B1=synthetic_arm(self.NEW, vram_before=520 * MIB)), frozen=frozen)["word"], "faster")

    def test_a_setting_of_the_machine_that_differs_between_arms_is_named(self):
        state = {"boot_id": "a", "kernel": "7.2.9", "gpu_power_profile": "COMPUTE", "thp": "always"}
        results = self.results(**{name: synthetic_arm(speeds, machine_state=dict(state)) for name, speeds in (("A1", self.OLD), ("A2", self.OLD), ("B1", self.NEW))})
        results["B2"] = synthetic_arm(self.NEW, machine_state={**state, "gpu_power_profile": "3D_FULL_SCREEN", "boot_id": "b"})
        self.assertEqual(self.cell(results)["word"], "not evaluated (machine regime differs: gpu_power_profile is COMPUTE in A1, COMPUTE in A2, COMPUTE in B1, 3D_FULL_SCREEN in B2)")

    def test_a_new_boot_alone_and_an_arm_that_recorded_no_state_are_not_differences(self):
        state = {"boot_id": "a", "kernel": "7.2.9", "gpu_power_profile": "COMPUTE"}
        results = self.results(A1=synthetic_arm(self.OLD, machine_state=dict(state)), B1=synthetic_arm(self.NEW, machine_state={**state, "boot_id": "b"}))
        self.assertEqual(self.cell(results)["word"], "faster")

    def test_a_change_of_the_clock_limits_between_the_arms_is_another_machine(self):
        """The levers `clock=2500` and `cpu=4300` of 2026-12-20 23:38: an arm from before them and one from after read as the same machine, and the second was slower for the limit alone."""
        before, after = {"gpu_sclk_max_mhz": None, "cpu_max_mhz": 5998.32}, {"gpu_sclk_max_mhz": 2500, "cpu_max_mhz": 4300.0}
        results = self.results(**{name: synthetic_arm(speeds, machine_state=dict(state)) for name, speeds, state in
                                  (("A1", self.OLD, before), ("A2", self.OLD, before), ("B1", self.NEW, after), ("B2", self.NEW, after))})
        word = self.cell(results)["word"]
        self.assertIn("machine regime differs: cpu_max_mhz is 5998.32 in A1, 5998.32 in A2, 4300.0 in B1, 4300.0 in B2", word)
        self.assertIn("machine regime differs: gpu_sclk_max_mhz is None in A1, None in A2, 2500 in B1, 2500 in B2", word)  # no OverDrive, so no limit, is not the limit

    def test_a_figure_that_an_older_arm_did_not_record_is_no_difference(self):
        old, new = {"kernel": "7.2.9"}, {"kernel": "7.2.9", "gpu_sclk_max_mhz": 2500, "cpu_max_mhz": 4300.0}  # the keys came with an overgear that is newer than the arm
        results = self.results(**{name: synthetic_arm(speeds, machine_state=dict(state)) for name, speeds, state in
                                  (("A1", self.OLD, old), ("A2", self.OLD, old), ("B1", self.NEW, new), ("B2", self.NEW, new))})
        self.assertEqual(self.cell(results)["word"], "faster")
        results["B2"]["machine_state"]["cpu_max_mhz"] = 5998.32  # and those that recorded it are compared with each other
        self.assertEqual(self.cell(results)["word"], "not evaluated (machine regime differs: cpu_max_mhz is 4300.0 in B1, 5998.32 in B2)")

    # ---- what the files say

    def test_the_note_of_the_table_and_the_end_lines_say_how_many_requests_were_left_out(self):
        results = self.results(B1=synthetic_arm(self.NEW, paused=[0, 1]))
        cell = seriesresult._cell(self.entry(), "u2", results, {}, rules.DEFAULTS)
        result = {"sid": "s", "kind": "abba", "order": ["A1", "B1", "B2", "A2"], "rules_sha256": "x" * 64, "rules_differ": {}, "rules_added_later": [], "compare": [{"u2": cell}], "read_notes": [[]],
                  "arms": {name: {"failed": None, "disturbed": False, "off_card": None, "summary": {}, "machine": seriesresult.machine(arm), "prompt_reading": {}, "engine_figures": {}}
                           for name, arm in results.items()}}
        result = json.loads(json.dumps(result))
        text = seriesresult._markdown(result, 0.4)
        self.assertIn("A request that the graphics driver paused", text)
        self.assertRegex(text, r"(?m)^\| B1 \| new \| 8 \| [^|]* \| [^|]* \| 2 of 10 paused by the driver \|$")
        self.assertRegex(text, r"(?m)^\| A1 \| old \| 8 \| [^|]* \| [^|]* \| 2 left out as another arm lost them \|$")
        self.assertIn("requests paused by the graphics driver and left out of every arm: B1 2 of 10", next(line for line in seriesresult.summary(result) if line.startswith("  u2:")))
        clean = json.loads(json.dumps({**result, "compare": [{"u2": seriesresult._cell(self.entry(), "u2", self.results(), {}, rules.DEFAULTS)}]}))
        self.assertNotIn("A request that the graphics driver paused", seriesresult._markdown(clean, 0.4))
        self.assertNotIn("paused by the graphics driver", " ".join(seriesresult.summary(clean)))


class TheAnswersAreTheModelsTest(unittest.TestCase):
    """`seriesresult._cells`: a comparison whose arms may no longer compute the model has no word (`overgear.answers`). On 2026-12-19 an engine variant that dropped the output of eight attention blocks
    read +24 % on prose, the arm failed nothing, and the answers were the only sign: of the 10 timed requests of `u2` (cap 256) four ended early and of `u5` (cap 512) three, where a good arm has the
    fifth prompt's end near 200 tokens and no other. The speeds here are those of `VerdictOnWhatTheMachineSparedTest`, 10 % apart, so a comparison whose answers are in order says `faster`."""

    OLD, NEW = VerdictOnWhatTheMachineSparedTest.OLD, VerdictOnWhatTheMachineSparedTest.NEW
    GOOD = {"u2": [256, 256, 256, 256, 200, 256, 256, 256, 256, 256], "u5": [512] * 10}
    INCIDENT = {"u2": [256, 256, 150, 256, 162, 137, 256, 256, 211, 256], "u5": [512, 512, 512, 57, 512, 30, 135, 512, 512, 512]}  # the broken variant's timed requests
    SIX = {"u2": [150, 100, 100, 256, 200, 100, 100, 256, 100, 256]}  # six units that the good arm's do not have, the fifth that both end early

    def arm(self, speeds, lengths: dict, **kwargs) -> dict:
        arm = synthetic_arm(speeds, "u2", **kwargs)
        arm["requests"] = []
        for workload, tokens in lengths.items():
            arm["requests"] += requests_of(speeds, workload)
        for request in arm["requests"]:
            request["completion_tokens"] = lengths[request["workload"]][int(request["prompt_sha"][1:])]
        return arm

    def results(self, new: dict | None = None, old: dict | None = None, **kwargs) -> dict:
        old, new = old or {"u2": self.GOOD["u2"]}, new or {"u2": self.GOOD["u2"]}
        return {"A1": self.arm(self.OLD, old, **kwargs), "A2": self.arm(self.OLD, old, **kwargs), "B1": self.arm(self.NEW, new, **kwargs), "B2": self.arm(self.NEW, new, **kwargs)}

    def cells(self, results: dict, workloads=("u2",), frozen: dict | None = None) -> tuple:
        entry = {"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": list(workloads), "targets": {}}
        return seriesresult._cells(entry, results, {}, frozen or copy.deepcopy(rules.DEFAULTS), None)

    def test_answers_that_are_the_models_leave_the_word_alone_and_say_what_was_looked_at(self):
        cells, notes = self.cells(self.results())
        self.assertEqual(cells["u2"]["word"], "faster")
        self.assertEqual(notes, [])
        self.assertEqual((cells["u2"]["answers"]["says"], cells["u2"]["answers"]["not_compared"]), (None, []))
        self.assertEqual([(pair["old"], pair["new"], pair["units"], pair["new_only"], pair["old_only"]) for pair in cells["u2"]["answers"]["pairs"]],
                         [(old, new, 10, 0, 0) for old in ("A1", "A2") for new in ("B1", "B2")])

    def test_the_incident_of_2026_12_19_has_no_word(self):
        """Six of 20 answers ended early in each new arm where the old arms' did not, and the speed was +10 %."""
        cells, _ = self.cells(self.results(new=self.INCIDENT, old=self.GOOD), workloads=("u2", "u5"))
        for workload in ("u2", "u5"):
            word = cells[workload]["word"]
            self.assertTrue(word.startswith("not evaluated (6 of 20 answers ended before the token limit more often in B1 than in A1 (0 more often in A1; sign test p 0.031): "), word)
            self.assertTrue(word.endswith("the engine may no longer compute the model; run its numerics before any speed counts (3 more pairs of arms say the same))"), word)
            self.assertEqual(cells[workload]["answers"]["says"], word[len("not evaluated ("):-1])
            self.assertNotIn("pooled_diff", cells[workload])  # no word of a speed: not faster, not slower, not "no difference measured"
        self.assertEqual([pair["fires"] for pair in cells["u2"]["answers"]["pairs"]], [True] * 4)

    def test_three_early_ends_are_no_sign_and_the_word_stands(self):
        cells, _ = self.cells(self.results(new={"u2": self.INCIDENT["u2"]}))
        self.assertEqual(cells["u2"]["word"], "faster")  # 3 of 10: p 0.25
        self.assertEqual((cells["u2"]["answers"]["pairs"][0]["new_only"], cells["u2"]["answers"]["pairs"][0]["p"]), (3, 0.25))

    def test_slower_and_no_difference_measured_are_withheld_as_faster_is(self):
        good = {"u2": self.GOOD["u2"]}
        slower = {"A1": self.arm(self.NEW, good), "A2": self.arm(self.NEW, good), "B1": self.arm(self.OLD, self.SIX), "B2": self.arm(self.OLD, self.SIX)}
        self.assertEqual(self.cells({**slower, "B1": self.arm(self.OLD, good), "B2": self.arm(self.OLD, good)})[0]["u2"]["word"], "slower")
        self.assertTrue(self.cells(slower)[0]["u2"]["word"].startswith("not evaluated (6 of 10 answers"))
        same = {"A1": self.arm(self.OLD, good), "A2": self.arm(self.OLD, good), "B1": self.arm(self.OLD, self.SIX), "B2": self.arm(self.OLD, self.SIX)}
        self.assertEqual(self.cells({**same, "B1": self.arm(self.OLD, good), "B2": self.arm(self.OLD, good)})[0]["u2"]["word"], "no difference measured")
        self.assertTrue(self.cells(same)[0]["u2"]["word"].startswith("not evaluated (6 of 10 answers"))

    def test_one_broken_arm_of_four_is_enough_and_is_named(self):
        cells, _ = self.cells({**self.results(), "B2": self.arm(self.NEW, self.SIX)})
        self.assertTrue(cells["u2"]["word"].startswith("not evaluated (6 of 10 answers ended before the token limit more often in B2 than in A1 "), cells["u2"]["word"])
        self.assertIn("(1 more pair of arms says the same)", cells["u2"]["word"])

    def test_every_cell_of_the_entry_has_the_sentence_the_prompt_reading_too_and_so_has_a_workload_with_no_cap(self):
        results = self.results(new=self.SIX)
        for arm in results.values():
            for request in arm["requests"]:
                request["read"] = {"tokens": 89516, "seconds": 100.0, "tok_s": 895.16, "source": "client"}
            arm["requests"] += [{"workload": "cc", "prompt_sha": "c%d" % number, "timed": True, "decode_tok_s": 50.0, "completion_tokens": 40, "engine": {"requests": 1}} for number in range(3)]
        cells, _ = self.cells(results, workloads=("u2", "cc"))
        self.assertEqual(sorted(cells), ["cc", "u2", "u2.read"])
        for name, cell in cells.items():
            self.assertTrue(cell["word"].startswith("not evaluated (6 of 10 answers"), (name, cell["word"]))
            self.assertIs(cell["answers"], cells["u2"]["answers"])

    def test_the_sentence_goes_beside_the_other_reasons(self):
        results = self.results(new=self.SIX)
        results["B1"]["vram_before"] = 520 * MIB
        word = self.cells(results)[0]["u2"]["word"]
        self.assertTrue(word.startswith("not evaluated (machine regime differs: A1 had 30 MiB of VRAM in use before its start and B1 520 MiB, more than 256 MiB apart, 6 of 10 answers"), word)

    def test_an_arm_that_failed_has_no_answers_to_compare(self):
        results = self.results()
        results["B2"] = self.arm(self.NEW, {"u2": [10] * 10}, failed="the engine died")
        cells, notes = self.cells(results)
        self.assertEqual(cells["u2"]["word"], "not evaluated (arm B2 failed)")
        self.assertEqual((cells["u2"]["answers"]["says"], len(cells["u2"]["answers"]["pairs"]), notes), (None, 2, []))

    def test_arms_of_another_sampling_are_not_compared_and_the_series_says_so(self):
        results = self.results(new=self.SIX)
        results["B1"]["sampled"] = results["B2"]["sampled"] = True
        cells, notes = self.cells(results)
        self.assertEqual(cells["u2"]["word"], "faster")
        self.assertEqual(notes, ["answers not compared: %s ran greedy and %s sampled: their answers are not of one question" % (old, new) for old in ("A1", "A2") for new in ("B1", "B2")])
        self.assertEqual(cells["u2"]["answers"]["pairs"], [])

    def test_a_workload_that_runs_to_no_cap_has_nothing_to_compare_and_nothing_to_say(self):
        results = {name: synthetic_arm(speeds, "cc") for name, speeds in (("A1", self.OLD), ("A2", self.OLD), ("B1", self.NEW), ("B2", self.NEW))}
        for arm in results.values():
            for request in arm["requests"]:
                request["completion_tokens"] = 40
        cells, notes = self.cells(results, workloads=("cc",))
        self.assertEqual((cells["cc"]["word"], cells["cc"]["answers"], notes), ("faster", {"says": None, "pairs": [], "not_compared": []}, []))

    def test_the_limits_are_the_rules_of_the_series(self):
        frozen = copy.deepcopy(rules.DEFAULTS)
        frozen["answers"]["max_p"] = 0.001
        cells, _ = self.cells(self.results(new=self.SIX), frozen=frozen)
        self.assertEqual(cells["u2"]["word"], "faster")  # six units are p 0.031, and this series asks for 0.001

    def test_a_cell_that_was_made_without_the_look_has_none(self):
        cell = seriesresult._cell({"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": ["u2"], "targets": {}}, "u2", self.results(new=self.SIX), {}, copy.deepcopy(rules.DEFAULTS))
        self.assertEqual((cell["word"], cell["answers"]), ("faster", None))

    def test_the_files_carry_the_sentence_and_the_summary_prints_it(self):
        cells, _ = self.cells(self.results(new=self.SIX))
        result = {"sid": "s", "kind": "abba", "order": ["A1", "B1", "B2", "A2"], "rules_sha256": "x" * 64, "rules_differ": {}, "rules_added_later": [], "compare": [cells], "read_notes": [[]],
                  "arms": {name: {"failed": None, "disturbed": False, "off_card": None, "summary": {}, "machine": seriesresult.machine(arm), "prompt_reading": {}, "engine_figures": {}}
                           for name, arm in self.results().items()}}
        result = json.loads(json.dumps(result))
        self.assertIn("Verdict: **not evaluated (6 of 10 answers ended before the token limit", seriesresult._markdown(result, 0.4))
        self.assertTrue(next(line for line in seriesresult.summary(result) if line.startswith("  u2:")).startswith("  u2: not evaluated (6 of 10 answers"))


class ResultOfTheArmsTest(SeriesBase):
    """What RESULT.json says of arms whose `arm.json` the machine marked, and that a result which is written is not written again. The arms run for real against the fake
    engine; a test then writes what a real arm would have recorded into its `arm.json` and has the result made again."""

    def edit_arm(self, name: str, change, sid: str = "s1") -> None:
        path = os.path.join(self.series_dir(sid), "arms", name, "arm.json")
        data = read_json(path)
        change(data)
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)

    def rejudge(self, sid: str = "s1") -> dict:
        for result in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(sid), result))
        return self.resume_series(sid)

    def test_an_arm_whose_own_sample_before_the_start_was_not_quiet_has_no_verdict_and_is_disturbed_in_the_result(self):
        self.create()
        self.run_series()
        sample = {"ok": False, "why": ["disk 2500 KiB/s, sda 2500 (limit 2048)"], "busy_cores": 0.1, "disk_kbps": 2500.0, "top": [[612, "kworker/u16:3-btrfs-endio", 0.0]]}
        self.edit_arm("B1", lambda data: data.update(quiet_before=sample))
        self.assertEqual(self.progress()["disturbed"], {})  # the series' own wait saw a quiet machine, seconds earlier
        result = self.rejudge()
        self.assertEqual(result["compare"][0]["w2"]["word"], "not evaluated (arm B1 disturbed: disk 2500 KiB/s, sda 2500 (limit 2048))")
        self.assertEqual({name: arm["disturbed"] for name, arm in result["arms"].items()}, {"A1": False, "B1": True, "B2": False, "A2": False})
        self.assertEqual(result["arms"]["B1"]["machine"]["quiet_before_ok"], False)  # the Machine table says DISTURBED and the verdict now agrees
        text = self.file("RESULT.md")
        self.assertRegex(text, r"(?m)^\| B1 \| new \| 2 \| [^|]* \| [^|]* \| DISTURBED \|$")

    def test_an_arm_that_a_burst_of_other_programs_met_says_so_in_the_two_files_and_in_the_job_log(self):
        self.create()
        self.run_series()
        burst = BURST
        says = BURST_SAYS
        self.edit_arm("B2", lambda data: data.update(cpu_others=burst))
        self.edit_arm("A1", lambda data: data.update(cpu_others={**burst, "cores_max": 0.32, "process": [7012, "code"], "process_cores": 0.08, "confined_max": 12.75}))
        for name in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(), name))
        code, out, err = self.cli("series", "resume", "t1", "s1", "--root", self.root)
        self.assertEqual((code, err), (3, ""))  # as for an arm whose first sample was not quiet
        self.assertIn("w2: not evaluated (arm B2 disturbed: %s)" % says, out)
        self.assertIn("\narm B2: DISTURBED: %s\n" % says, out)
        result = read_json(os.path.join(self.series_dir(), "RESULT.json"))
        self.assertEqual({name: (arm["disturbed"], arm["why_disturbed"]) for name, arm in result["arms"].items()},
                         {"A1": (False, []), "B1": (False, []), "B2": (True, [says]), "A2": (False, [])})
        self.assertEqual({key: result["arms"]["B2"]["machine"][key] for key in ("cpu_others_max", "cpu_others_process", "cpu_confined_max", "quiet_before_ok")},
                         {"cpu_others_max": 21.11, "cpu_others_process": "ffmpeg", "cpu_confined_max": 0.0, "quiet_before_ok": True})
        text = self.file("RESULT.md")
        self.assertIn("\n- arm B2: DISTURBED: %s.\n" % says, text)
        self.assertRegex(text, r"(?m)^\| B2 \| new \| 2 \| [^|]* \| [^|]* \| DISTURBED \|$")
        self.assertRegex(text, r"(?m)^\| B2 \| .* \| 0 \| 21\.1 \| 0\.0 \| - \| none \| ok \|$")
        self.assertRegex(text, r"(?m)^\| A1 \| .* \| 0 \| 0\.3 \| 12\.8 \| - \| none \| ok \|$")

    def test_a_series_that_judges_nothing_says_why_an_arm_was_disturbed(self):
        """A baseline has no cell to say it in: its table said DISTURBED and the reason was in no file but the arm's."""
        self.create("base", "sweep", [self.arm("x"), self.arm("y")], [])
        self.run_series("base")
        self.edit_arm("x", lambda data: data.update(quiet_before={"ok": False, "why": ["CPU 1.50 cores (limit 0.5)"]}), sid="base")
        result = self.rejudge("base")
        self.assertIn("arm x: DISTURBED: CPU 1.50 cores (limit 0.5)", seriesresult.summary(result))
        self.assertIn("\n- arm x: DISTURBED: CPU 1.50 cores (limit 0.5).\n", self.file("RESULT.md", sid="base"))

    def test_the_exit_code_of_a_series_with_an_arm_that_its_own_sample_called_disturbed_is_3(self):
        self.create()
        self.run_series()
        self.edit_arm("B2", lambda data: data.update(quiet_before={"ok": False, "why": ["CPU 1.50 cores (limit 0.5)"]}))
        for name in ("RESULT.json", "RESULT.md"):
            os.remove(os.path.join(self.series_dir(), name))
        code, out, err = self.cli("series", "resume", "t1", "s1", "--root", self.root)
        self.assertEqual((code, err), (3, ""))
        self.assertIn("w2: not evaluated (arm B2 disturbed: CPU 1.50 cores (limit 0.5))", out)

    def test_a_finished_series_is_not_judged_again_by_a_resume(self):
        """The finding: the batch resumes a series that has a progress.json, and a finished one had its RESULT.json and RESULT.md written again with the code of that day,
        so a change of a default or of the rule moved a word that `adopt` had cited."""
        self.create()
        first = self.run_series()
        paths_ = [os.path.join(self.series_dir(), name) for name in ("RESULT.json", "RESULT.md")]
        before = [(self.file(os.path.basename(path), "rb"), os.stat(path).st_mtime_ns) for path in paths_]
        diario = self.diario()
        with mock.patch.object(seriesresult, "_cell", side_effect=AssertionError("judged again")), mock.patch.object(seriesresult, "_markdown", side_effect=AssertionError("written again")):
            again = self.resume_series()
        self.assertEqual(again, first)
        self.assertEqual([(self.file(os.path.basename(path), "rb"), os.stat(path).st_mtime_ns) for path in paths_], before)
        self.assertEqual(self.diario(), diario)  # not even a journal line
        self.assertTrue(any("is finished" in note for note in self.notes))

    def test_a_series_whose_result_was_left_half_written_is_made_from_its_arms(self):
        self.create()
        self.run_series()
        os.remove(os.path.join(self.series_dir(), "RESULT.md"))
        self.assertIn(self.resume_series()["compare"][0]["w2"]["word"], WORDS)
        self.assertTrue(os.path.exists(os.path.join(self.series_dir(), "RESULT.md")))

    def test_a_series_frozen_before_a_rule_existed_is_resumed_under_its_default_and_the_result_and_the_journal_say_so(self):
        """The finding: a new key of RULES.json made every series that was cut at the end of a night impossible to resume (the batch then dropped the job)."""
        self.create()
        _, patch = self.interrupt_at(3)
        with patch, self.assertRaises(KeyboardInterrupt):
            self.run_series()
        rules_path = os.path.join(self.series_dir(), "RULES.json")
        data = read_json(rules_path)
        del data["quality"], data["verdict"]["min_unpaused_share"]
        with open(rules_path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        with open(os.path.join(self.series_dir(), "RULES.lock"), "w", encoding="utf-8") as stream:
            json.dump({"sha256": hashlib.sha256(self.file("RULES.json", "rb")).hexdigest(), "frozen_at": "2026-12-01T10:00:00+01:00"}, stream)
        result = self.resume_series()
        self.assertIn(result["compare"][0]["w2"]["word"], WORDS)
        self.assertEqual(result["rules_added_later"], ["verdict.min_unpaused_share", "quality.refusals_max"])
        self.assertIn("resumed under rules it was frozen without, taken from today's defaults: verdict.min_unpaused_share, quality.refusals_max", self.diario())
        text = self.file("RESULT.md")
        self.assertIn("Rules that the series was frozen without, taken from today's defaults: verdict.min_unpaused_share, quality.refusals_max.", text)

    def test_a_series_frozen_now_has_no_rules_added_later_and_says_nothing(self):
        self.create()
        result = self.run_series()
        self.assertEqual(result["rules_added_later"], [])
        self.assertNotIn("taken from today's defaults", self.file("RESULT.md"))
        self.assertNotIn("taken from today's defaults", self.diario())


if __name__ == "__main__":
    unittest.main()
