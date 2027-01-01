"""`firemine report`, the block that a person pastes into a public issue: what it says, and that nothing private is in it."""
import contextlib
import io
import os
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from firemine import bench, benchdb, calibrate, cli, hardware, httpd, report
from firemine.engines import llama

from . import fixtures, helpers
from .test_llama import AppCase

READ_IT = "firemine: read the block before you send it: it shows the name of the model's file\n"
NEW = {"firemine_commit": "0123456789abcdef0123456789abcdef01234567", "firemine_dirty": False, "kernel": "7.2.9-2-cachyos", "rocm_version": "7.2.4", "mesa_version": "26.2.4-arch3.1"}


class ReportCase(unittest.TestCase):
    """The command on a fake machine, with no launcher, no engine and records as `BenchRunner` makes them. The home folder is one that must not be seen."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = os.path.join(self.tmp.name, "home", "ada")
        self.root = fixtures.fake_sysfs(os.path.join(self.tmp.name, "machine"))
        self.data = os.path.join(self.home, "data")
        self.options = ["--config", os.path.join(self.home, "none.json"), "--data-dir", self.data, "--state-dir", os.path.join(self.home, "state")]
        self.db = benchdb.BenchDB(self.data)
        self.key = hardware.hardware_key(hardware.probe(self.root), 0)
        self.at = 1000.0

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {cli.ROOT_VARIABLE: self.root}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(self.options + list(args))
        return code, out.getvalue(), err.getvalue()

    def add(self, name="Small-4B-Q8_0.gguf"):
        os.makedirs(os.path.join(self.home, "models"), exist_ok=True)
        code, said, _ = self.run_cli("add", fixtures.small_gguf(os.path.join(self.home, "models"), name))
        self.assertEqual(code, 0)
        return said.split()[1]

    def record(self, model, engine="llama-vulkan", suite="quick", speeds=(50.0, 40.0, 60.0), context=8192, failing=(), **changes):
        """A record of `suite` whose runs of each workload have the decode speeds `speeds`, in turn; the requests of the numbers `failing` fail with their error."""
        asked = iter(range(1000))

        def measure(port, served, workload):
            number = next(asked)
            if number in failing:
                raise failing[number]
            speed = speeds[(number - bench.SUITES[suite]["warmup"]) % len(speeds)]
            return {"ttft_ms": 1000 / speed, "decode_tok_s": speed}

        with mock.patch.object(bench, "served_model", return_value=None), mock.patch.object(bench.BenchRunner, "_progress"):
            made = bench.BenchRunner(None, measure)._suite(suite, {"port": 1, "engine": engine, "model_id": model, "hardware": {}, "hardware_key": self.key, "toolchain": NEW,
                                                                   "launch": {"engine": engine, "options": {"max_context": context}, "argv": [os.path.join(self.home, "llama-server")]}})
        self.at += 1
        self.db.add({**made, "created_at": self.at, **changes})

    def rows(self, out, first):
        return [line for line in out.splitlines() if line.startswith("| " + first)]


class BlockTest(ReportCase):
    def test_the_whole_block(self):
        self.record(self.add())
        code, out, err = self.run_cli("report")
        self.assertEqual((code, err), (0, READ_IT))
        self.assertEqual(out, """\
### firemine on AMD Radeon AI PRO R9700

| Part | Value |
|---|---|
| Card | AMD Radeon AI PRO R9700, gfx1201, 32 GiB |
| Processor | AMD Ryzen 9 Test |
| RAM | 125 GiB that Linux can use |
| System | Test Linux 42, Linux 7.2.9-2 |
| Mesa | 26.2.4 |
| ROCm | 7.2.4 |
| firemine | commit 0123456789ab, not changed |
| Model | `Small-4B-Q8_0.gguf`, 0.0 GB, Q8_0 |

| Engine | Context | Workload | Runs | Writing, tok/s: median | worst | First token, ms: median | worst |
|---|---|---|---|---|---|---|---|
| llama-vulkan | 8,192 | decode-128 | 3 | 50.0 | 40.0 | 20 | 25 |
""")

    def test_the_model_is_the_one_measured_last_or_the_one_that_is_named(self):
        first, second = self.add("First-Q8_0.gguf"), self.add("Second-Q4_K_M.gguf")
        self.record(second)
        self.record(first)
        self.assertIn("`First-Q8_0.gguf`", self.run_cli("report")[1])
        named = self.run_cli("report", second)[1]
        self.assertIn("`Second-Q4_K_M.gguf`, 0.0 GB, Q4_K_M |", named)
        self.assertNotIn("First-", named)
        self.assertEqual(self.run_cli("report", "no-such-model")[:2], (1, ""))

    def test_every_engine_and_workload_has_its_newest_figures(self):
        model = self.add()
        self.record(model, speeds=(10.0,))
        self.record(model, speeds=(50.0,))
        self.record(model, engine="llama-hip", speeds=(45.0,), context=262144)
        self.record(model, suite="standard", speeds=(49.0,))
        out = self.run_cli("report")[1]
        self.assertEqual([(cells[1], cells[2], cells[3], cells[4], cells[5]) for cells in ([cell.strip() for cell in row.split("|")] for row in self.rows(out, "llama-"))],
                         [("llama-vulkan", "8,192", "decode-256", "5", "49.0"), ("llama-vulkan", "8,192", "prompt-1k", "5", "49.0"), ("llama-vulkan", "8,192", "prompt-4k", "5", "49.0"),
                          ("llama-hip", "262,144", "decode-128", "3", "45.0"), ("llama-vulkan", "8,192", "decode-128", "3", "50.0")])

    def test_figures_of_other_software_or_another_card_are_left_out(self):
        """One line of the block says the driver and the commit: figures taken with others would stand under the wrong one. So would those of the card that was in the PC before."""
        model = self.add()
        self.record(model, engine="llama-hip", toolchain={**NEW, "mesa_version": "26.1.0"})
        self.record(model)
        self.record(model, engine="llama-hip", hardware_key="AMD GPU [1002:744c]|gfx1100|24560 MiB|60 GiB")
        out = self.run_cli("report")[1]
        self.assertEqual([len(self.rows(out, "llama-vulkan")), len(self.rows(out, "llama-hip"))], [1, 0])

    def test_figures_of_a_start_that_was_only_tried_are_left_out(self):
        """overgear measures a start before it adopts it (`calibrate.ModelRecords`): until then it is not what the model does."""
        self.record(self.add(), launch={"start": {"engine": "llama-vulkan", "options": {}, "config_patch": None}, "options": {"max_context": 8192}})
        self.assertIn("Nothing measured yet.", self.run_cli("report")[1])

    def test_the_card_is_the_one_that_was_measured(self):
        """`serve --gpu 1` on a PC whose integrated GPU is the first: the report has no such option and needs none."""
        self.record(self.add())
        two = hardware.probe(self.root)
        two["gpus"].insert(0, {**two["gpus"][0], "index": 0, "card": "card7", "name": "AMD GPU [1002:13c0]", "gfx": "gfx1036", "vram_total_mib": 2048})
        two["gpus"][1]["index"] = 1
        with mock.patch.object(hardware, "probe", return_value=two):
            self.assertIn("| Card | AMD Radeon AI PRO R9700, gfx1201, 32 GiB |", self.run_cli("report")[1])

    def test_a_part_that_cannot_be_read_says_so(self):
        for gone in ("usr/share/libdrm/amdgpu.ids", "etc/os-release"):
            os.remove(os.path.join(self.root, gone))
        self.record(self.add(), toolchain={"rocm_version": None, "firemine_dirty": False})
        out = self.run_cli("report")[1]
        for line in ("| Card | AMD GPU [1002:7551], gfx1201, 32 GiB |", "| System | unknown, Linux unknown |", "| Mesa | unknown |", "| ROCm | none |", "| firemine | commit unknown |"):
            self.assertIn(line, out)

    def test_a_version_is_whole_or_it_is_not_there(self):
        """The numbers of a distribution's version, without its own words: none of them is cut in the middle."""
        for text, version in (("6.17.0-14-generic", "6.17.0-14"), ("6.17.5-200.fc42.x86_64", "6.17.5-200"), ("7.2.9-arch1-1", "7.2.9"), ("6.12.10_1", "6.12.10"), ("6.12.48+deb13-amd64", "6.12.48"),
                              ("26.3.0-rc2", "26.3.0-rc2"), ("25.2.8-0ubuntu0.24.04.1", "25.2.8"), ("7.2.4-120", "7.2.4-120"), ("main", None), (None, None)):
            with self.subTest(text):
                self.assertEqual(report._version(text), version)


class NothingMeasuredTest(ReportCase):
    def test_without_a_measurement_it_has_the_machine_and_says_how_to_measure(self):
        code, out, err = self.run_cli("report")
        self.assertEqual(code, 0)
        self.assertIn("| Card | AMD Radeon AI PRO R9700, gfx1201, 32 GiB |", out)
        self.assertIn("| Mesa | 26.2.4 |", out)
        self.assertRegex(out, r"\| firemine \| commit (unknown|[0-9a-f]{12}, (not )?changed) \|")
        self.assertNotIn("| Model |", out)
        self.assertTrue(out.endswith("\nNothing measured yet.\n"))
        self.assertIn("scripts/firemine add FILE", err)
        self.assertIn("scripts/firemine calibrate ID", err)
        self.assertTrue(err.endswith(READ_IT))

    def test_without_git_nothing_is_said_of_changes(self):
        """A copy of the sources that is no clone, or a PC without git: nobody knows whether a file was changed."""
        with mock.patch.object(httpd.subprocess, "run", side_effect=FileNotFoundError("git")):
            self.assertIn("| firemine | commit unknown |\n", self.run_cli("report")[1])

    def test_the_commit_is_of_firemine_and_not_of_a_folder_above_it(self):
        """The sources as an archive, in a home folder that is a repository of its own: that one's commit is not ours, and it is private."""
        copy = os.path.join(self.home, "firemine")
        os.makedirs(copy)
        for words in (["init", "-q"], ["-c", "user.name=x", "-c", "user.email=x@example.org", "commit", "-q", "--allow-empty", "-m", "x"]):
            subprocess.run(["git", "-C", self.home, *words], check=True)
        self.assertRegex(httpd._git(self.home, "rev-parse", "HEAD"), "^[0-9a-f]{40}$")
        self.assertIsNone(httpd._git(copy, "rev-parse", "HEAD"))

    def test_the_command_that_measures_names_the_model(self):
        model = self.add()
        for args in ((), (model,)):
            with self.subTest(args):
                out, err = self.run_cli("report", *args)[1:]
                self.assertIn("scripts/firemine calibrate %s" % model, err)
                self.assertNotIn("scripts/firemine add", err)
                self.assertEqual("`Small-4B-Q8_0.gguf`" in out, bool(args))


class ErrorsTest(ReportCase):
    def fail(self, model, engine, error):
        calibrate.Calibrator(None, self.data)._record_failure(calibrate.Calibrator._key(model, self.key), engine, error)

    def test_a_run_that_failed_is_told_by_its_kind(self):
        self.record(self.add(), suite="standard", failing={0: TimeoutError("timed out"), 8: bench.BenchError("stream_cut", "the stream ended before its [DONE]"),
                                                           9: bench.BenchError("http_500", "%s/models: no such file" % self.home)})
        out = self.run_cli("report")[1]
        self.assertEqual(self.rows(out, "llama-vulkan | 8,192 | prompt-1k")[0].split("|")[4].strip(), "3")
        self.assertIn("\nRuns that failed:\n\n- llama-vulkan, warm-up 1: no answer in time\n- llama-vulkan, prompt-1k run 2: the answer was cut\n- llama-vulkan, prompt-1k run 3: the request failed\n", out)
        self.assertNotIn("ada", out)

    def test_an_engine_that_did_not_run_is_part_of_the_report(self):
        """On a card that nobody has tried this may be all there is to tell."""
        model = self.add()
        home = "; 0.00 E cannot open %s/models/x.gguf" % self.home
        self.fail(model, "llama-vulkan", "llama-vulkan exited with code 1 while loading" + home)
        self.fail(model, "llama-hip", "llama-hip was killed by SIGKILL while loading: out of memory, the kernel's OOM killer killed 1 process of its scope" + home)
        self.fail(model, "llama-next-hip", "not ready after 600 s" + home)
        self.fail(model, "llama-next-vulkan", "1 of the 3 runs of decode-128 succeeded: decode-128 run 2: %s" % home)
        self.fail(model, "strata", "%s exited with code 9 while loading" % self.home)
        self.fail(model, "strata-q4", "strata-q4 was killed by SIGABRT while serving" + home)
        out, err = self.run_cli("report")[1:]
        self.assertIn("| Model | `Small-4B-Q8_0.gguf`", out)
        self.assertTrue(out.endswith("""
Engines that did not run:

- llama-hip: was killed by SIGKILL while loading: out of memory
- llama-next-hip: not ready after 600 s
- llama-next-vulkan: 1 of the 3 runs of decode-128 succeeded
- llama-vulkan: exited with code 1 while loading
- strata: another error
- strata-q4: was killed by SIGABRT while serving
"""), out)
        self.assertEqual(err, READ_IT)
        self.record(model, created_at=time.time() + 1)  # measured since: it runs
        out = self.run_cli("report")[1]
        self.assertNotIn("- llama-vulkan:", out)
        self.assertIn("- llama-hip:", out)

    def test_a_card_that_vulkan_does_not_show_is_told_from_any_other_failure(self):
        """`exited with code 1` alone would leave the reader of the issue to ask."""
        meaning = llama.LlamaAdapter("llama-vulkan", "").explain(['error while handling argument "--device": invalid device: Vulkan0'])
        self.fail(self.add(), "llama-vulkan", "llama-vulkan exited with code 1 while loading; " + meaning)
        self.assertTrue(self.run_cli("report")[1].endswith("\n- llama-vulkan: no Vulkan driver shows the card\n"))

    def test_an_engine_that_failed_after_its_figures_were_taken_is_told(self):
        """An update, a new build, `calibrate --force`: the figures of before stay in bench.json, and alone they would say that all is well."""
        model = self.add()
        self.record(model)
        self.fail(model, "llama-vulkan", "llama-vulkan exited with code 1 while loading; x")
        out = self.run_cli("report")[1]
        self.assertEqual(len(self.rows(out, "llama-vulkan")), 1)
        self.assertTrue(out.endswith("\nEngines that did not run:\n\n- llama-vulkan: exited with code 1 while loading, after the figures above were taken\n"), out)


class PrivacyTest(ReportCase):
    """Every text of the records is private here, in every place where a record has a text."""
    SECRETS = ("ada", "wonderland", "hunter2", "sk-", "hf_", "S3R1AL", "/", "192.168", "127.0.0.1", "0000:03", "18111")
    PRIVATE = "/home/ada/x wonderland hunter2 sk-abc hf_abc S3R1AL 192.168.1.7 | ` @ada"

    def poisoned(self, value):
        """`value` with the private text in the place of each text, and before and after it, one after the other."""
        if isinstance(value, dict):
            return {key: self.poisoned(each) for key, each in value.items()}
        if isinstance(value, list):
            return [self.poisoned(each) for each in value]
        return self.wrap(value) if isinstance(value, str) else value

    def assert_clean(self, text):
        for secret in self.SECRETS:
            self.assertNotIn(secret, text.replace("tok/s", ""))

    def test_nothing_of_a_record_comes_out_but_what_was_chosen(self):
        fixtures._write(self.root, "proc/sys/kernel/hostname", "wonderland\n")
        fixtures._write(self.root, "sys/class/drm/card0/device/serial_number", "S3R1AL\n")
        model = self.add()
        self.record(model, suite="standard", failing={9: OSError(self.PRIVATE)})
        [clean] = self.db.records()
        clean["launch"]["env"] = {"HF_TOKEN": "hf_abc"}
        clean["toolchain"]["engine_binary"] = {"path": self.home + "/llama-server", "exists": True}
        whole = self.run_cli("report")[1]
        self.assert_clean(whole)
        self.assertEqual(len(self.rows(whole, "llama-vulkan")), 3)
        for name, wrap in (("in its place", lambda text: self.PRIVATE), ("before", lambda text: self.PRIVATE + text), ("after", lambda text: text + self.PRIVATE), ("after a dash", lambda text: text + "-ada.wonderland")):
            self.wrap = wrap
            with self.subTest(name, whole=True):
                self.at += 1
                self.db.add({**self.poisoned(clean), "model_id": model, "hardware_key": self.key, "engine": "llama-vulkan", "created_at": self.at})
                out = self.run_cli("report")[1]
                self.assert_clean(out)
                self.assertIn("| Card | AMD Radeon AI PRO R9700, gfx1201, 32 GiB |", out)
            for part in ("toolchain", "launch", "workloads", "exceptions", "summary", "conditions", "hardware", "served_model", "suite"):
                with self.subTest(name, part=part):
                    self.at += 1
                    self.db.add({**clean, part: self.poisoned(clean[part]), "created_at": self.at})
                    self.assert_clean(self.run_cli("report")[1])

    def test_a_figure_that_is_a_text_is_no_figure(self):
        model = self.add()
        self.record(model)
        [record] = self.db.records()
        record["workloads"][0]["summary"] = {"decode_tok_s": {"n": self.PRIVATE, "median": self.PRIVATE, "min": self.PRIVATE}, "ttft_ms": self.PRIVATE}
        record["launch"]["options"]["max_context"] = self.PRIVATE
        self.db.add({**record, "created_at": self.at + 1})
        out = self.run_cli("report")[1]
        self.assert_clean(out)
        self.assertEqual(self.rows(out, "llama-vulkan"), ["| llama-vulkan | unknown | decode-128 | 0 | - | - | - | - |"])

    def test_the_name_of_the_file_is_shown_without_its_folder_and_cannot_break_the_table(self):
        self.record(self.add("My | `odd` Model-Q8_0.gguf"))
        out = self.run_cli("report")[1]
        self.assertIn("| Model | `My odd Model-Q8_0.gguf`, 0.0 GB, Q8_0 |", out)
        self.assert_clean(out)


class VulkanAloneTest(AppCase):
    """A PC with the Vulkan engine and nothing else. A start measures nothing there, because there is no choice to make; `calibrate` and `bench` both put their record in bench.json."""
    engines = (("llama-vulkan", "0.002"),)

    def setUp(self):
        super().setUp()
        self.app.root = fixtures.fake_sysfs(os.path.join(self.dir, "machine"))

    def block(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.cmd_report(self.app, cli.build_parser().parse_args(["report"])), 0)
        return out.getvalue()

    def test_a_calibration_is_reported(self):
        self.app.calibrate(self.model, False, False)
        self.assertEqual(self.finished()["state"], "done")
        self.assertRegex(self.block(), r"\| llama-vulkan \| [\d,]+ \| decode-128 \| 3 \| \d+\.\d \| \d+\.\d \| \d+ \| \d+ \|")

    def test_a_benchmark_is_reported_and_a_start_alone_is_none(self):
        self.app.start_engine(self.model, None, {})
        self.assertEqual(self.supervisor.wait_for(("ready", "failed"), 30), True)
        self.assertIn("Nothing measured yet.", self.block())
        self.app.bench.start("quick", self.app.bench_context())
        self.assertTrue(helpers.wait_until(lambda: self.app.bench.job()["state"] != "running", timeout=60))
        block = self.block()
        self.assertRegex(block, r"\| llama-vulkan \| [\d,]+ \| decode-128 \| 3 \|")
        self.assertIn("| Mesa | 26.2.4 |", block)  # the record keeps the driver that it was measured with
        self.assertEqual(self.app.benchdb.records()[0]["toolchain"]["mesa_version"], "26.2.4-arch3.1")
