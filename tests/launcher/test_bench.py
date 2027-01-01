import itertools
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from firemine import bench, benchdb
from firemine.supervisor import free_port

from . import helpers, ports


class DistributionTest(unittest.TestCase):
    def test_quantiles(self):
        result = bench.distribution([5, 1, 4, 2, 3, None])
        self.assertEqual(result["n"], 5)
        self.assertEqual(result["median"], 3)
        self.assertAlmostEqual(result["p10"], 1.4)
        self.assertAlmostEqual(result["p90"], 4.6)
        self.assertEqual((result["min"], result["max"], result["mean"]), (1, 5, 3))
        self.assertIsNone(bench.distribution([None]))
        self.assertEqual(bench.distribution([7.0])["p90"], 7.0)


class MeasureTest(unittest.TestCase):
    def setUp(self):
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            process.kill()
            process.wait()

    def serve(self, mode):
        port = free_port(ports.port_base("other"))
        self.processes.append(helpers.start_fake(mode, port, "--fake-chunks", "5", "--fake-chunk-delay-s", "0.05"))
        with tempfile.TemporaryDirectory() as directory:
            adapter = helpers.llama_adapter(directory) if mode == "llama" else helpers.strata_adapter(directory)
            self.assertTrue(helpers.wait_until(lambda: adapter.is_ready(port), 10))
        return port

    def check(self, port):
        result = bench.measure(port, "fake-model", bench.Workload("w", "hi", 16))
        self.assertGreater(result["ttft_ms"], 0)
        self.assertEqual(result["completion_tokens"], 5)
        self.assertEqual(result["token_source"], "usage")
        self.assertEqual(result["chunks"], 5)
        self.assertTrue(10 < result["decode_tok_s"] < 40, result)  # 4 intervals of ~0.05 s
        self.assertEqual(bench.served_model(port), "fake-model")

    def test_chunked_stream(self):
        self.check(self.serve("llama"))

    def test_close_delimited_stream(self):
        self.check(self.serve("strata"))


class CutStreamTest(unittest.TestCase):
    """A stream that breaks off after five tokens. The reply is HTTP/1.0 and ends with the connection, as Strata's server's is, so nothing but the stream's own
    words tells an answer that was cut from a short one."""

    def measured(self, *last):
        """`bench.measure` on a server that streams five tokens, then the events `last`, and closes the connection."""
        token = json.dumps({"choices": [{"index": 0, "delta": {"content": "t"}}]})

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in [token] * 5 + list(last):
                    self.wfile.write(("data: %s\n\n" % event).encode())

        server = HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.handle_request, daemon=True).start()
        return bench.measure(server.server_address[1], "m", bench.Workload("w", "hi", 128))

    def test_a_whole_answer_ends_with_done(self):
        self.assertEqual(self.measured("[DONE]")["completion_tokens"], 5)

    def test_an_answer_that_was_cut_is_no_run(self):
        with self.assertRaises(bench.BenchError) as raised:
            self.measured()  # the server went away
        self.assertIn("ended before its [DONE]", str(raised.exception))
        died = json.dumps({"error": {"type": "server_error", "message": "the engine died"}})
        for last in ((died, "[DONE]"), (died,), (json.dumps({"error": "the engine died"}), "[DONE]")):  # Strata's server says so, then closes the stream properly
            with self.subTest(last=last), self.assertRaises(bench.BenchError) as raised:
                self.measured(*last)
            self.assertIn("the engine died", str(raised.exception))


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = benchdb.BenchDB(self.tmp.name)
        self.context = {"port": 1, "engine": "llama-vulkan", "model_id": "m", "hardware": {}, "hardware_key": "k",
                        "toolchain": {"rocm_version": "6.4.1"}, "launch": {"argv": ["llama-server"]}}

    def tearDown(self):
        self.tmp.cleanup()

    def run_suite(self, measure, suite="quick"):
        runner = bench.BenchRunner(self.db, measure)
        runner.start(suite, self.context)
        self.assertTrue(helpers.wait_until(lambda: runner.job()["state"] != "running", 10), runner.job())
        return runner.job()

    @staticmethod
    def failing(*numbers):
        """A measure function whose requests number `numbers` (0 is the first warm-up) fail."""
        counter = itertools.count()

        def measure(port, model, workload):
            if next(counter) in numbers:
                raise bench.BenchError("http_500", "boom")
            return {"ttft_ms": 100.0, "decode_tok_s": 50.0}

        return measure

    def test_a_suite_whose_runs_all_succeed_is_stored(self):
        job = self.run_suite(self.failing())
        self.assertEqual((job["state"], job["error"]), ("done", None))
        record = job["record"]
        self.assertEqual((record["summary"]["decode_tok_s"]["n"], record["summary"]["workload"], record["exceptions"]), (3, "decode-128", []))
        self.assertEqual(record["toolchain"], {"rocm_version": "6.4.1"})
        self.assertEqual(self.db.records(), [record])

    def test_a_suite_that_was_cut_short_is_not_a_measurement(self):
        """An engine that crashed in the second of three runs, or that was stopped there, was stored as measured by the first: the matrix chose it by that speed."""
        for failed, said in (((2,), "2 of the 3 runs of decode-128"), ((2, 3), "1 of the 3 runs of decode-128"), ((0, 1, 2, 3), "0 of the 3 runs of decode-128")):
            with self.subTest(failed=failed):
                job = self.run_suite(self.failing(*failed))
                self.assertEqual(job["state"], "failed")
                self.assertIn(said, job["error"])
                self.assertIn("boom", job["error"])
                self.assertEqual(len(job["record"]["exceptions"]), len(failed))  # what did run is in the job, to be read
        self.assertEqual(self.db.records(), [])

    def test_a_failed_warm_up_or_a_later_workload_is_an_exception_of_a_measurement(self):
        """The record's summary is the first workload's: the engine whose context is too short for the prompt of 4,000 tokens is measured all the same."""
        job = self.run_suite(self.failing(0))
        self.assertEqual((job["state"], len(job["record"]["exceptions"])), ("done", 1))
        self.assertIn("warm-up 1: boom", job["record"]["exceptions"][0])
        job = self.run_suite(self.failing(*range(12, 17)), "standard")  # 2 warm-ups, then 5 runs of each of three workloads
        self.assertEqual((job["state"], len(job["record"]["exceptions"])), ("done", 5))
        self.assertEqual([len(workload["runs"]) for workload in job["record"]["workloads"]], [5, 5, 0])
        self.assertEqual(len(self.db.records()), 2)

    def test_a_record_that_cannot_be_saved_ends_the_job(self):
        """The job stayed `running` for ever, with no thread behind it: every /v1 request, reservation and calibration waited for it until the launcher's restart."""
        with mock.patch.object(self.db, "add", side_effect=OSError(28, "No space left on device")):
            job = self.run_suite(self.failing())
            self.assertEqual(job["state"], "failed")
            self.assertIn("No space left on device", job["error"])
            self.assertEqual(job["record"]["summary"]["decode_tok_s"]["median"], 50.0)  # what was measured is still in the job
        self.assertEqual(self.db.records(), [])

    def test_one_job_at_a_time(self):
        def slow(port, model, workload):
            time.sleep(0.5)
            return {"ttft_ms": 1, "decode_tok_s": 1}

        runner = bench.BenchRunner(self.db, slow)
        runner.start("quick", self.context)
        with self.assertRaises(bench.BenchError) as caught:
            runner.start("quick", self.context)
        self.assertEqual(caught.exception.code, "bench_running")
        helpers.wait_until(lambda: runner.job()["state"] != "running", 10)


if __name__ == "__main__":
    unittest.main()
