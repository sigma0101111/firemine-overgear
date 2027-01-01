"""What a calibration says when no engine ran, and the calibration of a start that the caller gives (`start` of `POST /api/calibrate` as an object): overgear's `adopt` measures the start that it is about to write in the registry, and until it is written nothing of that
calibration is the model's own. The calibrations of a model's own start are in test_llama.py and test_strata_q4.py, the route's in test_httpd.py."""

from firemine import httpd

from . import fixtures, helpers
from .test_llama import AppCase


class NoEngineRanTest(AppCase):
    """A PC that built llama-vulkan alone and has no Vulkan driver for its card. The HIP engine, not built, is what the matrix would then name as its choice."""
    NO_DEVICE = """error while handling argument "--device": invalid device: Vulkan0

usage:
-dev,  --device <dev1,dev2,..>          comma-separated list of devices to use for offloading (none = don t
                                        offload)
                                        use --list-devices to see a list of available devices
                                        (env: LLAMA_ARG_DEVICE)


to show complete usage, run with -h"""  # llama-server's own words, but for an apostrophe

    def setUp(self):
        super().setUp()
        self.app.adapters["llama-vulkan"] = helpers.llama_adapter(self.dir, "--fake-load-s", "30", "--fake-die-after-s", "0.2", "--fake-last-words", self.NO_DEVICE)
        self.app.adapters["llama-hip"] = httpd.engines_module.LlamaAdapter("llama-hip", "")

    def test_the_reason_is_the_engine_that_failed_and_not_the_one_that_is_not_built(self):
        self.app.calibrate(self.model, True, False)
        job = self.finished()
        self.assertEqual((job["state"], job["error"], job["choice"]), ("done", None, None), job)
        [step] = job["engines"]
        self.assertEqual((step["engine"], step["state"]), ("llama-vulkan", "failed"))
        self.assertTrue(step["error"].startswith("llama-vulkan exited with code 3 while loading; no Vulkan driver"), step["error"])
        self.assertIn("vulkan-radeon", step["error"])
        self.assertIn("mesa-vulkan-drivers", step["error"])

    def test_a_start_says_it_too(self):
        """The launcher would start the engine that is not built: why the one that is there cannot run comes first."""
        self.app.calibrate(self.model, False, False)
        self.finished()
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(self.model, None, {})
        self.assertEqual(raised.exception.code, "engine_not_runnable")
        self.assertRegex(raised.exception.message, "^no engine can run [^ ]+ now: llama-vulkan did not run when the launcher measured it: .*no Vulkan driver.*; llama-hip is not built")
        with self.assertRaises(httpd.ApiError) as raised:  # an engine that was asked for is refused for what it lacks
            self.app.start_engine(self.model, "llama-hip", {})
        self.assertRegex(raised.exception.message, "^llama-hip cannot run [^ ]+: llama-hip is not built")


class GivenStartTest(AppCase):
    """Two fake llama.cpp engines, llama-vulkan the faster one; the start that is given is of the slower one, with a context that no start of the model has."""

    START = {"engine": "llama-hip", "options": {"max_context": 8192}, "config_patch": None}

    def calibrate(self, start=None):
        """The finished job of a calibration of `start`, else of the model's own start (every engine that has no measurement)."""
        self.app.calibrate(self.model, False, False, start=start)
        return self.finished()

    def row(self, engine="llama-hip"):
        """What the pages and a start of the model are told of `engine`."""
        return self.app.models()[0]["decision"]["engines"][engine]

    def failures(self):
        return self.app.calibrator.failures(self.model, self.app.hardware_key(self.app.hardware_fn()))

    def fails(self):
        """llama-hip dies while it loads, from now on."""
        self.app.adapters["llama-hip"] = helpers.llama_adapter(self.dir, "--fake-load-s", "30", "--fake-die-after-s", "0.2", flavour="llama-hip")

    def test_the_start_that_is_given_is_measured_and_not_the_registrys(self):
        own = {"engine": "llama-hip", "options": {"max_context": 16384, "ubatch": 256}}
        self.app.registry.set_start(self.model, own)
        job = self.calibrate(self.START)
        self.assertEqual((job["state"], job["start"], job["then_start"]), ("done", self.START, False), job)
        self.assertEqual([(step["engine"], step["state"]) for step in job["engines"]], [("llama-hip", "measured")])  # the engine that it names, and no other
        [record] = self.app.benchdb.records()
        self.assertEqual((record["suite"], record["engine"], record["launch"]["start"]), ("quick", "llama-hip", self.START))
        self.assertEqual(record["launch"]["options"]["max_context"], 8192)
        self.assertNotIn("ubatch", record["launch"]["options"])  # in the place of the registry's start, not over it
        self.assertEqual(self.app.registry.get(self.model)["options"]["start"], own)
        self.assertEqual(self.supervisor.status()["state"], "stopped")  # nothing is started at the end: the model's own start is another one
        self.assertIsNone(self.calibrate()["start"])  # the model's own start, as it was: the job says that none was given

    def test_a_calibration_of_another_start_is_not_the_models_own(self):
        """`matrix.evaluate` reads the records of `bench.json` for every decision: the choice of the engine, the measured speed that the page shows, whether the page has the model measured first. A record of a start that the
        registry does not have says nothing of what a start of the model does; the same record is the model's own once that start is in the registry."""
        self.calibrate(self.START)
        self.assertIsNone(self.row()["measured"])
        self.assertTrue(self.app.models()[0]["decision"]["calibration"]["needed"])  # the page still has to measure it
        self.assertEqual([step["engine"] for step in self.calibrate()["engines"]], ["llama-vulkan", "llama-hip"])  # and so does the launcher
        own = self.row()["measured"]["record_id"]
        self.calibrate(self.START)
        given = self.app.benchdb.records()[0]["id"]
        self.assertEqual(self.row()["measured"]["record_id"], own)  # the newer one is not read
        for adopted, read in ((self.START, given), ({"engine": "llama-hip", "options": {"max_context": 8192}}, given),  # a start that was adopted without the key is the same start
                              ({**self.START, "options": {"max_context": 4096}}, own), (None, own)):
            with self.subTest(adopted=adopted):
                self.app.registry.set_start(self.model, adopted)
                self.assertEqual(self.row()["measured"]["record_id"], read)

    def test_the_choice_is_the_launchers_with_the_start_that_was_measured(self):
        """The page says `choice` as the fastest engine and the record of an adoption as the launcher's own choice: it is the one that the launcher makes once the registry has that start, and not before."""
        self.app.adapters["llama-vulkan"] = helpers.llama_adapter(self.dir, "--fake-chunk-delay-s", "0.02", flavour="llama-vulkan")
        self.app.adapters["llama-hip"] = helpers.llama_adapter(self.dir, "--fake-chunk-delay-s", "0.002", flavour="llama-hip")
        self.app.calibrate(self.model, False, False, ["llama-vulkan"])
        self.assertEqual(self.finished()["choice"], "llama-vulkan")
        self.assertEqual(self.calibrate(self.START)["choice"], "llama-hip")
        for start, chosen in ((None, "llama-vulkan"), (self.START, "llama-hip")):
            with self.subTest(start=start):
                self.app.registry.set_start(self.model, start)
                self.assertEqual(self.app.models()[0]["decision"]["choice"], chosen)

    def test_a_given_start_is_measured_whatever_the_launcher_has_measured(self):
        self.calibrate()
        self.app.registry.set_start(self.model, self.START)
        before = len(self.app.benchdb.records())
        self.calibrate(self.START)
        self.assertEqual(len(self.app.benchdb.records()), before + 1)

    def test_a_given_start_that_fails_is_no_failure_of_the_model(self):
        """`calibration.json` keeps an engine out of the matrix whatever the start options: a failure of the start that was tried would take the engine from the start that the model has."""
        self.fails()
        job = self.calibrate(self.START)
        self.assertEqual((job["state"], [step["state"] for step in job["engines"]]), ("done", ["failed"]), job)
        self.assertIn("exited with code 3", job["engines"][0]["error"])  # the job says it, and nothing else does
        self.assertIsNone(job["choice"])  # the page says it as the fastest engine, and nothing was measured
        self.assertEqual((self.failures(), self.app.benchdb.records(), self.row()["runnable"]), ({}, [], True))
        self.assertEqual([step["state"] for step in self.calibrate()["engines"]], ["measured", "failed"])  # a calibration of the model's own start records it, as before
        self.assertEqual(list(self.failures()), ["llama-hip"])

    def test_a_start_that_the_engine_cannot_run_is_refused_before_anything_is_stopped(self):
        """Refused with the words of the check that a start of the model goes through, before the calibration looks at the card: an engine that runs goes on, and nothing is recorded or forgotten."""
        self.model = self.app.register(fixtures.small_gguf(self.dir, "trained.gguf", **{"llama.context_length": 32768}), {})["id"]
        self.app.start_engine(self.model, "llama-vulkan", {})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        serving = self.supervisor.status()["pid"]
        self.app.adapters["llama-next-hip"] = httpd.engines_module.LlamaAdapter("llama-next-hip", "")  # an engine that is configured and not built
        starts = (({**self.START, "engine": "llama-metal"}, "unknown engine 'llama-metal'"),
                  ({**self.START, "options": {"ubatch": 0}}, "ubatch"),
                  ({**self.START, "options": {"max_context": 65536}}, "max_context 65536 does not fit"),
                  ({**self.START, "engine": "llama-next-hip"}, "llama-next-hip cannot run"),
                  ({**self.START, "config_patch": {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}}, "the config_patch of the adopted start is refused"))
        for start, why in starts:
            with self.subTest(start=start):
                with self.assertRaises(httpd.ApiError) as raised:
                    self.app.calibrate(self.model, False, False, start=start)
                self.assertEqual((raised.exception.status, raised.exception.code), (400, "invalid_start"))
                self.assertIn(why, raised.exception.message)
        with self.assertRaises(httpd.ApiError) as raised:  # one that it can run is refused for the engine that runs, which it does not stop either
            self.app.calibrate(self.model, False, False, start=self.START)
        self.assertEqual((raised.exception.status, raised.exception.code), (409, "engine_busy"))
        self.assertEqual((self.supervisor.status()["state"], self.supervisor.status()["pid"]), ("ready", serving))
        self.assertEqual((self.app.calibrator.job(), self.app.benchdb.records(), self.failures()), (None, [], {}))

    def test_an_engine_that_the_launcher_has_as_failed_is_refused_for_a_given_start_too(self):
        """Every start of it is, until a calibration that is forced forgets the failure: a given start is no way past it."""
        self.fails()
        self.calibrate()
        kept = self.failures()
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.calibrate(self.model, False, False, start=self.START)
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "invalid_start"))
        self.assertIn("did not run when the launcher measured it", raised.exception.message)
        self.assertEqual(self.failures(), kept)
