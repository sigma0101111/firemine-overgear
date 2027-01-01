import json
import os
import tempfile
import time
import unittest

from firemine import benchdb, calibrate, classify, jsonstore, registry

from . import fixtures


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.registry = registry.Registry(os.path.join(self.dir, "data"))
        # the header says `dense`, and `renamed` after the file changes: both are words of the file's name, so the descriptor's name is the header's (`firemine.modelname`)
        self.path = fixtures.dense_gguf(self.dir, "dense-renamed.gguf")

    def tearDown(self):
        self.tmp.cleanup()

    def test_add_list_remove(self):
        entry = self.registry.add(self.registry.describe(self.path))
        self.assertEqual(entry["name"], "dense")
        self.assertEqual([e["id"] for e in self.registry.list()], [entry["id"]])
        self.assertEqual(self.registry.get(entry["id"])["path"], self.path)
        self.assertTrue(self.registry.remove(entry["id"]))
        self.assertFalse(self.registry.remove(entry["id"]))
        self.assertEqual(self.registry.list(), [])

    def test_duplicate_path(self):
        descriptor = self.registry.describe(self.path)
        self.registry.add(descriptor)
        with self.assertRaises(registry.RegistryError) as caught:
            self.registry.add(descriptor)
        self.assertEqual(caught.exception.code, "already_registered")

    def test_changed_file_is_classified_again(self):
        entry = self.registry.add(self.registry.describe(self.path))
        fixtures.dense_gguf(self.dir, "dense-renamed.gguf", title="renamed")
        os.utime(self.path, ns=(time.time_ns(), time.time_ns() + 10**9))
        self.assertEqual(self.registry.get(entry["id"])["name"], "renamed")

    def test_descriptor_of_an_older_classifier_is_read_again(self):
        entry = self.registry.add(self.registry.describe(self.path))
        with self.registry._store.update() as data:
            data["models"][0]["descriptor_version"] -= 1
            data["models"][0]["descriptor"]["arch"] = "stale"
        self.assertEqual(self.registry.get(entry["id"])["descriptor"]["arch"], "llama")
        with self.registry._store.update() as data:  # a file the classifier no longer reads keeps its entry
            data["models"][0]["descriptor_version"] -= 1
        with open(self.path, "r+b") as stream:
            stream.write(b"\0\0\0\0")
        self.assertEqual(self.registry.get(entry["id"])["error"]["code"], "unknown_format")

    def test_vanished_file_marks_the_entry(self):
        entry = self.registry.add(self.registry.describe(self.path))
        os.remove(self.path)
        refreshed = self.registry.get(entry["id"])
        self.assertEqual(refreshed["error"]["code"], "path_not_found")

    def test_set_start_stores_and_clears_the_adopted_start(self):
        entry = self.registry.add(self.registry.describe(self.path), {"pack_dir": "/packs/p"})
        start = {"engine": "llama-vulkan", "options": {"drafter": "dflash2"}}
        stored = self.registry.set_start(entry["id"], start)
        self.assertEqual(stored["options"], {"pack_dir": "/packs/p", "start": start})  # beside the options it was registered with
        self.assertEqual(self.registry.get(entry["id"])["options"]["start"], start)
        self.assertEqual(self.registry.set_start(entry["id"], None)["options"], {"pack_dir": "/packs/p"})
        self.assertNotIn("start", self.registry.get(entry["id"])["options"])
        self.assertNotIn("start", self.registry.set_start(entry["id"], None)["options"])  # clearing what is not there is not an error
        for start in (start, None):
            with self.assertRaises(registry.RegistryError) as caught:
                self.registry.set_start("no-such-model", start)
            self.assertEqual(caught.exception.code, "unknown_model")
        self.assertEqual([e["id"] for e in self.registry.list()], [entry["id"]])  # an unknown id changed nothing

    def test_the_adopted_start_is_kept_when_the_model_is_classified_again(self):
        entry = self.registry.add(self.registry.describe(self.path))
        start = {"engine": "llama-vulkan", "options": {"spec": 2}}
        self.registry.set_start(entry["id"], start)
        self.assertEqual(self.registry.describe(self.path, self.registry.get(entry["id"])["options"])["id"], entry["id"])  # classify ignores it
        fixtures.dense_gguf(self.dir, "dense-renamed.gguf", title="renamed")
        os.utime(self.path, ns=(time.time_ns(), time.time_ns() + 10**9))
        refreshed = self.registry.get(entry["id"])
        self.assertEqual((refreshed["name"], refreshed["options"]["start"]), ("renamed", start))

    FIGURES = {"kv_bytes": 0.5625, "ubatch": 512, "draft_ubatch": None, "drafter": None, "context_bytes_per_token": 4768.03125, "beside_weights_bytes": 1 << 29,
               "holds": {"context": 1048576, "vram_bytes": 22 << 30}, "of": "m", "build": "sha", "at": "2026-12-22T09:00:00+01:00"}

    def test_measured_figures_survive_a_new_classification(self):
        entry = self.registry.add(self.registry.describe(self.path), {"pack_dir": "/packs/p"})
        self.assertEqual(self.registry.measured(entry["id"]), {})
        stored = self.registry.set_measured(entry["id"], "llama-vulkan", self.FIGURES)
        self.assertEqual((stored["measured_memory"], stored["options"]), ({"llama-vulkan": self.FIGURES}, {"pack_dir": "/packs/p"}))  # beside the options, not among them
        fixtures.dense_gguf(self.dir, "dense-renamed.gguf", title="renamed")
        os.utime(self.path, ns=(time.time_ns(), time.time_ns() + 10**9))
        self.assertEqual(self.registry.get(entry["id"])["name"], "renamed")  # the descriptor was made again
        self.assertEqual(self.registry.measured(entry["id"]), {"llama-vulkan": self.FIGURES})
        # one set for each engine; None takes the engine's away, and with the last of them the key
        other = {**self.FIGURES, "context_bytes_per_token": 6668.0}
        self.registry.set_measured(entry["id"], "llama-hip", other)
        self.assertEqual(self.registry.measured(entry["id"]), {"llama-vulkan": self.FIGURES, "llama-hip": other})
        self.registry.set_measured(entry["id"], "llama-vulkan", None)
        self.assertEqual(self.registry.measured(entry["id"]), {"llama-hip": other})
        self.assertNotIn("measured_memory", self.registry.set_measured(entry["id"], "llama-hip", None))
        self.assertEqual(self.registry.set_measured(entry["id"], "llama-hip", None)["id"], entry["id"])  # clearing what is not there is not an error

    def test_measured_figures_go_with_the_entry(self):
        entry = self.registry.add(self.registry.describe(self.path))
        self.registry.set_measured(entry["id"], "llama-vulkan", self.FIGURES)
        self.registry.remove(entry["id"])
        self.assertEqual(self.registry.measured(entry["id"]), {})
        self.registry.add(self.registry.describe(self.path))
        self.assertEqual(self.registry.measured(entry["id"]), {})
        for figures in (self.FIGURES, None):
            with self.assertRaises(registry.RegistryError) as caught:
                self.registry.set_measured("no-such-model", "llama-vulkan", figures)
            self.assertEqual(caught.exception.code, "unknown_model")
        self.assertEqual((self.registry.measured("no-such-model"), self.registry.measured(None)), ({}, {}))

    def test_measured_steps_are_kept_for_each_engine_and_context_and_go_with_the_entry(self):
        entry = self.registry.add(self.registry.describe(self.path))
        self.assertEqual(self.registry.steps(entry["id"]), {})
        figures = {"kv_bytes": 0.5625, "ubatch": 512, "experts_on_host": False, "context": 1048576, "steps": [[1024, 434176], [2048, 126976]], "reserved_mib": 3000, "adds_mib": 0, "build": "sha",
                   "at": "2026-12-29T09:00:00+01:00"}
        none = {**figures, "steps": []}  # measured, and none fits: that is a figure too
        self.registry.set_steps(entry["id"], "llama-vulkan", none)
        self.registry.set_steps(entry["id"], "llama-hip", none)
        stored = self.registry.set_steps(entry["id"], "llama-vulkan", figures)
        self.assertEqual((stored["measured_steps"], stored["options"]), ({"llama-vulkan": [figures], "llama-hip": [none]}, {}))
        half, whole = {**figures, "context": 524288}, {**figures, "ubatch": 256}  # of another context, and of another start: each stays beside the first
        self.registry.set_steps(entry["id"], "llama-vulkan", half)
        self.assertEqual(self.registry.set_steps(entry["id"], "llama-vulkan", whole)["measured_steps"]["llama-vulkan"], [half, figures, whole])
        fixtures.dense_gguf(self.dir, "dense-renamed.gguf", title="renamed")
        os.utime(self.path, ns=(time.time_ns(), time.time_ns() + 10**9))
        self.assertEqual(self.registry.get(entry["id"])["name"], "renamed")  # the descriptor was made again
        self.assertEqual(self.registry.steps(entry["id"]), {"llama-vulkan": [half, figures, whole], "llama-hip": [none]})
        self.registry.remove(entry["id"])
        self.registry.add(self.registry.describe(self.path))
        self.assertEqual((self.registry.steps(entry["id"]), self.registry.steps(None)), ({}, {}))
        with self.assertRaises(registry.RegistryError) as caught:
            self.registry.set_steps("no-such-model", "llama-vulkan", figures)
        self.assertEqual(caught.exception.code, "unknown_model")

    def test_describe_rejects(self):
        with self.assertRaises(classify.Rejection):
            self.registry.describe(os.path.join(self.dir, "missing.gguf"))


def read(path: str) -> bytes:
    with open(path, "rb") as stream:
        return stream.read()


def write(path: str, data: bytes) -> None:
    with open(path, "wb") as stream:
        stream.write(data)


class LastGoodCopyTest(unittest.TestCase):
    """The copy that each write of a file leaves beside it (`jsonstore.keep_good`), and its return when a power-off has cut the file (`jsonstore.recover`)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.data = os.path.join(self.dir, "data")
        self.file = os.path.join(self.data, "registry.json")
        self.registry = registry.Registry(self.data)
        self.model = self.add("dense-first.gguf")

    def add(self, name) -> str:
        return self.registry.add(self.registry.describe(fixtures.dense_gguf(self.dir, name)))["id"]

    def test_a_cut_registry_gives_way_to_its_copy_and_the_broken_file_stays(self):
        whole, copied = read(self.file), 1766322300.0
        os.utime(self.file + ".good", (copied, copied))
        for cut in (whole[:len(whole) // 2], b"", bytes(4096)):
            with self.subTest(cut=cut[:8]):
                write(self.file, cut)
                found = jsonstore.recover(self.file)
                self.assertRegex(found["broken"], r"/data/registry\.json\.broken-\d{8}-\d{6}$")
                self.assertEqual(found, {"file": self.file, "broken": found["broken"], "copy_at": copied})
                self.assertEqual((read(found["broken"]), read(self.file), read(self.file + ".good")), (cut, whole, whole))
                self.assertEqual([entry["id"] for entry in self.registry.list()], [self.model])
                self.assertIsNone(jsonstore.recover(self.file))  # it is whole again
                os.unlink(found["broken"])
        self.assertEqual(sorted(os.listdir(self.data)), ["registry.json", "registry.json.good", "registry.json.lock"])  # no temporary file is left

    def test_the_copy_has_the_model_that_was_added_last(self):
        """A copy made only when the launcher starts would lose what was registered and adopted since."""
        last, start = self.add("dense-last.gguf"), {"engine": "llama-vulkan", "options": {"spec": 2}}
        self.registry.set_start(last, start)
        write(self.file, b"")
        self.assertIsNotNone(jsonstore.recover(self.file))
        self.assertEqual([(entry["id"], entry["options"].get("start")) for entry in self.registry.list()], [(self.model, None), (last, start)])

    def test_another_schema_version_never_goes_back_to_a_copy(self):
        newer = json.dumps({"schema_version": 99, "models": ["of a later launcher"]}).encode()
        write(self.file, newer)
        self.assertIsNone(jsonstore.recover(self.file))
        self.assertEqual((read(self.file), len(os.listdir(self.data))), (newer, 3))
        with self.assertRaisesRegex(jsonstore.StoreError, "schema_version 99"):
            self.registry.list()

    def test_with_no_copy_the_error_is_the_one_of_before(self):
        whole = read(self.file)
        os.unlink(self.file + ".good")
        for copy in (None, b"", whole[:-20], b"[]"):  # or one that is no better
            with self.subTest(copy=copy and copy[:8]):
                if copy is not None:
                    write(self.file + ".good", copy)
                write(self.file, whole[:40])
                self.assertIsNone(jsonstore.recover(self.file))
                self.assertEqual(read(self.file), whole[:40])
                with self.assertRaisesRegex(jsonstore.StoreError, "registry.json is not valid JSON"):
                    self.registry.list()
        write(self.file + ".good", whole)
        os.unlink(self.file)
        self.assertIsNone(jsonstore.recover(self.file))
        self.assertEqual(self.registry.list(), [])  # a registry that somebody deleted is empty, as before

    def test_a_file_that_is_no_object_never_becomes_the_copy(self):
        whole = read(self.file)
        write(self.file, whole[:40])
        jsonstore.keep_good(self.file)
        self.assertEqual(read(self.file + ".good"), whole)
        write(self.file, b"{}")
        os.unlink(self.file + ".good")
        os.mkdir(self.file + ".good")  # a copy that cannot be made is no error of the write that it follows
        jsonstore.keep_good(self.file)
        jsonstore.keep_good(os.path.join(self.dir, "none.json"))
        self.assertEqual(sorted(os.listdir(self.data)), ["registry.json", "registry.json.good", "registry.json.lock"])

    def test_the_benchmarks_and_the_engines_that_did_not_run_have_a_copy_too(self):
        benchmarks, calibrations = benchdb.BenchDB(self.data), calibrate.Calibrator(None, self.data)
        benchmarks.add({"id": "r1", "created_at": 1})
        calibrations._record_failure("m\nk", "llama-hip", "no device")
        for name in ("bench.json", "calibration.json"):
            write(os.path.join(self.data, name), b"")
            self.assertIsNotNone(jsonstore.recover(os.path.join(self.data, name)))
        self.assertEqual(([record["id"] for record in benchmarks.records()], calibrations.failures("m", "k")), (["r1"], {"llama-hip": "no device"}))


class BenchDBTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = benchdb.BenchDB(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, created, median, engine="llama-hip", model="m", key="k", suite="quick"):
        self.db.add({"id": "%s-%s" % (engine, created), "created_at": created, "model_id": model, "engine": engine,
                     "hardware_key": key, "suite": suite, "summary": {"decode_tok_s": {"median": median}}})

    def test_records_newest_first_and_latest(self):
        self.add(1, 30.0)
        self.add(3, 10.0)  # measured again: it replaces the faster earlier record
        self.add(4, 50.0, suite="standard")
        self.add(2, 20.0, engine="strata")
        self.assertEqual([r["created_at"] for r in self.db.records()], [4, 3, 2, 1])
        self.assertEqual(self.db.latest("m", "llama-hip", "k", "quick")["summary"]["decode_tok_s"]["median"], 10.0)
        self.assertEqual(self.db.latest("m", "llama-hip", "k", "standard")["created_at"], 4)
        self.assertIsNone(self.db.latest("m", "llama-hip", "other machine", "quick"))
        self.assertEqual(benchdb.summarize(self.db.latest("m", "strata", "k", "quick"))["basis"], "measured")


if __name__ == "__main__":
    unittest.main()
