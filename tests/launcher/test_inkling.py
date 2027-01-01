"""The strata-inkling engine: its adapter (run config, argv, drafter, tokenizer export, readiness), its configuration and
the way the Control Center's decision gets the drafter file. The matrix rows are in test_matrix.py."""
import json
import os
import tempfile
import time
import unittest

from firemine import benchdb, config, engines, httpd, matrix, registry
from firemine.engines import InklingAdapter
from firemine.engines.inkling import ARCHES
from firemine.supervisor import free_port

from . import fixtures, helpers, ports

DRAFTER = "dflash2.safetensors"
DRAFT_ON = ["--draft", "dflash2", "--draft-beam", "1", "--draft-adapt"]


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def calls(self, adapter):
        try:
            with open(adapter.exe + ".calls") as stream:
                return stream.read().splitlines()
        except FileNotFoundError:
            return []


class InklingAdapterTest(Case):
    def test_run_config_and_argv(self):
        adapter = helpers.inkling_adapter(self.dir)
        model = helpers.inkling_model(self.dir)
        spec = adapter.build_launch(model, {"max_context": 262144}, 18200)
        path = adapter.config_path(model["id"])
        self.assertEqual(path, os.path.join(self.dir, "state", "run", "strata-inkling-%s.json" % model["id"]))
        server = os.path.join(adapter.root, "terminal", "serve", "server.py")
        self.assertEqual(spec.argv, [adapter.python, server, "--engine", "strata", "--config", path, "--port", "18200",
                                     "--host", "127.0.0.1", "--no-api-key", "--offline"])
        self.assertEqual(spec.cwd, os.path.dirname(server))
        config_ = json.loads(spec.files[path])
        self.assertEqual(list(spec.files), [path])
        self.assertEqual(config_, {
            "exe": os.path.abspath(adapter.exe), "arch": "inkling2_loop", "backend": "hip",
            "args": ["--native", model["path"], "--max-context", "262144", "--parallel", "1", "--conversation-cache-mib",
                     "8192", *DRAFT_ON],
            "cwd": self.dir, "tokenizer": os.path.join(self.dir, "state", "inkling-tokenizer", model["id"]),
            "model_name": model["id"], "drafting": "dflash2", "host": "127.0.0.1", "gpu": 0,
            "log": os.path.join(self.dir, "state", "logs", "strata-inkling-engine-%s.log" % model["id"])})
        self.assertNotIn("port", config_)  # --port is always on the command line
        self.assertEqual(spec.env_set, {})

    def test_options_and_extra_args(self):
        adapter = helpers.inkling_adapter(self.dir, extra_args=["--kv", "fp16"])
        model = helpers.inkling_model(self.dir)
        config_ = adapter.run_config(model, {"max_context": 65536, "gpu": 1})
        self.assertEqual(config_["gpu"], 1)
        self.assertEqual(config_["args"][-13:], ["--max-context", "65536", "--parallel", "1", "--conversation-cache-mib",
                                                 "8192", *DRAFT_ON, "--kv", "fp16"])  # the config's flags last
        self.assertNotIn("--max-context", adapter.run_config(model, {})["args"])  # the engine's own default
        self.assertEqual(adapter.check_options({"max_context": 4096, "gpu": 0, "drafter": "off"}),
                         {"max_context": 4096, "gpu": 0, "drafter": "off"})
        for bad in ({"max_context": -1}, {"drafter": "mtp"}, {"drafter": "dspark"}, {"kv": "fp16"}, {"gpu": True}):
            with self.assertRaises(ValueError, msg=bad):
                adapter.check_options(bad)
        with self.assertRaises(ValueError):
            InklingAdapter(adapter.exe, adapter.python, adapter.root, self.dir, drafter="mtp")

    def test_parallel_slots(self):
        adapter = helpers.inkling_adapter(self.dir, parallel=4)
        args = adapter.run_config(helpers.inkling_model(self.dir), {})["args"]
        self.assertEqual(args[args.index("--parallel") + 1], "4")
        for bad in (0, 65, True, "2", 2.0):
            with self.assertRaises(ValueError, msg=repr(bad)):
                helpers.inkling_adapter(self.dir, parallel=bad)

    def test_conversation_cache(self):
        adapter = helpers.inkling_adapter(self.dir, conversation_cache_mib=512)
        args = adapter.run_config(helpers.inkling_model(self.dir), {})["args"]
        self.assertEqual(args[args.index("--conversation-cache-mib") + 1], "512")
        self.assertEqual(adapter.describe()["conversation_cache_mib"], 512)
        # 0 is the engine's own default (off): the flag is left out, so an engine without patch 0004 starts
        adapter = helpers.inkling_adapter(self.dir, conversation_cache_mib=0)
        self.assertNotIn("--conversation-cache-mib", adapter.run_config(helpers.inkling_model(self.dir), {})["args"])
        self.assertEqual(adapter.describe()["conversation_cache_mib"], 0)
        for bad in (-1, (1 << 20) + 1, True, "8192", 8192.0):
            with self.assertRaises(ValueError, msg=repr(bad)):
                helpers.inkling_adapter(self.dir, conversation_cache_mib=bad)

    def test_the_drafter_is_on_when_its_file_sits_beside_the_model(self):
        adapter = helpers.inkling_adapter(self.dir)
        with_file = helpers.inkling_model(self.dir)
        self.assertEqual(adapter.drafter_file(with_file["descriptor"]), os.path.join(self.dir, DRAFTER))
        self.assertEqual(adapter.chosen_drafter(with_file["descriptor"], {}), ("dflash2", os.path.join(self.dir, DRAFTER)))
        # none beside it: --draft off, said explicitly (the server's own "auto" would probe for three minutes)
        other = os.path.join(self.dir, "other")
        os.makedirs(other)
        alone = helpers.inkling_model(other, drafters=())
        self.assertIsNone(adapter.drafter_file(alone["descriptor"]))
        config_ = adapter.run_config(alone, {"max_context": 8192})
        self.assertEqual(config_["args"], ["--native", alone["path"], "--max-context", "8192", "--parallel", "1",
                                           "--conversation-cache-mib", "8192", "--draft", "off"])
        self.assertEqual(config_["drafting"], "off")

    def test_configured_and_requested_drafter(self):
        model = helpers.inkling_model(self.dir)
        off = helpers.inkling_adapter(self.dir, drafter="off")
        config_ = off.run_config(model, {})
        self.assertEqual((config_["drafting"], config_["args"][-2:]), ("off", ["--draft", "off"]))
        self.assertNotIn("--draft-beam", config_["args"])  # the file is beside the model, and unused
        on_by_option = off.run_config(model, {"drafter": "dflash2"})  # a start option wins
        self.assertEqual((on_by_option["drafting"], on_by_option["args"][-5:]), ("dflash2", DRAFT_ON))
        on = helpers.inkling_adapter(self.dir)
        self.assertEqual(on.run_config(model, {"drafter": "off"})["drafting"], "off")

    def test_only_the_engines_file_name_counts(self):
        adapter = helpers.inkling_adapter(self.dir)
        model = helpers.inkling_model(self.dir, drafters=("Inkling-2-Mini-DFlash2-mix.safetensors", "dspark-Inkling-2-Mini-Q8_0.gguf"))
        self.assertIsNone(adapter.drafter_file(model["descriptor"]))  # other names, an old DSpark file: not read
        self.assertEqual(adapter.run_config(model, {})["drafting"], "off")
        os.mkdir(os.path.join(self.dir, DRAFTER))  # a directory of that name does not count
        self.assertIsNone(adapter.drafter_file(model["descriptor"]))

    def test_only_inkling_models_look_for_a_drafter(self):
        adapter = helpers.inkling_adapter(self.dir)
        open(os.path.join(self.dir, DRAFTER), "w").close()
        dense = helpers.llama_model(self.dir)
        self.assertIsNone(adapter.drafter_file(dense["descriptor"]))
        for arch in ARCHES:
            model = helpers.inkling_model(self.dir, name="%s.gguf" % arch, arch=arch, drafters=())
            self.assertTrue(adapter.drafter_file(model["descriptor"]), arch)

    def test_environment(self):
        adapter = helpers.inkling_adapter(self.dir, env={"STRATA_X": "1", "HOME_NOT_WANTED": None})
        os.environ["HOME_NOT_WANTED"] = "x"
        self.addCleanup(os.environ.pop, "HOME_NOT_WANTED", None)
        spec = adapter.build_launch(helpers.inkling_model(self.dir), {}, 18200)
        self.assertEqual(spec.env["STRATA_X"], "1")
        self.assertNotIn("HOME_NOT_WANTED", spec.env)  # null removes a variable
        self.assertEqual(spec.env_set, {"STRATA_X": "1", "HOME_NOT_WANTED": None})  # recorded with the launch
        self.assertEqual(spec.env["PATH"], os.environ["PATH"])
        for bad in ({"A": 1}, {"A": ["x"]}):
            with self.assertRaises(ValueError):
                helpers.inkling_adapter(self.dir, env=bad)

    def test_is_built_needs_the_binary_the_python_and_the_checkout(self):
        adapter = helpers.inkling_adapter(self.dir)
        self.assertTrue(adapter.is_built())
        self.assertEqual(adapter.describe()["built"], True)
        self.assertEqual(adapter.describe()["drafter"], "dflash2")
        os.remove(adapter.server)
        self.assertFalse(adapter.is_built())
        adapter = helpers.inkling_adapter(self.dir)
        adapter.exe = os.path.join(self.dir, "missing")
        self.assertFalse(adapter.is_built())
        adapter = helpers.inkling_adapter(self.dir)
        adapter.python = os.path.join(self.dir, "missing")
        self.assertFalse(adapter.is_built())


class TokenizerExportTest(Case):
    def test_exported_once_per_model(self):
        adapter = helpers.inkling_adapter(self.dir)
        model = helpers.inkling_model(self.dir)
        directory = adapter.tokenizer_dir(model["id"])
        self.assertFalse(os.path.exists(directory))
        spec = adapter.build_launch(model, {}, 18200)
        self.assertEqual(self.calls(adapter), ["--export-tokenizer %s %s.new" % (model["path"], directory)])
        self.assertEqual(sorted(os.listdir(directory)), ["chat_template.jinja", "tokenizer.hf.json"])
        self.assertFalse(os.path.exists(directory + ".new"))
        self.assertEqual(json.loads(spec.files[adapter.config_path(model["id"])])["tokenizer"], directory)
        # the server's own files in it (vocab.json ...) and a second start: nothing is exported again
        open(os.path.join(directory, "vocab.json"), "w").close()
        adapter.build_launch(model, {}, 18201)
        self.assertEqual(len(self.calls(adapter)), 1)
        self.assertTrue(os.path.isfile(os.path.join(directory, "vocab.json")))

    def test_exported_again_when_a_file_is_missing_or_the_model_is_newer(self):
        adapter = helpers.inkling_adapter(self.dir)
        model = helpers.inkling_model(self.dir)
        directory = adapter.tokenizer_dir(model["id"])
        adapter.ensure_tokenizer(model)
        open(os.path.join(directory, "vocab.json"), "w").close()
        os.remove(os.path.join(directory, "chat_template.jinja"))
        adapter.ensure_tokenizer(model)
        self.assertEqual(len(self.calls(adapter)), 2)
        self.assertEqual(sorted(os.listdir(directory)), ["chat_template.jinja", "tokenizer.hf.json"])  # a clean directory
        past = os.path.getmtime(model["path"]) - 100
        for name in ("tokenizer.hf.json", "chat_template.jinja"):
            os.utime(os.path.join(directory, name), (past, past))  # the model is newer than its tokenizer: it was replaced
        adapter.ensure_tokenizer(model)
        self.assertEqual(len(self.calls(adapter)), 3)
        adapter.ensure_tokenizer(model)  # the new export is newer than the model
        self.assertEqual(len(self.calls(adapter)), 3)

    def test_a_failing_engine_stops_the_start(self):
        adapter = helpers.inkling_adapter(self.dir, fail="open: not an Inkling file")
        model = helpers.inkling_model(self.dir)
        with self.assertRaisesRegex(OSError, r"export-tokenizer failed.*exit 1.*open: not an Inkling file"):
            adapter.build_launch(model, {}, 18200)
        self.assertFalse(os.path.exists(adapter.tokenizer_dir(model["id"])))
        self.assertFalse(os.path.exists(adapter.tokenizer_dir(model["id"]) + ".new"))  # no half-made directory
        self.assertEqual(len(self.calls(adapter)), 1)

    def test_a_missing_engine_stops_the_start(self):
        adapter = helpers.inkling_adapter(self.dir)
        adapter.exe = os.path.join(self.dir, "missing-strata-inkling")
        with self.assertRaisesRegex(OSError, "did not run"):
            adapter.ensure_tokenizer(helpers.inkling_model(self.dir))

    def test_the_engine_gets_the_configured_environment(self):
        adapter = helpers.inkling_adapter(self.dir, env={"HIP_VISIBLE_DEVICES": "1"})
        with open(adapter.exe, "w") as stream:
            stream.write("#!/bin/sh\nmkdir -p \"$3\"; echo \"$HIP_VISIBLE_DEVICES\" > \"$3/tokenizer.hf.json\"\n"
                         "echo x > \"$3/chat_template.jinja\"\n")
        model = helpers.inkling_model(self.dir)
        directory = adapter.ensure_tokenizer(model)
        with open(os.path.join(directory, "tokenizer.hf.json")) as stream:
            self.assertEqual(stream.read().strip(), "1")


class InklingReadinessTest(Case):
    def setUp(self):
        super().setUp()
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            process.kill()
            process.wait()
        super().tearDown()

    def start(self, mode, *args):
        port = free_port(ports.port_base("other"))
        self.processes.append(helpers.start_fake(mode, port, *args))
        return port

    def test_ready_when_upstream_s_health_says_loaded(self):
        adapter = helpers.inkling_adapter(self.dir)
        port = self.start("strata", "--fake-load-s", "1.5")  # upstream's server keeps the port closed while it loads
        time.sleep(0.3)
        self.assertFalse(adapter.is_ready(port))
        self.assertTrue(helpers.wait_until(lambda: adapter.is_ready(port), 10))

    def test_the_health_body_must_be_upstream_s(self):
        port = self.start("llama")  # {"status": "ok"}: a llama-server, not Strata's server
        self.assertTrue(helpers.wait_until(lambda: helpers.llama_adapter(self.dir).is_ready(port), 10))
        self.assertFalse(helpers.inkling_adapter(self.dir).is_ready(port))
        self.assertFalse(helpers.inkling_adapter(self.dir).is_ready(free_port(ports.port_base("other") + 10)))  # nothing listens


class ConfigurationTest(Case):
    def load(self, env=None, file_config=None):
        path = os.path.join(self.dir, "config.json")
        with open(path, "w") as stream:
            json.dump(file_config or {}, stream)
        return config.load({"state_dir": os.path.join(self.dir, "state")}, env=env or {}, file_path=path)

    def test_defaults(self):
        loaded = self.load()
        section = loaded["strata_inkling"]
        self.assertEqual(section["exe"], os.path.join(config.REPO_ROOT, "build-strata", "src", "inkling2",
                                                      "strata-inkling"))  # the build that also makes `strata`
        self.assertEqual(section["python"], os.path.join(loaded["data_dir"], "venv-strata", "bin", "python"))
        self.assertEqual(section["root"], loaded["strata"]["root"])  # one pinned checkout for both engines
        self.assertEqual(os.path.basename(section["root"]), "strata")
        self.assertEqual((section["drafter"], section["parallel"], section["conversation_cache_mib"], section["port_base"],
                          section["env"], section["extra_args"]), ("dflash2", 1, 8192, 18150, {}, []))
        adapter = engines.from_config(loaded)["strata-inkling"]
        self.assertEqual((adapter.name, adapter.exe, adapter.root, adapter.port_base, adapter.drafter, adapter.parallel,
                          adapter.conversation_cache_mib), ("strata-inkling", section["exe"], section["root"], 18150,
                                                            "dflash2", 1, 8192))
        self.assertEqual(adapter.state_dir, loaded["state_dir"])

    def test_environment_and_file(self):
        loaded = self.load({"FIREMINE_STRATA_INKLING_EXE": "/e/strata-inkling", "FIREMINE_STRATA_INKLING_PYTHON": "/e/python",
                            "FIREMINE_STRATA_INKLING_ROOT": "/e/root"},
                           {"strata_inkling": {"drafter": "off", "extra_args": ["--kv", "fp16"], "env": {"A": "1"},
                                               "port_base": 18160}})
        adapter = engines.from_config(loaded)["strata-inkling"]
        self.assertEqual((adapter.exe, adapter.python, adapter.root), ("/e/strata-inkling", "/e/python", "/e/root"))
        self.assertEqual((adapter.drafter, adapter.extra_args, adapter.env, adapter.port_base),
                         ("off", ["--kv", "fp16"], {"A": "1"}, 18160))
        self.assertNotIn("strata-inkling", engines.from_config({k: v for k, v in loaded.items() if k != "strata_inkling"}))

    def test_a_bad_drafter_is_refused(self):
        with self.assertRaises(ValueError):
            engines.from_config(self.load(file_config={"strata_inkling": {"drafter": "dspark"}}))  # gone since v0.2.23


class DecisionTest(Case):
    """App.decide gives the matrix the drafter file beside each model, looked for at every decision."""

    def setUp(self):
        super().setUp()
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"),
                                "port": 0}, env={}, file_path=os.path.join(self.dir, "none.json"))
        self.adapter = helpers.inkling_adapter(self.dir)
        self.app = httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]),
                             None, {"strata-inkling": self.adapter}, fixtures.fake_hardware)
        self.model = helpers.inkling_model(self.dir, drafters=())

    def row(self):
        return self.app.decide(self.model["descriptor"], fixtures.fake_hardware())["engines"]["strata-inkling"]

    def test_the_drafter_file_is_found_when_it_is_added(self):
        row = self.row()
        self.assertEqual(row["config"]["drafter"], "off")
        self.assertIn("no_drafter", [w["code"] for w in row["warnings"]])
        open(os.path.join(self.dir, DRAFTER), "w").close()
        row = self.row()
        self.assertEqual(row["config"]["drafter"], "dflash2")
        self.assertNotIn("no_drafter", [w["code"] for w in row["warnings"]])
        self.assertTrue(row["runnable"])

    def test_a_drafter_that_is_off_in_the_configuration_is_not_missing(self):
        self.adapter.drafter = "off"
        row = self.row()
        self.assertEqual(row["config"]["drafter"], "off")
        self.assertNotIn("no_drafter", [w["code"] for w in row["warnings"]])

    def test_the_decision_chooses_the_engine_and_its_options_reach_the_adapter(self):
        open(os.path.join(self.dir, DRAFTER), "w").close()
        decision = self.app.decide(self.model["descriptor"], fixtures.fake_hardware())
        self.assertEqual((decision["choice"], decision["basis"]), ("strata-inkling", "only-eligible"))
        chosen = {k: v for k, v in decision["engines"]["strata-inkling"]["config"].items() if v is not None}
        self.assertEqual(chosen, {"max_context": 262144, "drafter": "dflash2", "gpu": 0})
        self.assertEqual(self.adapter.check_options(chosen), chosen)  # every key the matrix suggests is accepted
        args = self.adapter.run_config(self.model, chosen)["args"]
        self.assertEqual(args[args.index("--max-context") + 1], "262144")
        self.assertIn("strata-inkling", matrix.ENGINES)


if __name__ == "__main__":
    unittest.main()
