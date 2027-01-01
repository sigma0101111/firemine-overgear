"""The strata-nemochonk engine (Strata's NemoChonk engine for Mistral 5 Nano, driven by upstream's Python server): its adapter (run config,
argv, options), its configuration and the way the Control Center starts it. The matrix row is in test_matrix.py, the build script in
tests/overgear/test_build_scripts.py. The conditions of the server's security review are the tests of `ReviewConditionsTest`
(scripts/strata-nemochonk-patches/README.md, "How the engine is run")."""
import json
import os
import tempfile
import time
import unittest
from unittest import mock

from firemine import benchdb, classify, config, engines, httpd, registry, supervisor
from firemine.engines import strata_nemochonk as nc
from firemine.supervisor import free_port

from . import fixtures, helpers, ports

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# The row the matrix makes for a Mistral 5 Nano start on the reference machine: what App.start_plan merges with the options.
ROW = {"max_context": 1048576, "kv": "q4_0", "spec": 3, "chunk": 2048, "vram_reserve_mib": 384, "gpu": 0}


def nemochonk_model(directory: str, **kwargs) -> dict:
    descriptor = classify.classify(fixtures.nemochonk_gguf(directory, **kwargs))
    return {"id": descriptor["id"], "path": descriptor["path"], "descriptor": descriptor}


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.models = os.path.join(self.dir, "models")
        os.makedirs(self.models)

    def tearDown(self):
        self.tmp.cleanup()

    def launch(self, adapter, model, options=None, port=18200):
        spec = adapter.build_launch(model, {**ROW, **(options or {})}, port)
        return spec, json.loads(spec.files[adapter.config_path(model["id"])])


class AdapterTest(Case):
    def test_run_config_and_argv(self):
        adapter = helpers.nemochonk_adapter(self.dir)
        model = nemochonk_model(self.models)
        spec, run = self.launch(adapter, model)
        path = adapter.config_path(model["id"])
        self.assertEqual(path, os.path.join(self.dir, "state", "run", "strata-nemochonk-%s.json" % model["id"]))
        server = os.path.join(adapter.root, "terminal", "serve", "server.py")
        self.assertEqual(spec.argv, [adapter.python, server, "--engine", "strata", "--config", path, "--port", "18200",
                                     "--host", "127.0.0.1", "--no-api-key", "--offline"])
        self.assertEqual((spec.cwd, list(spec.files)), (adapter.root, [path]))
        self.assertEqual(run, {
            "exe": os.path.abspath(adapter.exe),
            "args": ["--model", model["path"], "--ctx", "1048576", "--kv", "q4_0", "--cpu-threads", "12", "--expert-profile", "off",
                     "--chunk", "2048", "--vram-reserve-gb", "0.3750", "--mtp", "1", "--mtp-depth", "3"],
            "cwd": adapter.root, "tokenizer": os.path.join(self.dir, "state", "run", "nemochonk-tokenizer-%s" % model["id"]),
            "model_name": model["id"], "host": "127.0.0.1", "gpu": 0, "backend": "hip", "arch": "nemochonk", "env": {},
            "log": os.path.join(self.dir, "state", "logs", "strata-nemochonk-engine-%s.log" % model["id"])})
        self.assertNotIn("port", run)  # --port is always on the server's command line
        self.assertEqual((spec.env_set, spec.drop_cache), ({}, model["descriptor"]["files"]))

    def test_the_options_of_a_start(self):
        adapter = helpers.nemochonk_adapter(self.dir)
        model = nemochonk_model(self.models)

        def args(**options):
            return self.launch(adapter, model, options)[1]["args"]

        def value(argv, flag):
            return argv[argv.index(flag) + 1]

        self.assertEqual(args(max_context=262144)[2:4], ["--ctx", "262144"])
        argv = args(spec=0)
        self.assertEqual(argv[-2:], ["--mtp", "0"])  # no drafts: no depth
        self.assertNotIn("--mtp-depth", argv)
        argv = args(spec=5, cpu_threads=16, chunk=4096, expert_profile="off", kv="q8_0", vram_reserve_mib=3072)
        self.assertEqual([value(argv, flag) for flag in ("--mtp-depth", "--cpu-threads", "--chunk", "--expert-profile", "--kv", "--vram-reserve-gb")],
                         ["5", "16", "4096", "off", "q8_0", "3.0000"])
        profile = os.path.join(self.dir, "state", "runs", "a.eprof")
        self.assertEqual(value(args(expert_profile=profile), "--expert-profile"), profile)
        # the adapter's own configuration is what a start that names nothing gets
        other = helpers.nemochonk_adapter(self.dir, kv_type="bf16", cpu_threads=8, spec=2, extra_args=["--promote", "5", "--cpu-threads", "6"])
        argv = self.launch(other, model, {"kv": None, "spec": None})[1]["args"]
        self.assertEqual((value(argv, "--kv"), value(argv, "--mtp-depth"), value(argv, "--cpu-threads")), ("bf16", "2", "8"))
        self.assertEqual(argv[-4:], ["--promote", "5", "--cpu-threads", "6"])  # the config's extra arguments come last: the engine takes the last of a repeated option

    def test_the_configurations_depth_is_written_once_and_a_start_that_asks_for_one_gets_it(self):
        """`extra_args` come after the adapter's words and the engine takes the last of a repeated option: with `--mtp-depth 5` there, as the user's configuration has it, a start that asked
        for `spec` 1 was planned and recorded at 1 and drafted 5 (the arms `depth1` and `depth5` of overgear's knob ran one engine)."""
        model = nemochonk_model(self.models)

        def drafts(words, configured=3, **options):
            """(the depth that the configuration makes, the words of the drafts that the engine is started with, the others of `extra_args`)."""
            adapter = helpers.nemochonk_adapter(self.dir, spec=configured, extra_args=words)
            self.assertEqual(adapter.extra_args, words)  # what the configuration says, for the records that name it
            row = {**ROW, "spec": adapter.spec, **options}  # the matrix makes the row for the configuration's depth, and lays the start's option over it
            argv = self.launch(adapter, model, row)[1]["args"]
            first = argv.index("--mtp")
            end = first + (4 if argv[first + 1] == "1" else 2)
            self.assertEqual([argv.count(flag) for flag in ("--mtp", "--mtp-depth")], [1, int(argv[first + 1])])
            return adapter.spec, argv[first:end], argv[end:]

        owners = ["--elastic", "1", "--kv-init", "65536", "--expert-heat", "128", "--mtp-depth", "5", "--mtp-min-p", "0.7"]
        others = ["--elastic", "1", "--kv-init", "65536", "--expert-heat", "128", "--mtp-min-p", "0.7"]
        self.assertEqual(drafts(owners), (5, ["--mtp", "1", "--mtp-depth", "5"], others))  # over the configuration's `spec`, as it always was
        for asked in (1, 3, 5):
            self.assertEqual(drafts(owners, spec=asked), (5, ["--mtp", "1", "--mtp-depth", str(asked)], others))
        self.assertEqual(drafts(owners, spec=0), (5, ["--mtp", "0"], others))
        self.assertEqual(drafts(["--mtp", "0"]), (0, ["--mtp", "0"], []))
        self.assertEqual(drafts(["--mtp", "0"], spec=2), (0, ["--mtp", "1", "--mtp-depth", "2"], []))
        # what the engine makes of the words, the configuration's `spec` first: the last of a repeated option, a depth that no `--mtp 1` turns on is none
        self.assertEqual(drafts(["--mtp-depth", "4", "--mtp-depth", "2"])[0], 2)
        self.assertEqual(drafts(["--mtp-depth", "4"], configured=0)[0], 0)
        self.assertEqual(drafts(["--mtp", "1", "--mtp-depth", "4"], configured=0)[0], 4)
        self.assertEqual(drafts(["--mtp", "1"], configured=0)[0], 3)  # the engine's own default
        self.assertEqual(drafts(["--promote", "8"], configured=2), (2, ["--mtp", "1", "--mtp-depth", "2"], ["--promote", "8"]))
        for words in (["--mtp-depth", "6"], ["--mtp-depth", "-1"], ["--mtp-depth", "deep"], ["--promote", "8", "--mtp-depth"], ["--mtp", "yes"]):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, "strata_nemochonk .*from 0"):
                helpers.nemochonk_adapter(self.dir, extra_args=words)

    def test_the_draft_vocabulary_is_passed_only_with_drafts_and_a_list(self):
        """Patch 0003's `--draft-vocab FILE`: the ids the MTP drafts choose among. The matrix's row gives the path when a list exists for the model's tokenizer (and drafts are on); the adapter
        passes the flag when drafts are on and the row has a path, after the depth and before the configuration's own words."""
        model = nemochonk_model(self.models)
        listing = os.path.join(self.dir, "list.txt")
        with open(listing, "w", encoding="utf-8") as stream:
            stream.write("0\n1\n2\n")
        adapter = helpers.nemochonk_adapter(self.dir, extra_args=["--promote", "5"])
        argv = self.launch(adapter, model, {"draft_vocab": listing})[1]["args"]
        self.assertEqual(argv[argv.index("--mtp-depth"):], ["--mtp-depth", "3", "--draft-vocab", listing, "--promote", "5"])
        self.assertNotIn("--draft-vocab", self.launch(adapter, model)[1]["args"])  # no list for the tokenizer: the row says None, which App.start_plan drops
        self.assertNotIn("--draft-vocab", self.launch(adapter, model, {"draft_vocab": None})[1]["args"])
        for options in ({"spec": 0, "draft_vocab": listing},):  # no drafts: the flag would be a list for a head that is not used
            with self.subTest(options=options):
                argv = self.launch(adapter, model, options)[1]["args"]
                self.assertNotIn("--draft-vocab", argv)
                self.assertEqual(argv[-4:], ["--mtp", "0", "--promote", "5"])
        nothing = helpers.nemochonk_adapter(self.dir, spec=0)  # the configuration's own depth is none
        self.assertNotIn("--draft-vocab", self.launch(nothing, model, {"spec": None, "draft_vocab": listing})[1]["args"])

    def test_the_draft_vocabulary_is_the_rows_not_a_start_option(self):
        adapter = helpers.nemochonk_adapter(self.dir)
        with self.assertRaises(ValueError) as raised:
            adapter.check_options({"draft_vocab": "/lists/v.txt"})
        self.assertIn("unknown strata-nemochonk option 'draft_vocab'", str(raised.exception))

    def test_the_context_of_a_start_is_the_one_asked_for_never_the_engines_8192(self):
        adapter = helpers.nemochonk_adapter(self.dir)
        model = nemochonk_model(self.models)
        with self.assertRaises(ValueError) as raised:
            adapter.build_launch(model, {key: value for key, value in ROW.items() if key != "max_context"}, 18200)
        self.assertIn("max_context", str(raised.exception))
        with self.assertRaises(ValueError):
            adapter.engine_args(model, {**ROW, "max_context": 0})
        self.assertEqual(adapter.check_options({"max_context": 65536}), {"max_context": 65536})
        for bad in (0, -1, True, "big"):
            with self.assertRaises(ValueError, msg=bad):
                adapter.check_options({"max_context": bad})

    def test_check_options(self):
        adapter = helpers.nemochonk_adapter(self.dir)
        self.assertEqual(adapter.check_options({"spec": 0, "cpu_threads": 8, "chunk": 512, "expert_profile": "off", "max_context": 4096}),
                         {"spec": 0, "cpu_threads": 8, "chunk": 512, "expert_profile": "off", "max_context": 4096})
        inside = os.path.join(self.dir, "state", "nemochonk", "b.eprof")
        self.assertEqual(adapter.check_options({"expert_profile": inside}), {"expert_profile": inside})
        state = os.path.join(self.dir, "state")
        for options, text in (({"spec": 6}, "from 0"), ({"spec": -1}, "whole number"), ({"cpu_threads": 0}, ">= 1"), ({"chunk": 0}, ">= 1"),
                              ({"expert_profile": "auto"}, "'off' or an absolute path under the launcher's state directory"), ({"expert_profile": "relative.eprof"}, "absolute"),
                              ({"expert_profile": "/a/b.eprof"}, "under the launcher's state directory"),  # beside no model of the state directory: the engine would write there
                              ({"expert_profile": os.path.join(self.models, "m.eprof")}, "under the launcher's state directory"),  # beside the model: `models/`
                              ({"expert_profile": state}, "under the launcher's state directory"), ({"expert_profile": os.path.join(state, "..", "m.eprof")}, "under the launcher's state directory"),
                              ({"expert_profile": 3}, "string"), ({"elastic": True}, "unknown strata-nemochonk option 'elastic'"),
                              ({"kv": "q4_0"}, "unknown"), ({"drafter": "dflash2"}, "unknown"), ({"gpu": 1}, "unknown")):
            with self.subTest(options=options):
                with self.assertRaises(ValueError) as raised:
                    adapter.check_options(options)
                self.assertIn(text, str(raised.exception))

    def test_the_options_that_change_the_card_are_planned_again(self):
        adapter = helpers.nemochonk_adapter(self.dir)
        self.assertEqual(adapter.plan_request({"spec": 0, "chunk": 2048, "cpu_threads": 8, "expert_profile": "off", "max_context": 4096}),
                         {"spec": 0, "chunk": 2048})
        self.assertEqual(adapter.plan_request({"cpu_threads": 8}), {})

    def test_constructor_checks(self):
        for kwargs in ({"kv_type": "f16"}, {"cpu_threads": 0}, {"cpu_threads": True}, {"spec": 6}, {"spec": -1}, {"spec": True}, {"env": {"A": 1}}, {"env": {1: "a"}}, {"sampling": {"temperature": -1}},
                       {"sampling": {"temperature": True}}, {"sampling": {"temperature": "1"}}, {"sampling": {"temperature": float("nan")}}, {"sampling": {"top_p": 0}}, {"sampling": {"min_p": 1.5}},
                       {"sampling": {"top_k": 0}}, {"sampling": {"top_k": 2.5}}, {"sampling": {"seed": 7}}):  # the server does not start with such a value, and one seed for all requests is refused here
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    helpers.nemochonk_adapter(self.dir, **kwargs)
        self.assertEqual(helpers.nemochonk_adapter(self.dir, spec=0).spec, 0)

    def test_the_sampling_of_a_request_that_names_none_is_a_block_of_the_run_config(self):
        model = nemochonk_model(self.models)
        card = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
        _, run = self.launch(helpers.nemochonk_adapter(self.dir, sampling=card), model)
        self.assertEqual(run["sampling"], card)
        _, plain = self.launch(helpers.nemochonk_adapter(self.dir), model)
        self.assertNotIn("sampling", plain)  # greedy, the server's own way for this architecture
        self.assertEqual({key: value for key, value in run.items() if key != "sampling"}, plain)

    def test_environment(self):
        model = nemochonk_model(self.models)
        spec, run = self.launch(helpers.nemochonk_adapter(self.dir, env={"STRATA_NC_CUDA_GRAPH": "1", "STRATA_X": None}), model)
        self.assertEqual(run["env"], {"STRATA_NC_CUDA_GRAPH": "1"})  # a null is left out of the run config...
        self.assertNotIn("STRATA_X", spec.env)  # ... and out of the server's own environment, which the engine inherits
        self.assertEqual(spec.env_set, {"STRATA_NC_CUDA_GRAPH": "1", "STRATA_X": None})  # the launch record keeps what the config set
        with mock.patch.dict(os.environ, {"STRATA_X": "1"}):
            spec, _ = self.launch(helpers.nemochonk_adapter(self.dir, env={"STRATA_X": None}), model)
        self.assertNotIn("STRATA_X", spec.env)

    def test_is_built_needs_the_binary_the_python_and_the_checkout(self):
        adapter = helpers.nemochonk_adapter(self.dir)
        self.assertTrue(adapter.is_built())
        os.remove(os.path.join(adapter.root, "terminal", "serve", "server.py"))
        self.assertFalse(adapter.is_built())
        open(os.path.join(adapter.root, "terminal", "serve", "server.py"), "w").close()
        os.chmod(adapter.exe, 0o644)
        self.assertFalse(adapter.is_built())
        os.chmod(adapter.exe, 0o755)
        os.remove(adapter.python)
        self.assertFalse(adapter.is_built())

    def test_the_start_drops_the_page_cache_of_every_shard_and_is_watched_while_it_loads(self):
        adapter = helpers.nemochonk_adapter(self.dir)
        model = nemochonk_model(self.models)
        spec, _ = self.launch(adapter, model)
        self.assertEqual(spec.drop_cache, model["descriptor"]["files"])
        self.assertEqual((spec.memory_guard.min_available_mib, spec.memory_guard.max_swap_growth_mib, spec.memory_guard.interval_s), (2560, 2048, 2.0))
        self.assertEqual(adapter.describe()["cpu_threads"], 12)


class ReviewConditionsTest(Case):
    """The security review of the Python server (scripts/strata-nemochonk-patches/README.md): what the run config and the argv may hold."""

    def setUp(self):
        super().setUp()
        self.adapter = helpers.nemochonk_adapter(self.dir)
        self.model = nemochonk_model(self.models)

    def test_the_run_config_names_the_engine_the_card_and_the_loopback_and_holds_no_other_section(self):
        for options in ({}, {"spec": 0}, {"expert_profile": "off"}, {"gpu": 1, "max_context": 4096}):
            with self.subTest(options=options):
                _, run = self.launch(self.adapter, self.model, options)
                self.assertTrue(os.path.isabs(run["exe"]))
                self.assertEqual(os.path.basename(run["exe"]), "strata-nemochonk")  # no `component:` reference, and a name the server does not take for `strata`
                self.assertFalse(run["exe"].startswith("component:"))
                self.assertEqual((run["arch"], run["backend"], run["host"]), ("nemochonk", "hip", "127.0.0.1"))
                self.assertIs(type(run["gpu"]), int)  # without it the server rewrites the config at its start and runs a probe program
                self.assertEqual(run["gpu"], options.get("gpu", 0))
                for key in ("vision", "images", "mcp_servers", "before_load", "drafting", "dflash2", "user_args", "slot_save_path"):
                    self.assertNotIn(key, run, key)

    def test_always_offline_and_never_a_session_directory_or_a_projector(self):
        for options in ({}, {"spec": 0}, {"expert_profile": "off", "chunk": 256}):
            spec, run = self.launch(self.adapter, self.model, options)
            self.assertIn("--offline", spec.argv)
            self.assertIn("--no-api-key", spec.argv)
            self.assertEqual(spec.argv[spec.argv.index("--host") + 1], "127.0.0.1")
            for forbidden in ("--slot-save-path", "--mmproj", "--mmproj-dir", "--image"):
                self.assertNotIn(forbidden, spec.argv)
                self.assertNotIn(forbidden, run["args"])
        # nor does an option put one there: the options are a closed list
        for option in ("slot_save_path", "mmproj", "offline", "image"):
            with self.assertRaises(ValueError):
                self.adapter.check_options({option: "x"})

    def test_the_tokenizer_is_under_the_state_directory_not_beside_the_model(self):
        _, run = self.launch(self.adapter, self.model)
        state, models = os.path.join(self.dir, "state"), os.path.dirname(self.model["path"])
        self.assertEqual(os.path.commonpath([run["tokenizer"], state]), state)
        self.assertNotEqual(os.path.commonpath([run["tokenizer"], models]), models)
        self.assertEqual(os.path.dirname(run["log"]), os.path.join(state, "logs"))

    def test_the_expert_profile_is_off_or_a_file_in_the_state_directory_that_the_start_names(self):
        def profile(**options):
            args = self.launch(self.adapter, self.model, self.adapter.check_options(options))[1]["args"]
            return args[args.index("--expert-profile") + 1]

        for options in ({}, {"spec": 0}, {"max_context": 4096}, {"expert_profile": "off"}):
            self.assertEqual(profile(**options), "off")  # said, never left out: the engine's own default, `auto`, writes a file beside the model
        self.assertFalse(os.path.exists(os.path.join(self.dir, "state")))  # a start that keeps none leaves nothing behind
        named = os.path.join(self.dir, "state", "profiles", "nano.eprof")
        self.assertEqual(profile(expert_profile=named), named)
        self.assertTrue(os.path.isdir(os.path.dirname(named)))  # the engine writes the file when it stops, and says nothing when its folder is not there: no start had ever read one
        self.assertFalse(os.path.exists(named))
        with self.assertRaises(ValueError):
            self.adapter.check_options({"expert_profile": "auto"})

    def test_the_configurations_extra_args_may_not_undo_a_condition_of_the_review(self):
        """The finding of 2026-12-19 (review-control I5): `extra_args` come after the adapter's own words and the engine takes the last of a repeated option, so an `--expert-profile auto`
        (a file beside the model), a projector, a port of the engine's own, a dump or a one-shot mode would have undone a condition. The constructor refuses them, in either spelling."""
        flags = ("--expert-profile", "--mmproj", "--image", "--slot-save-path", "--port", "--host", "--served-model-name", "--serve", "--dump-taps", "--dump-all", "--dump-list", "--force", "--ids", "--chat", "--prompt", "--system",
                 "--gen", "--bench", "--pp", "--tg", "--repeats", "--info", "--help", "-h", "--version", "--model", "--mtp-dir", "--mtp-gguf")
        for flag in flags:
            for words in ([flag, "x"], ["%s=x" % flag] if flag.startswith("--") else [flag]):
                with self.subTest(words=words), self.assertRaises(ValueError) as raised:
                    helpers.nemochonk_adapter(self.dir, extra_args=["--promote", "5", *words])
                self.assertIn("extra_args: %s is refused" % words[0], str(raised.exception))
        self.assertEqual(set(nc.REFUSED_FLAGS), set(flags))  # a flag added to the table is added here
        kept = helpers.nemochonk_adapter(self.dir, extra_args=["--promote", "5", "--cpu-threads", "6", "--overlap", "0", "--cuda-graph", "1"]).extra_args  # tuning is the user's
        self.assertEqual(kept, ["--promote", "5", "--cpu-threads", "6", "--overlap", "0", "--cuda-graph", "1"])
        self.assertIsNone(nc.refused_flag("--promote"))
        self.assertIn("projector", nc.refused_flag("--mmproj=/x.gguf"))
        path = os.path.join(self.dir, "config.json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump({"strata_nemochonk": {"extra_args": ["--expert-profile", "auto"]}}, stream)
        with self.assertRaisesRegex(ValueError, "extra_args: --expert-profile is refused"):
            engines.from_config(config.load(env={}, file_path=path))  # the launcher does not start with a configuration that undoes a condition

    def test_the_variables_that_the_review_of_the_newer_head_forbids_never_reach_the_engine(self):
        """The review of the fork's head 0f163593 (README, conditions 8 and 9): the engine inherits the launcher's whole environment, so `STRATA_NC_PIN_COLD` (it page-locks 46 GiB of the
        machine's 59.9 GiB) and `STRATA_NC_COLD_STAGE_MIB` (up to 25 GiB of pinned RAM) are taken out of what it inherits, whoever set them, and the configuration's `env` may not set them
        (it would win over the adapter's own table) nor `STRATA_PCIE_COLD_PREFILL` to anything but 0."""
        inherited = {"STRATA_NC_PIN_COLD": "1", "STRATA_NC_COLD_STAGE_MIB": "4096", "STRATA_PCIE_COLD_PREFILL": "0", "STRATA_X": "kept"}
        with mock.patch.dict(os.environ, inherited):
            spec, run = self.launch(self.adapter, self.model)
        self.assertNotIn("STRATA_NC_PIN_COLD", spec.env)
        self.assertNotIn("STRATA_NC_COLD_STAGE_MIB", spec.env)
        self.assertEqual((spec.env["STRATA_PCIE_COLD_PREFILL"], spec.env["STRATA_X"]), ("0", "kept"))  # what is not forbidden is inherited as before
        self.assertEqual((run["env"], spec.env_set), ({}, {}))  # the launch record (the arms' comparison) and the run config are what they were
        for name in ("STRATA_NC_PIN_COLD", "STRATA_NC_COLD_STAGE_MIB", "STRATA_PCIE_COLD_PREFILL"):
            for value in ("1", "0" if name != "STRATA_PCIE_COLD_PREFILL" else "2", ""):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError) as raised:
                    helpers.nemochonk_adapter(self.dir, env={name: value})
                self.assertIn("strata_nemochonk env: %s is refused" % name, str(raised.exception))
                self.assertIn("README", str(raised.exception))
        self.assertEqual(helpers.nemochonk_adapter(self.dir, env={"STRATA_PCIE_COLD_PREFILL": "0"}).engine_env(), {"STRATA_PCIE_COLD_PREFILL": "0"})
        self.assertEqual(helpers.nemochonk_adapter(self.dir, env={"STRATA_NC_PIN_COLD": None}).engine_env(), {})  # a null removes: no setting
        self.assertEqual(set(nc.REFUSED_ENV), {"STRATA_NC_PIN_COLD", "STRATA_NC_COLD_STAGE_MIB", "STRATA_PCIE_COLD_PREFILL"})
        path = os.path.join(self.dir, "config.json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump({"strata_nemochonk": {"env": {"STRATA_NC_PIN_COLD": "1"}}}, stream)
        with self.assertRaisesRegex(ValueError, "env: STRATA_NC_PIN_COLD is refused"):
            engines.from_config(config.load(env={}, file_path=path))  # the launcher does not start with a configuration that undoes a condition

    def test_the_python_environment_is_the_one_of_strata_q4_and_the_build_script_makes_none(self):
        loaded = config.load(env={}, file_path=os.path.join(self.dir, "none.json"))
        self.assertEqual(loaded["strata_nemochonk"]["python"], loaded["strata_q4"]["python"])
        with open(os.path.join(REPO, "scripts", "build-strata-nemochonk.sh"), encoding="utf-8") as stream:
            code = [line for line in stream.read().splitlines() if not line.lstrip().startswith("#")]
        self.assertFalse([line for line in code if "venv" in line or "pip install" in line])

    def test_no_picture_is_read_as_a_file(self):
        """The server answers 400 to a request with pictures when no projector was given; the launcher gives none (README, condition 2)."""
        self.assertNotIn("mmproj", json.dumps(self.launch(self.adapter, self.model)[1]))


class ReadinessTest(Case):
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

    def test_ready_when_the_server_says_loaded(self):
        adapter = helpers.nemochonk_adapter(self.dir)
        port = self.start("strata", "--fake-load-s", "1.5")
        time.sleep(0.3)
        self.assertFalse(adapter.is_ready(port))
        self.assertTrue(helpers.wait_until(lambda: adapter.is_ready(port), 10))

    def test_the_health_body_must_be_upstreams(self):
        port = self.start("llama")
        self.assertTrue(helpers.wait_until(lambda: helpers.llama_adapter(self.dir).is_ready(port), 10))
        self.assertFalse(helpers.nemochonk_adapter(self.dir).is_ready(port))


class ConfigurationTest(Case):
    def test_defaults(self):
        loaded = config.load(env={}, file_path=os.path.join(self.dir, "none.json"))
        nc_config = loaded["strata_nemochonk"]
        cache = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "firemine")
        self.assertEqual(nc_config["root"], os.path.join(cache, "strata-nemochonk"))  # its own checkout, not strata's or strata-q4's
        self.assertNotIn(nc_config["root"], (loaded["strata"]["root"], loaded["strata_q4"]["root"]))
        self.assertEqual(nc_config["exe"], os.path.join(config.REPO_ROOT, "build-strata-nemochonk", "strata-nemochonk"))
        self.assertEqual({k: nc_config[k] for k in ("kv_type", "cpu_threads", "spec", "sampling", "extra_args", "env", "port_base")},
                         {"kv_type": "q4_0", "cpu_threads": 12, "spec": 3, "sampling": {}, "extra_args": [], "env": {}, "port_base": 18190})
        ports = [section["port_base"] for section in (loaded["strata"], loaded["strata_inkling"], loaded["comfyui"], loaded["sdcpp"], loaded["strata_q4"], nc_config,
                                                       *loaded["llama"].values())]
        self.assertEqual(len(set(ports)), len(ports))  # one port base for each engine
        adapter = engines.from_config(loaded)["strata-nemochonk"]
        self.assertEqual((adapter.kv_type, adapter.cpu_threads, adapter.spec, adapter.port_base), ("q4_0", 12, 3, 18190))

    def test_environment_and_file(self):
        path = os.path.join(self.dir, "config.json")
        with open(path, "w") as stream:
            json.dump({"strata_nemochonk": {"spec": 5, "cpu_threads": 8, "kv_type": "q8_0", "sampling": {"temperature": 1.0}, "extra_args": ["--promote", "5"], "env": {"STRATA_X": "1"}}}, stream)
        loaded = config.load(env={"FIREMINE_STRATA_NEMOCHONK_EXE": "/e/strata-nemochonk", "FIREMINE_STRATA_NEMOCHONK_PYTHON": "/e/python",
                                  "FIREMINE_STRATA_NEMOCHONK_ROOT": "/e/checkout"}, file_path=path)
        adapter = engines.from_config(loaded)["strata-nemochonk"]
        self.assertEqual((adapter.exe, adapter.python, adapter.root, adapter.spec, adapter.cpu_threads, adapter.kv_type, adapter.sampling, adapter.extra_args, adapter.env),
                         ("/e/strata-nemochonk", "/e/python", "/e/checkout", 5, 8, "q8_0", {"temperature": 1.0}, ["--promote", "5"], {"STRATA_X": "1"}))
        self.assertNotIn("strata-nemochonk", engines.from_config({k: v for k, v in loaded.items() if k != "strata_nemochonk"}))


class LauncherTest(Case):
    """The Control Center's start of a Mistral 5 Nano file on the fake engine: the decision it takes, the options it passes, the start it refuses."""

    def setUp(self):
        super().setUp()
        self.cfg = config.load({"data_dir": os.path.join(self.dir, "data"), "state_dir": os.path.join(self.dir, "state"), "port": 0},
                               env={}, file_path=os.path.join(self.dir, "none.json"))
        self.supervisor = supervisor.Supervisor(self.cfg["state_dir"], helpers.patient(20), 2, 0.05)
        self.adapter = helpers.nemochonk_adapter(self.dir, "--fake-chunk-delay-s", "0.01")
        self.second = helpers.llama_adapter(self.dir, flavour="llama-next-vulkan")
        self.hardware = fixtures.fake_hardware(vram_mib=24560, ram_available_mib=56 * 1024)
        self.app = httpd.App(self.cfg, registry.Registry(self.cfg["data_dir"]), benchdb.BenchDB(self.cfg["data_dir"]), self.supervisor,
                             {"strata-nemochonk": self.adapter, "llama-next-vulkan": self.second}, lambda: self.hardware)
        self.second.architectures = lambda: frozenset({"llama", "nemochonk"})
        self.entry = self.app.register(nemochonk_model(self.models)["path"], {})

    def tearDown(self):
        self.supervisor.shutdown()
        super().tearDown()

    def run_file(self):
        with open(self.adapter.config_path(self.entry["id"])) as stream:
            return json.load(stream)

    def test_the_decision_prefers_the_engine_by_estimate_and_a_start_passes_the_rows_choices(self):
        self.assertEqual(self.entry["decision"]["choice"], "strata-nemochonk")
        self.assertEqual(self.entry["decision"]["basis"], "estimate")
        self.assertTrue(self.app.builds()["strata-nemochonk"])  # /api/status lists it
        status = self.app.start_engine(self.entry["id"], None, {})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
        self.assertEqual(self.supervisor.status()["engine"], "strata-nemochonk")
        args = self.run_file()["args"]
        self.assertEqual([args[args.index(flag) + 1] for flag in ("--ctx", "--kv", "--chunk", "--vram-reserve-gb", "--mtp-depth", "--cpu-threads")],
                         ["1048576", "q4_0", "2048", "0.3750", "3", "12"])
        self.assertEqual(status["argv"][1], self.adapter.server)
        self.assertEqual(self.app._launches[self.entry["id"]]["options"]["max_context"], 1048576)

    def test_a_context_and_the_options_that_change_the_card_are_decided_again(self):
        with mock.patch.object(self.app, "decide", wraps=self.app.decide) as decide:
            self.app.start_engine(self.entry["id"], "strata-nemochonk", {"max_context": 262144, "spec": 0, "chunk": 2048})
        self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)))
        self.assertEqual([call.args[2:] for call in decide.call_args_list], [(), (262144, None, {"spec": 0, "chunk": 2048})])
        args = self.run_file()["args"]
        self.assertEqual((args[args.index("--ctx") + 1], args[args.index("--chunk") + 1], args[-2:]), ("262144", "2048", ["--mtp", "0"]))
        launched = self.app._launches[self.entry["id"]]["options"]
        self.assertEqual((launched["max_context"], launched["spec"], launched["chunk"]), (262144, 0, 2048))

    def test_the_depth_a_start_asks_for_is_the_one_that_runs_whatever_the_configuration_holds(self):
        adapter = helpers.nemochonk_adapter(self.dir, "--fake-chunk-delay-s", "0.01", spec=3, extra_args=["--expert-heat", "128", "--mtp-depth", "5"])
        self.app.adapters["strata-nemochonk"] = adapter
        for options, depth in (({}, "5"), ({"spec": 1}, "1"), ({"spec": 3}, "3")):
            with self.subTest(options=options):
                self.app.start_engine(self.entry["id"], "strata-nemochonk", options)
                self.assertTrue(self.supervisor.wait_for(("ready",), helpers.patient(20)), self.supervisor.status())
                args = self.run_file()["args"]
                self.assertEqual([args[index + 1] for index, word in enumerate(args) if word == "--mtp-depth"], [depth])
                self.assertEqual(self.app._launches[self.entry["id"]]["options"]["spec"], int(depth))  # what is planned and recorded is what runs
                self.supervisor.stop(wait=True)

    def test_a_start_that_leaves_less_ram_than_the_floor_is_refused_before_the_engine_is_started(self):
        held = 29 * (classify.classify(self.entry["path"])["bytes"]["experts_by_layer"][3]) + (1 << 29)  # the experts of the file and the engine's own 0.5 GiB
        self.hardware = fixtures.fake_hardware(vram_mib=24560, ram_available_mib=int(held / (1 << 20)) + 4096)  # under the 5 GiB that must stay free
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(self.entry["id"], "strata-nemochonk", {})
        self.assertEqual((raised.exception.status, raised.exception.code), (400, "engine_not_runnable"))
        self.assertIn("at least 5 GiB must be left", raised.exception.message)
        self.assertEqual(self.supervisor.status()["state"], "stopped")  # nothing was launched
        self.assertFalse(os.path.exists(self.adapter.config_path(self.entry["id"])))

    def test_a_card_too_small_for_the_engines_buffers_is_not_runnable(self):
        self.hardware = fixtures.fake_hardware(vram_mib=1024, ram_available_mib=56 * 1024)  # the workspace, the HIP runtime's, the reserve and the buffers of a chunk of 2048 alone are 1.6 GiB
        with self.assertRaises(httpd.ApiError) as raised:
            self.app.start_engine(self.entry["id"], "strata-nemochonk", {})
        self.assertEqual(raised.exception.code, "engine_not_runnable")

    def test_the_options_the_engine_refuses_never_reach_it(self):
        for options in ({"expert_profile": "auto"}, {"expert_profile": os.path.join(self.models, "m.eprof")}, {"spec": 9}, {"elastic": True}):
            with self.assertRaises(httpd.ApiError) as raised:
                self.app.start_engine(self.entry["id"], "strata-nemochonk", options)
            self.assertEqual((raised.exception.status, raised.exception.code), (400, "bad_options"))
        self.assertEqual(self.supervisor.status()["state"], "stopped")

    def test_without_a_build_the_second_engine_is_what_runs(self):
        os.chmod(self.adapter.exe, 0o644)  # not built
        decision = self.app.decide(classify.classify(self.entry["path"]), self.hardware)
        self.assertEqual(decision["choice"], "llama-next-vulkan")
        self.assertIn("engine_not_built", [w["code"] for w in decision["engines"]["strata-nemochonk"]["warnings"]])


if __name__ == "__main__":
    unittest.main()
