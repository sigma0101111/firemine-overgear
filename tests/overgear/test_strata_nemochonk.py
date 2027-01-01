"""overgear and strata-nemochonk (Strata's NemoChonk engine for Mistral 5 Nano): its family (checkout, pin, build script, patches), its scout table, its variants
(whose identity covers the executable and the tree of the Python server), its arms, the reading of its log, its knob catalog and the refusal to bump a pin that must be
read first. The launcher side is in tests/launcher/test_strata_nemochonk.py."""
import json
import os
import tempfile
import unittest
from unittest import mock

from firemine import config as config_module
from firemine.engines import StrataNemochonkAdapter, from_config
from overgear import adaptercheck, adopt, arms, bumpfile, changes, knobs, logs, paths, scout, trees, variants
from tests.launcher import helpers as launcher_helpers

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENGINE = "strata-nemochonk"
# The line the engine prints when it has loaded (the real one, run-bench1/bench-c-ctx1m-q4-mtp.log of 2026-12-18), with and without its drafts.
LOADED = ("[nc] Loaded in 113.52s | CPU=12 thr (mxfp4=avx2-fma, sk=avx2) | FP8=0 KQ_lin=413 KQ_exp=0 SK=0 | P2P=0 | overlap=1 | promote=3 | MTP=%d | eprof=0 | kv=q4_0 | chunk=1024")
# The line of upstream's Python server for a finished request (serve/server.py:7237 of 8014537d), which is all a log says of a request on this route.
DONE = "[strata] done: %d tokens in %d s (%s tok/s) (stop, cancel=False), expert cache 82.2%% hit"


class FamilyTest(unittest.TestCase):
    def test_the_family_has_its_checkout_pin_build_script_and_patches(self):
        family = trees.FAMILIES[ENGINE]
        self.assertEqual((os.path.basename(family.checkout), os.path.basename(family.build_script), os.path.basename(family.patch_dir)),
                         ("strata-nemochonk", "build-strata-nemochonk.sh", "strata-nemochonk-patches"))
        with open(family.build_script, encoding="utf-8") as stream:
            text = stream.read()
        self.assertEqual(trees.pin(ENGINE), "8014537d4ceeda9f06fedb428be67d1ced922117")
        self.assertEqual(trees.upstream(ENGINE), "https://github.com/RubenTorney/Strata.git")
        self.assertIn("PIN=" + trees.pin(ENGINE), text)
        self.assertTrue(os.path.isdir(family.patch_dir))
        self.assertIsNone(family.mirror)  # its own upstream: no other family shares it

    def test_scout_runs_the_family_and_its_table_is_read(self):
        self.assertEqual(scout.engine_family(ENGINE), ENGINE)
        self.assertIsNone(scout.flavour_of(ENGINE, "a code job"))
        table = scout.table(ENGINE)
        self.assertEqual(table["branch"], "feat/nemochonk-nano-95b")
        self.assertIn("engine/src/nemochonk/**", table["paths"])
        self.assertIn("terminal/serve/**", table["paths"])
        self.assertIn("unit", [check["name"] for check in table["checks"]])

    def test_a_pin_is_not_bumped_it_is_read_first(self):
        with self.assertRaises(bumpfile.BumpError) as raised:
            bumpfile._check_arguments(ENGINE, None, None)
        self.assertIn("static review", str(raised.exception))
        self.assertIn("scripts/strata-nemochonk-patches/README.md", str(raised.exception))
        self.assertNotIn(ENGINE, bumpfile.TAG_PATTERNS)

    def test_the_adapter_check_knows_its_run_configurations(self):
        self.assertIn(ENGINE, adaptercheck.FAMILIES)
        self.assertEqual(adaptercheck.FAMILY_ENGINES[ENGINE], (ENGINE,))
        # `strata-nemochonk-<id>.json` is this engine's, not strata's: the longest name wins
        self.assertEqual(next(each for each in adaptercheck._ENGINE_PREFIXES if "strata-nemochonk-m1.json".startswith(each + "-")), ENGINE)


class LogTest(unittest.TestCase):
    def test_the_requests_are_the_servers_done_lines_and_no_pause_of_the_driver_is_counted(self):
        text = "\n".join([LOADED % 1, DONE % (217, 3, "73.3"), "noise", DONE % (80, 1, "86.1")])
        self.assertEqual(logs.parse(ENGINE, text), {"requests": 2, "eval_tokens": 297, "eval_tok_s": 79.7, "windows": 0})
        self.assertFalse(logs.counts_kfd_pauses(ENGINE))  # the engine prints no such line: a 0 would be a figure nobody measured
        self.assertFalse(logs.counts_kfd_pauses("strata-inkling"))  # nor does Inkling's engine: the line of a pause is the `strata` program's
        self.assertTrue(logs.counts_kfd_pauses("strata-q4"))
        self.assertEqual(logs.family(ENGINE), "strata")
        self.assertEqual(logs.parse(ENGINE, ""), {"requests": 0, "windows": 0})

    def test_a_request_that_failed_has_no_rate_and_a_line_of_another_engine_is_not_read(self):
        found = logs.parse(ENGINE, "strata serve: prompt 66 tokens = 61 reused + 5 read in 536 ms (9.3 tok/s), 256 generated in 3710 ms (69.0 tok/s)\n")
        self.assertEqual(found["requests"], 0)  # strata's engine line: the engine of this log prints none

    def test_the_drafter_started_when_the_load_line_says_so(self):
        self.assertIs(logs.drafter(ENGINE, LOADED % 1), True)
        self.assertIs(logs.drafter(ENGINE, LOADED % 0), False)
        self.assertIsNone(logs.drafter(ENGINE, "[nc] Loading Mistral 5 NemoChonk [native GGUF] ...\n"))
        # the start with `--mtp 0` names the option too: that is not a drafter on (the argument line of the other engines)
        self.assertIs(logs.drafter(ENGINE, "engine started: strata-nemochonk --model m --mtp 0\n" + LOADED % 0), False)


class VariantTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.tree = os.path.join(self.dir, "tree")
        for name in ("terminal/serve/server.py", "terminal/serve/nemochonk_dialect.py", "terminal/tools/nemochonk_tokenizer.py", "engine/src/nemochonk/nc_main.cpp"):
            path = os.path.join(self.tree, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("# %s\n" % name)
        self.exe = os.path.join(self.dir, "build", "strata-nemochonk")
        os.makedirs(os.path.dirname(self.exe))
        with open(self.exe, "w", encoding="utf-8") as stream:
            stream.write("an engine\n")
        self.binaries = {"exe": self.exe, "server": os.path.join(self.tree, variants.STRATA_SERVER)}

    def test_the_binaries_of_a_build_are_the_executable_and_the_trees_server(self):
        tree = {"dest": self.tree}
        self.assertEqual(variants._binaries(ENGINE, os.path.join(self.dir, "v"), True, tree),
                         {"exe": os.path.join(self.dir, "v", "build", "strata-nemochonk"), "server": self.binaries["server"]})
        self.assertEqual(variants._binaries("strata-q4", os.path.join(self.dir, "v"), True, tree),
                         {"exe": os.path.join(self.dir, "v", "build", "strata"), "server": os.path.join(self.tree, variants.STRATA_SERVER)})  # a Strata variant names its server too

    def test_the_identity_covers_the_executable_and_every_file_of_the_servers_tree(self):
        base = variants.identity(ENGINE, self.binaries)
        self.assertEqual(base, variants.identity(ENGINE, self.binaries))
        with open(self.exe, "a", encoding="utf-8") as stream:
            stream.write("another build\n")
        self.assertNotEqual(variants.identity(ENGINE, self.binaries), base)
        with open(self.exe, "w", encoding="utf-8") as stream:
            stream.write("an engine\n")
        self.assertEqual(variants.identity(ENGINE, self.binaries), base)
        for name in ("terminal/serve/nemochonk_dialect.py", "terminal/tools/nemochonk_tokenizer.py"):  # not only server.py: the dialect and the tokenizer tool are run too
            with self.subTest(name=name):
                path = os.path.join(self.tree, name)
                with open(path, "a", encoding="utf-8") as stream:
                    stream.write("changed\n")
                self.assertNotEqual(variants.identity(ENGINE, self.binaries), base)
                with open(path, "w", encoding="utf-8") as stream:
                    stream.write("# %s\n" % name)
        new = os.path.join(self.tree, "terminal", "serve", "added.py")
        with open(new, "w", encoding="utf-8") as stream:
            stream.write("x = 1\n")
        self.assertNotEqual(variants.identity(ENGINE, self.binaries), base)  # a file the tree gained is another server
        os.remove(new)
        os.makedirs(os.path.join(self.tree, "terminal", "serve", "__pycache__"))
        with open(os.path.join(self.tree, "terminal", "serve", "__pycache__", "server.cpython-314.pyc"), "wb") as stream:
            stream.write(b"bytecode")
        self.assertEqual(variants.identity(ENGINE, self.binaries), base)  # bytecode is made by running it, not part of the tree
        with open(os.path.join(self.tree, "engine", "src", "nemochonk", "nc_main.cpp"), "a", encoding="utf-8") as stream:
            stream.write("// the engine's sources are in the executable\n")
        self.assertEqual(variants.identity(ENGINE, self.binaries), base)
        for missing in ({"exe": self.exe}, {"server": self.binaries["server"]}):
            with self.assertRaises(variants.VariantError):
                variants.identity(ENGINE, missing)

    def test_the_pinned_engine_has_the_same_kind_of_identity_so_that_an_arms_record_names_both(self):
        adapter = launcher_helpers.nemochonk_adapter(self.dir)
        record = arms._binary_sha256(adapter)
        self.assertEqual(record, variants.identity(ENGINE, {"exe": adapter.exe, "server": adapter.server}))
        with open(adapter.server, "a", encoding="utf-8") as stream:
            stream.write("# the pinned server changed\n")
        self.assertNotEqual(arms._binary_sha256(adapter), record)
        os.remove(adapter.exe)
        self.assertIsNone(arms._binary_sha256(adapter))  # an executable that is not a file has no identity


class ArmTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = self.tmp.name

    def spec(self, **overrides) -> arms.ArmSpec:
        fields = dict(name="a1", model_id="m1", engine=ENGINE, options={"max_context": 65536}, extra_argv=[], env={}, workloads=["w2"])
        fields.update(overrides)
        return arms.ArmSpec(**fields)

    def test_an_arm_may_patch_the_keys_its_adapter_reads_and_no_other(self):
        for patch in ({"cpu_threads": 16}, {"kv_type": "q8_0"}, {"extra_args": ["--promote", "0"]}, {"env": {"STRATA_NC_CUDA_GRAPH": "1"}}):
            with self.subTest(patch=patch):
                section = arms._engine_patch(self.spec(config_patch={"strata_nemochonk": patch}))
                self.assertEqual(section, patch)
        for key in ("exe", "python", "root", "port_base", "gpu"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(arms.ArmError, "strata_nemochonk.%s' is refused" % key):
                    arms._engine_patch(self.spec(config_patch={"strata_nemochonk": {key: "x"}}))
        with self.assertRaisesRegex(arms.ArmError, "another engine"):
            arms._engine_patch(self.spec(config_patch={"strata_q4": {"spec": 4}}))
        self.assertEqual(arms.config_path(ENGINE), ("strata_nemochonk",))
        self.assertEqual(arms.patched_kv_type(ENGINE, {"strata_nemochonk": {"kv_type": "bf16"}}), "bf16")

    def test_the_depth_of_the_drafts_is_a_start_option_of_an_arm_and_no_key_of_its_patch(self):
        """The configuration's `extra_args` hold the depth (`--mtp-depth 5` in the user's), which wins over the section's key `spec`: an arm whose patch said `spec` 1 was planned at 5 and drafted
        5, the engine of its base, and a series would have found that a depth of 1 makes no difference. The start option is the depth that runs."""
        patch = {"strata_nemochonk": {"spec": 1}}
        with self.assertRaisesRegex(arms.ArmError, r"^arm 'a1': config_patch key 'strata_nemochonk\.spec' is refused: the depth of the drafts is the start option `spec`, in `options`: "
                                                   r"a `--mtp-depth` among the configured extra_args wins over this key"):
            arms.check_spec(self.spec(config_patch=patch))
        configured = {"strata_nemochonk": {"extra_args": ["--mtp-depth", "5"]}}
        model, context = {"id": "m1", "descriptor": {"path": "/m/a.gguf"}}, {"max_context": 65536}
        config = config_module.load({"data_dir": os.path.join(self.work, "data"), "state_dir": os.path.join(self.work, "state")}, env={}, file_path=os.path.join(self.work, "none.json"))
        adapter = from_config(arms.patch_config(arms.patch_config(config, configured), patch))[ENGINE]  # what the refused arm would have started
        self.assertEqual(changes.start_flags(["strata", *adapter.engine_args(model, context)])["--mtp-depth"], "5")
        spec = self.spec(options={**context, "spec": 1})
        arms.check_spec(spec)
        self.assertEqual(changes.start_flags(["strata", *from_config(arms.patch_config(config, configured))[ENGINE].engine_args(model, spec.options)])["--mtp-depth"], "1")

    def test_engine_flags_go_in_the_patch_not_in_the_servers_command_line(self):
        with self.assertRaisesRegex(arms.ArmError, 'put engine flags in config_patch {"strata_nemochonk": {"extra_args"'):
            arms.check_additions(self.spec(extra_argv=["--promote", "0"]), {})
        arms.check_additions(self.spec(config_patch={"strata_nemochonk": {"extra_args": ["--promote", "0"]}}), {})

    def test_the_flags_that_undo_a_condition_of_the_review_are_refused_before_any_configuration_is_made(self):
        """The adapter refuses them (`firemine.engines.strata_nemochonk.REFUSED_FLAGS`) when the configuration is made; `check_spec` has no configuration, so the arm's own table says it too."""
        for word in ("--expert-profile", "--mmproj", "--port", "--dump-taps", "--dump-all", "--dump-list", "--force", "--ids", "--slot-save-path=/x"):
            with self.subTest(word), self.assertRaisesRegex(arms.ArmError, "arm 'a1': %s is refused: " % word):
                arms.check_additions(self.spec(config_patch={"strata_nemochonk": {"extra_args": [word, "1"]}}), {})
        arms.check_additions(self.spec(engine="strata-q4", config_patch={"strata_q4": {"extra_args": ["--port", "1"]}}), {})  # another engine's flags are its own

    def test_the_variables_that_the_review_of_the_newer_head_forbids_are_refused_in_an_arms_env(self):
        """Conditions 8 and 9 of the README (the review of the fork's head 0f163593): `STRATA_NC_PIN_COLD` and `STRATA_NC_COLD_STAGE_MIB` are never set, `STRATA_PCIE_COLD_PREFILL` only to
        `0`: in the arm's own `env` and in the patch's. The reason is the adapter's own table (`refused_env`)."""
        for name in ("STRATA_NC_PIN_COLD", "STRATA_NC_COLD_STAGE_MIB", "STRATA_PCIE_COLD_PREFILL"):
            for where in ("env", "patch"):
                with self.subTest(name=name, where=where):
                    spec = self.spec(env={name: "1"}) if where == "env" else self.spec(config_patch={"strata_nemochonk": {"env": {name: "1"}}})
                    with self.assertRaises(arms.ArmError) as raised:
                        arms.check_additions(spec, {})
                    self.assertIn("arm 'a1': %s is refused: " % name, str(raised.exception))
                    self.assertIn("README, condition", str(raised.exception))
        arms.check_additions(self.spec(env={"STRATA_PCIE_COLD_PREFILL": "0"}), {})  # the reviewed path
        arms.check_additions(self.spec(config_patch={"strata_nemochonk": {"env": {"STRATA_PCIE_COLD_PREFILL": "0", "STRATA_NC_PIN_COLD": None}}}), {})  # a null removes a variable
        with self.assertRaisesRegex(arms.ArmError, "STRATA_PCIE_COLD_PREFILL is refused"):
            arms.check_additions(self.spec(env={"STRATA_PCIE_COLD_PREFILL": "0"}, config_patch={"strata_nemochonk": {"env": {"STRATA_PCIE_COLD_PREFILL": "1"}}}), {})  # each is read by itself
        arms.check_additions(self.spec(engine="strata-q4", env={"STRATA_NC_PIN_COLD": "1"}, config_patch=None), {})  # the rule is this engine's: another engine's environment is its own

    def test_an_arm_starts_the_engine_without_reading_or_writing_the_expert_profile_unless_it_names_one(self):
        row = {"config": {"max_context": 65536, "kv": "q4_0", "spec": 3, "chunk": 1024, "vram_reserve_mib": 384, "gpu": 0}, "warnings": []}
        for options, expected in (({"max_context": 65536}, "off"), ({"max_context": 65536, "expert_profile": "/runs/p.eprof"}, "/runs/p.eprof")):
            with mock.patch.object(arms, "check_arm", return_value=(object(), object(), options, row)):
                _, _, chosen, _ = arms._choose(None, self.spec(options=options), {})
            self.assertEqual(chosen["expert_profile"], expected)
            self.assertEqual((chosen["max_context"], chosen["spec"], chosen["chunk"]), (65536, 3, 1024))
        other = {"config": {"max_context": 65536}, "warnings": []}  # the rule is this engine's: another engine's start is not given an option it does not have
        with mock.patch.object(arms, "check_arm", return_value=(object(), object(), {"max_context": 65536}, other)):
            self.assertNotIn("expert_profile", arms._choose(None, self.spec(engine="strata-q4"), {})[2])

    def test_the_options_an_arm_sets_for_isolation_are_one_table_that_the_arm_and_the_adoption_read(self):
        """`arms._choose` sets what `arms.ISOLATION_OPTIONS` names for the engine unless the arm names it, and `adopt` leaves the same table out of the launcher's start: there is one table,
        and the engine constant that `_choose` once compared with is gone."""
        self.assertEqual(arms.ISOLATION_OPTIONS, {"strata-nemochonk": {"expert_profile": "off"}})
        self.assertFalse(hasattr(arms, "REPRODUCIBLE_PROFILE_ENGINE") or hasattr(adopt, "ISOLATION_OPTIONS"))
        row = {"config": {"max_context": 65536}, "warnings": []}
        with mock.patch.object(arms, "ISOLATION_OPTIONS", {"strata-q4": {"threads": 2}}), mock.patch.object(arms, "check_arm", return_value=(object(), object(), {"max_context": 65536}, row)):
            self.assertEqual(arms._choose(None, self.spec(engine="strata-q4"), {})[2], {"max_context": 65536, "threads": 2})  # the table is what `_choose` reads, for any engine in it
            self.assertNotIn("expert_profile", arms._choose(None, self.spec(), {})[2])  # and a table without the engine sets nothing

    def test_the_launcher_gives_the_engine_by_itself_what_an_arm_names_for_isolation(self):
        """`adopt` leaves the option's name out of the launcher's options and says in the record that the engine gets the same value: were it another, the adopted start would not be the one that
        the arms measured."""
        adapter = StrataNemochonkAdapter("/e/strata-nemochonk", "/e/python", "/e/tree", self.work)
        model, options = {"id": "m1", "descriptor": {"path": "/m/a.gguf"}}, {"max_context": 65536}
        self.assertEqual(list(arms.ISOLATION_OPTIONS), [ENGINE])  # another engine of the table needs its adapter here
        self.assertEqual(adapter.engine_args(model, options), adapter.engine_args(model, {**options, **arms.ISOLATION_OPTIONS[ENGINE]}))

    def test_a_variant_replaces_the_executable_and_the_tree_of_the_engine(self):
        lab = os.path.join(self.work, "lab")
        with mock.patch.object(paths, "lab_root", return_value=lab):
            tree = os.path.join(self.work, "tree")
            server = os.path.join(tree, variants.STRATA_SERVER)
            os.makedirs(os.path.dirname(server))
            open(server, "w", encoding="utf-8").close()
            directory = variants.variant_dir("nc1")
            build = os.path.join(directory, "build", "strata-nemochonk")
            os.makedirs(os.path.dirname(build))
            with open(build, "w", encoding="utf-8") as stream:
                stream.write("a variant's engine\n")
            binaries = {"exe": build, "server": server}
            record = {"id": "nc1", "family": ENGINE, "flavour": None, "tree": {"dest": tree}, "diff_sha256": "d" * 64, "build_argv": [], "built": "2026-12-18T10:00:00+01:00",
                      "binaries": binaries, "sha256": variants.identity(ENGINE, binaries)}
            with open(os.path.join(directory, "VARIANT.json"), "w", encoding="utf-8") as stream:
                json.dump(record, stream)
            config = config_module.load({"data_dir": os.path.join(self.work, "data"), "state_dir": os.path.join(self.work, "state")}, env={},
                                        file_path=os.path.join(self.work, "none.json"))
            adapter = arms.arm_app(config, self.spec(variant="nc1")).adapters[ENGINE]
            self.assertEqual((adapter.exe, adapter.root), (build, tree))
            for engine in ("strata-q4", "strata"):  # a variant of another family is not this engine's
                with self.assertRaisesRegex(arms.ArmError, "variant nc1 is a strata-nemochonk build, not one for %s" % engine):
                    arms.arm_app(config, self.spec(engine=engine, variant="nc1"))
            with open(build, "a", encoding="utf-8") as stream:
                stream.write("changed\n")
            with self.assertRaisesRegex(arms.ArmError, "changed since it was built"):
                arms.arm_app(config, self.spec(variant="nc1"))
            with open(build, "w", encoding="utf-8") as stream:
                stream.write("a variant's engine\n")
            with open(server, "a", encoding="utf-8") as stream:  # the server's tree is part of what was built
                stream.write("# changed\n")
            with self.assertRaisesRegex(arms.ArmError, "changed since it was built"):
                arms.arm_app(config, self.spec(variant="nc1"))


class KnobTest(unittest.TestCase):
    def test_the_catalog_has_the_engines_knobs_each_checked_against_its_adapter(self):
        found = [knob for knob in knobs.load() if ENGINE in knob["engines"]]
        self.assertEqual(sorted(knob["id"] for knob in found), ["chunk", "cpu_threads", "cuda_graph", "elastic", "expert_heat", "lookup", "mtp_depth", "mtp_min_p", "promote"])
        for knob in found:
            self.assertEqual(knob["engines"], [ENGINE])
            self.assertEqual(knob["exact"], "rounding", knob["id"])  # none of them is bitwise: the sources say why (the CPU sum's order, the batch, the kernel)
            self.assertNotEqual(knob["numerics"], knobs.KL, knob["id"])  # the engine has no per-position distribution for `overgear numerics`
            self.assertIn("overgear.ncnumerics", knob["numerics"])
        self.assertIs(knobs.ADAPTERS[ENGINE], StrataNemochonkAdapter)
        by_id = {knob["id"]: knob for knob in found}
        self.assertTrue(by_id["chunk"]["acts_at_fill"])
        self.assertTrue(by_id["cpu_threads"]["depends_on_ram"])
        self.assertEqual(by_id["mtp_depth"]["requires"], ["drafts"])

    def test_the_catalog_file_is_in_the_documents(self):
        with open(os.path.join(REPO, "overgear", "docs", "KNOBS.md"), encoding="utf-8") as stream:
            text = stream.read()
        for knob in ("cpu_threads", "chunk", "mtp_depth", "promote"):
            self.assertIn("`%s`" % knob, text)

if __name__ == "__main__":
    unittest.main()
